"""High-level tables used by clean analysis notebooks."""

from __future__ import annotations

from itertools import combinations
from time import perf_counter
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .events import (
    event_config,
    event_locked_continuous,
    event_locked_rate,
    modulation_metrics,
    session_event_times,
)
from .io import group_sessions_by_experiment
from .ccg_nulls import spike_ccg_null
from .shift_lookup import circular_pearson_lookup
from .event_nulls import event_shift_null, event_shift_null_target
from .synchrony import (
    bh_fdr,
    compute_segmented_correlogram,
    jitter_significance,
    pair_synchrony,
    segmented_jitter_significance,
    segmented_pair_synchrony,
)


def session_summary(sessions: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "experiment": session["experiment_name"],
                "session": session["session_name"],
                "duration_s": session["duration_ms"] / 1000.0,
                "n_cells": session["n_cells"],
                "ss_spikes": int(sum(len(values) for values in session["spike_times_ss"])),
                "cs_spikes": int(sum(len(values) for values in session["spike_times_cs"])),
                "fs_hz": session["fs_from_time"],
            }
            for session in sessions
        ]
    )


def pairwise_synchrony_table(
    sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
    include_null: bool = True,
) -> pd.DataFrame:
    """Pool repeated sessions within experiments; never align unrelated folders."""
    rows = []
    seed = int(settings["significance"]["seed"])
    rng = np.random.default_rng(seed)
    for experiment in group_sessions_by_experiment(sessions):
        for spike_type in ("ss", "cs"):
            for i, j in combinations(range(experiment["n_cells"]), 2):
                segments = [
                    (
                        session[f"spike_times_{spike_type}"][i],
                        session[f"spike_times_{spike_type}"][j],
                        float(session["time_ms"][0]),
                        float(session["time_ms"][-1]),
                    )
                    for session in experiment["sessions"]
                ]
                if include_null:
                    result = segmented_jitter_significance(segments, spike_type, settings, rng=rng)
                else:
                    result = {
                        "value": segmented_pair_synchrony(segments, spike_type, settings),
                        "p": np.nan,
                        "z": np.nan,
                    }
                rows.append(
                    {
                        "experiment": experiment["experiment_name"],
                        "experiment_folder": experiment["experiment_folder"],
                        "session": f"pooled_{experiment['n_sessions']}_sessions",
                        "n_sessions": experiment["n_sessions"],
                        "spike_type": spike_type.upper(),
                        "cell_i": experiment["cell_names"][i],
                        "cell_j": experiment["cell_names"][j],
                        "cell_i_index": i,
                        "cell_j_index": j,
                        "value": result["value"],
                        "p": result["p"],
                        "z": result["z"],
                    }
                )
    table = pd.DataFrame(rows, columns=['experiment', 'experiment_folder', 'session', 'n_sessions', 'spike_type', 'cell_i', 'cell_j', 'cell_i_index', 'cell_j_index', 'value', 'p', 'z'])
    if table.empty:
        return table.assign(q=np.nan)
    table["q"] = np.nan
    for spike_type in ("SS", "CS"):
        indices = table.index[table["spike_type"] == spike_type]
        table.loc[indices, "q"] = bh_fdr(table.loc[indices, "p"].to_numpy())
    return table


def event_modulation_table(
    sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
    event_type: str = "air_puff",
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    rows = []
    skipped = []
    for session in sessions:
        events = session_event_times(session, settings, event_type)
        if events.size == 0:
            skipped.append(
                {
                    "experiment": session["experiment_name"],
                    "session": session["session_name"],
                    "event_type": event_type,
                    "reason": session.get(f"{event_type}_event_source", "no_valid_event"),
                }
            )
            continue
        for event_index, event_time in enumerate(events):
            for spike_type in ("ss", "cs"):
                event_cfg = event_config(settings, event_type)[spike_type]
                for cell_index, spikes in enumerate(session[f"spike_times_{spike_type}"]):
                    metrics = modulation_metrics(
                        spikes,
                        event_time,
                        event_cfg["baseline_ms"],
                        event_cfg["response_ms"],
                    )
                    rows.append(
                        {
                            "experiment": session["experiment_name"],
                            "session": session["session_name"],
                            "event_index": event_index,
                            "event_time_ms": event_time,
                            "event_type": event_type,
                            "spike_type": spike_type.upper(),
                            "cell": session["cell_names"][cell_index],
                            **metrics,
                        }
                    )
    return pd.DataFrame(rows), skipped


def event_rate_curves_by_cell(
    sessions: list[dict[str, Any]],
    spike_type: str,
    settings: Mapping[str, Any],
    event_type: str = "air_puff",
) -> tuple[np.ndarray, dict[tuple[str, str, str], np.ndarray]]:
    """Collect peri-event firing-rate trials by experiment and cell identity."""
    spike_type = spike_type.lower()
    root_cfg = event_config(settings, event_type)
    cfg = root_cfg[spike_type]
    curves: dict[tuple[str, str, str], list[np.ndarray]] = {}
    centers = np.array([], dtype=float)
    for session in sessions:
        events = session_event_times(session, settings, event_type)
        for event_time in events:
            for cell_index, cell_name in enumerate(session["cell_names"]):
                centers, rate = event_locked_rate(
                    session[f"spike_times_{spike_type}"][cell_index],
                    event_time,
                    root_cfg["plot_window_ms"],
                    cfg["peth_bin_ms"],
                )
                key = (
                    str(session["experiment_folder"]),
                    str(session["experiment_name"]),
                    str(cell_name),
                )
                curves.setdefault(key, []).append(rate)
    return centers, {
        key: np.asarray(values, dtype=float) for key, values in curves.items()
    }


def event_vm_curves_by_cell(
    processed_sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
    event_type: str = "air_puff",
) -> tuple[np.ndarray, dict[tuple[str, str, str], np.ndarray]]:
    """Collect baseline-subtracted peri-event Vm trials by cell identity."""
    root_cfg = event_config(settings, event_type)
    cfg = root_cfg["vm"]
    start, end = map(float, root_cfg["plot_window_ms"])
    step = float(cfg["peth_step_ms"])
    relative = np.arange(start, end + 0.5 * step, step)
    baseline_mask = (
        (relative >= float(cfg["baseline_ms"][0]))
        & (relative <= float(cfg["baseline_ms"][1]))
    )
    multiplier = -100.0 if bool(cfg["display_inverted"]) else 100.0
    curves: dict[tuple[str, str, str], list[np.ndarray]] = {}
    for session in processed_sessions:
        events = session_event_times(session, settings, event_type)
        for event_time in events:
            for cell_index, cell_name in enumerate(session["cell_names"]):
                trace = event_locked_continuous(
                    session.get("event_vm_time_ms", session["time_ms"]),
                    session["event_vm"][:, cell_index],
                    event_time,
                    relative,
                )
                baseline = np.nanmean(trace[baseline_mask])
                if np.isfinite(baseline):
                    trace = multiplier * (trace - baseline)
                key = (
                    str(session["experiment_folder"]),
                    str(session["experiment_name"]),
                    str(cell_name),
                )
                curves.setdefault(key, []).append(trace)
    return relative, {
        key: np.asarray(values, dtype=float) for key, values in curves.items()
    }


def event_vm_standardized_curves_by_cell(
    processed_sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
    event_type: str = "air_puff",
) -> tuple[np.ndarray, dict[tuple[str, str, str], np.ndarray]]:
    """Trial-baseline-subtracted Vm divided by native raw baseline SD.

    SD is measured before filtering/masking in each trial's configured Vm
    baseline window. Both signals use session-median dF/F units, so the ratio
    is dimensionless. Trials with unavailable/constant baselines are omitted.
    """
    cfg = event_config(settings, event_type)
    vm_cfg = cfg["vm"]
    step = float(vm_cfg["peth_step_ms"])
    relative = np.arange(float(cfg["plot_window_ms"][0]),
                         float(cfg["plot_window_ms"][1]) + .5 * step, step)
    left, right = map(float, vm_cfg["baseline_ms"])
    baseline = (relative >= left) & (relative <= right)
    polarity = -1.0 if vm_cfg["display_inverted"] else 1.0
    curves = {}
    for session in processed_sessions:
        native_time = session["time_ms"]
        for event in session_event_times(session, settings, event_type):
            raw_baseline = (native_time >= event + left) & (native_time <= event + right)
            for cell, name in enumerate(session["cell_names"]):
                raw = session["normalized_dff"][raw_baseline, cell]
                raw = raw[np.isfinite(raw)]
                scale = np.std(raw, ddof=1) if len(raw) >= 2 else np.nan
                if not np.isfinite(scale) or scale <= 1e-12:
                    continue
                trace = event_locked_continuous(
                    session["event_vm_time_ms"], session["event_vm"][:, cell], event, relative
                )
                center = np.nanmean(trace[baseline])
                if not np.isfinite(center):
                    continue
                key = (str(session["experiment_folder"]), str(session["experiment_name"]), str(name))
                curves.setdefault(key, []).append(polarity * (trace - center) / scale)
    return relative, {key: np.asarray(trials) for key, trials in curves.items()}


def event_window_synchrony_table(
    sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
    event_type: str = "air_puff",
    progress: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Compare baseline and response synchrony with the globally selected metric/null."""
    rows = []
    skipped = []
    rng = np.random.default_rng(int(settings["significance"]["seed"]))
    test_each_trial = bool(event_config(settings, event_type).get("per_trial_synchrony_null", False))
    for session_number, session in enumerate(sessions, 1):
        events = session_event_times(session, settings, event_type)
        if progress:
            print(f"  {event_type} synchrony: session {session_number}/{len(sessions)} "
                  f"({session['session_name']}), {len(events)} events, "
                  f"per-trial null {'on' if test_each_trial else 'off'}", flush=True)
        if events.size == 0:
            skipped.append(
                {
                    "experiment": session["experiment_name"],
                    "session": session["session_name"],
                    "event_type": event_type,
                    "reason": session.get(f"{event_type}_event_source", "no_valid_event"),
                }
            )
            continue
        for event_index, event_time in enumerate(events):
            for spike_type in ("ss", "cs"):
                trains = session[f"spike_times_{spike_type}"]
                event_cfg = event_config(settings, event_type)[spike_type]
                windows = {
                    "baseline": event_cfg["synchrony_baseline_ms"],
                    "response": event_cfg["synchrony_response_ms"],
                }
                for i, j in combinations(range(session["n_cells"]), 2):
                    pair_results = {}
                    for phase, relative_window in windows.items():
                        start_ms = float(event_time + relative_window[0])
                        end_ms = float(event_time + relative_window[1])
                        if test_each_trial:
                            pair_results[phase] = jitter_significance(
                                trains[i], trains[j], start_ms, end_ms, spike_type, settings, rng=rng
                            )
                        else:
                            pair_results[phase] = {
                                "value": pair_synchrony(
                                    trains[i], trains[j], start_ms, end_ms, spike_type, settings
                                ),
                                "p": np.nan,
                            }
                    rows.append(
                        {
                            "experiment": session["experiment_name"],
                            "session": session["session_name"],
                            "event_index": event_index,
                            "event_type": event_type,
                            "spike_type": spike_type.upper(),
                            "cell_i": session["cell_names"][i],
                            "cell_j": session["cell_names"][j],
                            "baseline_value": pair_results["baseline"]["value"],
                            "response_value": pair_results["response"]["value"],
                            "delta_value": pair_results["response"]["value"] - pair_results["baseline"]["value"],
                            "baseline_p": pair_results["baseline"]["p"],
                            "response_p": pair_results["response"]["p"],
                        }
                    )
    table = pd.DataFrame(rows, columns=['experiment', 'session', 'event_index', 'event_type', 'spike_type', 'cell_i', 'cell_j', 'baseline_value', 'response_value', 'delta_value', 'baseline_p', 'response_p'])
    if not table.empty:
        table["baseline_q"] = np.nan
        table["response_q"] = np.nan
        for spike_type in ("SS", "CS"):
            indices = table.index[table["spike_type"] == spike_type]
            table.loc[indices, "baseline_q"] = bh_fdr(table.loc[indices, "baseline_p"].to_numpy())
            table.loc[indices, "response_q"] = bh_fdr(table.loc[indices, "response_p"].to_numpy())
    return table, skipped


def event_pair_correlogram_table(
    sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
    event_type: str = "air_puff",
    progress: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Pool event windows within each experiment/pair and retain CCG curves."""
    root_cfg = event_config(settings, event_type)
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    rng = np.random.default_rng(int(settings["significance"]["seed"]))
    show_null = bool(root_cfg.get("compute_ccg_null_curves", False))
    pooled_settings = dict(settings)
    pooled_settings["significance"] = dict(settings["significance"])
    pooled_settings["significance"]["n_null_shuffles"] = int(
        root_cfg.get("pooled_ccg_n_null_shuffles", settings["significance"]["n_null_shuffles"])
    )
    for experiment in group_sessions_by_experiment(sessions):
        events_by_session: list[tuple[dict[str, Any], np.ndarray]] = []
        for session in experiment["sessions"]:
            events = session_event_times(session, settings, event_type)
            if events.size:
                events_by_session.append((session, events))
            else:
                skipped.append({
                    "experiment": session["experiment_name"],
                    "session": session["session_name"],
                    "event_type": event_type,
                    "reason": session.get(f"{event_type}_event_source", "no_valid_event"),
                })
        if not events_by_session:
            continue
        for spike_type in ("ss", "cs"):
            started = perf_counter()
            n_pairs = experiment["n_cells"] * (experiment["n_cells"] - 1) // 2
            if progress:
                print(f"  {event_type} CCG: {experiment['experiment_name']} {spike_type.upper()}, "
                      f"0/{n_pairs} pairs, {sum(len(events) for _, events in events_by_session)} "
                      f"events, {pooled_settings['significance']['n_null_shuffles']} "
                      f"scalar jitters, display null {'on' if show_null else 'off'}", flush=True)
            spike_cfg = root_cfg[spike_type]
            sync_cfg = settings["synchrony"][spike_type]
            windows = {
                "baseline": spike_cfg["synchrony_baseline_ms"],
                "response": spike_cfg["synchrony_response_ms"],
            }
            for pair_number, (i, j) in enumerate(combinations(range(experiment["n_cells"]), 2), 1):
                for phase, relative_window in windows.items():
                    start_rel, end_rel = map(float, relative_window)
                    segments = []
                    reference_segments = []
                    target_segments = []
                    trial_groups = []
                    for session, events in events_by_session:
                        trains = session[f"spike_times_{spike_type}"]
                        for event_time in events:
                            start_abs = float(event_time + start_rel)
                            end_abs = float(event_time + end_rel)
                            if start_abs < session['time_ms'][0] or end_abs > session['time_ms'][-1]:
                                continue
                            reference = np.asarray(trains[i], dtype=float)
                            target = np.asarray(trains[j], dtype=float)
                            reference = reference[(reference >= start_abs) & (reference < end_abs)] - start_abs
                            target = target[(target >= start_abs) & (target < end_abs)] - start_abs
                            duration = end_abs - start_abs
                            segments.append((reference, target, 0.0, duration))
                            reference_segments.append(reference)
                            target_segments.append(target)
                            trial_groups.append(session['session_name'])
                    if not segments:
                        continue
                    result = segmented_jitter_significance(
                        segments, spike_type, pooled_settings, rng=rng
                    )
                    lag, curve = compute_segmented_correlogram(
                        reference_segments,
                        target_segments,
                        float(sync_cfg["ccg_bin_ms"]),
                        float(sync_cfg["ccg_window_ms"]),
                        normalization=settings["synchrony"]["ccg"]["normalization"],
                    )
                    rows.append({
                        "experiment": experiment["experiment_name"],
                        "experiment_folder": experiment["experiment_folder"],
                        "event_type": event_type,
                        "spike_type": spike_type.upper(),
                        "phase": phase,
                        "cell_i": experiment["cell_names"][i],
                        "cell_j": experiment["cell_names"][j],
                        "cell_i_index": i,
                        "cell_j_index": j,
                        "n_windows": len(segments),
                        "value": result["value"],
                        "p": result["p"],
                        "z": result["z"],
                        "lag_ms": lag,
                        "ccg": curve,
                        "ccg_null": spike_ccg_null(
                            segments, spike_type, settings,
                            key=(experiment['experiment_folder'], event_type, i, j, phase),
                            trial_groups=trial_groups) if show_null else None,
                    })
                if progress and (pair_number == 1 or pair_number % 5 == 0 or pair_number == n_pairs):
                    print(f"    {spike_type.upper()} pair {pair_number}/{n_pairs} "
                          f"in {perf_counter() - started:.1f} s", flush=True)
    table = pd.DataFrame(rows, columns=['experiment', 'experiment_folder', 'event_type', 'spike_type', 'phase', 'cell_i', 'cell_j', 'cell_i_index', 'cell_j_index', 'n_windows', 'value', 'p', 'z', 'lag_ms', 'ccg', 'ccg_null'])
    if table.empty:
        return table.assign(q=np.nan), skipped
    table["q"] = np.nan
    for spike_type in ("SS", "CS"):
        for phase in ("baseline", "response"):
            indices = table.index[(table.spike_type == spike_type) & (table.phase == phase)]
            table.loc[indices, "q"] = bh_fdr(table.loc[indices, "p"].to_numpy())
    return table, skipped


def _fisher_pool(correlations: list[float], weights: list[float]) -> float:
    if not correlations:
        return np.nan
    clipped = np.clip(np.asarray(correlations, dtype=float), -0.999999, 0.999999)
    return float(np.tanh(np.average(np.arctanh(clipped), weights=weights)))


def _pair_correlation(a: Any, b: Any, metric: str, minimum_samples: int = 4) -> float:
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    good = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(good)) < int(minimum_samples):
        return np.nan
    a, b = a[good], b[good]
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return np.nan
    if str(metric).lower() == "spearman":
        a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1])


def _empirical_p(observed: float, null: np.ndarray, tail: str) -> float:
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if not np.isfinite(observed) or not null.size:
        return np.nan
    tail = str(tail).lower()
    if tail == "right":
        extreme = np.sum(null >= observed)
    elif tail == "left":
        extreme = np.sum(null <= observed)
    else:
        center = float(np.nanmedian(null))
        extreme = np.sum(np.abs(null - center) >= abs(observed - center))
    return float((extreme + 1.0) / (null.size + 1.0))


def _random_circular_shift(
    n_samples: int,
    minimum_samples: int,
    rng: np.random.Generator,
) -> int | None:
    if n_samples <= 2 * minimum_samples + 1:
        return None
    return int(rng.integers(minimum_samples, n_samples - minimum_samples + 1))


def _metric_summary(
    observed: float,
    null: np.ndarray,
    tail: str,
) -> tuple[float, float]:
    finite = np.asarray(null, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return np.nan, np.nan
    p_value = _empirical_p(observed, finite, tail)
    z_value = float((observed - np.mean(finite)) / (np.std(finite) + 1e-12))
    return p_value, z_value


def _session_count_matrix(session: Mapping[str, Any], bin_ms: float) -> tuple[np.ndarray, np.ndarray]:
    start = float(session["time_ms"][0])
    stop = float(session["time_ms"][-1])
    n_bins = int(np.floor((stop - start) / float(bin_ms)))
    if n_bins < 1:
        return np.empty((0, session["n_cells"])), np.array([], dtype=float)
    edges = start + np.arange(n_bins + 1, dtype=float) * float(bin_ms)
    counts = np.column_stack(
        [np.histogram(spikes, bins=edges)[0] for spikes in session["spike_times_ss"]]
    ).astype(float)
    return counts, edges[:-1] + 0.5 * float(bin_ms)


def ss_rate_correlation_table(
    sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
) -> pd.DataFrame:
    """Pool 100-ms SS count co-modulation across repeated sessions."""
    cfg = settings["ss_rate_correlation"]
    metric = str(cfg["method"]).lower()
    rows = []
    rng = np.random.default_rng(int(settings["significance"]["seed"]) + 104729)
    for experiment in group_sessions_by_experiment(sessions):
        count_sessions = []
        for session in experiment["sessions"]:
            counts, _ = _session_count_matrix(session, float(cfg["bin_ms"]))
            if len(counts) >= 4:
                count_sessions.append(counts)
        for i, j in combinations(range(experiment["n_cells"]), 2):
            observed_values, weights = [], []
            pair_sessions = []
            for counts in count_sessions:
                values_a = rankdata(counts[:, i])
                values_b = rankdata(counts[:, j])
                value = _pair_correlation(values_a, values_b, "pearson")
                if np.isfinite(value):
                    observed_values.append(value)
                    weights.append(max(len(counts) - 3, 1))
                    pair_sessions.append((values_a, values_b))
            observed = _fisher_pool(observed_values, weights)
            null = np.full(int(cfg["n_null_shuffles"]), np.nan)
            for shuffle_index in range(len(null)):
                values, null_weights = [], []
                for values_a, values_b in pair_sessions:
                    minimum = max(1, int(np.ceil(float(cfg["minimum_shift_ms"]) / float(cfg["bin_ms"]))))
                    shift = _random_circular_shift(len(values_b), minimum, rng)
                    if shift is None:
                        continue
                    value = _pair_correlation(
                        values_a, np.roll(values_b, shift), "pearson"
                    )
                    if np.isfinite(value):
                        values.append(value)
                        null_weights.append(max(len(values_b) - 3, 1))
                null[shuffle_index] = _fisher_pool(values, null_weights)
            p_value, z_value = _metric_summary(
                observed, null, settings["significance"]["tail"]
            )
            rows.append(
                {
                    "experiment": experiment["experiment_name"],
                    "experiment_folder": experiment["experiment_folder"],
                    "session": f"pooled_{experiment['n_sessions']}_sessions",
                    "n_sessions": experiment["n_sessions"],
                    "cell_i": experiment["cell_names"][i],
                    "cell_j": experiment["cell_names"][j],
                    "cell_i_index": i,
                    "cell_j_index": j,
                    "metric": metric,
                    "bin_ms": float(cfg["bin_ms"]),
                    "ss_spearman_rho": observed,
                    "value": observed,
                    "p": p_value,
                    "z": z_value,
                }
            )
    table = pd.DataFrame(rows, columns=['experiment', 'experiment_folder', 'session', 'n_sessions', 'cell_i', 'cell_j', 'cell_i_index', 'cell_j_index', 'metric', 'bin_ms', 'ss_spearman_rho', 'value', 'p', 'z'])
    if table.empty:
        return table.assign(q=np.nan)
    table["q"] = np.nan
    for experiment_folder in table["experiment_folder"].unique():
        indices = table.index[table["experiment_folder"] == experiment_folder]
        table.loc[indices, "q"] = bh_fdr(table.loc[indices, "p"].to_numpy())
    return table


def _event_indices(
    time_ms: np.ndarray,
    event_times: np.ndarray,
    relative_window: Any,
) -> list[np.ndarray]:
    start, stop = map(float, relative_window)
    return [
        np.flatnonzero((time_ms >= event + start) & (time_ms < event + stop))
        for event in np.asarray(event_times, dtype=float)
    ]


def _event_segment_pool(
    session_records: list[dict[str, Any]],
    metric: str,
    shifted: bool = False,
    shifts: list[int | None] | None = None,
) -> float:
    values, weights = [], []
    for record_index, record in enumerate(session_records):
        b = record["b"]
        if shifted:
            shift = None if shifts is None else shifts[record_index]
            if shift is None:
                continue
            b = np.roll(b, shift)
        for indices in record["indices"]:
            value = _pair_correlation(record["a"][indices], b[indices], metric)
            if np.isfinite(value):
                values.append(value)
                weights.append(max(len(indices) - 3, 1))
    return _fisher_pool(values, weights)


def event_ss_rate_correlation_table(
    sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
    event_type: str = "air_puff",
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Compare SS-rate Spearman co-modulation before and after an event."""
    cfg = settings["ss_rate_correlation"]
    root_cfg = event_config(settings, event_type)
    windows = {
        "baseline": root_cfg["ss"]["synchrony_baseline_ms"],
        "response": root_cfg["ss"]["synchrony_response_ms"],
    }
    rows, skipped = [], []
    rng = np.random.default_rng(int(settings["significance"]["seed"]) + 130363)
    for experiment in group_sessions_by_experiment(sessions):
        prepared = []
        for session in experiment["sessions"]:
            events = session_event_times(session, settings, event_type)
            if not events.size:
                skipped.append(
                    {
                        "experiment": session["experiment_name"],
                        "session": session["session_name"],
                        "event_type": event_type,
                        "reason": session.get(f"{event_type}_event_source", "no_valid_event"),
                    }
                )
                continue
            counts, centers = _session_count_matrix(session, float(cfg["bin_ms"]))
            if len(counts) >= 4:
                prepared.append((session, counts, centers, events))
        for i, j in combinations(range(experiment["n_cells"]), 2):
            for phase, relative_window in windows.items():
                records = []
                for _, counts, centers, events in prepared:
                    records.append(
                        {
                            "a": counts[:, i],
                            "b": counts[:, j],
                            "indices": _event_indices(centers, events, relative_window),
                            "fs": 1000.0 / float(cfg["bin_ms"]),
                        }
                    )
                observed = _event_segment_pool(records, "spearman")
                null = np.full(int(cfg["n_null_shuffles"]), np.nan)
                shift_rows = []
                for shuffle_index in range(len(null)):
                    shifts = [
                        _random_circular_shift(
                            len(record["b"]),
                            max(1, int(np.ceil(float(cfg["minimum_shift_ms"]) * record["fs"] / 1000.0))),
                            rng,
                        )
                        for record in records
                    ]
                    shift_rows.append(shifts)
                null = event_shift_null(records, 'spearman', shift_rows)
                p_value, z_value = _metric_summary(
                    observed, null, settings["significance"]["tail"]
                )
                rows.append(
                    {
                        "experiment": experiment["experiment_name"],
                        "experiment_folder": experiment["experiment_folder"],
                        "event_type": event_type,
                        "phase": phase,
                        "cell_i": experiment["cell_names"][i],
                        "cell_j": experiment["cell_names"][j],
                        "cell_i_index": i,
                        "cell_j_index": j,
                        "metric": "spearman",
                        "bin_ms": float(cfg["bin_ms"]),
                        "value": observed,
                        "p": p_value,
                        "z": z_value,
                    }
                )
    table = pd.DataFrame(rows, columns=['experiment', 'experiment_folder', 'event_type', 'phase', 'cell_i', 'cell_j', 'cell_i_index', 'cell_j_index', 'metric', 'bin_ms', 'value', 'p', 'z'])
    if table.empty:
        return table.assign(q=np.nan), skipped
    table["q"] = np.nan
    for experiment_folder in table["experiment_folder"].unique():
        for phase in ("baseline", "response"):
            indices = table.index[
                (table["experiment_folder"] == experiment_folder)
                & (table["phase"] == phase)
            ]
            table.loc[indices, "q"] = bh_fdr(table.loc[indices, "p"].to_numpy())
    return table, skipped


def subthreshold_pair_table(
    processed_sessions: list[dict[str, Any]],
    settings: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Pool Pearson and Spearman Vm correlations with the same shift null."""
    rows = []
    rng = np.random.default_rng(
        int(settings["significance"]["seed"]) if settings is not None else 123
    )
    for experiment in group_sessions_by_experiment(processed_sessions):
        for i, j in combinations(range(experiment["n_cells"]), 2):
            correlations = {"pearson": [], "spearman": []}
            weights = {"pearson": [], "spearman": []}
            valid_sessions = []
            for session in experiment["sessions"]:
                values = np.asarray(session.get("analysis_vm", session["subthreshold"]), dtype=float)
                good = np.isfinite(values[:, i]) & np.isfinite(values[:, j])
                n_good = int(np.sum(good))
                if n_good < 50 or np.std(values[good, i]) <= 0 or np.std(values[good, j]) <= 0:
                    continue
                for metric in ("pearson", "spearman"):
                    value = _pair_correlation(values[good, i], values[good, j], metric, 50)
                    if np.isfinite(value):
                        correlations[metric].append(value)
                        weights[metric].append(max(n_good - 3, 1))
                trace_a, trace_b = values[good, i], values[good, j]
                valid_sessions.append(
                    (
                        trace_a,
                        trace_b,
                        rankdata(trace_a),
                        rankdata(trace_b),
                        float(session.get("analysis_vm_fs", session["fs"])),
                    )
                )
            observed = {
                metric: _fisher_pool(correlations[metric], weights[metric])
                for metric in ("pearson", "spearman")
            }
            inference = {
                metric: {"p": np.nan, "z": np.nan}
                for metric in ("pearson", "spearman")
            }
            if settings is not None and valid_sessions:
                cfg = settings["subthreshold"]
                n_null = int(cfg["n_null_shuffles"])
                null = {
                    metric: np.full(n_null, np.nan, dtype=float)
                    for metric in ("pearson", "spearman")
                }
                shift_lookups = [
                    (circular_pearson_lookup(a, b), circular_pearson_lookup(ra, rb))
                    for a, b, ra, rb, _ in valid_sessions
                ]
                for shuffle_index in range(n_null):
                    shifted_correlations = {"pearson": [], "spearman": []}
                    shifted_weights = {"pearson": [], "spearman": []}
                    for session_index, (trace_a, trace_b, ranked_a, ranked_b, fs) in enumerate(valid_sessions):
                        n_samples = len(trace_b)
                        minimum = max(1, int(np.ceil(float(cfg["minimum_shift_ms"]) * fs / 1000.0)))
                        shift = _random_circular_shift(n_samples, minimum, rng)
                        if shift is None:
                            continue
                        n_good = len(trace_a)
                        for metric, lookup in (
                            ("pearson", shift_lookups[session_index][0]),
                            ("spearman", shift_lookups[session_index][1]),
                        ):
                            value = lookup[shift]
                            if np.isfinite(value):
                                shifted_correlations[metric].append(value)
                                shifted_weights[metric].append(max(n_good - 3, 1))
                    for metric in ("pearson", "spearman"):
                        null[metric][shuffle_index] = _fisher_pool(
                            shifted_correlations[metric], shifted_weights[metric]
                        )
                for metric in ("pearson", "spearman"):
                    p_value, z_value = _metric_summary(
                        observed[metric], null[metric], settings["significance"]["tail"]
                    )
                    inference[metric] = {"p": p_value, "z": z_value}
            rows.append(
                {
                    "experiment": experiment["experiment_name"],
                    "experiment_folder": experiment["experiment_folder"],
                    "session": f"pooled_{experiment['n_sessions']}_sessions",
                    "n_sessions": experiment["n_sessions"],
                    "cell_i": experiment["cell_names"][i],
                    "cell_j": experiment["cell_names"][j],
                    "cell_i_index": i,
                    "cell_j_index": j,
                    "vm_pearson_r": observed["pearson"],
                    "vm_spearman_rho": observed["spearman"],
                    "pearson_p": inference["pearson"]["p"],
                    "pearson_z": inference["pearson"]["z"],
                    "spearman_p": inference["spearman"]["p"],
                    "spearman_z": inference["spearman"]["z"],
                    "p": inference["pearson"]["p"],
                    "z": inference["pearson"]["z"],
                }
            )
    table = pd.DataFrame(rows, columns=['experiment', 'experiment_folder', 'session', 'n_sessions', 'cell_i', 'cell_j', 'cell_i_index', 'cell_j_index', 'vm_pearson_r', 'vm_spearman_rho', 'pearson_p', 'pearson_z', 'spearman_p', 'spearman_z', 'p', 'z'])
    if table.empty:
        return table.assign(
            pearson_q=np.nan, spearman_q=np.nan, q=np.nan
        )
    table["pearson_q"] = np.nan
    table["spearman_q"] = np.nan
    for experiment_folder in table["experiment_folder"].unique():
        indices = table.index[table["experiment_folder"] == experiment_folder]
        table.loc[indices, "pearson_q"] = bh_fdr(
            table.loc[indices, "pearson_p"].to_numpy()
        )
        table.loc[indices, "spearman_q"] = bh_fdr(
            table.loc[indices, "spearman_p"].to_numpy()
        )
    table["q"] = table["pearson_q"]
    return table


def event_vm_correlation_table(
    processed_sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
    event_type: str = "air_puff",
    progress: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Pool event-window Vm Pearson and Spearman correlations across trials/sessions."""
    root_cfg = event_config(settings, event_type)
    windows = {
        "baseline": root_cfg["vm"]["correlation_baseline_ms"],
        "response": root_cfg["vm"]["correlation_response_ms"],
    }
    cfg = settings["subthreshold"]
    rows, skipped = [], []
    rng = np.random.default_rng(int(settings["significance"]["seed"]) + 155921)
    for experiment in group_sessions_by_experiment(processed_sessions):
        prepared = []
        for session in experiment["sessions"]:
            events = session_event_times(session, settings, event_type)
            if not events.size:
                skipped.append(
                    {
                        "experiment": session["experiment_name"],
                        "session": session["session_name"],
                        "event_type": event_type,
                        "reason": session.get(f"{event_type}_event_source", "no_valid_event"),
                    }
                )
                continue
            values = np.asarray(session.get("analysis_vm", session["subthreshold"]), dtype=float)
            time_ms = np.asarray(
                session.get("analysis_vm_time_ms", session["time_ms"]), dtype=float
            )
            fs = float(session.get("analysis_vm_fs", session["fs"]))
            prepared.append((values, time_ms, fs, events))
        phase_records = {
            phase: [
                {"values": values, "indices": _event_indices(time_ms, events, window), "fs": fs}
                for values, time_ms, fs, events in prepared
            ]
            for phase, window in windows.items()
        }
        results = {}
        started = perf_counter()
        for j in range(1, experiment["n_cells"]):
            for phase in windows:
                target_records = phase_records[phase]
                for metric in ("pearson", "spearman"):
                    shift_rows = [
                        [
                            _random_circular_shift(
                                len(record["values"]),
                                max(1, int(np.ceil(
                                    float(cfg["minimum_shift_ms"]) * record["fs"] / 1000.0
                                ))),
                                rng,
                            )
                            for record in target_records
                        ]
                        for _ in range(int(cfg["n_null_shuffles"]))
                    ]
                    nulls = event_shift_null_target(target_records, j, metric, shift_rows)
                    for i in range(j):
                        pair_records = [
                            {"a": record["values"][:, i], "b": record["values"][:, j],
                             "indices": record["indices"]}
                            for record in target_records
                        ]
                        observed = _event_segment_pool(pair_records, metric)
                        p_value, z_value = _metric_summary(
                            observed, nulls[:, i], settings["significance"]["tail"]
                        )
                        results[(i, j, phase, metric)] = (observed, p_value, z_value)
            if progress:
                elapsed = perf_counter() - started
                total_targets = experiment["n_cells"] - 1
                completed_pairs = j * (j + 1) // 2
                total_pairs = total_targets * (total_targets + 1) // 2
                estimate = elapsed * (total_pairs - completed_pairs) / completed_pairs
                print(f"  {event_type} Vm: target {j}/{total_targets} "
                      f"({j} pairs, {experiment['experiment_name']}), "
                      f"{elapsed:.1f} s elapsed, ~{estimate:.1f} s remaining", flush=True)
        for i, j in combinations(range(experiment["n_cells"]), 2):
            for phase in windows:
                for metric in ("pearson", "spearman"):
                    observed, p_value, z_value = results[(i, j, phase, metric)]
                    rows.append({
                        "experiment": experiment["experiment_name"],
                        "experiment_folder": experiment["experiment_folder"],
                        "event_type": event_type,
                        "phase": phase,
                        "metric": metric,
                        "cell_i": experiment["cell_names"][i],
                        "cell_j": experiment["cell_names"][j],
                        "cell_i_index": i,
                        "cell_j_index": j,
                        "value": observed,
                        "p": p_value,
                        "z": z_value,
                    })
    table = pd.DataFrame(rows, columns=['experiment', 'experiment_folder', 'event_type', 'phase', 'metric', 'cell_i', 'cell_j', 'cell_i_index', 'cell_j_index', 'value', 'p', 'z'])
    if table.empty:
        return table.assign(q=np.nan), skipped
    table["q"] = np.nan
    for experiment_folder in table["experiment_folder"].unique():
        for phase in ("baseline", "response"):
            for metric in ("pearson", "spearman"):
                indices = table.index[
                    (table["experiment_folder"] == experiment_folder)
                    & (table["phase"] == phase)
                    & (table["metric"] == metric)
                ]
                table.loc[indices, "q"] = bh_fdr(table.loc[indices, "p"].to_numpy())
    return table, skipped
