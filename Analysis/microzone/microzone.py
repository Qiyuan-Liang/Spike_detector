"""Compact, settings-driven CS/Vm microzone analysis.

The workflow deliberately keeps spatial coordinates out of clustering.  XY is
used only after the activity-defined partition has been locked, for a compactness
test and for transparent-background anatomical overlays.
"""

from __future__ import annotations

import re
import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.manifold import spectral_embedding
from sklearn.metrics import adjusted_rand_score

from microzone.tools import benchmark as benchmark

from spike_analysis.config import resolve_data_folders
from spike_analysis.io import load_session
from spike_analysis.subthreshold import build_subthreshold_dataset, vm_frequency_band_hz
from spike_analysis.synchrony import bh_fdr
from .microzone_regions import local_region_grid, draw_local_regions
from .microzone_autok import plot_cluster_count_selection
from spike_analysis.plotting import style_xy_axes
from .slide_style import slide_plot,plot_format


METHODS = {"combined", "puff_ignorant", "puff_masked", "baseline_only"}
CS_COLORS = ("#F28E61", "#56B4A9", "#8DA0CB", "#E5C494", "#B3DE69", "#BC80BD")
VM_COLORS = ("#0072B2", "#A6D854", "#7B2CBF", "#E69F00", "#009E73", "#CC79A7")


def _safe_mean(matrices: Sequence[np.ndarray]) -> np.ndarray:
    return benchmark._safe_nanmean(list(matrices), axis=0)


def _event_sessions(dataset: benchmark.DatasetRecord, method: str) -> tuple[benchmark.DatasetRecord, list[str]]:
    """For puff-dependent methods, exclude sessions whose puff stream is absent."""
    method = str(method).lower()
    if method == "puff_ignorant":
        return dataset, []
    retained = [session for session in dataset.sessions if len(session.puff_times_ms)]
    excluded = [session.name for session in dataset.sessions if not len(session.puff_times_ms)]
    if not retained:
        raise RuntimeError(
            f"{method} clustering requires matched puff events, but none were found. "
            "Check the Behavior CSV names or select puff_ignorant in the notebook settings."
        )
    return replace(dataset, sessions=retained), excluded


def _shifted_spike_trains(session, rng: np.random.Generator) -> list[np.ndarray]:
    start = float(session.time_ms[0])
    stop = float(session.time_ms[-1])
    duration = stop - start
    minimum = min(1000.0, max(1.0, 0.25 * duration))
    maximum = max(minimum + 1e-9, duration - minimum)
    return [
        ((np.asarray(train, float) - start + rng.uniform(minimum, maximum)) % duration) + start
        for train in session.spike_times_cs
    ]


def _normalize_above_null(
    observed: Sequence[np.ndarray], null95: np.ndarray
) -> list[np.ndarray]:
    n_cells = int(null95.shape[0])
    upper = np.triu_indices(n_cells, 1)
    normalized = []
    for matrix in observed:
        value = np.maximum(0.0, np.asarray(matrix, float) - null95)
        scale = float(np.nanmax(value[upper])) if upper[0].size else 0.0
        if not np.isfinite(scale) or scale <= 0:
            value = np.eye(n_cells)
        else:
            value = value / scale
            np.fill_diagonal(value, 1.0)
        normalized.append(value)
    return normalized


def _cs_baseline_views(
    dataset: benchmark.DatasetRecord,
    dt_ms: float,
    mask_window_ms: tuple[float, float] | None,
    n_null: int,
    seed: int,
    *, return_components: bool = False, baseline_only_null: bool = False,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    intervals = []
    observed = []
    for session in dataset.sessions:
        if mask_window_ms is None:
            keep = [(float(session.time_ms[0]), float(session.time_ms[-1]))]
        else:
            keep = benchmark._unmasked_intervals(
                float(session.time_ms[0]), float(session.time_ms[-1]),
                session.puff_times_ms, mask_window_ms,
            )
        intervals.append(keep)
        observed.append(benchmark._sttc_matrix_intervals(session.spike_times_cs, dt_ms, keep))

    rng = np.random.default_rng(int(seed))
    null = []; session_null = []
    if baseline_only_null:
        from .cs_parallel import shift_baseline_trains
    for _ in range(int(n_null)):
        matrices = [
            benchmark._sttc_matrix_intervals(
                shift_baseline_trains(session.spike_times_cs,keep,rng) if baseline_only_null
                else _shifted_spike_trains(session, rng), dt_ms, keep
            )
            for session, keep in zip(dataset.sessions, intervals)
        ]
        session_null.append(matrices)
        null.append(_safe_mean(matrices))
    null95 = np.nanpercentile(np.asarray(null), 95, axis=0)
    result = (_normalize_above_null(observed, null95), _safe_mean(observed), null95)
    if return_components:
        return (*result, dict(baseline_raw_session_matrices=np.asarray(observed),
            baseline_null_session_draws=np.asarray(session_null).transpose(1,0,2,3)))
    return result


def _event_profile_views(
    dataset: benchmark.DatasetRecord,
    bin_ms: float,
    baseline_ms: tuple[float, float],
    response_ms: tuple[float, float],
) -> tuple[list[np.ndarray], list[int], int]:
    start = min(float(baseline_ms[0]), float(response_ms[0]))
    stop = max(float(baseline_ms[1]), float(response_ms[1]))
    edges = np.arange(start, stop + float(bin_ms), float(bin_ms))
    centers = edges[:-1] + 0.5 * float(bin_ms)
    baseline = (centers >= baseline_ms[0]) & (centers < baseline_ms[1])
    response = (centers >= response_ms[0]) & (centers < response_ms[1])
    if np.sum(baseline) < 2 or np.sum(response) < 3:
        raise ValueError("CS PETH baseline needs >=2 bins and response needs >=3 bins")

    matrices: list[np.ndarray] = []
    session_ids: list[int] = []
    trial_count = 0
    for session_index, session in enumerate(dataset.sessions):
        events = np.asarray(session.puff_times_ms, float)
        events = events[
            (events + edges[0] >= session.time_ms[0])
            & (events + edges[-1] <= session.time_ms[-1])
        ]
        if not len(events):
            continue
        trials = benchmark._event_trials(session, events, edges)
        profile = benchmark._safe_nanmean(trials, axis=0)
        profile -= benchmark._safe_nanmean(profile[:, baseline], axis=1)[:, None]
        matrices.append(benchmark._profile_similarity(profile[:, response]))
        session_ids.append(session_index)
        trial_count += len(events)
    return matrices, session_ids, trial_count


def _make_evidence(
    dataset: benchmark.DatasetRecord,
    session_views: Mapping[str, Sequence[np.ndarray]],
    view_session_ids: Mapping[str, Sequence[int]],
    n_bootstrap: int,
    seed: int,
    metadata: Mapping[str, Any] | None = None,
) -> benchmark.DatasetEvidence:
    views = {name: _safe_mean(matrices) for name, matrices in session_views.items()}
    bootstrap_views = benchmark.paired_session_bootstrap(
        session_views, view_session_ids, len(dataset.sessions), int(n_bootstrap), int(seed)
    )
    # Recalibrate the shift threshold on the SAME session draw as the PETH view.
    # Holding the full-recording threshold fixed understates resampling uncertainty.
    if metadata is not None and 'baseline_null_session_draws' in metadata:
        raw=np.asarray(metadata['baseline_raw_session_matrices'],float)
        null=np.asarray(metadata['baseline_null_session_draws'],float)
        draws=np.random.default_rng(seed).integers(0,len(dataset.sessions),
            size=(int(n_bootstrap),len(dataset.sessions)))
        for i,draw in enumerate(draws):
            cutoff=np.nanpercentile(np.mean(null[draw],axis=0),95,axis=0)
            bootstrap_views['baseline_sttc'][i]=_safe_mean(_normalize_above_null(raw[draw],cutoff))
    reliability = {
        name: benchmark._split_half_reliability(
            matrices, n_splits=200, rng_seed=int(seed) + 1009 * (index + 1)
        )
        for index, (name, matrices) in enumerate(session_views.items())
    }
    details = dict(metadata or {})
    details.update(
        session_views={name: list(value) for name, value in session_views.items()},
        view_session_ids={name: list(value) for name, value in view_session_ids.items()},
        n_sessions_by_view={name: len(value) for name, value in session_views.items()},
        reliability=reliability,
        bootstrap_null_calibration='refit within each paired session draw' if
            metadata is not None and 'baseline_null_session_draws' in metadata else 'fixed input views',
    )
    return benchmark.DatasetEvidence(dataset, views, bootstrap_views, reliability, details)


def _build_cs_evidence(dataset, cfg, cluster_cfg):
    method = str(cfg["method"]).lower()
    active_dataset, excluded = _event_sessions(dataset, method)
    mask = None if method == "puff_ignorant" else tuple(map(float, cfg["puff_mask_window_ms"]))
    baseline, raw_sttc, null95, components = _cs_baseline_views(
        active_dataset,
        float(cfg["sttc_dt_ms"]),
        mask,
        int(cluster_cfg["shift_null_draws"]),
        int(cluster_cfg["seed"]), return_components=True, baseline_only_null=method=='baseline_only',
    )
    session_views: dict[str, Sequence[np.ndarray]] = {"baseline_sttc": baseline}
    ids: dict[str, Sequence[int]] = {"baseline_sttc": list(range(len(active_dataset.sessions)))}
    puff_trials = 0
    if method == "combined":
        peth, peth_ids, puff_trials = _event_profile_views(
            active_dataset,
            float(cfg["peth_bin_ms"]),
            tuple(map(float, cfg["peth_baseline_ms"])),
            tuple(map(float, cfg["peth_response_ms"])),
        )
        if not peth:
            raise RuntimeError("Combined CS clustering found no complete puff-response trials")
        session_views["puff_peth"] = peth
        ids["puff_peth"] = peth_ids
    evidence = _make_evidence(
        active_dataset, session_views, ids,
        int(cluster_cfg["bootstrap_replicates"]), int(cluster_cfg["seed"]),
        dict(
            signal="CS", method=method, excluded_eventless_sessions=excluded,
            n_puff_trials=puff_trials, raw_baseline_matrix=raw_sttc,
            baseline_null95=null95, baseline_null_scope='retained baseline exposure only' if method=='baseline_only' else 'legacy whole-session shift, then mask', **components,
        ),
    )
    return evidence


def _correlation_matrix(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, float)
    n_cells = data.shape[1]
    result = np.eye(n_cells)
    for i, j in combinations(range(n_cells), 2):
        valid = np.isfinite(data[:, i]) & np.isfinite(data[:, j])
        if np.sum(valid) >= 3 and np.nanstd(data[valid, i]) > 1e-12 and np.nanstd(data[valid, j]) > 1e-12:
            value = float(np.corrcoef(data[valid, i], data[valid, j])[0, 1])
        else:
            value = np.nan
        result[i, j] = result[j, i] = value
    return result


def _match_raw_sessions(dataset, settings):
    paths = sorted(path for path in dataset.root.glob("spike_detection/*_analyzed.npz") if not path.name.startswith("._"))
    raw_by_key = {}
    for path in paths:
        data_cfg = settings["data"]
        session = load_session(
            path, dataset.root,
            initial_blank_ms=float(data_cfg.get("analysis_initial_blank_ms", 150.0)),
            final_blank_ms=float(data_cfg.get("analysis_final_blank_ms", 50.0)),
        )
        raw_by_key[benchmark._normal_key(session["session_name"])] = session
    selected = []
    for record in dataset.sessions:
        key = benchmark._normal_key(record.name)
        if key not in raw_by_key:
            raise RuntimeError(f"Cannot match raw Vm session for {record.name}")
        raw = raw_by_key[key]
        lookup = {name: index for index, name in enumerate(raw["cell_names"])}
        if not all(name in lookup for name in dataset.cell_names):
            raise RuntimeError(f"{record.name}: retained CS cells do not match raw Vm cells")
        indices = [lookup[name] for name in dataset.cell_names]
        subset = dict(raw)
        subset["raw_data"] = np.asarray(raw["raw_data"])[:, indices]
        subset["cell_names"] = list(dataset.cell_names)
        subset["cell_ids"] = [raw["cell_ids"][index] for index in indices]
        subset["spike_times_ss"] = [raw["spike_times_ss"][index] for index in indices]
        subset["spike_times_cs"] = [raw["spike_times_cs"][index] for index in indices]
        subset["n_cells"] = len(indices)
        selected.append(subset)
    processed = build_subthreshold_dataset(selected, settings)
    return {benchmark._normal_key(session["session_name"]): session for session in processed}


def _continuous_profile_similarity(
    session,
    events: np.ndarray,
    step_ms: float,
    window_ms: tuple[float, float],
    baseline_ms: tuple[float, float],
    response_ms: tuple[float, float],
) -> np.ndarray | None:
    relative = np.arange(window_ms[0], window_ms[1] + 0.5 * step_ms, step_ms)
    baseline = (relative >= baseline_ms[0]) & (relative < baseline_ms[1])
    response = (relative >= response_ms[0]) & (relative < response_ms[1])
    if np.sum(baseline) < 2 or np.sum(response) < 3:
        raise ValueError("Vm PETH baseline needs >=2 samples and response needs >=3 samples")
    complete = np.asarray(events, float)
    time_ms = np.asarray(
        session.get("analysis_vm_time_ms", session["time_ms"]), dtype=float
    )
    event_vm = np.asarray(
        session.get("analysis_vm", session["event_vm"]), dtype=float
    )
    complete = complete[
        (complete + relative[0] >= time_ms[0])
        & (complete + relative[-1] <= time_ms[-1])
    ]
    if not len(complete):
        return None
    trials = []
    for event in complete:
        values = np.column_stack([
            np.interp(
                event + relative,
                time_ms, event_vm[:, cell],
                left=np.nan, right=np.nan,
            )
            for cell in range(session["n_cells"])
        ])
        values -= np.nanmean(values[baseline], axis=0, keepdims=True)
        trials.append(values)
    profile = np.nanmean(np.asarray(trials), axis=0).T
    return benchmark._profile_similarity(profile[:, response])


def _build_vm_evidence(dataset, settings, cfg, cluster_cfg):
    method = str(cfg["method"]).lower()
    active_dataset, excluded = _event_sessions(dataset, method)
    processed = _match_raw_sessions(active_dataset, settings)
    sub_cfg = settings["subthreshold"]
    band = vm_frequency_band_hz(settings)
    mask_window = None if method == "puff_ignorant" else tuple(map(float, cfg["puff_mask_window_ms"]))
    prepared = []
    raw_correlations = []
    for record in active_dataset.sessions:
        session = processed[benchmark._normal_key(record.name)]
        filtered = np.asarray(session["analysis_vm"], dtype=float)
        time_ms = np.asarray(session["analysis_vm_time_ms"], dtype=float)
        keep = np.ones(len(time_ms), dtype=bool)
        if mask_window is not None:
            for event in record.puff_times_ms:
                keep &= ~(
                    (time_ms >= event + mask_window[0])
                    & (time_ms < event + mask_window[1])
                )
        if np.sum(keep) < 20:
            raise RuntimeError(f"{record.name}: too few Vm samples remain after puff masking")
        raw_correlations.append(_correlation_matrix(filtered[keep]))
        prepared.append((record, session, filtered, keep))

    rng = np.random.default_rng(int(cluster_cfg["seed"]) + 7919)
    null = []; session_null = []
    for _ in range(int(cluster_cfg["shift_null_draws"])):
        matrices = []
        for _, session, data, keep in prepared:
            shift_data=data[keep] if method=='baseline_only' else data
            fs = float(session["analysis_vm_fs"])
            minimum = max(
                1,
                int(np.ceil(float(sub_cfg["minimum_shift_ms"]) * fs / 1000.0)),
            )
            shifted = np.column_stack([
                np.roll(
                    shift_data[:, cell],
                    rng.integers(minimum, len(shift_data) - minimum + 1)
                    if len(shift_data) > 2 * minimum + 1
                    else rng.integers(1, len(shift_data)),
                )
                for cell in range(shift_data.shape[1])
            ])
            matrices.append(_correlation_matrix(shifted if method=='baseline_only' else shifted[keep]))
        session_null.append(matrices)
        null.append(_safe_mean(matrices))
    null95 = np.nanpercentile(np.asarray(null), 95, axis=0)
    baseline = _normalize_above_null(raw_correlations, null95)
    session_views: dict[str, Sequence[np.ndarray]] = {"baseline_sttc": baseline}
    ids: dict[str, Sequence[int]] = {"baseline_sttc": list(range(len(active_dataset.sessions)))}
    peth_matrices = []
    peth_ids = []
    if method == "combined":
        for session_index, (record, session, _, _) in enumerate(prepared):
            matrix = _continuous_profile_similarity(
                session, record.puff_times_ms,
                float(cfg["peth_step_ms"]), tuple(map(float, cfg["peth_window_ms"])),
                tuple(map(float, cfg["peth_baseline_ms"])),
                tuple(map(float, cfg["peth_response_ms"])),
            )
            if matrix is not None:
                peth_matrices.append(matrix)
                peth_ids.append(session_index)
        if not peth_matrices:
            raise RuntimeError("Combined Vm clustering found no complete puff-response trials")
        session_views["puff_peth"] = peth_matrices
        ids["puff_peth"] = peth_ids
    return _make_evidence(
        active_dataset, session_views, ids,
        int(cluster_cfg["bootstrap_replicates"]), int(cluster_cfg["seed"]) + 7919,
        dict(
            signal="Vm", method=method, excluded_eventless_sessions=excluded,
            raw_baseline_matrix=_safe_mean(raw_correlations), baseline_null95=null95,
            frequency_range_hz=band,
            baseline_null_scope='retained baseline samples only' if method=='baseline_only' else 'legacy whole-session shift, then mask',
            baseline_raw_session_matrices=np.asarray(raw_correlations),
            baseline_null_session_draws=np.asarray(session_null).transpose(1,0,2,3),
        ),
    )


def _method_configuration(method: str, algorithm: str, signal_cfg: Mapping[str, Any]) -> dict[str, Any]:
    combined = str(method).lower() == "combined"
    baseline_only = str(method).lower() == "baseline_only"
    response_stop = float(signal_cfg.get("peth_response_ms", [0.0, 1.0])[1])
    timing_scale = float(signal_cfg.get("sttc_dt_ms", signal_cfg.get("peth_step_ms", 1.0)))
    return dict(
        dt_ms=timing_scale,
        response_stop_ms=response_stop,
        view_set="puff_shape" if combined else "baseline",
        min_reliability=0.0,
        fusion="geometric" if combined or baseline_only else "raw_positive",
        weight_scheme="equal",
        snf_neighbors=5,
        algorithm=str(algorithm),
    )


def _ari_distribution(evidence, config, solution, seed):
    view_names = benchmark._view_subset(evidence, True, config)
    reference = np.asarray(solution["labels"], int)
    n_bootstrap = min(evidence.bootstrap_views[name].shape[0] for name in view_names)
    values = []
    for index in range(n_bootstrap):
        sample = {name: evidence.bootstrap_views[name][index] for name in view_names}
        if not all(np.all(np.isfinite(matrix)) for matrix in sample.values()):
            continue
        fused = benchmark.fuse_views(
            sample, config["fusion"], config["weight_scheme"],
            evidence.reliability, config["snf_neighbors"],
        )
        labels, _, _ = benchmark.cluster_similarity(
            fused, len(np.unique(reference)), config["algorithm"], int(seed) + index + 1
        )
        values.append(adjusted_rand_score(reference, labels))
    return np.asarray(values, float), n_bootstrap


def _cluster_evidence(evidence, method, requested_k, cluster_cfg, signal, signal_cfg):
    config = _method_configuration(method, cluster_cfg["algorithm"], signal_cfg)
    n_cells = len(evidence.dataset.cell_names)
    if method=='baseline_only':
        values=np.asarray(evidence.views['baseline_sttc'])[np.triu_indices(n_cells,1)]
        if not np.isfinite(values).all() or np.ptp(values)<=1e-10:
            raise RuntimeError(f'{signal}: no variable baseline coupling above the shift null; no groups assigned')
    if str(requested_k).lower() == "auto":
        candidates = range(
            max(2, int(cluster_cfg["minimum_clusters"])),
            min(int(cluster_cfg["maximum_clusters"]), n_cells - 1,
                n_cells//int(cluster_cfg['support_thresholds']['minimum_cluster_size'])) + 1,
        )
    else:
        candidates = [min(int(requested_k), n_cells - 1)]
    table, solutions = benchmark.evaluate_configuration(
        evidence, config, True, k_values=candidates, rng_seed=int(cluster_cfg["seed"])
    )
    if table.empty:
        raise RuntimeError(f"{signal}: no valid clustering partition was produced")
    if str(requested_k).lower() == "auto":
        eligible = table.loc[
            table["min_cluster_size"] >= int(cluster_cfg["support_thresholds"]["minimum_cluster_size"])
        ]
        if eligible.empty:raise RuntimeError(f'{signal}: no K satisfies the minimum cluster size; no supported subdivision')
        selected = eligible.sort_values(['silhouette','k'],ascending=[False,True]).iloc[0]
    else:
        selected = table.iloc[0]
    k = int(selected["k"])
    solution = solutions[k]
    ari, attempted = _ari_distribution(
        evidence, config, solution, int(cluster_cfg["seed"]) + (0 if signal == "CS" else 100_000)
    )
    thresholds = cluster_cfg["support_thresholds"]
    median_ari = float(np.nanmedian(ari)) if ari.size else np.nan
    supported = bool(
        float(selected["silhouette"]) >= float(thresholds["silhouette_min"])
        and median_ari >= float(thresholds["median_ari_min"])
        and float(selected["PAC_0.1_0.9"]) <= float(thresholds["pac_max"])
        and int(selected["min_cluster_size"]) >= int(thresholds["minimum_cluster_size"])
        and ari.size / max(1, attempted) >= 0.95
    )
    summary = dict(
        signal=signal,
        method=str(method),
        views=" + ".join(benchmark._view_subset(evidence, True, config)),
        algorithm=str(config["algorithm"]),
        k=k,
        silhouette=float(selected["silhouette"]),
        bootstrap_ARI_mean=float(np.nanmean(ari)) if ari.size else np.nan,
        bootstrap_ARI_median=median_ari,
        PAC=float(selected["PAC_0.1_0.9"]),
        min_cluster_size=int(selected["min_cluster_size"]),
        bootstrap_valid_fraction=float(ari.size / max(1, attempted)),
        activity_gate_pass=supported,
    )
    table['K_size_eligible']=table['min_cluster_size']>=int(thresholds['minimum_cluster_size'])
    if str(requested_k).lower()=='auto':
        from .microzone_autok import reselected_bootstrap
        diagnostic=reselected_bootstrap(evidence,config,list(candidates),solution['labels'],int(thresholds['minimum_cluster_size']),int(cluster_cfg['seed']))
        solution['automatic_k']=diagnostic
        summary.update(K_selection='maximum size-valid silhouette; no spatial input',
            fixed_k_activity_gate_pass=supported,reselected_bootstrap_ARI_median=diagnostic['median_ARI'],
            reselected_PAC=diagnostic['PAC'],auto_K_valid_fraction=diagnostic['valid_fraction'],
            selected_K_bootstrap_fraction=float((diagnostic['draws'].k==k).mean()),
            K_at_upper_search_boundary=k==max(candidates))
        summary['activity_gate_pass']=bool(supported and diagnostic['valid_fraction']>=.95 and
            diagnostic['median_ARI']>=float(thresholds['median_ari_min']) and diagnostic['PAC']<=float(thresholds['pac_max']))
    return solution, summary, table


def _canonical_labels(labels: np.ndarray, coordinates: np.ndarray | None) -> np.ndarray:
    labels = np.asarray(labels, int)
    groups = np.unique(labels)
    if coordinates is None:
        order = sorted(groups, key=lambda value: int(np.flatnonzero(labels == value)[0]))
    else:
        order = sorted(
            groups,
            key=lambda value: (
                float(np.mean(coordinates[labels == value, 0])),
                float(np.mean(coordinates[labels == value, 1])),
            ),
        )
    lookup = {old: new for new, old in enumerate(order, 1)}
    return np.asarray([lookup[value] for value in labels], int)


def _spectral_feature_table(
    cell_names: Sequence[str],
    similarity: np.ndarray,
    labels: np.ndarray,
    seed: int,
) -> pd.DataFrame:
    """Return the 2-D diagnostic embedding of the fitted affinity graph.

    This uses the same normalized-Laplacian graph representation as
    scikit-learn's precomputed-affinity ``SpectralClustering``.  The constant
    first eigenvector is omitted so both displayed axes can show structure.  It
    is exported for visualization only; cluster labels are never refit in 2-D.
    """
    affinity = np.clip(np.nan_to_num(np.asarray(similarity, float)), 0.0, 1.0)
    affinity = 0.5 * (affinity + affinity.T)
    np.fill_diagonal(affinity, 1.0)
    n_cells = len(affinity)
    if not np.any(np.asarray(labels,int)>0):
        return pd.DataFrame(dict(cell=list(cell_names),cluster=np.zeros(n_cells,int),
            spectral_coordinate_1=np.zeros(n_cells),spectral_coordinate_2=np.zeros(n_cells)))
    n_components = min(2, max(1, n_cells - 1))
    coordinates = spectral_embedding(
        affinity,
        n_components=n_components,
        norm_laplacian=True,
        drop_first=True,
        random_state=int(seed),
    )
    if coordinates.shape[1] == 1:
        coordinates = np.column_stack([coordinates[:, 0], np.zeros(n_cells)])
    # Eigenvector signs are arbitrary.  Fix each sign so repeated exports have
    # the same visual orientation without altering pairwise geometry.
    for column in range(2):
        pivot = int(np.argmax(np.abs(coordinates[:, column])))
        if coordinates[pivot, column] < 0:
            coordinates[:, column] *= -1.0
    return pd.DataFrame(
        {
            "cell": list(cell_names),
            "cluster": np.asarray(labels, int),
            "spectral_coordinate_1": coordinates[:, 0],
            "spectral_coordinate_2": coordinates[:, 1],
        }
    )


def run_microzone_analysis(settings: Mapping[str, Any], *, output_dir: str | Path | None = None, dataset=None) -> dict[str, Any]:
    """Load one experiment and return the three compact notebook result blocks."""
    cfg = settings["microzone"]
    roots = resolve_data_folders(settings)
    if len(roots) != 1:
        raise ValueError(
            "microzone.ipynb requires exactly one data.experiment_folders entry; "
            f"received {len(roots)}. Run experiments separately for cell-level maps."
        )
    root = roots[0]
    target_output_dir=Path(output_dir) if output_dir is not None else root/str(cfg["output_folder"])
    dataset = dataset if dataset is not None else benchmark.load_dataset(
        root, min_cs_rate_hz=float(cfg["min_cs_rate_hz"]),
        initial_blank_ms=float(settings["data"].get("analysis_initial_blank_ms", 150.0)),
        final_blank_ms=float(settings["data"].get("analysis_final_blank_ms", 50.0)),
        min_cs_snr_mean=cfg.get("min_cs_snr_mean"),
    )
    cluster_cfg = cfg["clustering"]
    cs_method = str(cfg["cs"]["method"]).lower()
    vm_method = str(cfg["vm"]["method"]).lower()
    requested_vm_method = vm_method
    if vm_method != 'puff_ignorant' and not any(len(s.puff_times_ms) for s in dataset.sessions):
        if cfg['vm'].get('eventless_method') != 'puff_ignorant':
            raise ValueError('No puff events for requested Vm method; configure an explicit eventless_method')
        from copy import deepcopy
        settings = deepcopy(settings)
        cfg = settings['microzone']
        cfg['vm']['method'] = vm_method = 'puff_ignorant'
    if cs_method not in METHODS or vm_method not in METHODS:
        raise ValueError("Microzone methods must be combined, baseline_only, puff_ignorant, or puff_masked")

    parallel_cfg=cfg['cs'].get('parallel',{})
    primary_model=cfg['cs'].get('primary_model',
        'baseline_ward' if parallel_cfg.get('enabled',False) else 'configured')
    cs_parallel = None
    compare_methods=parallel_cfg.get('enabled',False) and parallel_cfg.get('compare_methods',True)
    if primary_model=='baseline_ward' or compare_methods:
        from .cs_parallel import run_cs_parallel
        comparison_folder=cfg.get("exports",{}).get("cs_comparison_subfolder","05_CS_method_comparison")
        cs_parallel=run_cs_parallel(dataset,settings,target_output_dir/comparison_folder if compare_methods else None,
            variants=None if compare_methods else ('baseline',))
    if primary_model=='baseline_ward':
        primary=cs_parallel["variants"]["baseline"]
        cs_solution=primary["solution"]
        cs_summary=dict(primary["summary"],method="baseline",views="baseline_sttc")
        cs_summary["bootstrap_ARI_mean"]=cs_summary.get("bootstrap_ARI_median",np.nan)
        cs_summary["bootstrap_valid_fraction"]=cs_summary.get("valid_bootstraps",0)/int(cluster_cfg["bootstrap_replicates"])
        cs_candidates=cs_parallel["summary"].copy()
        display_method="puff_masked" if primary["summary"]["baseline_scope"]=="puff_masked" else "puff_ignorant"
        cs_evidence=benchmark.DatasetEvidence(dataset,{"baseline_sttc":cs_solution["similarity"]},{},{},
            dict(signal="CS",method="baseline",display_method=display_method,
                raw_baseline_matrix=primary["raw_matrix"],baseline_null95=primary["null95"]))
    else:
        if primary_model in {'combined_spectral','baseline_spectral'}:
            from copy import deepcopy
            settings=deepcopy(settings);cfg=settings['microzone']
            cs_method='combined' if primary_model=='combined_spectral' else 'baseline_only'
            if not any(len(s.puff_times_ms) for s in dataset.sessions):
                if cfg['cs'].get('eventless_method')!='puff_ignorant':
                    raise ValueError('Puff-masked CS needs puff events; set cs.eventless_method explicitly for a no-puff recording')
                cs_method='puff_ignorant'
            cfg['cs']['method']=cs_method
        cs_evidence = _build_cs_evidence(dataset, cfg["cs"], cluster_cfg)
        cs_solution, cs_summary, cs_candidates = _cluster_evidence(
            cs_evidence, cs_method, cluster_cfg["cs_clusters"],
            dict(cluster_cfg,algorithm='spectral') if primary_model in {'combined_spectral','baseline_spectral'} else cluster_cfg, "CS", cfg["cs"]
        )
    cs_summary['primary_model']=primary_model
    cs_summary['eventless_fallback']=primary_model in {'combined_spectral','baseline_spectral'} and cs_method=='puff_ignorant'
    vm_evidence = _build_vm_evidence(dataset, settings, cfg["vm"], cluster_cfg)
    vm_solution, vm_summary, vm_candidates = _cluster_evidence(
        vm_evidence, vm_method, cluster_cfg["vm_clusters"], cluster_cfg, "Vm", cfg["vm"]
    )
    vm_summary['requested_method'] = requested_vm_method
    vm_summary['eventless_fallback'] = requested_vm_method != vm_method

    coordinates = dataset.coordinates_xy_um
    if coordinates is not None:
        if primary_model!='baseline_ward':
            cs_solution["labels"] = _canonical_labels(cs_solution["labels"], coordinates)
        vm_solution["labels"] = _canonical_labels(vm_solution["labels"], coordinates)
        spatial_rows = []
        for signal, solution in (("CS", cs_solution), ("Vm", vm_solution)):
            if len(np.unique(solution["labels"]))<2:
                spatial_rows.append(dict(signal=signal,spatial_permutation_p_compact=np.nan))
                continue
            row = benchmark.spatial_compactness_test(
                coordinates, solution["labels"],
                n_permutations=int(cfg["spatial"]["spatial_permutations"]),
                rng_seed=int(cluster_cfg["seed"]) + (0 if signal == "CS" else 1),
            )
            row["signal"] = signal
            spatial_rows.append(row)
        spatial = pd.DataFrame(spatial_rows)
        spatial["spatial_BH_q"] = bh_fdr(spatial["spatial_permutation_p_compact"].to_numpy())
    else:
        spatial = pd.DataFrame(
            [dict(signal=signal, spatial_permutation_p_compact=np.nan, spatial_BH_q=np.nan)
             for signal in ("CS", "Vm")]
        )

    summary = pd.DataFrame([cs_summary, vm_summary]).merge(
        spatial[["signal", "spatial_permutation_p_compact", "spatial_BH_q"]], on="signal", how="left"
    )
    membership = pd.DataFrame(
        {
            "cell": dataset.cell_names,
            "CS_cluster": cs_solution["labels"],
            "Vm_cluster": vm_solution["labels"],
            "CS_rate_hz": dataset.cs_rate_hz,
        }
    )
    output_dir = target_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if not dataset.roi_qc.empty:
        dataset.roi_qc.to_csv(output_dir / 'ROI_quality_control.csv', index=False)
        dataset.session_qc.to_csv(output_dir / 'session_ROI_quality_control.csv', index=False)
    if cs_parallel is not None:
        cs_parallel['functional_check'].to_csv(output_dir/'CS_baseline_puff_functional_check.csv',index=False)
    summary.to_csv(output_dir / "microzone_cluster_summary.csv", index=False)
    membership.to_csv(output_dir / "microzone_membership.csv", index=False)
    pd.DataFrame(cs_solution["similarity"], index=dataset.cell_names, columns=dataset.cell_names).to_csv(
        output_dir / "CS_clustering_matrix.csv"
    )
    pd.DataFrame(vm_solution["similarity"], index=dataset.cell_names, columns=dataset.cell_names).to_csv(
        output_dir / "Vm_clustering_matrix.csv"
    )
    pd.DataFrame(
        cs_evidence.metadata["raw_baseline_matrix"], index=dataset.cell_names, columns=dataset.cell_names
    ).to_csv(output_dir / "CS_coupling_matrix.csv")
    pd.DataFrame(
        vm_evidence.metadata["raw_baseline_matrix"], index=dataset.cell_names, columns=dataset.cell_names
    ).to_csv(output_dir / "Vm_correlation_matrix.csv")
    pd.DataFrame(cs_solution["coassignment"], index=dataset.cell_names, columns=dataset.cell_names).to_csv(
        output_dir / "CS_bootstrap_coassignment.csv"
    )
    pd.DataFrame(vm_solution["coassignment"], index=dataset.cell_names, columns=dataset.cell_names).to_csv(
        output_dir / "Vm_bootstrap_coassignment.csv"
    )
    feature_spaces = {
        "CS": _spectral_feature_table(
            dataset.cell_names, cs_solution["similarity"], cs_solution["labels"],
            int(cluster_cfg["seed"]),
        ),
        "Vm": _spectral_feature_table(
            dataset.cell_names, vm_solution["similarity"], vm_solution["labels"],
            int(cluster_cfg["seed"]) + 100_000,
        ),
    }
    for signal, table in feature_spaces.items():
        table.to_csv(output_dir / f"{signal}_spectral_feature_space.csv", index=False)
    result = dict(
        root=root, output_dir=output_dir, dataset=dataset, coordinates=coordinates,
        cs_evidence=cs_evidence, vm_evidence=vm_evidence,
        cs_solution=cs_solution, vm_solution=vm_solution,
        summary=summary, membership=membership, spatial=spatial,
        feature_spaces=feature_spaces,
        cs_candidates=cs_candidates, vm_candidates=vm_candidates,
        settings=settings,
        cs_parallel=cs_parallel,
    )
    for signal in ['CS','Vm']:
        key=signal.lower();result[key+'_candidates'].to_csv(output_dir/f'{signal}_K_candidates.csv',index=False)
        diagnostic=result[key+'_solution'].get('automatic_k')
        if diagnostic is not None:
            diagnostic['draws'].to_csv(output_dir/f'{signal}_K_reselected_bootstrap.csv',index=False)
    if cfg.get("exports",{}).get("save_standard_figures_on_run",True):
        result["figure_paths"]=export_microzone_figures(result)
    return result


def _matrix_title(
    signal: str,
    method: str,
    cfg: Mapping[str, Any],
    subthreshold_cfg: Mapping[str, Any] | None = None,
) -> str:
    if signal == "CS":
        base = f"{float(cfg['sttc_dt_ms']):g}-ms STTC"
    else:
        if subthreshold_cfg is None:
            raise ValueError("Vm matrix titles require shared subthreshold settings")
        low = float(subthreshold_cfg["highpass_cutoff_hz"])
        high = float(subthreshold_cfg["lowpass_cutoff_hz"])
        base = f"{low:g}–{high:g} Hz Vm Pearson r"
    descriptions = {
        "puff_ignorant": f"puff-ignorant {base}",
        "puff_masked": f"puff-masked {base}",
        "baseline_only": f"baseline-only puff-masked {base}",
        "combined": f"puff-masked {base}\n(baseline component of combined clustering)",
    }
    return descriptions[str(method)]


@slide_plot
def plot_selected_matrices(result: Mapping[str, Any], *, cluster_ordered: bool = False, signal: str | None = None):
    """Plot the raw coupling values, optionally grouped by final cluster labels.

    Grouping is a simultaneous row/column permutation.  Keep the original
    within-cluster order, matrix values, annotations, and color limits.
    """
    settings = result["settings"]
    cfg = settings["microzone"]
    labels = result["dataset"].cell_names
    signals=['CS','Vm'] if signal is None else [signal]
    if any(s not in {'CS','Vm'} for s in signals):raise ValueError('signal must be CS or Vm')
    fig, axes = plt.subplots(1,len(signals),figsize=(6.8*len(signals),6.5),constrained_layout=True,squeeze=False)
    for ax, signal in zip(axes.flat,signals):
        solution=result[signal.lower()+'_solution']
        order = np.asarray(solution["order"], int)
        groups = np.asarray(solution["labels"], int) if cluster_ordered else None
        if cluster_ordered:
            order = order[np.argsort(groups[order], kind="stable")]
        evidence = result["cs_evidence"] if signal == "CS" else result["vm_evidence"]
        matrix = np.asarray(evidence.metadata["raw_baseline_matrix"], float)[np.ix_(order, order)].copy()
        np.fill_diagonal(matrix, np.nan)
        finite = np.abs(matrix[np.isfinite(matrix)])
        limit = max(0.10, float(np.nanpercentile(finite, 98))) if finite.size else 0.10
        sns.heatmap(
            matrix, ax=ax, cmap="vlag", vmin=-limit, vmax=limit, center=0, square=True,
            linewidths=0.35, linecolor="white",
            xticklabels=[labels[index] for index in order],
            yticklabels=[labels[index] for index in order],
            annot=len(labels) <= 12, fmt=".2f",
            annot_kws={"fontsize": 7},
            cbar=False,
        )
        color_ax=ax.inset_axes([1.025,0,.045,1])
        bar=fig.colorbar(ax.collections[0],cax=color_ax)
        bar.set_label("CS STTC" if signal=="CS" else "Vm Pearson r",fontsize=10)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", rotation=0, labelsize=7)
        ax.set_title(
            _matrix_title(
                signal,
                evidence.metadata.get("display_method",cfg[signal.lower()]["method"]),
                cfg[signal.lower()],
                settings["subthreshold"],
            ),
            pad=65 if cluster_ordered else 8,
        )
        if cluster_ordered:
            ordered_groups = groups[order]
            boundaries = np.r_[0, np.flatnonzero(np.diff(ordered_groups)) + 1, len(order)]
            palette = CS_COLORS if signal == "CS" else VM_COLORS
            for boundary in boundaries[1:-1]:
                ax.axhline(boundary, color="#111827", lw=1.3)
                ax.axvline(boundary, color="#111827", lw=1.3)
            for start, stop in zip(boundaries[:-1], boundaries[1:]):
                group = int(ordered_groups[start])
                ax.plot(
                    [start, stop], [1.012, 1.012], transform=ax.get_xaxis_transform(),
                    color=palette[(group - 1) % len(palette)] if group>0 else "#9CA3AF", lw=3, clip_on=False,
                )
                ax.text(
                    0.5 * (start + stop), 1.025, f"{signal} {group}" if group>0 else "Unassigned",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=13,rotation=90,
                )
    fig.suptitle(
        ("CS and Vm" if len(signals)>1 else signals[0])+" coupling matrices"+
        (" — cluster ordered" if cluster_ordered else "")
    )
    return fig


@slide_plot
def plot_clustering_matrices(result: Mapping[str,Any],signal: str | None = None):
    """The fitted CS/Vm affinities, separately from raw coupling and bootstrap matrices."""
    names=np.asarray(result["dataset"].cell_names)
    signals=['CS','Vm'] if signal is None else [signal]
    if any(s not in {'CS','Vm'} for s in signals):raise ValueError('signal must be CS or Vm')
    fig,axes=plt.subplots(1,len(signals),figsize=(6.8*len(signals),6.5),layout="constrained",squeeze=False)
    for ax,signal in zip(axes.flat,signals):
        cmap='Greens' if signal=='CS' else 'Blues'
        solution=result[f"{signal.lower()}_solution"]
        labels=np.asarray(solution["labels"],int)
        order=np.lexsort((np.arange(len(labels)),labels))
        matrix=np.asarray(solution["similarity"],float)[np.ix_(order,order)].copy()
        np.fill_diagonal(matrix,np.nan)
        sns.heatmap(matrix,ax=ax,cmap=cmap,vmin=0,vmax=1,square=True,cbar=False,
            xticklabels=names[order],yticklabels=names[order],linewidths=.3,linecolor="white")
        color_ax=ax.inset_axes([1.025,0,.045,1]);bar=fig.colorbar(ax.collections[0],cax=color_ax)
        bar.set_label(f"{signal} fitted affinity",fontsize=10)
        for boundary in np.flatnonzero(np.diff(labels[order]))+1:
            ax.axhline(boundary,c="#111827",lw=1.2);ax.axvline(boundary,c="#111827",lw=1.2)
        ax.tick_params(axis="x",rotation=90,labelsize=7);ax.tick_params(axis="y",rotation=0,labelsize=7)
        primary="baseline primary" if signal=="CS" and result.get("cs_parallel") else result["settings"]["microzone"][signal.lower()]["method"]
        ax.set_title(f"{signal} clustering matrix | {primary}")
    fig.suptitle(("CS and Vm" if len(signals)>1 else signals[0])+" fitted affinity — cluster ordered")
    return fig


@slide_plot
def plot_cluster_diagnostics(result: Mapping[str, Any]):
    labels = result["dataset"].cell_names
    colors = {"CS": result["settings"]["colors"]["cs"], "Vm": result["settings"]["colors"]["vm"]}
    fig, axes = plt.subplots(1, 3, figsize=(17.0,6.4), constrained_layout=True)
    for ax, signal, solution, cmap in (
        (axes[0], "CS", result["cs_solution"], "Greens"),
        (axes[1], "Vm", result["vm_solution"], "Blues"),
    ):
        order = np.asarray(solution["order"], int)
        matrix = np.asarray(solution["coassignment"], float)[np.ix_(order, order)]
        sns.heatmap(
            matrix, ax=ax, cmap=cmap, vmin=0, vmax=1, square=True,
            xticklabels=[labels[index] for index in order],
            yticklabels=[labels[index] for index in order],
            linewidths=0.35, linecolor="white", cbar=False,
        )
        color_ax = ax.inset_axes([1.025, 0, .045, 1])
        fig.colorbar(ax.collections[0], cax=color_ax).set_label("Bootstrap co-assignment", fontsize=9)
        ordered_groups = np.asarray(solution["labels"])[order]
        for boundary in np.flatnonzero(np.diff(ordered_groups)) + 1:
            ax.axhline(boundary, color="#111827", lw=1.2)
            ax.axvline(boundary, color="#111827", lw=1.2)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", rotation=0, labelsize=7)
        ax.set_title(f"{signal} bootstrap co-assignment")

    summary = result["summary"].set_index("signal")
    metrics = ["silhouette", "bootstrap_ARI_median", "PAC"]
    x = np.arange(len(metrics))
    width = 0.34
    for offset, signal in ((-width / 2, "CS"), (width / 2, "Vm")):
        values = [summary.loc[signal, metric] for metric in metrics]
        axes[2].bar(x + offset, values, width, color=colors[signal], label=signal)
        for xpos, value in zip(x + offset, values):
            axes[2].text(xpos, min(1.02, value + 0.035), f"{value:.2f}", ha="center", fontsize=8)
    axes[2].set_xticks(x, ["Silhouette", "Median ARI", "PAC"])
    finite=summary[metrics].to_numpy(float);finite=finite[np.isfinite(finite)]
    axes[2].set_ylim(min(0.,float(finite.min())-.07) if len(finite) else 0., 1.08)
    axes[2].axhline(0,color='gray',linewidth=.7)
    axes[2].set_ylabel("Score")
    axes[2].set_title("Partition quality\n(higher is better except PAC)")
    axes[2].legend(frameon=False)
    fig.suptitle("CS and Vm clustering stability")
    return fig


@slide_plot
def plot_cluster_feature_space(result: Mapping[str, Any]):
    """Show each neuron as an affinity profile and in spectral feature space.

    The heatmaps expose the baseline/fused affinities. Parallel CS fits Ward
    coupling profiles, whereas Vm spectral clustering uses a precomputed graph.
    Self-affinity is hidden only in the display. The scatter plots
    show the first two non-trivial normalized-Laplacian coordinates.  They are
    diagnostic projections of the fitted graph, not a separate PCA or a second
    clustering.
    """
    cell_names = list(result["dataset"].cell_names)
    seed = int(result["settings"]["microzone"]["clustering"]["seed"])
    fig, axes = plt.subplots(2, 2, figsize=(17.0,12.0), constrained_layout=True)
    for row, (signal, solution, palette, cmap) in enumerate(
        (
            ("CS", result["cs_solution"], CS_COLORS, "Greens"),
            ("Vm", result["vm_solution"], VM_COLORS, "Blues"),
        )
    ):
        labels = np.asarray(solution["labels"], int)
        order = np.lexsort((np.arange(len(labels)), labels))
        affinity = np.asarray(solution["similarity"], float)[np.ix_(order, order)].copy()
        display_affinity = affinity.copy()
        np.fill_diagonal(display_affinity, np.nan)
        sns.heatmap(
            display_affinity,
            ax=axes[row, 0],
            cmap=cmap,
            vmin=0,
            vmax=1,
            square=True,
            linewidths=0.35,
            linecolor="white",
            xticklabels=[cell_names[index] for index in order],
            yticklabels=[cell_names[index] for index in order],
            cbar_kws={"label": f"{signal} fused affinity", "shrink": 0.78},
        )
        ordered_labels = labels[order]
        for boundary in np.flatnonzero(np.diff(ordered_labels)) + 1:
            axes[row, 0].axhline(boundary, color="#111827", lw=1.2)
            axes[row, 0].axvline(boundary, color="#111827", lw=1.2)
        axes[row, 0].tick_params(axis="x", rotation=45, labelsize=7)
        axes[row, 0].tick_params(axis="y", rotation=0, labelsize=7)
        axes[row, 0].set_xlabel("Feature: affinity to neuron")
        axes[row, 0].set_ylabel("Sample: neuron")
        axes[row, 0].set_title(
            f"{signal} neuron × affinity-feature matrix\n"
            "cluster ordered; self-affinity hidden"
        )
        if not np.any(labels>0):
            axes[row,1].text(.5,.5,"Unassigned: no valid subdivision",ha="center",va="center",transform=axes[row,1].transAxes)
            axes[row,1].axis("off")
            continue

        table = result.get("feature_spaces", {}).get(signal)
        if table is None:
            table = _spectral_feature_table(
                cell_names,
                solution["similarity"],
                labels,
                seed + (0 if signal == "CS" else 100_000),
            )
        x = table["spectral_coordinate_1"].to_numpy(float)
        y = table["spectral_coordinate_2"].to_numpy(float)
        for cluster in np.unique(labels):
            selected = labels == cluster
            axes[row, 1].scatter(
                x[selected], y[selected], s=plot_format()['node_area_pt2'],
                facecolor=palette[(cluster - 1) % len(palette)],
                edgecolor="#111827", linewidth=1.4,
                label=f"{signal} {cluster}", zorder=2,
            )
        for index, name in enumerate(cell_names):
            axes[row, 1].text(
                x[index], y[index], _roi_text(name),
                ha="center", va="center", fontsize=plot_format()['roi_pt'], color="#111827", zorder=3,gid='roi-label',
            )
        x_span = max(float(np.ptp(x)), 1e-6)
        y_span = max(float(np.ptp(y)), 1e-6)
        axes[row, 1].set_xlim(float(np.min(x)) - 0.12 * x_span, float(np.max(x)) + 0.12 * x_span)
        axes[row, 1].set_ylim(float(np.min(y)) - 0.12 * y_span, float(np.max(y)) + 0.12 * y_span)
        axes[row, 1].set_xlabel("Spectral coordinate 1")
        axes[row, 1].set_ylabel("Spectral coordinate 2")
        axes[row, 1].set_title(
            f"{signal} spectral feature space\n"
            "first two non-trivial graph coordinates"
        )
        axes[row, 1].set_aspect("equal", adjustable="box")
        axes[row, 1].set_gid('diagnostic-projection')
        axes[row, 1].legend(frameon=False, title="Cluster", loc="upper left",bbox_to_anchor=(1.02,1.0))
    fig.suptitle(
        "CS and Vm affinities with diagnostic graph embeddings\n"
        "2-D display only; parallel CS uses Ward profiles, Vm uses the configured estimator"
    )
    return fig


def _square_limits(coordinates: np.ndarray, padding_fraction: float):
    x = np.asarray(coordinates[:, 0], float)
    y = np.asarray(coordinates[:, 1], float)
    cx = 0.5 * (np.nanmin(x) + np.nanmax(x))
    cy = 0.5 * (np.nanmin(y) + np.nanmax(y))
    span = max(np.ptp(x), np.ptp(y), 1.0) * (1.0 + 2.0 * float(padding_fraction))
    return (cx - span / 2, cx + span / 2), (cy - span / 2, cy + span / 2)


def _selected_edges(matrix: np.ndarray, fraction: float):
    matrix = np.asarray(matrix, float)
    upper = np.triu_indices(len(matrix), 1)
    values = matrix[upper]
    valid = np.isfinite(values)
    pairs = [(int(i), int(j), float(value)) for i, j, value in zip(upper[0][valid], upper[1][valid], values[valid])]
    pairs.sort(key=lambda item: item[2], reverse=True)
    count = max(1, int(np.ceil(float(fraction) * len(pairs)))) if pairs else 0
    return pairs[:count]


def _draw_edges(ax, coordinates, edges, cmap, minimum, maximum):
    scale = max(maximum - minimum, np.finfo(float).eps)
    for i, j, value in reversed(edges):
        normalized = np.clip((value - minimum) / scale, 0.0, 1.0)
        ax.plot(
            coordinates[[i, j], 0], coordinates[[i, j], 1],
            color=cmap(normalized), alpha=0.10 + 0.85 * normalized,
            lw=2.0 + 4.0 * normalized, zorder=1,
        )


def _roi_text(label: str) -> str:
    match = re.search(r"\d+", str(label))
    return match.group(0) if match else str(label)


def _draw_nodes(ax, result, mode: str, xlim, ylim):
    coordinates = result["coordinates"]
    cs_labels = np.asarray(result["cs_solution"]["labels"], int)
    vm_labels = np.asarray(result["vm_solution"]["labels"], int)
    # Uniform area for every ROI; Vm coupling is no longer encoded by size.
    size=plot_format()['node_area_pt2']
    show_labels = bool(result["settings"]["microzone"]["spatial"]["show_roi_labels"])
    for index, (x, y) in enumerate(coordinates):
        fill = (CS_COLORS[(cs_labels[index] - 1) % len(CS_COLORS)] if cs_labels[index]>0 else "#D1D5DB") if mode in {"cs", "overlay"} else "white"
        ring = (VM_COLORS[(vm_labels[index] - 1) % len(VM_COLORS)] if vm_labels[index]>0 else "#9CA3AF") if mode in {"vm", "overlay"} else "none"
        ax.scatter(x, y, s=size, facecolor=fill, edgecolor=ring,
            linewidth=1.5 if mode in {'vm','overlay'} else 0., zorder=3)
        if show_labels:
            ax.text(x, y, _roi_text(result["dataset"].cell_names[index]), ha="center", va="center", fontsize=plot_format()['roi_pt'], zorder=4,gid='roi-label')
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_box_aspect(1)
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.set_facecolor("none")
    # Seaborn's white style disables tick marks even when labels are visible.
    # Re-enable the physical X/Y rulers locally, not global syn/GUI styling.
    style_xy_axes(ax)
    plot_cfg=result['settings']['plotting']
    ax.tick_params(axis='both',which='major',bottom=True,left=True,top=False,right=False,
        labelbottom=True,labelleft=True,length=float(plot_cfg['major_tick_length']),
        width=float(plot_cfg['axis_line_width']))
    for side in ['top','right']:
        ax.spines[side].set_visible(bool(result['settings']['plotting'].get('show_'+side+'_spine',False)))


@slide_plot
def plot_spatial_clusters(result: Mapping[str, Any]):
    if result["coordinates"] is None:
        raise RuntimeError(
            "No matching *_coordinates.csv or *roi_coords.csv with ROI, "
            "Center_um_X, and Center_um_Y was found"
        )
    cfg = result["settings"]["microzone"]["spatial"]
    coordinates = np.asarray(result["coordinates"], float)
    xlim, ylim = _square_limits(coordinates, float(cfg["padding_fraction"]))
    edges = _selected_edges(result["cs_solution"]["coassignment"], float(cfg["cs_edge_top_fraction"])) if cfg.get('show_cs_edges',False) else []
    edge_min = min((value for _, _, value in edges), default=0.0)
    edge_max = max((value for _, _, value in edges), default=1.0)
    cmap = plt.get_cmap("Reds")
    fig=plt.figure(figsize=(19.8,7.0),layout="constrained")
    grid=fig.add_gridspec(1,4,width_ratios=[1,1,1,.68])
    axes=[fig.add_subplot(grid[0,i]) for i in range(3)]
    regions=_region_grid(result,xlim,ylim)
    if regions is not None:
        _draw_partition_regions(axes[0],result,regions,'cs')
        _draw_partition_regions(axes[1],result,regions,'vm')
        _draw_partition_regions(axes[2],result,regions,'overlay')
    _draw_edges(axes[0], coordinates, edges, cmap, edge_min, edge_max)
    _draw_nodes(axes[0], result, "cs", xlim, ylim)
    axes[0].set_title("CS candidate microbands")
    _draw_nodes(axes[1], result, "vm", xlim, ylim)
    vm_low = float(result["settings"]["subthreshold"]["highpass_cutoff_hz"])
    vm_high = float(result["settings"]["subthreshold"]["lowpass_cutoff_hz"])
    axes[1].set_title(f"Vm modules ({vm_low:g}–{vm_high:g} Hz)")
    _draw_edges(axes[2], coordinates, edges, cmap, edge_min, edge_max)
    _draw_nodes(axes[2], result, "overlay", xlim, ylim)
    axes[2].set_title("CS fill + Vm outline")

    _spatial_legends(fig,grid[0,3],result,edges,edge_min,edge_max)
    fig.patch.set_alpha(0.0)
    fig.suptitle("Activity-defined CS and Vm clustering in raw XY coordinates",fontsize=13,fontweight='bold')
    if regions is not None:fig.supxlabel(_region_note(regions),fontsize=8)
    return fig


def _region_grid(result,xlim,ylim):
    cfg=result['settings']['microzone']['spatial']
    if not cfg.get('show_regions',True):return None
    return local_region_grid(result['coordinates'],xlim,ylim,cfg.get('region_radius_um'),fill_gaps=cfg.get('region_fill_gaps',True))


def _draw_partition_regions(ax,result,grid,mode):
    cfg=result['settings']['microzone']['spatial'];alpha=cfg.get('region_alpha',.18)
    if mode in {'cs','overlay'}:
        draw_local_regions(ax,grid,result['cs_solution']['labels'],CS_COLORS,alpha)
    if mode in {'vm','overlay'}:
        draw_local_regions(ax,grid,result['vm_solution']['labels'],VM_COLORS,alpha,outline=mode=='overlay')


def _region_note(grid):
    if grid['fill_gaps']:
        return "Nearest-ROI coloring; gaps filled within shared ROI envelope. Visual guide, not measured anatomical boundaries."
    return f"Local nearest-ROI shading ≤{grid['radius_um']:.1f} µm; illustrative footprints, not measured anatomical boundaries"


def _spatial_legends(fig,spec,result,edges,edge_min,edge_max):
    """Dedicated legend column: no legend is drawn over ROI locations."""
    cs_labels=np.unique(result["cs_solution"]["labels"])
    vm_labels=np.unique(result["vm_solution"]["labels"])
    grid=spec.subgridspec(3,1,height_ratios=[max(3,len(cs_labels)+1),3,max(3,len(vm_labels)+1)])
    fill_ax=fig.add_subplot(grid[0,0]);fill_ax.axis("off")
    fill_handles=[Line2D([],[],marker="o",linestyle="none",markersize=10,
        markerfacecolor=CS_COLORS[(int(k)-1)%len(CS_COLORS)] if k>0 else "#D1D5DB",
        markeredgecolor="none",markeredgewidth=0,label=f"CS {k}" if k>0 else "Unassigned") for k in cs_labels]
    fill_ax.legend(handles=fill_handles,title="Fill: CS clusters",loc="upper left",frameon=False,fontsize=9,title_fontsize=11)
    if edges:
        key=grid[1,0].subgridspec(1,2,width_ratios=[.16,.84])
        bar_ax=fig.add_subplot(key[0,0]);note_ax=fig.add_subplot(key[0,1]);note_ax.axis('off')
        norm=plt.Normalize(edge_min,edge_max if edge_max>edge_min else edge_min+1e-6)
        bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap="Reds"),cax=bar_ax)
        bar.ax.tick_params(labelsize=8)
        fraction=100*float(result["settings"]["microzone"]["spatial"]["cs_edge_top_fraction"])
        note_ax.text(.05,.95,f"CS edges\nTop {fraction:g}% pairs\nColor: bootstrap\nco-assignment",ha="left",va="top",fontsize=8)
    else:
        note_ax=fig.add_subplot(grid[1,0]);note_ax.axis('off')
        note=("Regions: CS fill\nVm: dashed boundaries\nNo ROI-connection lines\nShading is illustrative" if
            result['settings']['microzone']['spatial'].get('show_regions',True) else
            "ROI markers only\nCS fill; Vm ring\nNo ROI-connection lines")
        note_ax.text(0,.95,note,
            va="top",fontsize=9)
    ring_ax=fig.add_subplot(grid[2,0]);ring_ax.axis("off")
    ring_handles=[Line2D([],[],marker="o",linestyle="none",markersize=10,markerfacecolor="none",
        markeredgecolor=VM_COLORS[(int(k)-1)%len(VM_COLORS)] if k>0 else '#9CA3AF',markeredgewidth=1.5,label=f"Vm{k}" if k>0 else 'Unassigned') for k in vm_labels]
    ring_ax.legend(handles=ring_handles,title="Ring: Vm clusters",loc="upper left",frameon=False,fontsize=9,title_fontsize=11)


@slide_plot
def plot_spatial_overlay(result: Mapping[str,Any]):
    """Square raw-XY CS-fill/Vm-ring overlay with all keys outside the FOV."""
    if result["coordinates"] is None:raise RuntimeError("No matching ROI coordinates found")
    cfg=result["settings"]["microzone"]["spatial"]
    xy=np.asarray(result["coordinates"],float)
    xlim,ylim=_square_limits(xy,float(cfg["padding_fraction"]))
    edges=_selected_edges(result["cs_solution"]["coassignment"],float(cfg["cs_edge_top_fraction"])) if cfg.get('show_cs_edges',False) else []
    minimum=min((v for _,_,v in edges),default=0.)
    maximum=max((v for _,_,v in edges),default=1.)
    fig=plt.figure(figsize=(11.2,8.6),layout="constrained")
    grid=fig.add_gridspec(1,2,width_ratios=[1,.36])
    ax=fig.add_subplot(grid[0,0])
    regions=_region_grid(result,xlim,ylim)
    if regions is not None:_draw_partition_regions(ax,result,regions,'overlay')
    _draw_edges(ax,xy,edges,plt.get_cmap("Reds"),minimum,maximum)
    _draw_nodes(ax,result,"overlay",xlim,ylim)
    _spatial_legends(fig,grid[0,1],result,edges,minimum,maximum)
    low,high=vm_frequency_band_hz(result["settings"])
    fig.suptitle(f"CS candidate clusters and Vm modules ({low:g}–{high:g} Hz)\nRaw ROI coordinates; equal X/Y scale",fontsize=13)
    fig.patch.set_alpha(0)
    if regions is not None:fig.supxlabel(_region_note(regions),fontsize=8)
    return fig


@slide_plot
def plot_spatial_panel(result,signal='CS'):
    """Single presentation panel, with the exact same raw coordinates/labels."""
    if signal not in {'CS','Vm'}:raise ValueError('signal must be CS or Vm')
    if result['coordinates'] is None:raise RuntimeError('No matching ROI coordinates found')
    cfg=result['settings']['microzone']['spatial'];xy=np.asarray(result['coordinates'],float)
    xlim,ylim=_square_limits(xy,float(cfg['padding_fraction']))
    fig,ax=plt.subplots(figsize=(6.4,6.1),layout='constrained')
    mode=signal.lower();regions=_region_grid(result,xlim,ylim)
    if regions is not None:_draw_partition_regions(ax,result,regions,mode)
    _draw_nodes(ax,result,mode,xlim,ylim)
    labels=np.unique(result[mode+'_solution']['labels']);palette=CS_COLORS if mode=='cs' else VM_COLORS
    handles=[Line2D([],[],marker='o',linestyle='none',markersize=9,
        markerfacecolor=(palette[(int(k)-1)%len(palette)] if k>0 else '#D1D5DB') if signal=='CS' else 'none',
        markeredgecolor='none' if signal=='CS' else (palette[(int(k)-1)%len(palette)] if k>0 else '#9CA3AF'),
        markeredgewidth=1.5,label=f'{signal} {k}' if k>0 else 'Unassigned') for k in labels]
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
    ax.set_title('CS candidate microbands' if signal=='CS' else 'Vm modules')
    return fig


def export_microzone_figures(result: Mapping[str,Any]):
    """Always retain the full analysis; the CS-only comparison is an add-on."""
    factories=[
        ("01_CS_Vm_selected_pair_matrices",lambda:plot_selected_matrices(result),False),
        ("02_CS_Vm_clustering_stability",lambda:plot_cluster_diagnostics(result),False),
        ("02a_CS_Vm_clustering_matrices",lambda:plot_clustering_matrices(result),False),
        ("02b_CS_Vm_coupling_matrices_cluster_ordered",lambda:plot_selected_matrices(result,cluster_ordered=True),False),
        ("03_CS_Vm_neuron_feature_space",lambda:plot_cluster_feature_space(result),False),
    ]
    missing=[]
    if any('automatic_k' in result[key+'_solution'] for key in ['cs','vm']):
        factories.append(('02c_CS_Vm_automatic_K_selection',lambda:plot_cluster_count_selection(result),False))
    if result["coordinates"] is not None:
        factories.extend([
            ("04_CS_Vm_spatial_clustering_raw_XY",lambda:plot_spatial_clusters(result),True),
            ("04b_CS_Vm_combined_spatial_overlay_raw_XY",lambda:plot_spatial_overlay(result),True),
        ])
    else:missing.append("ROI spatial maps skipped: no matching coordinate export")
    paths={}
    with plt.rc_context({"svg.fonttype":"none"}):
        for stem,create,transparent in factories:
            fig=create()
            try:paths[stem]=[str(p) for p in save_microzone_figure(fig,result,stem,transparent=transparent)]
            finally:plt.close(fig)
    comparison=result.get("cs_parallel")
    manifest=dict(primary_figures=paths,skipped=missing,
        cs_comparison_folder=str(comparison['output_dir']) if comparison is not None and 'output_dir' in comparison else None,
        note="Standard CS/Vm figures are primary; three-method CS comparison is additional.")
    (Path(result["output_dir"])/"figure_manifest.json").write_text(json.dumps(manifest,indent=2))
    (Path(result["output_dir"])/"OUTPUTS_README.md").write_text(
        "# Full CS/Vm microzone outputs\n\n01: raw CS STTC / Vm correlations. "
        "02: bootstrap cluster matrices and stability. 02a: fitted clustering affinities. "
        "02b: the same raw coupling values reordered by cluster. "
        "02c: automatic K selection and K-reselected bootstrap uncertainty (when enabled). "
        "03: feature-space diagnostics. "
        "04: separate CS, Vm and combined raw-XY maps. 04b: the square CS-fill/Vm-ring overlay. "
        "Spatial axes retain equal µm scales and transparent backgrounds. Local nearest-ROI shading "
        "illustrates the CS/Vm groups; it is not a measured anatomical boundary. CS fills and Vm "
        "dashed outlines show mismatched memberships without ROI-connection lines by default.\n\n"
        "For within-recording stability look at 02: median session-bootstrap ARI higher and PAC lower "
        "are better. Silhouette measures separation, not stability. In explore_microzone.ipynb the "
        "matched-cohort trial-stability right panel (disjoint-session ARI) is the stronger independent "
        "recovery comparison; compare fixed/reselected k separately at matched trial counts.\n\n"
        "All classification-method trials and bank summaries belong to explore_microzone.ipynb. "
        "The CS-only comparison runner never calculates Vm. Use the full microzone workflow for these primary outputs.\n")
    return paths


def save_microzone_figure(fig, result: Mapping[str, Any], stem: str, transparent: bool = False):
    output_dir = Path(result["output_dir"])
    plotting = result["settings"]["plotting"]
    paths = []
    if bool(plotting["save_png"]):
        path = output_dir / f"{stem}.png"
        fig.savefig(
            path, dpi=int(plotting["export_dpi"]), bbox_inches="tight",
            transparent=bool(transparent), facecolor="none" if transparent else "white",pad_inches=.035,
        )
        paths.append(path)
    if bool(plotting["save_svg"]):
        path = output_dir / f"{stem}.svg"
        with plt.rc_context({"svg.fonttype":"none"}):
            fig.savefig(
                path, format="svg", bbox_inches="tight",
                transparent=bool(transparent), facecolor="none" if transparent else "white",pad_inches=.035,
            )
        paths.append(path)
    return paths
