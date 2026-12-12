"""Cross-recording Vm microzone parameter benchmark.

The search is deliberately activity-only.  XY coordinates are withheld until
the leading parameterizations have been locked, then used for a post-hoc
compactness test.  Session bootstrap resampling preserves the pairing between
whole-recording and puff-response views.

Run with::

    PYTHONPATH=Analysis python -m microzone.tools.vm_benchmark
"""

from __future__ import annotations

from microzone.paths import managed_output_dir

from microzone.paths import load_cache

import copy
import json
import pickle
import warnings
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score, silhouette_score

from microzone.tools import benchmark as b
from spike_analysis.config import load_settings, resolve_named_data_folders
from microzone.microzone import _match_raw_sessions


METHOD_COLORS = {
    "puff_ignorant": "#7F7F7F",
    "puff_masked": "#4C72B0",
    "combined": "#009E73",
}

warnings.filterwarnings("ignore", message="Graph is not fully connected")


def _band_label(band: Sequence[float]) -> str:
    return f"{float(band[0]):g}-{float(band[1]):g}Hz"


def _mask_label(mask: Sequence[float] | None) -> str:
    if mask is None:
        return "none"
    return f"{float(mask[0]):g}to{float(mask[1]):g}ms"


def _peth_label(spec: Mapping[str, Any] | None) -> str:
    if spec is None:
        return "none"
    start, stop = map(float, spec["response_ms"])
    return f"{spec['metric']}_{start:g}to{stop:g}ms"


def configuration_id(config: Mapping[str, Any]) -> str:
    return (
        f"{config['method']}|band={_band_label(config['band_hz'])}"
        f"|corr={config['baseline_metric']}|base={config['baseline_transform']}"
        f"|mask={_mask_label(config.get('mask_ms'))}"
        f"|peth={_peth_label(config.get('peth'))}|fusion={config['fusion']}"
        f"/{config['weight_scheme']}|algorithm={config['algorithm']}"
    )


def representation_id(config: Mapping[str, Any]) -> str:
    """Identity excluding the clustering algorithm and selected cluster count."""
    value = dict(config)
    value["algorithm"] = "*"
    return configuration_id(value)


def _safe_corr(data: np.ndarray, metric: str = "pearson") -> np.ndarray:
    data = np.asarray(data, float)
    if data.ndim != 2 or data.shape[0] < 3:
        return np.eye(data.shape[1] if data.ndim == 2 else 1)
    metric = str(metric).lower()
    if metric == "spearman":
        data = rankdata(data, axis=0)
    elif metric != "pearson":
        raise ValueError(f"Unknown Vm correlation metric: {metric}")
    matrix = np.corrcoef(data, rowvar=False)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix = np.clip(0.5 * (matrix + matrix.T), -1.0, 1.0)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def _baseline_matrix(data: np.ndarray, transform: str, metric: str = "pearson") -> np.ndarray:
    if transform == "population_residual":
        data = data - np.nanmean(data, axis=1, keepdims=True)
        return np.clip(_safe_corr(data, metric), 0.0, 1.0)
    correlation = _safe_corr(data, metric)
    if transform == "positive_r":
        return np.clip(correlation, 0.0, 1.0)
    if transform == "null_excess":
        return correlation
    raise ValueError(f"Unknown Vm baseline transform: {transform}")


def _profile_similarity(profile: np.ndarray, metric: str) -> np.ndarray:
    profile = np.asarray(profile, float)
    n_cells = profile.shape[0]
    result = np.eye(n_cells)
    for i, j in combinations(range(n_cells), 2):
        valid = np.isfinite(profile[i]) & np.isfinite(profile[j])
        if np.sum(valid) < 3:
            value = 0.5
        elif metric in {"correlation", "pearson", "spearman"}:
            if np.std(profile[i, valid]) <= 1e-12 or np.std(profile[j, valid]) <= 1e-12:
                value = 0.5
            else:
                left = profile[i, valid]
                right = profile[j, valid]
                if metric == "spearman":
                    left = rankdata(left)
                    right = rankdata(right)
                value = 0.5 * (float(np.corrcoef(left, right)[0, 1]) + 1.0)
        elif metric == "cosine":
            left = profile[i, valid]
            right = profile[j, valid]
            denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
            value = 0.5 * (float(np.dot(left, right)) / denominator + 1.0) if denominator > 1e-12 else 0.5
        else:
            raise ValueError(f"Unknown Vm PETH similarity metric: {metric}")
        result[i, j] = result[j, i] = float(np.clip(value, 0.0, 1.0))
    return result


def _event_profile(
    session: Mapping[str, Any],
    events_ms: np.ndarray,
    step_ms: float,
    window_ms: Sequence[float],
    baseline_ms: Sequence[float],
    response_ms: Sequence[float],
) -> np.ndarray | None:
    relative = np.arange(float(window_ms[0]), float(window_ms[1]) + 0.5 * step_ms, step_ms)
    baseline = (relative >= float(baseline_ms[0])) & (relative < float(baseline_ms[1]))
    response = (relative >= float(response_ms[0])) & (relative < float(response_ms[1]))
    time_ms = np.asarray(session["analysis_vm_time_ms"], float)
    vm = np.asarray(session["analysis_vm"], float)
    events = np.asarray(events_ms, float)
    events = events[(events + relative[0] >= time_ms[0]) & (events + relative[-1] <= time_ms[-1])]
    if not len(events) or np.sum(baseline) < 2 or np.sum(response) < 3:
        return None
    trials = []
    for event in events:
        values = np.column_stack([
            np.interp(event + relative, time_ms, vm[:, cell])
            for cell in range(vm.shape[1])
        ])
        values -= np.nanmean(values[baseline], axis=0, keepdims=True)
        trials.append(values)
    return np.nanmean(np.asarray(trials), axis=0).T[:, response]


def _keep_mask(time_ms: np.ndarray, events_ms: np.ndarray, mask_ms: Sequence[float] | None) -> np.ndarray:
    keep = np.ones(len(time_ms), dtype=bool)
    if mask_ms is not None:
        for event in np.asarray(events_ms, float):
            keep &= ~(
                (time_ms >= event + float(mask_ms[0]))
                & (time_ms < event + float(mask_ms[1]))
            )
    return keep


def _null_excess_views(
    raw_by_mask: Mapping[str, list[np.ndarray]],
    shifted_by_mask: Mapping[str, list[np.ndarray]],
) -> dict[str, list[np.ndarray]]:
    output: dict[str, list[np.ndarray]] = {}
    for mask_key, observed in raw_by_mask.items():
        null95 = np.nanpercentile(np.asarray(shifted_by_mask[mask_key]), 95, axis=0)
        n_cells = len(null95)
        upper = np.triu_indices(n_cells, 1)
        matrices = []
        for matrix in observed:
            value = np.maximum(0.0, matrix - null95)
            scale = float(np.nanmax(value[upper])) if upper[0].size else 0.0
            if not np.isfinite(scale) or scale <= 1e-12:
                value = np.eye(n_cells)
            else:
                value /= scale
                np.fill_diagonal(value, 1.0)
            matrices.append(value)
        output[mask_key] = matrices
    return output


def build_components(
    dataset: b.DatasetRecord,
    settings: Mapping[str, Any],
    cfg: Mapping[str, Any],
    bands: Sequence[Sequence[float]],
    n_shift_null: int,
) -> dict[str, Any]:
    """Build reusable session-level Vm similarity views for one recording."""
    session_views: dict[str, list[np.ndarray]] = {}
    view_ids: dict[str, list[int]] = {}
    puff_sessions = [index for index, session in enumerate(dataset.sessions) if len(session.puff_times_ms)]
    mask_specs: list[Sequence[float] | None] = [None]
    if puff_sessions:
        mask_specs.extend(cfg["puff_mask_windows_ms"])

    for band_index, band in enumerate(bands):
        local_settings = copy.deepcopy(dict(settings))
        local_settings["subthreshold"] = copy.deepcopy(dict(settings["subthreshold"]))
        local_settings["subthreshold"]["highpass_cutoff_hz"] = float(band[0])
        local_settings["subthreshold"]["lowpass_cutoff_hz"] = float(band[1])
        processed = _match_raw_sessions(dataset, local_settings)
        prepared = []
        for session_index, record in enumerate(dataset.sessions):
            session = processed[b._normal_key(record.name)]
            prepared.append((session_index, record, session))

        raw_by_mask_metric: dict[str, list[np.ndarray]] = {}
        for metric in cfg["baseline_metrics"]:
            for mask in mask_specs:
                mask_metric_key = f"{_mask_label(mask)}|{metric}"
                raw_by_mask_metric[mask_metric_key] = []
                for _, record, session in prepared:
                    time_ms = np.asarray(session["analysis_vm_time_ms"], float)
                    vm = np.asarray(session["analysis_vm"], float)
                    keep = _keep_mask(time_ms, record.puff_times_ms, mask)
                    if np.sum(keep) < 20:
                        raise RuntimeError(f"{dataset.name}/{record.name}: too few samples after Vm mask")
                    raw_by_mask_metric[mask_metric_key].append(_safe_corr(vm[keep], str(metric)))

        rng = np.random.default_rng(int(cfg["seed"]) + 100003 * (band_index + 1))
        shifted_by_mask_metric = {key: [] for key in raw_by_mask_metric}
        for _ in range(int(n_shift_null)):
            pooled = {key: [] for key in raw_by_mask_metric}
            for _, record, session in prepared:
                vm = np.asarray(session["analysis_vm"], float)
                time_ms = np.asarray(session["analysis_vm_time_ms"], float)
                fs = float(session["analysis_vm_fs"])
                minimum = max(1, int(np.ceil(float(settings["subthreshold"]["minimum_shift_ms"]) * fs / 1000.0)))
                shifted = np.column_stack([
                    np.roll(
                        vm[:, cell],
                        rng.integers(minimum, len(vm) - minimum + 1)
                        if len(vm) > 2 * minimum + 1 else rng.integers(1, len(vm)),
                    )
                    for cell in range(vm.shape[1])
                ])
                for metric in cfg["baseline_metrics"]:
                    for mask in mask_specs:
                        key = f"{_mask_label(mask)}|{metric}"
                        keep = _keep_mask(time_ms, record.puff_times_ms, mask)
                        pooled[key].append(_safe_corr(shifted[keep], str(metric)))
            for key in shifted_by_mask_metric:
                shifted_by_mask_metric[key].append(b._safe_nanmean(pooled[key], axis=0))
        null_views = _null_excess_views(raw_by_mask_metric, shifted_by_mask_metric)

        band_name = _band_label(band)
        for metric in cfg["baseline_metrics"]:
            for mask in mask_specs:
                mask_key = _mask_label(mask)
                mask_metric_key = f"{mask_key}|{metric}"
                for transform in cfg["baseline_transforms"]:
                    key = f"baseline|{band_name}|{mask_key}|{metric}|{transform}"
                    if transform == "null_excess":
                        matrices = null_views[mask_metric_key]
                    else:
                        matrices = []
                        for _, record, session in prepared:
                            time_ms = np.asarray(session["analysis_vm_time_ms"], float)
                            vm = np.asarray(session["analysis_vm"], float)
                            keep = _keep_mask(time_ms, record.puff_times_ms, mask)
                            matrices.append(_baseline_matrix(vm[keep], str(transform), str(metric)))
                    session_views[key] = matrices
                    view_ids[key] = list(range(len(dataset.sessions)))

        if puff_sessions:
            for spec in cfg["peth_variants"]:
                key = f"peth|{band_name}|{_peth_label(spec)}"
                matrices = []
                ids = []
                for session_index, record, session in prepared:
                    profile = _event_profile(
                        session, record.puff_times_ms, float(cfg["peth_step_ms"]),
                        cfg["peth_window_ms"], cfg["peth_baseline_ms"], spec["response_ms"],
                    )
                    if profile is not None:
                        matrices.append(_profile_similarity(profile, str(spec["metric"])))
                        ids.append(session_index)
                if matrices:
                    session_views[key] = matrices
                    view_ids[key] = ids

    reliability = {
        key: b._split_half_reliability(
            matrices, n_splits=200, rng_seed=int(cfg["seed"]) + 1009 * (index + 1)
        )
        for index, (key, matrices) in enumerate(session_views.items())
    }
    return {
        "dataset": dataset,
        "session_views": session_views,
        "view_session_ids": view_ids,
        "reliability": reliability,
        "n_shift_null": int(n_shift_null),
    }


def screen_configurations(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    configurations: list[dict[str, Any]] = []
    for band in cfg["frequency_bands_hz"]:
        for metric in cfg["baseline_metrics"]:
            for transform in cfg["baseline_transforms"]:
                for method, mask in [("puff_ignorant", None)] + [
                    ("puff_masked", value) for value in cfg["puff_mask_windows_ms"]
                ]:
                    configurations.append({
                        "method": method, "band_hz": list(map(float, band)),
                        "baseline_metric": str(metric),
                        "baseline_transform": str(transform), "mask_ms": mask,
                        "peth": None, "fusion": "raw_positive", "weight_scheme": "equal",
                        "snf_neighbors": 5, "algorithm": "spectral",
                    })
                for mask in cfg["puff_mask_windows_ms"]:
                    for peth in cfg["peth_variants"]:
                        for fusion in cfg["fusion_variants"]:
                            configurations.append({
                                "method": "combined", "band_hz": list(map(float, band)),
                                "baseline_metric": str(metric),
                                "baseline_transform": str(transform), "mask_ms": mask,
                                "peth": dict(peth), "fusion": str(fusion["fusion"]),
                                "weight_scheme": str(fusion["weight_scheme"]),
                                "snf_neighbors": 5, "algorithm": "spectral",
                            })
    unique = {configuration_id(value): value for value in configurations}
    return list(unique.values())


def _view_keys(config: Mapping[str, Any]) -> tuple[str, str | None]:
    band = _band_label(config["band_hz"])
    baseline = (
        f"baseline|{band}|{_mask_label(config.get('mask_ms'))}|"
        f"{config['baseline_metric']}|{config['baseline_transform']}"
    )
    peth = None if config.get("peth") is None else f"peth|{band}|{_peth_label(config['peth'])}"
    return baseline, peth


def make_evidence(
    components: Mapping[str, Any], config: Mapping[str, Any], n_bootstrap: int, seed: int
) -> b.DatasetEvidence:
    baseline_key, peth_key = _view_keys(config)
    names = {"baseline_sttc": components["session_views"][baseline_key]}
    ids = {"baseline_sttc": components["view_session_ids"][baseline_key]}
    reliability = {"baseline_sttc": components["reliability"][baseline_key]}
    if peth_key is not None:
        if peth_key not in components["session_views"]:
            raise KeyError(f"Unavailable Vm PETH view: {peth_key}")
        names["puff_peth"] = components["session_views"][peth_key]
        ids["puff_peth"] = components["view_session_ids"][peth_key]
        reliability["puff_peth"] = components["reliability"][peth_key]
    bootstrap = b.paired_session_bootstrap(
        names, ids, len(components["dataset"].sessions), int(n_bootstrap), int(seed)
    )
    return b.DatasetEvidence(
        components["dataset"],
        {name: b._safe_nanmean(matrices, axis=0) for name, matrices in names.items()},
        bootstrap, reliability,
        {"session_views": names, "view_session_ids": ids, "reliability": reliability},
    )


def _benchmark_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dt_ms": float(config["band_hz"][0]),
        "response_stop_ms": float(config["peth"]["response_ms"][1]) if config.get("peth") else 0.0,
        "view_set": "puff_shape" if config.get("peth") else "baseline",
        "min_reliability": 0.0,
        "fusion": config["fusion"],
        "weight_scheme": config["weight_scheme"],
        "snf_neighbors": int(config.get("snf_neighbors", 5)),
        "algorithm": config["algorithm"],
    }


def _selected_k(table: pd.DataFrame) -> int | None:
    if table.empty:
        return None
    eligible = table.loc[(table.min_cluster_size >= 2) & (table.balance_entropy >= 0.55)]
    pool = eligible if not eligible.empty else table.loc[table.min_cluster_size >= 2]
    if pool.empty:
        return None
    return int(pool.sort_values(["silhouette", "quality"], ascending=False).iloc[0].k)


def _ari_distribution(evidence: b.DatasetEvidence, config: Mapping[str, Any], labels: np.ndarray) -> np.ndarray:
    benchmark_config = _benchmark_config(config)
    views = b._view_subset(evidence, True, benchmark_config)
    values = []
    n = min(evidence.bootstrap_views[name].shape[0] for name in views)
    for index in range(n):
        sample = {name: evidence.bootstrap_views[name][index] for name in views}
        if not all(np.all(np.isfinite(matrix)) for matrix in sample.values()):
            continue
        fused = b.fuse_views(
            sample, benchmark_config["fusion"], benchmark_config["weight_scheme"],
            evidence.reliability, benchmark_config["snf_neighbors"],
        )
        candidate, _, _ = b.cluster_similarity(
            fused, len(np.unique(labels)), benchmark_config["algorithm"], 900001 + index
        )
        values.append(adjusted_rand_score(labels, candidate))
    return np.asarray(values, float)


def evaluate(
    components: Mapping[str, Any], config: Mapping[str, Any], n_bootstrap: int, seed: int
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, b.DatasetEvidence]:
    evidence = make_evidence(components, config, n_bootstrap, seed)
    benchmark_config = _benchmark_config(config)
    view_names = b._view_subset(evidence, True, benchmark_config)
    full_fused = b.fuse_views(
        {name: evidence.views[name] for name in view_names}, config["fusion"],
        config["weight_scheme"], evidence.reliability, int(config.get("snf_neighbors", 5)),
    )
    maximum = min(6, len(evidence.dataset.cell_names) - 1, len(evidence.dataset.cell_names) // 2)
    if maximum < 2:
        return None, None, evidence
    candidates = []
    for k_here in range(2, maximum + 1):
        labels, distance, order = b.cluster_similarity(
            full_fused, k_here, config["algorithm"], int(seed)
        )
        sizes = np.unique(labels, return_counts=True)[1]
        if sizes.min() < 2:
            continue
        proportions = sizes / sizes.sum()
        entropy = float(-np.sum(proportions * np.log(proportions + 1e-12)) / np.log(len(sizes)))
        if entropy < 0.55:
            continue
        silhouette = float(silhouette_score(distance, labels, metric="precomputed"))
        if np.isfinite(silhouette):
            candidates.append((silhouette, labels, distance, order, entropy, sizes))
    if not candidates:
        return None, None, evidence
    silhouette, labels, distance, order, entropy, sizes = max(candidates, key=lambda value: value[0])
    k = len(np.unique(labels))
    coassignment = np.zeros_like(full_fused)
    ari = []
    attempted = min(evidence.bootstrap_views[name].shape[0] for name in view_names)
    for bootstrap_index in range(attempted):
        sample = {name: evidence.bootstrap_views[name][bootstrap_index] for name in view_names}
        if not all(np.all(np.isfinite(matrix)) for matrix in sample.values()):
            continue
        fused = b.fuse_views(
            sample, config["fusion"], config["weight_scheme"], evidence.reliability,
            int(config.get("snf_neighbors", 5)),
        )
        candidate, _, _ = b.cluster_similarity(
            fused, k, config["algorithm"], int(seed) + bootstrap_index + 1
        )
        coassignment += candidate[:, None] == candidate[None, :]
        ari.append(adjusted_rand_score(labels, candidate))
    if not ari:
        return None, None, evidence
    ari = np.asarray(ari, float)
    coassignment /= len(ari)
    np.fill_diagonal(coassignment, 1.0)
    upper = np.triu_indices(len(labels), 1)
    co_values = coassignment[upper]
    same = labels[upper[0]] == labels[upper[1]]
    within = float(np.mean(co_values[same])) if np.any(same) else np.nan
    between = float(np.mean(co_values[~same])) if np.any(~same) else np.nan
    gap = within - between
    pac = float(np.mean((co_values > 0.10) & (co_values < 0.90)))
    row = {
        "dataset": evidence.dataset.name, "k": int(k), "silhouette": silhouette,
        "PAC_0.1_0.9": pac, "bootstrap_ARI": float(np.mean(ari)),
        "within_between_gap": gap, "min_cluster_size": int(np.min(sizes)),
        "balance_entropy": entropy,
    }
    solution = {"labels": labels, "distance": distance, "order": order,
                "similarity": full_fused, "coassignment": coassignment}
    row.update({
        "configuration": configuration_id(config),
        "representation": representation_id(config),
        "method": config["method"],
        "band_low_hz": float(config["band_hz"][0]),
        "band_high_hz": float(config["band_hz"][1]),
        "baseline_transform": config["baseline_transform"],
        "baseline_metric": config["baseline_metric"],
        "mask": _mask_label(config.get("mask_ms")),
        "peth": _peth_label(config.get("peth")),
        "peth_metric": str(config["peth"]["metric"]) if config.get("peth") else "none",
        "algorithm": config["algorithm"],
        "fusion": config["fusion"],
        "weight_scheme": config["weight_scheme"],
        "bootstrap_ARI_median": float(np.nanmedian(ari)) if ari.size else np.nan,
        "bootstrap_ARI_q10": float(np.nanquantile(ari, 0.10)) if ari.size else np.nan,
        "bootstrap_valid_fraction": float(len(ari) / max(1, attempted)),
    })
    row["supported"] = bool(
        row["silhouette"] >= 0.25 and row["bootstrap_ARI_median"] >= 0.60
        and row["PAC_0.1_0.9"] <= 0.50 and row["min_cluster_size"] >= 2
        and row["balance_entropy"] >= 0.55 and row["bootstrap_valid_fraction"] >= 0.95
    )
    row["quality"] = (
        float(row["silhouette"]) + float(row["within_between_gap"])
        + float(row["bootstrap_ARI_median"]) + 0.25 * float(row["balance_entropy"])
        - float(row["PAC_0.1_0.9"])
    )
    return row, solution, evidence


def evaluate_full(
    components: Mapping[str, Any], config: Mapping[str, Any], seed: int
) -> dict[str, Any] | None:
    """Fast activity-only pre-screen before any bootstrap ranking."""
    evidence = make_evidence(components, config, 1, seed)
    benchmark_config = _benchmark_config(config)
    views = b._view_subset(evidence, True, benchmark_config)
    fused = b.fuse_views(
        {name: evidence.views[name] for name in views}, config["fusion"],
        config["weight_scheme"], evidence.reliability, int(config.get("snf_neighbors", 5)),
    )
    upper = np.triu_indices(len(fused), 1)
    candidates = []
    maximum = min(6, len(fused) - 1, len(fused) // 2)
    for k in range(2, maximum + 1):
        labels, distance, _ = b.cluster_similarity(fused, k, config["algorithm"], int(seed))
        sizes = np.unique(labels, return_counts=True)[1]
        if sizes.min() < 2:
            continue
        proportions = sizes / sizes.sum()
        entropy = float(-np.sum(proportions * np.log(proportions + 1e-12)) / np.log(len(sizes)))
        if entropy < 0.55:
            continue
        silhouette = float(silhouette_score(distance, labels, metric="precomputed"))
        same = labels[upper[0]] == labels[upper[1]]
        within = float(np.mean(fused[upper][same])) if np.any(same) else np.nan
        between = float(np.mean(fused[upper][~same])) if np.any(~same) else np.nan
        gap = within - between
        candidates.append((silhouette, gap, entropy, k))
    if not candidates:
        return None
    silhouette, gap, entropy, k = max(candidates, key=lambda value: (value[0], value[1]))
    return {
        "dataset": evidence.dataset.name, "configuration": configuration_id(config),
        "representation": representation_id(config), "method": config["method"],
        "band_low_hz": float(config["band_hz"][0]), "band_high_hz": float(config["band_hz"][1]),
        "baseline_transform": config["baseline_transform"], "mask": _mask_label(config.get("mask_ms")),
        "baseline_metric": config["baseline_metric"],
        "peth": _peth_label(config.get("peth")),
        "peth_metric": str(config["peth"]["metric"]) if config.get("peth") else "none",
        "algorithm": config["algorithm"],
        "fusion": config["fusion"], "weight_scheme": config["weight_scheme"],
        "k": int(k), "silhouette": silhouette, "within_between_gap": gap,
        "balance_entropy": entropy,
        "full_data_quality": silhouette + gap + 0.25 * entropy,
    }


def _rank_full(rows: pd.DataFrame) -> pd.DataFrame:
    counts = rows.groupby("configuration").dataset.nunique()
    complete = rows.loc[rows.configuration.isin(counts[counts == rows.dataset.nunique()].index)].copy()
    complete["quality_percentile"] = complete.groupby("dataset")["full_data_quality"].rank(
        ascending=False, pct=True, method="average"
    )
    return complete.groupby("configuration", as_index=False).agg(
        method=("method", "first"), representation=("representation", "first"),
        band_low_hz=("band_low_hz", "first"), band_high_hz=("band_high_hz", "first"),
        baseline_metric=("baseline_metric", "first"),
        baseline_transform=("baseline_transform", "first"), mask=("mask", "first"),
        peth=("peth", "first"), peth_metric=("peth_metric", "first"),
        fusion=("fusion", "first"),
        weight_scheme=("weight_scheme", "first"), algorithm=("algorithm", "first"),
        median_quality_percentile=("quality_percentile", "median"),
        median_full_data_quality=("full_data_quality", "median"),
        median_silhouette=("silhouette", "median"), median_k=("k", "median"),
    ).sort_values(
        ["median_quality_percentile", "median_full_data_quality"], ascending=[True, False]
    ).reset_index(drop=True)


def _prescreen_ids(ranking: pd.DataFrame, total: int) -> list[str]:
    selected = list(ranking.configuration.head(max(1, int(total) - 6)))
    for method in ("puff_ignorant", "puff_masked", "combined"):
        for value in ranking.loc[ranking.method == method, "configuration"].head(2):
            if value not in selected:
                selected.append(value)
    return selected[: int(total)]


def _rank(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()
    counts = rows.groupby("configuration").dataset.nunique()
    required = rows.dataset.nunique()
    complete = rows.loc[rows.configuration.isin(counts[counts == required].index)].copy()
    complete["quality_percentile"] = complete.groupby("dataset")["quality"].rank(
        ascending=False, pct=True, method="average"
    )
    return complete.groupby("configuration", as_index=False).agg(
        method=("method", "first"), representation=("representation", "first"),
        band_low_hz=("band_low_hz", "first"), band_high_hz=("band_high_hz", "first"),
        baseline_metric=("baseline_metric", "first"),
        baseline_transform=("baseline_transform", "first"), mask=("mask", "first"),
        peth=("peth", "first"), peth_metric=("peth_metric", "first"),
        fusion=("fusion", "first"),
        weight_scheme=("weight_scheme", "first"), algorithm=("algorithm", "first"),
        supported_fraction=("supported", "mean"),
        median_quality_percentile=("quality_percentile", "median"),
        median_quality=("quality", "median"), median_silhouette=("silhouette", "median"),
        median_bootstrap_ARI=("bootstrap_ARI_median", "median"),
        median_PAC=("PAC_0.1_0.9", "median"), median_k=("k", "median"),
    ).sort_values(
        ["supported_fraction", "median_quality_percentile", "median_quality"],
        ascending=[False, True, False],
    ).reset_index(drop=True)


def _leave_one_dataset_out(rows: pd.DataFrame) -> pd.DataFrame:
    output = []
    for held_out in sorted(rows.dataset.unique()):
        train = rows.loc[rows.dataset != held_out]
        ranking = _rank(train)
        if ranking.empty:
            continue
        selected = ranking.iloc[0]
        test = rows.loc[(rows.dataset == held_out) & (rows.configuration == selected.configuration)]
        if test.empty:
            continue
        row = test.iloc[0].to_dict()
        row.update(held_out_dataset=held_out, selected_on_other_recordings=selected.configuration)
        output.append(row)
    return pd.DataFrame(output)


def _shortlist(ranking: pd.DataFrame, count: int) -> list[str]:
    selected: list[str] = []
    for configuration in ranking.configuration:
        if configuration not in selected:
            selected.append(configuration)
        if len(selected) >= max(6, int(count) - 6):
            break
    for method in ("puff_ignorant", "puff_masked", "combined"):
        for configuration in ranking.loc[ranking.method == method, "configuration"].head(2):
            if configuration not in selected:
                selected.append(configuration)
    return selected[: int(count)]


def _top_distinct(ranking: pd.DataFrame, count: int) -> pd.DataFrame:
    rows = []
    seen = set()
    for _, row in ranking.iterrows():
        family = row["representation"]
        if family in seen:
            continue
        rows.append(row)
        seen.add(family)
        if len(rows) == int(count):
            break
    return pd.DataFrame(rows).reset_index(drop=True)


def _configuration_lookup(configurations: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {configuration_id(config): dict(config) for config in configurations}


def _matched_metric_ids(lookup: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Pearson/Spearman factorial at the previous benchmark winner's settings."""
    selected = []
    for baseline_metric in ("pearson", "spearman"):
        for peth_metric in ("pearson", "spearman"):
            config = {
                "method": "combined", "band_hz": [2.0, 20.0],
                "baseline_metric": baseline_metric,
                "baseline_transform": "population_residual", "mask_ms": [-100.0, 500.0],
                "peth": {"metric": peth_metric, "response_ms": [0.0, 300.0]},
                "fusion": "pca2", "weight_scheme": "equal", "snf_neighbors": 5,
                "algorithm": "spectral",
            }
            config_id = configuration_id(config)
            if config_id in lookup:
                selected.append(config_id)
    return selected


def _save(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _plot_ranking(ranking: pd.DataFrame, output: Path) -> None:
    shown = ranking.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), constrained_layout=True)
    colors = [METHOD_COLORS[value] for value in shown.method]
    axes[0].barh(range(len(shown)), shown.median_silhouette, color=colors)
    axes[0].axvline(0.25, color="#222222", ls="--", lw=1)
    axes[0].set(yticks=range(len(shown)), yticklabels=[f"#{index}" for index in shown.index + 1],
                xlabel="Median silhouette", title="Separation")
    axes[1].barh(range(len(shown)), shown.median_bootstrap_ARI, color=colors)
    axes[1].axvline(0.60, color="#222222", ls="--", lw=1)
    axes[1].set(yticks=range(len(shown)), yticklabels=[], xlabel="Median bootstrap ARI", title="Session stability")
    axes[2].barh(range(len(shown)), shown.median_PAC, color=colors)
    axes[2].axvline(0.50, color="#222222", ls="--", lw=1)
    axes[2].set(yticks=range(len(shown)), yticklabels=[], xlabel="Median PAC (lower is better)", title="Membership ambiguity")
    fig.suptitle("Vm microzone parameter search across puff recordings")
    _save(fig, output, "vm_method_ranking")


def _plot_top_validation(final: pd.DataFrame, output: Path) -> None:
    if final.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)
    order = list(final.method_rank.drop_duplicates())
    sns.stripplot(data=final, x="method_rank", y="silhouette", order=order, hue="method",
                  palette=METHOD_COLORS, size=7, ax=axes[0])
    sns.stripplot(data=final, x="method_rank", y="bootstrap_ARI_median", order=order, hue="method",
                  palette=METHOD_COLORS, size=7, ax=axes[1])
    sns.stripplot(data=final, x="method_rank", y="PAC_0.1_0.9", order=order, hue="method",
                  palette=METHOD_COLORS, size=7, ax=axes[2])
    axes[0].axhline(0.25, color="#222222", ls="--", lw=1)
    axes[1].axhline(0.60, color="#222222", ls="--", lw=1)
    axes[2].axhline(0.50, color="#222222", ls="--", lw=1)
    axes[0].set(title="Separation", ylabel="Silhouette", xlabel="")
    axes[1].set(title="Fixed-k session bootstrap", ylabel="Median ARI", xlabel="")
    axes[2].set(title="Ambiguous-pair fraction", ylabel="PAC", xlabel="")
    for axis in axes:
        legend = axis.get_legend()
        if legend is not None:
            legend.remove()
    fig.suptitle("Locked 500-bootstrap validation of the three leading Vm methods")
    _save(fig, output, "vm_top3_locked_validation")


def _fdr(values: Sequence[float]) -> np.ndarray:
    values = np.asarray(values, float)
    result = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return result
    order = valid[np.argsort(values[valid])]
    adjusted = values[order] * len(order) / np.arange(1, len(order) + 1)
    result[order] = np.minimum(1.0, np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def _adaptive_bootstrap(
    evidence: b.DatasetEvidence, config: Mapping[str, Any], seed: int
) -> dict[str, Any]:
    benchmark_config = _benchmark_config(config)
    views = b._view_subset(evidence, True, benchmark_config)
    full = b.fuse_views(
        {name: evidence.views[name] for name in views}, config["fusion"], config["weight_scheme"],
        evidence.reliability, int(config.get("snf_neighbors", 5)),
    )

    def choose(matrix: np.ndarray, local_seed: int):
        candidates = []
        maximum = min(6, len(matrix) - 1, len(matrix) // 2)
        for k in range(2, maximum + 1):
            labels, distance, order = b.cluster_similarity(matrix, k, config["algorithm"], local_seed)
            sizes = np.unique(labels, return_counts=True)[1]
            if sizes.min() < 2:
                continue
            proportions = sizes / sizes.sum()
            entropy = -np.sum(proportions * np.log(proportions + 1e-12)) / np.log(len(sizes))
            if entropy < 0.55:
                continue
            score = silhouette_score(distance, labels, metric="precomputed")
            if np.isfinite(score):
                candidates.append((float(score), labels, order))
        return max(candidates, key=lambda value: value[0]) if candidates else None

    reference = choose(full, int(seed))
    if reference is None:
        return {"adaptive_k": np.nan, "adaptive_median_ARI": np.nan, "adaptive_PAC": np.nan,
                "adaptive_same_k_fraction": np.nan, "adaptive_valid_fraction": 0.0}
    _, reference_labels, _ = reference
    coassignment = np.zeros_like(full)
    aris = []
    counts = []
    attempted = min(evidence.bootstrap_views[name].shape[0] for name in views)
    for index in range(attempted):
        sample = {name: evidence.bootstrap_views[name][index] for name in views}
        if not all(np.all(np.isfinite(matrix)) for matrix in sample.values()):
            continue
        fused = b.fuse_views(sample, config["fusion"], config["weight_scheme"],
                             evidence.reliability, int(config.get("snf_neighbors", 5)))
        chosen = choose(fused, int(seed) + index + 1)
        if chosen is None:
            continue
        _, labels, _ = chosen
        aris.append(adjusted_rand_score(reference_labels, labels))
        counts.append(len(np.unique(labels)))
        coassignment += labels[:, None] == labels[None, :]
    if not aris:
        return {"adaptive_k": len(np.unique(reference_labels)), "adaptive_median_ARI": np.nan,
                "adaptive_PAC": np.nan, "adaptive_same_k_fraction": np.nan,
                "adaptive_valid_fraction": 0.0}
    coassignment /= len(aris)
    upper = np.triu_indices(len(reference_labels), 1)
    values = coassignment[upper]
    return {
        "adaptive_k": len(np.unique(reference_labels)),
        "adaptive_median_ARI": float(np.median(aris)),
        "adaptive_PAC": float(np.mean((values > 0.10) & (values < 0.90))),
        "adaptive_same_k_fraction": float(np.mean(np.asarray(counts) == len(np.unique(reference_labels)))),
        "adaptive_valid_fraction": float(len(aris) / max(1, attempted)),
        "adaptive_k_distribution": json.dumps({str(k): counts.count(k) for k in sorted(set(counts))}),
    }


def _write_report(
    output: Path, inventory: pd.DataFrame, ranking: pd.DataFrame, top3: pd.DataFrame,
    final: pd.DataFrame, adaptive: pd.DataFrame, spatial: pd.DataFrame,
    baseline_ranking: pd.DataFrame, lodo: pd.DataFrame, class_validation: pd.DataFrame,
    metric_factorial: pd.DataFrame,
) -> None:
    recommendation = top3.iloc[0]
    config = recommendation.configuration
    n_puff_recordings = int(np.sum(inventory["n_puff_events"] > 0))
    final_top = final.loc[final.method_rank == "Method 1"]
    adaptive_top = adaptive.loc[adaptive.method_rank == "Method 1"]
    spatial_top = spatial.loc[spatial.method_rank == "Method 1"]
    lodo_success = float(np.sum(lodo.supported) / max(1, final_top.dataset.nunique())) if not lodo.empty else np.nan
    class_summary = class_validation.groupby("method", as_index=False).agg(
        supported_fraction=("supported", "mean"), median_silhouette=("silhouette", "median"),
        median_bootstrap_ARI=("bootstrap_ARI_median", "median"),
        median_PAC=("PAC_0.1_0.9", "median"), median_k=("k", "median"),
    ).sort_values("supported_fraction", ascending=False)
    expected_metric_recordings = int(np.sum(inventory["n_puff_events"] > 0))
    metric_summary = metric_factorial.groupby(
        ["baseline_metric", "peth_metric"], as_index=False
    ).agg(
        valid_recordings=("dataset", "nunique"), supported_recordings=("supported", "sum"),
        median_silhouette=("silhouette", "median"),
        median_bootstrap_ARI=("bootstrap_ARI_median", "median"),
        median_PAC=("PAC_0.1_0.9", "median"), median_k=("k", "median"),
    )
    metric_summary["expected_recordings"] = expected_metric_recordings
    metric_summary["invalid_recordings"] = (
        expected_metric_recordings - metric_summary["valid_recordings"]
    )
    metric_summary["supported_fraction"] = (
        metric_summary["supported_recordings"] / expected_metric_recordings
    )
    metric_summary = metric_summary.sort_values(
        ["supported_fraction", "median_silhouette"], ascending=[False, False]
    )
    metric_summary.to_csv(output / "vm_pearson_spearman_factorial_summary.csv", index=False)
    lines = [
        "# Vm microzone parameter benchmark",
        "",
        "## Recommendation",
        "",
        f"Use **{config}** as the current activity-defined Vm clustering method. ",
        f"Across the {n_puff_recordings} puff recording(s) its locked validation gave median silhouette "
        f"{final_top.silhouette.median():.3f}, median fixed-k bootstrap ARI "
        f"{final_top.bootstrap_ARI_median.median():.3f}, and median PAC "
        f"{final_top['PAC_0.1_0.9'].median():.3f}. ",
        "This is a relative winner, not proof that every FOV contains discrete Vm microzones.",
        "",
        "## What was searched",
        "",
        "- The shared Vm preprocessing band is locked to 2–20 Hz for both integrated and microzone analyses.",
        "- Pearson and Spearman whole-recording correlation, each tested with three transforms: circular-shift-null excess, positive correlation, and population-mean-residual correlation.",
        "- Puff-ignorant whole recording, puff-masked recording (−100…300 or −100…500 ms), and combined masked-baseline + puff-PETH methods.",
        "- Puff PETH Pearson/Spearman/cosine similarity, three response durations, six fusion rules, five clustering algorithms, and k=2…6 subject to at least two cells per cluster.",
        "- Broad screen: 20 paired-session bootstraps and 20 null draws. Shortlisted representations were rebuilt with 100 null draws, refined with 100 bootstraps, then the top three were locked and checked with 500 bootstraps.",
        "",
        "## Mathematical definition",
        "",
        r"For cell pair $(i,j)$, the baseline Vm view is $B_{ij}=g[m_{ij}(V_i,V_j)]$, with $m\in\{r_{\rm Pearson},\rho_{\rm Spearman}\}$; puff masks are applied before $m$ when selected.",
        r"For combined models, $P_{ij}=m[\Delta\bar V_i(t),\Delta\bar V_j(t)]$, with $m\in\{r,\rho,\cos\}$, and $C_{ij}=F(B_{ij},P_{ij})$; clustering uses $D_{ij}=1-C_{ij}$ (or the equivalent spectral affinity).",
        "",
        "## Bootstrap interpretation",
        "",
        "Each bootstrap replicate resamples complete recording sessions with replacement. The same session draw is used for the baseline and puff views, so their pairing is preserved. ARI measures agreement between the resampled and full-data labels (1=identical; 0=chance-like). PAC is the fraction of cell pairs whose co-assignment probability lies between 0.1 and 0.9 (0=unambiguous; 1=mostly uncertain). Adaptive-k validation additionally reselects k inside every replicate; it is intentionally stricter than fixed-k validation.",
        "",
        "## Main results",
        "",
        f"- Leave-one-recording-out supported fraction for the method selected on the other recordings: {lodo_success:.2f} (missing/invalid held-out partitions count as failures).",
        f"- Method 1 adaptive-k median ARI: {adaptive_top.adaptive_median_ARI.median():.3f}; adaptive PAC: {adaptive_top.adaptive_PAC.median():.3f}; same-k fraction: {adaptive_top.adaptive_same_k_fraction.median():.3f}.",
        f"- Post-hoc XY compactness for Method 1 passed BH q<0.05 in {int(np.sum(spatial_top.spatial_BH_q < 0.05))}/{len(spatial_top)} puff recordings. Spatial coordinates were not used to choose or fit the clusters.",
        "",
        "## Top three locked methods",
        "",
        top3[["configuration", "supported_fraction", "median_silhouette", "median_bootstrap_ARI", "median_PAC"]].to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Direct comparison of the best method in each evidence class",
        "",
        class_summary.to_markdown(index=False, floatfmt=".3f"),
        "",
        f"The comparison above uses the same {n_puff_recordings} puff recording(s) and 500 paired-session bootstraps. High ARI alone does not rescue a control when its silhouette remains weak.",
        "",
        "## Matched Pearson-versus-Spearman test",
        "",
        f"The four rows below hold the previous winning settings fixed (2–20 Hz, population-residual baseline, −100…500 ms puff mask, 0…300 ms puff PETH, PCA2 fusion, spectral clustering) and independently switch the baseline and PETH similarities between Pearson and Spearman. Each row is attempted on the same {n_puff_recordings} recording(s) with 500 paired-session bootstraps; a recording with no eligible partition counts as an unsupported failure rather than disappearing from the denominator.",
        "",
        metric_summary.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Puff-ignorant control across all eight recordings",
        "",
        baseline_ranking.head(5)[["configuration", "supported_fraction", "median_silhouette", "median_bootstrap_ARI", "median_PAC"]].to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Recording inventory",
        "",
        inventory.to_markdown(index=False),
        "",
        "## Interpretation cautions",
        "",
        "- High ARI with low silhouette means a reproducible but weak separation; high silhouette with high PAC means a visually separated full-data partition whose pair memberships are not stable across sessions.",
        "- Frequency-band and preprocessing comparisons are conditional on the same spike interpolation and session-median dF/F pipeline.",
        "- The 0.1 Hz CS-rate criterion is a recording-quality gate inherited from the microzone bank; it does not select cells by Vm clustering outcome.",
        "- Spatial compactness and agreement with CS should remain validation outcomes, not inputs used to tune Vm parameters on this same bank.",
        "",
        "## Files",
        "",
        "The folder contains all per-recording screen/refinement/final tables, leave-one-recording-out results, adaptive-k diagnostics, post-hoc spatial tests, and PNG/SVG summary figures.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(settings_path: str | Path = "Analysis/settings.yaml") -> dict[str, Any]:
    settings = load_settings(settings_path)
    cfg = dict(settings["vm_microzone_benchmark"])
    cfg["datasets"] = resolve_named_data_folders(settings)
    output = managed_output_dir(Path(settings_path).resolve().parent / str(cfg["output_folder"]))
    output.mkdir(parents=True, exist_ok=True)
    datasets = {}
    inventory_rows = []
    for name, root in cfg["datasets"].items():
        dataset = b.load_dataset(root, name, min_cs_rate_hz=float(cfg["min_cs_rate_hz"]), min_cs_snr_mean=cfg.get("min_cs_snr_mean"))
        datasets[name] = dataset
        row = dict(dataset.inventory)
        row["n_puff_events"] = sum(len(session.puff_times_ms) for session in dataset.sessions)
        inventory_rows.append(row)
    inventory = pd.DataFrame(inventory_rows)
    inventory.to_csv(output / "dataset_inventory.csv", index=False)
    puff_names = [name for name, dataset in datasets.items()
                  if sum(len(session.puff_times_ms) for session in dataset.sessions) > 0]

    configurations = screen_configurations(cfg)
    lookup = _configuration_lookup(configurations)
    full_rows = []
    screen_components = {}
    for dataset_index, (name, dataset) in enumerate(datasets.items()):
        component_path = output / f"{name}_vm_screen_components.pkl"
        table_path = output / f"{name}_vm_full_data_prescreen.csv"
        if component_path.exists():
            print(f"LOAD SCREEN CACHE {name}", flush=True)
            with component_path.open("rb") as handle:
                components = load_cache(handle)
        else:
            print(f"BUILD SCREEN {name}", flush=True)
            components = build_components(
                dataset, settings, cfg, cfg["frequency_bands_hz"], int(cfg["screen_shift_null_draws"])
            )
            with component_path.open("wb") as handle:
                pickle.dump(components, handle)
        screen_components[name] = components
        if table_path.exists():
            full_rows.extend(pd.read_csv(table_path).to_dict("records"))
        else:
            candidates = configurations if name in puff_names else [
                value for value in configurations if value["method"] == "puff_ignorant"
            ]
            dataset_rows = []
            for index, config in enumerate(candidates):
                row = evaluate_full(components, config, int(cfg["seed"]) + 10000 * dataset_index + index)
                if row is not None:
                    dataset_rows.append(row)
            full_rows.extend(dataset_rows)
            pd.DataFrame(dataset_rows).to_csv(table_path, index=False)
        print(f"PRESCREENED {name}", flush=True)
    full_screen = pd.DataFrame(full_rows)
    full_screen.to_csv(output / "vm_full_data_prescreen_all_recordings.csv", index=False)
    full_puff_ranking = _rank_full(full_screen.loc[full_screen.dataset.isin(puff_names)])
    full_puff_ranking.to_csv(output / "vm_full_data_prescreen_ranking.csv", index=False)
    prescreen_ids = _prescreen_ids(full_puff_ranking, max(36, int(cfg["shortlist_size"]) * 3))
    matched_metric_ids = _matched_metric_ids(lookup)
    prescreen_ids.extend(value for value in matched_metric_ids if value not in prescreen_ids)
    prescreen_configs = [lookup[value] for value in prescreen_ids]

    screen_rows = []
    for dataset_index, name in enumerate(puff_names):
        for index, config in enumerate(prescreen_configs):
            row, _, _ = evaluate(
                screen_components[name], config, int(cfg["screen_bootstraps"]),
                int(cfg["seed"]) + 100000 + 10000 * dataset_index + index,
            )
            if row is not None:
                screen_rows.append(row)
    screen = pd.DataFrame(screen_rows)
    screen.to_csv(output / "vm_bootstrap_screen_all_puff_recordings.csv", index=False)
    puff_screen = screen.copy()
    ranking = _rank(puff_screen)
    ranking.to_csv(output / "vm_screen_ranking.csv", index=False)
    lodo = _leave_one_dataset_out(puff_screen)
    lodo.to_csv(output / "vm_screen_leave_one_recording_out.csv", index=False)
    full_baseline_ranking = _rank_full(full_screen.loc[full_screen.method == "puff_ignorant"])
    baseline_ids = list(full_baseline_ranking.configuration.head(12))
    baseline_rows = []
    for dataset_index, name in enumerate(datasets):
        for index, config_id in enumerate(baseline_ids):
            row, _, _ = evaluate(
                screen_components[name], lookup[config_id], int(cfg["screen_bootstraps"]),
                int(cfg["seed"]) + 150000 + 10000 * dataset_index + index,
            )
            if row is not None:
                baseline_rows.append(row)
    baseline_screen = pd.DataFrame(baseline_rows)
    baseline_screen.to_csv(output / "vm_puff_ignorant_bootstrap_screen_all8.csv", index=False)
    baseline_ranking = _rank(baseline_screen)
    baseline_ranking.to_csv(output / "vm_puff_ignorant_all8_ranking.csv", index=False)
    _plot_ranking(ranking, output)

    shortlist_ids = _shortlist(ranking, int(cfg["shortlist_size"]))
    shortlist_ids.extend(value for value in matched_metric_ids if value not in shortlist_ids)
    shortlist = [lookup[value] for value in shortlist_ids]
    bands = sorted({tuple(map(float, config["band_hz"])) for config in shortlist})
    refined_components = {}
    for name, dataset in datasets.items():
        component_path = output / f"{name}_vm_refined_components.pkl"
        if component_path.exists():
            print(f"LOAD REFINED CACHE {name}", flush=True)
            with component_path.open("rb") as handle:
                components = load_cache(handle)
            available = {key.split("|")[1] for key in components["session_views"]
                         if key.startswith("baseline|")}
            required = {_band_label(band) for band in bands}
            if not required.issubset(available):
                print(f"REFRESH REFINED CACHE {name}: shortlist bands changed", flush=True)
                components = build_components(
                    dataset, settings, cfg, bands, int(cfg["final_shift_null_draws"])
                )
                with component_path.open("wb") as handle:
                    pickle.dump(components, handle)
        else:
            print(f"REBUILD FINAL NULL {name}", flush=True)
            components = build_components(
                dataset, settings, cfg, bands, int(cfg["final_shift_null_draws"])
            )
            with component_path.open("wb") as handle:
                pickle.dump(components, handle)
        refined_components[name] = components

    refined_configs = []
    for config in shortlist:
        for algorithm in cfg["clustering_algorithms"]:
            candidate = dict(config)
            candidate["algorithm"] = str(algorithm)
            refined_configs.append(candidate)
    refined_configs = list(_configuration_lookup(refined_configs).values())
    refined_lookup = _configuration_lookup(refined_configs)
    refined_rows = []
    for dataset_index, name in enumerate(puff_names):
        for index, config in enumerate(refined_configs):
            row, _, _ = evaluate(
                refined_components[name], config, int(cfg["refine_bootstraps"]),
                int(cfg["seed"]) + 200000 + 10000 * dataset_index + index,
            )
            if row is not None:
                refined_rows.append(row)
        pd.DataFrame([row for row in refined_rows if row["dataset"] == name]).to_csv(
            output / f"{name}_vm_refined.csv", index=False
        )
    refined = pd.DataFrame(refined_rows)
    refined.to_csv(output / "vm_refined_all_recordings.csv", index=False)
    refined_ranking = _rank(refined)
    refined_ranking.to_csv(output / "vm_refined_ranking.csv", index=False)
    refined_lodo = _leave_one_dataset_out(refined)
    refined_lodo.to_csv(output / "vm_refined_leave_one_recording_out.csv", index=False)
    top3 = _top_distinct(refined_ranking, int(cfg["top_method_count"]))
    top3.to_csv(output / "vm_top3_methods.csv", index=False)

    class_winners = []
    for method in ("combined", "puff_masked", "puff_ignorant"):
        rows = refined_ranking.loc[refined_ranking.method == method]
        if not rows.empty:
            class_winners.append(rows.iloc[0])
    class_validation_rows = []
    for class_index, winner in enumerate(class_winners):
        config = refined_lookup[winner.configuration]
        for dataset_index, name in enumerate(puff_names):
            row, _, _ = evaluate(
                refined_components[name], config, int(cfg["final_bootstraps"]),
                int(cfg["seed"]) + 350000 + 10000 * dataset_index + class_index,
            )
            if row is not None:
                row["class_winner_configuration"] = winner.configuration
                class_validation_rows.append(row)
    class_validation = pd.DataFrame(class_validation_rows)
    class_validation.to_csv(output / "vm_method_class_winners_500_bootstrap.csv", index=False)

    metric_factorial_rows = []
    for metric_index, config_id in enumerate(matched_metric_ids):
        config = refined_lookup[config_id]
        for dataset_index, name in enumerate(puff_names):
            row, _, _ = evaluate(
                refined_components[name], config, int(cfg["final_bootstraps"]),
                int(cfg["seed"]) + 375000 + 10000 * dataset_index + metric_index,
            )
            if row is not None:
                metric_factorial_rows.append(row)
    metric_factorial = pd.DataFrame(metric_factorial_rows)
    metric_factorial.to_csv(output / "vm_pearson_spearman_factorial_500_bootstrap.csv", index=False)

    final_rows = []
    adaptive_rows = []
    spatial_rows = []
    for rank, record in top3.iterrows():
        config = refined_lookup[record.configuration]
        method_rank = f"Method {rank + 1}"
        for dataset_index, name in enumerate(puff_names):
            row, solution, evidence = evaluate(
                refined_components[name], config, int(cfg["final_bootstraps"]),
                int(cfg["seed"]) + 400000 + 10000 * dataset_index + rank,
            )
            if row is None or solution is None:
                continue
            row["method_rank"] = method_rank
            final_rows.append(row)
            adaptive = _adaptive_bootstrap(
                evidence, config, int(cfg["seed"]) + 600000 + 10000 * dataset_index + rank
            )
            adaptive.update(dataset=name, method_rank=method_rank, configuration=record.configuration,
                            method=config["method"])
            adaptive_rows.append(adaptive)
            coordinates = evidence.dataset.coordinates_xy_um
            if coordinates is not None and np.all(np.isfinite(coordinates)):
                spatial = b.spatial_compactness_test(
                    coordinates, np.asarray(solution["labels"], int),
                    n_permutations=int(cfg["spatial_permutations"]),
                    rng_seed=int(cfg["seed"]) + 800000 + 10000 * dataset_index + rank,
                )
                spatial.update(dataset=name, method_rank=method_rank,
                               configuration=record.configuration, method=config["method"])
                spatial_rows.append(spatial)
            pd.DataFrame({
                "cell": evidence.dataset.cell_names,
                "cluster": solution["labels"],
                "CS_rate_Hz": evidence.dataset.cs_rate_hz,
            }).to_csv(output / f"{name}_vm_method{rank + 1}_memberships.csv", index=False)
    final = pd.DataFrame(final_rows)
    adaptive = pd.DataFrame(adaptive_rows)
    spatial = pd.DataFrame(spatial_rows)
    if not spatial.empty:
        spatial["spatial_BH_q"] = _fdr(spatial["spatial_permutation_p_compact"])
    final.to_csv(output / "vm_top3_locked_500_bootstrap_validation.csv", index=False)
    adaptive.to_csv(output / "vm_top3_adaptive_k_bootstrap_validation.csv", index=False)
    spatial.to_csv(output / "vm_top3_posthoc_spatial_validation.csv", index=False)
    _plot_top_validation(final, output)
    _write_report(output, inventory, ranking, top3, final, adaptive, spatial,
                  baseline_ranking, refined_lodo, class_validation, metric_factorial)
    manifest = {
        "settings": str(Path(settings_path).resolve()),
        "puff_recordings": puff_names,
        "all_recordings": list(datasets),
        "screen_configurations": len(configurations),
        "refined_configurations": len(refined_configs),
        "top3": list(top3.configuration),
        "matched_metric_configurations": matched_metric_ids,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"output": output, "ranking": ranking, "top3": top3, "final": final,
            "adaptive": adaptive, "spatial": spatial, "inventory": inventory,
            "metric_factorial": metric_factorial}


if __name__ == "__main__":
    result = run()
    print(f"Vm benchmark complete: {result['output']}")
