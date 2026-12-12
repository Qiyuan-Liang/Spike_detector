"""Shared SS/CS synchrony, correlogram, and null-test algorithms."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _finite_sorted(values: Any, start: float | None = None, end: float | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    values = np.sort(values[np.isfinite(values)])
    if start is not None:
        values = values[values >= float(start)]
    if end is not None:
        values = values[values <= float(end)]
    return values


def _covered_fraction(spikes: np.ndarray, start: float, end: float, dt_ms: float) -> float:
    if spikes.size == 0 or end <= start:
        return 0.0
    intervals = np.column_stack((np.maximum(start, spikes - dt_ms), np.minimum(end, spikes + dt_ms)))
    intervals = intervals[intervals[:, 1] > intervals[:, 0]]
    if intervals.size == 0:
        return 0.0
    intervals = intervals[np.argsort(intervals[:, 0])]
    left, right = intervals.T
    previous_right = np.maximum.accumulate(right)[:-1]
    total = right[0] - left[0]
    total += np.maximum(0.0, right[1:] - np.maximum(left[1:], previous_right)).sum()
    return float(total / (end - start))


def _partner_fraction(source: np.ndarray, target: np.ndarray, dt_ms: float) -> float:
    if source.size == 0 or target.size == 0:
        return 0.0
    indices = np.searchsorted(target, source)
    matched = np.zeros(source.size, dtype=bool)
    right = indices < target.size
    matched[right] |= np.abs(target[indices[right]] - source[right]) <= dt_ms
    left = indices > 0
    matched[left] |= np.abs(target[indices[left] - 1] - source[left]) <= dt_ms
    return float(np.mean(matched))


def sttc(times_a: Any, times_b: Any, start_ms: float, end_ms: float, dt_ms: float) -> float:
    """Compute the Cutts-Eglen spike-time tiling coefficient."""
    a = _finite_sorted(times_a, start_ms, end_ms)
    b = _finite_sorted(times_b, start_ms, end_ms)
    if a.size == 0 or b.size == 0 or end_ms <= start_ms:
        return np.nan
    ta = _covered_fraction(a, start_ms, end_ms, dt_ms)
    tb = _covered_fraction(b, start_ms, end_ms, dt_ms)
    pa = _partner_fraction(a, b, dt_ms)
    pb = _partner_fraction(b, a, dt_ms)
    den_a = 1.0 - pa * tb
    den_b = 1.0 - pb * ta
    if abs(den_a) < 1e-12 or abs(den_b) < 1e-12:
        return np.nan
    return float(0.5 * ((pa - tb) / den_a + (pb - ta) / den_b))


def _pearson_counts(times_a: Any, times_b: Any, start_ms: float, end_ms: float, bin_ms: float) -> float:
    edges = np.arange(float(start_ms), float(end_ms) + float(bin_ms), float(bin_ms))
    if edges.size < 3:
        return np.nan
    a = np.histogram(_finite_sorted(times_a, start_ms, end_ms), edges)[0]
    b = np.histogram(_finite_sorted(times_b, start_ms, end_ms), edges)[0]
    if np.std(a) <= 0 or np.std(b) <= 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def pair_synchrony(
    times_a: Any,
    times_b: Any,
    start_ms: float,
    end_ms: float,
    spike_type: str,
    settings: Mapping[str, Any],
) -> float:
    spike_type = spike_type.lower()
    sync_cfg = settings["synchrony"]
    metric = str(sync_cfg["metric"]).lower()
    type_cfg = sync_cfg[spike_type]
    if metric == "sttc":
        return sttc(times_a, times_b, start_ms, end_ms, float(type_cfg["sttc_dt_ms"]))
    return _pearson_counts(
        times_a,
        times_b,
        start_ms,
        end_ms,
        float(type_cfg["pearson_bin_ms"]),
    )


def segmented_pair_synchrony(
    segments: list[tuple[Any, Any, float, float]],
    spike_type: str,
    settings: Mapping[str, Any],
) -> float:
    """Pool repeated sessions without introducing cross-session coincidences."""
    valid = [segment for segment in segments if float(segment[3]) > float(segment[2])]
    if not valid:
        return np.nan
    spike_type = spike_type.lower()
    sync_cfg = settings["synchrony"]
    type_cfg = sync_cfg[spike_type]
    if str(sync_cfg["metric"]).lower() == "pearson":
        bin_ms = float(type_cfg["pearson_bin_ms"])
        counts_a = []
        counts_b = []
        for times_a, times_b, start_ms, end_ms in valid:
            edges = np.arange(float(start_ms), float(end_ms) + bin_ms, bin_ms)
            if edges.size < 3:
                continue
            counts_a.append(np.histogram(_finite_sorted(times_a, start_ms, end_ms), edges)[0])
            counts_b.append(np.histogram(_finite_sorted(times_b, start_ms, end_ms), edges)[0])
        if not counts_a:
            return np.nan
        pooled_a = np.concatenate(counts_a)
        pooled_b = np.concatenate(counts_b)
        if np.std(pooled_a) <= 0 or np.std(pooled_b) <= 0:
            return np.nan
        return float(np.corrcoef(pooled_a, pooled_b)[0, 1])

    dt_ms = float(type_cfg["sttc_dt_ms"])
    total_duration = 0.0
    total_a = total_b = 0
    matched_a = matched_b = 0.0
    covered_a = covered_b = 0.0
    for times_a, times_b, start_ms, end_ms in valid:
        start_ms = float(start_ms)
        end_ms = float(end_ms)
        duration = end_ms - start_ms
        a = _finite_sorted(times_a, start_ms, end_ms)
        b = _finite_sorted(times_b, start_ms, end_ms)
        total_duration += duration
        total_a += a.size
        total_b += b.size
        matched_a += _partner_fraction(a, b, dt_ms) * a.size
        matched_b += _partner_fraction(b, a, dt_ms) * b.size
        covered_a += _covered_fraction(a, start_ms, end_ms, dt_ms) * duration
        covered_b += _covered_fraction(b, start_ms, end_ms, dt_ms) * duration
    if total_duration <= 0 or total_a == 0 or total_b == 0:
        return np.nan
    pa = matched_a / total_a
    pb = matched_b / total_b
    ta = covered_a / total_duration
    tb = covered_b / total_duration
    den_a = 1.0 - pa * tb
    den_b = 1.0 - pb * ta
    if abs(den_a) < 1e-12 or abs(den_b) < 1e-12:
        return np.nan
    return float(0.5 * ((pa - tb) / den_a + (pb - ta) / den_b))


def compute_synchrony_matrix(
    spike_times_by_cell: list[Any],
    start_ms: float,
    end_ms: float,
    spike_type: str,
    settings: Mapping[str, Any],
) -> np.ndarray:
    n_cells = len(spike_times_by_cell)
    matrix = np.full((n_cells, n_cells), np.nan, dtype=float)
    for i in range(n_cells):
        for j in range(i + 1, n_cells):
            value = pair_synchrony(
                spike_times_by_cell[i],
                spike_times_by_cell[j],
                start_ms,
                end_ms,
                spike_type,
                settings,
            )
            matrix[i, j] = matrix[j, i] = value
    return matrix


def compute_correlogram(
    reference_times: Any,
    target_times: Any,
    bin_ms: float,
    window_ms: float,
    normalization: str = "probability",
    is_acg: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    reference = _finite_sorted(reference_times)
    target = _finite_sorted(target_times)
    edges = np.arange(-window_ms - bin_ms / 2.0, window_ms + bin_ms, bin_ms)
    centers = edges[:-1] + bin_ms / 2.0
    if reference.size == 0 or target.size == 0:
        return centers, np.zeros_like(centers)

    chunks = []
    for spike in reference:
        left = np.searchsorted(target, spike - window_ms, side="left")
        right = np.searchsorted(target, spike + window_ms, side="right")
        if right > left:
            chunks.append(target[left:right] - spike)
    differences = np.concatenate(chunks) if chunks else np.array([], dtype=float)
    counts = np.histogram(differences, bins=edges)[0].astype(float)
    if is_acg:
        counts[np.abs(centers) < 0.5 * bin_ms + 1e-12] = 0.0
    if str(normalization).lower() in {"prob", "probability"} and reference.size:
        counts /= float(reference.size)
    return centers, counts


def compute_segmented_correlogram(
    reference_segments: list[Any],
    target_segments: list[Any],
    bin_ms: float,
    window_ms: float,
    normalization: str = "probability",
    is_acg: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum within-session correlograms while excluding cross-session spike pairs."""
    if len(reference_segments) != len(target_segments):
        raise ValueError("reference_segments and target_segments must have equal length")
    edges = np.arange(-window_ms - bin_ms / 2.0, window_ms + bin_ms, bin_ms)
    centers = edges[:-1] + bin_ms / 2.0
    counts = np.zeros_like(centers, dtype=float)
    n_reference = 0
    for reference_times, target_times in zip(reference_segments, target_segments):
        reference = _finite_sorted(reference_times)
        target = _finite_sorted(target_times)
        n_reference += reference.size
        if not reference.size or not target.size:
            continue
        chunks = []
        for spike in reference:
            left = np.searchsorted(target, spike - window_ms, side="left")
            right = np.searchsorted(target, spike + window_ms, side="right")
            if right > left:
                chunks.append(target[left:right] - spike)
        if chunks:
            counts += np.histogram(np.concatenate(chunks), bins=edges)[0]
    if is_acg:
        counts[np.abs(centers) < 0.5 * bin_ms + 1e-12] = 0.0
    if str(normalization).lower() in {"prob", "probability"} and n_reference:
        counts /= float(n_reference)
    return centers, counts


def _jitter_train(times: Any, start_ms: float, end_ms: float, jitter_ms: float, rng: np.random.Generator) -> np.ndarray:
    times = _finite_sorted(times, start_ms, end_ms)
    if times.size == 0:
        return times
    return np.sort(np.clip(times + rng.uniform(-jitter_ms, jitter_ms, size=times.size), start_ms, end_ms))


def jitter_significance(
    times_a: Any,
    times_b: Any,
    start_ms: float,
    end_ms: float,
    spike_type: str,
    settings: Mapping[str, Any],
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    sig_cfg = settings["significance"]
    rng = rng or np.random.default_rng(int(sig_cfg["seed"]))
    observed = pair_synchrony(times_a, times_b, start_ms, end_ms, spike_type, settings)
    if not np.isfinite(observed) or not bool(sig_cfg.get("enabled", True)):
        return {"value": observed, "p": np.nan, "z": np.nan, "null": np.array([])}

    jitter_ms = float(sig_cfg[f"{spike_type.lower()}_jitter_ms"])
    null = np.empty(int(sig_cfg["n_null_shuffles"]), dtype=float)
    for index in range(null.size):
        jittered_a = _jitter_train(times_a, start_ms, end_ms, jitter_ms, rng)
        jittered_b = _jitter_train(times_b, start_ms, end_ms, jitter_ms, rng)
        null[index] = pair_synchrony(jittered_a, jittered_b, start_ms, end_ms, spike_type, settings)
    null = null[np.isfinite(null)]
    if null.size == 0:
        return {"value": observed, "p": np.nan, "z": np.nan, "null": null}

    tail = str(sig_cfg["tail"]).lower()
    if tail == "right":
        extreme = np.sum(null >= observed)
    elif tail == "left":
        extreme = np.sum(null <= observed)
    else:
        extreme = np.sum(np.abs(null) >= abs(observed))
    p_value = float((extreme + 1.0) / (null.size + 1.0))
    z_value = float((observed - np.mean(null)) / (np.std(null) + 1e-12))
    return {"value": float(observed), "p": p_value, "z": z_value, "null": null}


def segmented_jitter_significance(
    segments: list[tuple[Any, Any, float, float]],
    spike_type: str,
    settings: Mapping[str, Any],
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Jitter each repeated session independently and test the pooled metric."""
    sig_cfg = settings["significance"]
    rng = rng or np.random.default_rng(int(sig_cfg["seed"]))
    observed = segmented_pair_synchrony(segments, spike_type, settings)
    if not np.isfinite(observed) or not bool(sig_cfg.get("enabled", True)):
        return {"value": observed, "p": np.nan, "z": np.nan, "null": np.array([])}
    jitter_ms = float(sig_cfg[f"{spike_type.lower()}_jitter_ms"])
    null = np.empty(int(sig_cfg["n_null_shuffles"]), dtype=float)
    for index in range(null.size):
        jittered = [
            (
                _jitter_train(times_a, start_ms, end_ms, jitter_ms, rng),
                _jitter_train(times_b, start_ms, end_ms, jitter_ms, rng),
                start_ms,
                end_ms,
            )
            for times_a, times_b, start_ms, end_ms in segments
        ]
        null[index] = segmented_pair_synchrony(jittered, spike_type, settings)
    null = null[np.isfinite(null)]
    if null.size == 0:
        return {"value": observed, "p": np.nan, "z": np.nan, "null": null}
    tail = str(sig_cfg["tail"]).lower()
    if tail == "right":
        extreme = np.sum(null >= observed)
    elif tail == "left":
        extreme = np.sum(null <= observed)
    else:
        extreme = np.sum(np.abs(null) >= abs(observed))
    p_value = float((extreme + 1.0) / (null.size + 1.0))
    z_value = float((observed - np.mean(null)) / (np.std(null) + 1e-12))
    return {"value": float(observed), "p": p_value, "z": z_value, "null": null}


def bh_fdr(p_values: Any) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    result = np.full(values.shape, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(values.reshape(-1)))
    if valid.size == 0:
        return result
    flat = values.reshape(-1)
    order = valid[np.argsort(flat[valid])]
    ranked = flat[order]
    adjusted = ranked * ranked.size / np.arange(1, ranked.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    result_flat = result.reshape(-1)
    result_flat[order] = adjusted
    return result
