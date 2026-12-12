"""Shared, settings-driven subthreshold extraction for analysis notebooks."""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Mapping

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def vm_frequency_band_hz(settings: Mapping[str, Any]) -> tuple[float, float]:
    """Return the single canonical Vm preprocessing band used by all workflows."""
    cfg = settings["subthreshold"]
    return float(cfg["highpass_cutoff_hz"]), float(cfg["lowpass_cutoff_hz"])


def _spike_mask(n_samples: int, fs: float, times_ms: Any, window_ms: Any) -> np.ndarray:
    mask = np.zeros(n_samples, dtype=bool)
    start_ms, end_ms = map(float, window_ms)
    for time_ms in np.asarray(times_ms, dtype=float).reshape(-1):
        if not np.isfinite(time_ms):
            continue
        peak = int(round(time_ms * fs / 1000.0))
        start = max(0, int(round(peak + start_ms * fs / 1000.0)))
        end = min(n_samples - 1, int(round(peak + end_ms * fs / 1000.0)))
        if end >= start:
            mask[start : end + 1] = True
    return mask


def mask_and_interpolate(
    trace: Any,
    fs: float,
    ss_times_ms: Any,
    cs_times_ms: Any,
    ss_window_ms: Any,
    cs_window_ms: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask detected spikes and linearly bridge each masked interval."""
    trace = np.asarray(trace, dtype=float).copy()
    mask = _spike_mask(trace.size, fs, ss_times_ms, ss_window_ms)
    mask |= _spike_mask(trace.size, fs, cs_times_ms, cs_window_ms)
    valid = np.flatnonzero(~mask & np.isfinite(trace))
    replace = mask | ~np.isfinite(trace)
    if np.any(replace) and valid.size >= 2:
        trace[replace] = np.interp(np.flatnonzero(replace), valid, trace[valid])
    return trace, mask


def _sos_filter_with_padding(
    trace: np.ndarray,
    fs: float,
    cutoff_hz: float,
    order: int,
    btype: str,
    padding_ms: float,
) -> np.ndarray:
    """Apply a zero-phase SOS filter to reflected padding, then trim the padding."""
    values = np.asarray(trace, dtype=float)
    if values.size < 4:
        return values.copy()
    nyquist = 0.5 * float(fs)
    cutoff = min(float(cutoff_hz), 0.95 * nyquist)
    if cutoff <= 0 or (btype == "highpass" and cutoff >= nyquist):
        return values.copy()
    sos = butter(int(order), cutoff / nyquist, btype=btype, output="sos")
    pad_samples = min(
        values.size - 1,
        max(1, int(round(float(padding_ms) * fs / 1000.0))),
    )
    padded = np.pad(values, (pad_samples, pad_samples), mode="reflect")
    filtered = sosfiltfilt(sos, padded, padtype=None)
    return filtered[pad_samples : pad_samples + values.size]


def _session_median_dff(raw_data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.nanmedian(raw_data, axis=0)
    scale = np.abs(median)
    scale[~np.isfinite(scale) | (scale <= 1e-12)] = 1.0
    return (raw_data - median) / scale, median, scale


def _downsample(
    values: np.ndarray,
    time_ms: np.ndarray,
    fs: float,
    target_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Polyphase-resample after low-pass filtering; never upsample a slow recording."""
    target = min(float(target_hz), float(fs))
    if target >= float(fs) * (1.0 - 1e-9):
        return values.copy(), time_ms.copy(), float(fs)
    ratio = Fraction(target / float(fs)).limit_denominator(10000)
    resampled = resample_poly(values, ratio.numerator, ratio.denominator, axis=0)
    output_fs = float(fs) * ratio.numerator / ratio.denominator
    output_time = float(time_ms[0]) + np.arange(resampled.shape[0]) * 1000.0 / output_fs
    keep = output_time <= float(time_ms[-1]) + 0.5 * 1000.0 / output_fs
    return resampled[keep], output_time[keep], output_fs


def build_subthreshold_dataset(
    sessions: list[dict[str, Any]],
    settings: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Create the shared settings-defined, spike-masked Vm representation."""
    cfg = settings["subthreshold"]
    highpass_hz, lowpass_hz = vm_frequency_band_hz(settings)
    output = []
    for session in sessions:
        raw = np.asarray(session["raw_data"], dtype=float)
        time_ms = np.asarray(session["time_ms"], dtype=float)
        fs = float(session["fs"])
        normalized, raw_median, raw_scale = _session_median_dff(raw)
        baseline = np.empty_like(raw)
        corrected = np.empty_like(raw)
        despiked = np.empty_like(raw)
        subthreshold = np.empty_like(raw)
        spike_mask = np.zeros(raw.shape, dtype=bool)
        masked_fraction = np.empty(raw.shape[1], dtype=float)
        padding_ms = float(cfg["filter_padding_ms"])

        for cell in range(raw.shape[1]):
            highpassed = normalized[:, cell].copy()
            if bool(cfg["highpass_enabled"]):
                highpassed = _sos_filter_with_padding(
                    highpassed,
                    fs,
                    highpass_hz,
                    cfg["highpass_order"],
                    "highpass",
                    padding_ms,
                )
            clean, mask = mask_and_interpolate(
                highpassed,
                fs,
                np.asarray(session["spike_times_ss"][cell], float) - time_ms[0],
                np.asarray(session["spike_times_cs"][cell], float) - time_ms[0],
                cfg["spike_mask_ss_ms"],
                cfg["spike_mask_cs_ms"],
            )
            filtered = clean
            if bool(cfg["lowpass_enabled"]):
                filtered = _sos_filter_with_padding(
                    filtered,
                    fs,
                    lowpass_hz,
                    cfg["lowpass_order"],
                    "lowpass",
                    padding_ms,
                )
            slow_dff = normalized[:, cell] - highpassed
            baseline[:, cell] = raw_median[cell] + slow_dff * raw_scale[cell]
            corrected[:, cell] = highpassed
            despiked[:, cell] = clean
            subthreshold[:, cell] = filtered
            spike_mask[:, cell] = mask
            masked_fraction[cell] = float(np.mean(mask))

        if bool(cfg["downsample_enabled"]):
            analysis_vm, analysis_time_ms, analysis_fs = _downsample(
                subthreshold,
                time_ms,
                fs,
                cfg["downsample_target_hz"],
            )
        else:
            analysis_vm, analysis_time_ms, analysis_fs = (
                subthreshold.copy(),
                time_ms.copy(),
                fs,
            )

        processed = dict(session)
        processed.update(
            {
                "baseline": baseline,
                "normalized_dff": normalized,
                "corrected": corrected,
                "despiked": despiked,
                "denoised": subthreshold,
                "subthreshold": subthreshold,
                "analysis_vm": analysis_vm,
                "analysis_vm_time_ms": analysis_time_ms,
                "analysis_vm_fs": analysis_fs,
                "event_normalized": normalized,
                "event_vm": analysis_vm,
                "event_vm_time_ms": analysis_time_ms,
                "spike_mask": spike_mask,
                "puff_response_normalized": normalized,
                "puff_response_vm": analysis_vm,
                "masked_fraction": masked_fraction,
            }
        )
        output.append(processed)
    return output
