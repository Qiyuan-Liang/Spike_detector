"""Reusable peri-event firing-rate and modulation helpers."""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


def _normalized_recording_stem(name: Any) -> str:
    stem = Path(str(name)).stem.lower()
    stem = re.sub(r"_analyzed(?:_temp_\d+)?$", "", stem)
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


def _recording_match_keys(name: Any) -> tuple[str, ...]:
    stem = _normalized_recording_stem(name)
    stem = re.sub(r"_munit_\d+(?:_.*)?$", "", stem)
    stem = re.sub(r"_(?:19|20)\d{6}_\d{6}$", "", stem)
    keys = [stem]
    subjectless = re.sub(r"^[a-z]+\d+_", "", stem)
    if subjectless and subjectless != stem:
        keys.append(subjectless)
    puff = re.search(r"(?:^|_)([a-z0-9]+_)?puff_(\d+)(?:_|$)", stem)
    if puff:
        context = (puff.group(1) or "").strip("_")
        if context:
            keys.insert(0, f"{context}_puff_{int(puff.group(2))}")
        keys.append(f"puff_{int(puff.group(2))}")
    return tuple(dict.fromkeys(key for key in keys if key))


def find_behavior_csv(session: Mapping[str, Any], settings: Mapping[str, Any]) -> Path | None:
    """Match within the source recording folder before shared parent behavior.

    Recursive NPZ discovery can start at a container holding unrelated recordings
    with identical session names. Never use a sibling recording's Behavior CSV.
    """
    pattern = str(settings["events"]["behavior_csv_glob"])
    experiment_root = Path(str(session.get("experiment_folder", ""))).resolve()
    npz_path = session.get("npz_path")
    recording_root = Path(str(npz_path)).resolve().parent.parent if npz_path else experiment_root
    session_keys = _recording_match_keys(session.get("session_name", ""))
    for root in dict.fromkeys((recording_root, experiment_root)):
        if not root.is_dir():
            continue
        candidates = [Path(item).resolve() for item in glob.glob(str(root / pattern), recursive=True)]
        if root != recording_root:
            # A container may provide a shared direct Behavior folder, but its
            # other acquisition subfolders are not valid fallbacks.
            candidates = [path for path in candidates
                          if path.parent.parent == root and path.parent.name.lower() == "behavior"]
        candidates = sorted(set(path for path in candidates
                                if path.suffix.lower() == ".csv" and not path.name.startswith("._")))
        candidate_keys = {path: _recording_match_keys(path) for path in candidates}
        for key in session_keys:
            matches = [path for path, keys in candidate_keys.items() if key in keys]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                names = ", ".join(str(path) for path in matches)
                raise RuntimeError(f"Ambiguous Behavior CSV matches for {session['session_name']}: {names}")
    return None


def detect_rising_edges(csv_path: str | Path, minimum_separation_ms: float = 100.0) -> np.ndarray:
    """Read Arduino rising edges from a matched behavior CSV."""
    frame = pd.read_csv(csv_path)
    if frame.empty:
        return np.array([], dtype=float)
    columns = {str(column).strip().lower(): column for column in frame.columns}
    state_column = next(
        (columns[key] for key in ("arduino_state", "arduino state", "event_flag", "state") if key in columns),
        None,
    )
    time_column = next(
        (columns[key] for key in ("time_s", "time_ms", "time") if key in columns),
        None,
    )
    if state_column is None or time_column is None:
        return np.array([], dtype=float)
    state = pd.to_numeric(frame[state_column], errors="coerce").fillna(0.0).to_numpy()
    times = pd.to_numeric(frame[time_column], errors="coerce").to_numpy(dtype=float)
    on = np.isfinite(times) & (state > 0.5)
    rising = on & ~np.r_[False, on[:-1]]
    events = times[rising]
    if "ms" not in str(time_column).lower():
        events = events * 1000.0
    events = np.sort(np.unique(events[np.isfinite(events)]))
    if events.size <= 1:
        return events
    keep = np.r_[True, np.diff(events) >= float(minimum_separation_ms)]
    return events[keep]


def event_config(settings: Mapping[str, Any], event_type: str) -> Mapping[str, Any]:
    """Return one event's complete analysis block without mutating settings."""
    event_type = str(event_type).lower()
    if event_type == "air_puff":
        return settings["events"]
    if event_type == "locomotion":
        return settings["events"]["locomotion"]
    raise ValueError(f"Unsupported event type: {event_type}")


def load_behavior_velocity(
    csv_path: str | Path,
    event_cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Load finite, time-sorted behavior velocity samples from a CSV."""
    frame = pd.read_csv(csv_path)
    if frame.empty:
        return np.array([], dtype=float), np.array([], dtype=float)
    lowered = {str(column).strip().lower(): column for column in frame.columns}

    def find(candidates: Iterable[str]) -> Any | None:
        return next((lowered[str(candidate).strip().lower()] for candidate in candidates if str(candidate).strip().lower() in lowered), None)

    time_column = find(event_cfg["time_column_candidates"])
    velocity_column = find(event_cfg["velocity_column_candidates"])
    if time_column is None or velocity_column is None:
        return np.array([], dtype=float), np.array([], dtype=float)
    times = pd.to_numeric(frame[time_column], errors="coerce").to_numpy(dtype=float, copy=True)
    velocity = pd.to_numeric(frame[velocity_column], errors="coerce").to_numpy(dtype=float, copy=True)
    if "ms" not in str(time_column).lower():
        times = times * 1000.0
    if bool(event_cfg.get("use_absolute_velocity", True)):
        velocity = np.abs(velocity)
    good = np.isfinite(times) & np.isfinite(velocity)
    table = pd.DataFrame({"time_ms": times[good], "velocity": velocity[good]})
    if table.empty:
        return np.array([], dtype=float), np.array([], dtype=float)
    table = table.groupby("time_ms", as_index=False)["velocity"].mean().sort_values("time_ms")
    return table["time_ms"].to_numpy(), table["velocity"].to_numpy()


def detect_locomotion_onsets(
    time_ms: Any,
    velocity_cm_s: Any,
    threshold_cm_s: float,
    min_rest_s: float,
    min_run_s: float,
    minimum_separation_ms: float = 100.0,
) -> np.ndarray:
    """Detect sustained rest-to-running transitions on the native behavior clock."""
    time = np.asarray(time_ms, dtype=float).reshape(-1)
    speed = np.asarray(velocity_cm_s, dtype=float).reshape(-1)
    if time.size < 5 or speed.size != time.size:
        return np.array([], dtype=float)
    dt_ms = float(np.nanmedian(np.diff(time)))
    if not np.isfinite(dt_ms) or dt_ms <= 0:
        return np.array([], dtype=float)
    n_rest = max(1, int(round(float(min_rest_s) * 1000.0 / dt_ms)))
    n_run = max(1, int(round(float(min_run_s) * 1000.0 / dt_ms)))
    moving = np.isfinite(speed) & (speed >= float(threshold_cm_s))
    candidates = np.where((~moving[:-1]) & moving[1:])[0] + 1
    accepted: list[int] = []
    for index in candidates:
        if index - n_rest < 0 or index + n_run > speed.size:
            continue
        rested = np.all(np.isfinite(speed[index - n_rest:index])) and np.all(
            speed[index - n_rest:index] < float(threshold_cm_s)
        )
        ran = np.nanmean(speed[index:index + n_run]) >= float(threshold_cm_s)
        if rested and ran:
            accepted.append(int(index))
    events = time[np.asarray(accepted, dtype=int)] if accepted else np.array([], dtype=float)
    if events.size <= 1:
        return events
    keep = np.r_[True, np.diff(events) >= float(minimum_separation_ms)]
    return events[keep]


def session_event_times(
    session: dict[str, Any],
    settings: Mapping[str, Any],
    event_type: str | None = None,
) -> np.ndarray:
    """Resolve configured event times; missing automatic events return an empty array."""
    event_cfg = settings["events"]
    source = str(event_type or event_cfg["source"]).lower()
    if source == "fixed_time":
        events = np.array([float(event_cfg["fixed_time_ms"])])
        session["event_source"] = "fixed_time"
        return events
    csv_path = find_behavior_csv(session, settings)
    if csv_path is not None and source == "air_puff":
        events = detect_rising_edges(csv_path, float(event_cfg["minimum_separation_ms"]))
        if events.size:
            session["behavior_csv_path"] = str(csv_path)
            session[f"{source}_event_source"] = f"behavior_csv:{csv_path.name}"
            return events
    if csv_path is not None and source == "locomotion":
        locomotion_cfg = event_cfg["locomotion"]
        behavior_time, velocity = load_behavior_velocity(csv_path, locomotion_cfg)
        events = detect_locomotion_onsets(
            behavior_time,
            velocity,
            locomotion_cfg["threshold_cm_s"],
            locomotion_cfg["min_rest_s"],
            locomotion_cfg["min_run_s"],
            locomotion_cfg["minimum_separation_ms"],
        )
        if events.size:
            session["behavior_csv_path"] = str(csv_path)
            session[f"{source}_event_source"] = f"behavior_csv:{csv_path.name}"
            return events
    if source == "air_puff" and bool(event_cfg.get("allow_manual_fallback", False)):
        session["event_source"] = "fixed_time_fallback"
        return np.array([float(event_cfg["fixed_time_ms"])])
    session[f"{source}_event_source"] = "no_valid_event"
    return np.array([], dtype=float)


def event_locked_rate(
    spike_times_ms: Any,
    event_time_ms: float,
    window_ms: tuple[float, float] | list[float],
    bin_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    start, end = map(float, window_ms)
    edges = np.arange(start, end + float(bin_ms), float(bin_ms))
    centers = edges[:-1] + float(bin_ms) / 2.0
    relative = np.asarray(spike_times_ms, dtype=float) - float(event_time_ms)
    relative = relative[np.isfinite(relative)]
    counts = np.histogram(relative, bins=edges)[0]
    return centers, counts.astype(float) / (float(bin_ms) / 1000.0)


def event_locked_continuous(
    time_ms: Any,
    values: Any,
    event_time_ms: float,
    relative_time_ms: Any,
) -> np.ndarray:
    """Interpolate a continuous signal onto a common peri-event time grid."""
    time = np.asarray(time_ms, dtype=float).reshape(-1)
    signal = np.asarray(values, dtype=float).reshape(-1)
    relative = np.asarray(relative_time_ms, dtype=float).reshape(-1)
    good = np.isfinite(time) & np.isfinite(signal)
    if np.sum(good) < 2:
        return np.full(relative.shape, np.nan, dtype=float)
    return np.interp(
        float(event_time_ms) + relative,
        time[good],
        signal[good],
        left=np.nan,
        right=np.nan,
    )


def _smooth(values: np.ndarray, bin_ms: float, smoothing_ms: float) -> np.ndarray:
    width = max(1, int(round(float(smoothing_ms) / float(bin_ms))))
    if width <= 1:
        return values.copy()
    kernel = np.ones(width, dtype=float) / width
    return np.convolve(values, kernel, mode="same")


def pooled_event_locked_rate(
    spike_trains: Iterable[Any],
    event_times_ms: Iterable[float],
    window_ms: tuple[float, float] | list[float],
    bin_ms: float,
    smoothing_ms: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    curves = []
    centers = None
    for spikes, event_time in zip(spike_trains, event_times_ms):
        centers, rate = event_locked_rate(spikes, event_time, window_ms, bin_ms)
        curves.append(rate)
    if not curves or centers is None:
        start, end = map(float, window_ms)
        centers = np.arange(start, end, float(bin_ms)) + float(bin_ms) / 2.0
        empty = np.full(centers.shape, np.nan)
        return centers, empty, empty
    array = np.asarray(curves, dtype=float)
    mean = np.nanmean(array, axis=0)
    sem = np.nanstd(array, axis=0, ddof=1) / np.sqrt(array.shape[0]) if array.shape[0] > 1 else np.zeros_like(mean)
    return centers, _smooth(mean, bin_ms, smoothing_ms), _smooth(sem, bin_ms, smoothing_ms)


def modulation_metrics(
    spike_times_ms: Any,
    event_time_ms: float,
    baseline_ms: tuple[float, float] | list[float],
    response_ms: tuple[float, float] | list[float],
) -> dict[str, float]:
    spikes = np.asarray(spike_times_ms, dtype=float)
    relative = spikes[np.isfinite(spikes)] - float(event_time_ms)

    def rate(window: tuple[float, float] | list[float]) -> float:
        start, end = map(float, window)
        if end <= start:
            return np.nan
        return float(np.sum((relative >= start) & (relative < end)) / ((end - start) / 1000.0))

    baseline = rate(baseline_ms)
    response = rate(response_ms)
    denominator = response + baseline
    modulation_index = (response - baseline) / denominator if denominator > 0 else np.nan
    percent_change = 100.0 * (response - baseline) / baseline if baseline > 0 else np.nan
    return {
        "baseline_hz": baseline,
        "response_hz": response,
        "modulation_index": float(modulation_index),
        "percent_change": float(percent_change),
    }
