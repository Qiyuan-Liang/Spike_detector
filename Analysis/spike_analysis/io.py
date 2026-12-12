"""Loading and validation for Spike Detector analyzed NPZ files."""

from __future__ import annotations

import glob
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


def prepare_output_directory(path: str | Path, clear: bool = False) -> Path:
    """Prepare generated outputs, tolerating files removed during traversal.

    macOS may remove an AppleDouble sidecar as its associated figure is deleted.
    Only missing-file races are ignored; permission and device errors propagate.
    """
    path = Path(path)
    if clear:
        def onerror(function, filename, exc_info):
            if not isinstance(exc_info[1], FileNotFoundError):
                raise exc_info[1]
        shutil.rmtree(path, onerror=onerror)
    path.mkdir(parents=True, exist_ok=True)
    return path


REQUIRED_KEYS = (
    "time_ms",
    "raw_data",
    "spike_times_cs",
    "spike_times_ss",
    "cell_names",
    "fs",
)


@dataclass
class LoadResult:
    sessions: list[dict[str, Any]]
    excluded: list[dict[str, str]]
    experiment_folders: list[Path]
    pooled_only: bool

    @property
    def multiple_experiments(self) -> bool:
        return len(self.experiment_folders) > 1


def _finite_1d(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array)]


def recording_observation_mask(
    data: Any, n_samples: int, fs: float,
    initial_blank_ms: float = 150.0, final_blank_ms: float = 50.0,
) -> np.ndarray:
    """Intersect saved observation bounds with minimum source-edge exclusions.

    The minimum blanks are measured from the original NPZ sample indices, so
    an archive that already has an observation mask is not trimmed twice.
    """
    values = np.asarray([fs, initial_blank_ms, final_blank_ms], dtype=float)
    if not np.isfinite(values).all() or fs <= 0 or initial_blank_ms < 0 or final_blank_ms < 0:
        raise ValueError("Sampling rate and observation blanks must be finite and nonnegative")
    if 'analysis_valid_mask' in data.files:
        observed = np.asarray(data['analysis_valid_mask'])
        if observed.shape != (n_samples,) or not np.all(np.isin(observed, [0, 1])):
            raise ValueError('Invalid analysis_valid_mask')
        observed = observed.astype(bool)
    else:
        observed = np.ones(n_samples, dtype=bool)
        if 'detection_params_json' in data.files:
            params = json.loads(str(np.asarray(data['detection_params_json']).item()))
            initial_blank_ms = max(initial_blank_ms, float(params.get('INITIAL_BLANK_MS', 0)))
            final_blank_ms = max(final_blank_ms, float(params.get('FINAL_BLANK_MS', 0)))
    initial = int(np.ceil(initial_blank_ms * fs / 1000 - 1e-9))
    final = int(np.ceil(final_blank_ms * fs / 1000 - 1e-9))
    observed[:initial] = False
    if final:
        observed[max(0, n_samples-final):] = False
    indices = np.flatnonzero(observed)
    if indices.size < 2 or np.any(np.diff(indices) != 1):
        raise ValueError('Recording analysis requires one contiguous observed interval')
    return observed


def load_session(
    path: str | Path, experiment_folder: str | Path | None = None,
    *, initial_blank_ms: float = 150.0, final_blank_ms: float = 50.0,
) -> dict[str, Any]:
    path = Path(path).resolve()
    with np.load(path, allow_pickle=True) as data:
        missing = [key for key in REQUIRED_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"Missing NPZ keys: {missing}")

        time_ms = _finite_1d(data["time_ms"])
        raw_data = np.asarray(data["raw_data"], dtype=float)
        if raw_data.ndim != 2:
            raise ValueError("raw_data must be [samples, cells]")
        n_samples, n_cells = raw_data.shape
        if time_ms.size != n_samples:
            raise ValueError("time_ms length does not match raw_data")

        cell_names = [str(value) for value in np.asarray(data["cell_names"]).tolist()]
        if len(cell_names) != n_cells:
            raise ValueError("cell_names length does not match raw_data")

        ss_raw = np.asarray(data["spike_times_ss"], dtype=object)
        cs_raw = np.asarray(data["spike_times_cs"], dtype=object)
        if len(ss_raw) != n_cells or len(cs_raw) != n_cells:
            raise ValueError("spike_times arrays must have one entry per cell")

        source_time_range = [float(time_ms[0]), float(time_ms[-1])]
        fs = float(np.asarray(data["fs"]).reshape(-1)[0])
        observed = recording_observation_mask(data, n_samples, fs, initial_blank_ms, final_blank_ms)
        time_ms = time_ms[observed]
        raw_data = raw_data[observed]
        t0, t1 = float(time_ms[0]), float(time_ms[-1])
        spike_times_ss = []
        spike_times_cs = []
        for index in range(n_cells):
            ss = _finite_1d(ss_raw[index])
            cs = _finite_1d(cs_raw[index])
            spike_times_ss.append(ss[(ss >= t0) & (ss <= t1)])
            spike_times_cs.append(cs[(cs >= t0) & (cs <= t1)])

        optional_arrays = {}
        for key in ("cs_traces", "ss_traces", "raw_sigmas", "roi_positions",
                    "cs_exclusion_mask", "ss_exclusion_mask"):
            if key in data.files:
                optional_arrays[key] = np.asarray(data[key])
                if key in ("cs_exclusion_mask", "ss_exclusion_mask"):
                    values = optional_arrays[key]
                    if values.shape == (n_samples,) and n_cells == 1:
                        values = values[:, None]
                    if values.shape != (n_samples, n_cells):
                        raise ValueError(f"Invalid {key} shape")
                    optional_arrays[key] = values[observed].astype(bool)
                elif key in ("cs_traces", "ss_traces"):
                    optional_arrays[key] = optional_arrays[key][observed]

    root = Path(experiment_folder).resolve() if experiment_folder else path.parent.parent
    experiment_name = root.name
    session_name = path.stem.removesuffix("_analyzed")
    dt = float(np.nanmedian(np.diff(time_ms)))
    return {
        "session_name": session_name,
        "source_time_range_ms": source_time_range,
        "analysis_blanking_applied": bool(np.any(~observed)),
        "session_id": f"{experiment_name}/{session_name}",
        "experiment_name": experiment_name,
        "experiment_folder": str(root),
        "npz_path": str(path),
        "time_ms": time_ms,
        "duration_ms": t1 - t0,
        "raw_data": raw_data,
        "n_cells": n_cells,
        "cell_names": cell_names,
        "cell_ids": [f"{experiment_name}/{name}" for name in cell_names],
        "spike_times_ss": spike_times_ss,
        "spike_times_cs": spike_times_cs,
        "fs": fs,
        "fs_from_time": 1000.0 / dt if dt > 0 else np.nan,
        **optional_arrays,
    }


def _session_paths(folder: Path, pattern: str, recursive_fallback: bool) -> list[Path]:
    paths = [Path(item) for item in sorted(glob.glob(str(folder / pattern), recursive=True))]
    if paths or not recursive_fallback:
        return paths
    return [Path(item) for item in sorted(glob.glob(str(folder / "**/*_analyzed.npz"), recursive=True))]


def load_experiments(
    folders: Iterable[str | Path],
    settings: Mapping[str, Any],
) -> LoadResult:
    """Load one or more experiments, enforcing cell consistency only within each folder."""
    roots = [Path(folder).resolve() for folder in folders]
    data_cfg = settings["data"]
    sessions: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []

    for root in roots:
        paths = _session_paths(
            root,
            str(data_cfg["session_glob"]),
            bool(data_cfg.get("recursive_fallback", True)),
        )
        if not paths:
            excluded.append({"path": str(root), "reason": "No analyzed NPZ sessions found"})
            continue

        reference_names: list[str] | None = None
        for path in paths:
            try:
                session = load_session(
                    path, root,
                    initial_blank_ms=float(data_cfg.get("analysis_initial_blank_ms", 150.0)),
                    final_blank_ms=float(data_cfg.get("analysis_final_blank_ms", 50.0)),
                )
                if reference_names is None:
                    reference_names = session["cell_names"]
                elif bool(data_cfg.get("strict_cell_names_within_experiment", True)):
                    if session["cell_names"] != reference_names:
                        raise ValueError("cell_names mismatch within experiment")
                sessions.append(session)
            except Exception as error:
                excluded.append({"path": str(path), "reason": str(error)})

    if not sessions:
        reasons = "; ".join(f"{row['path']}: {row['reason']}" for row in excluded)
        raise RuntimeError(f"No valid sessions loaded. {reasons}")

    pooled_only = len(roots) > 1 and bool(data_cfg.get("pooled_only_for_multiple_experiments", True))
    return LoadResult(sessions, excluded, roots, pooled_only)


def group_sessions_by_experiment(
    sessions: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Group repeated recordings of the same named cells by experiment root."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for session in sessions:
        grouped.setdefault(str(session["experiment_folder"]), []).append(session)

    experiments = []
    for experiment_folder, members in grouped.items():
        members = sorted(members, key=lambda item: str(item["session_name"]))
        reference_names = list(members[0]["cell_names"])
        if any(list(member["cell_names"]) != reference_names for member in members[1:]):
            raise ValueError(
                f"Cannot pool {Path(experiment_folder).name}: cell names/order differ between sessions"
            )
        experiments.append(
            {
                "experiment_name": str(members[0]["experiment_name"]),
                "experiment_folder": experiment_folder,
                "sessions": members,
                "session_names": [str(member["session_name"]) for member in members],
                "n_sessions": len(members),
                "n_cells": int(members[0]["n_cells"]),
                "cell_names": reference_names,
                "cell_ids": list(members[0]["cell_ids"]),
                "duration_ms": float(sum(float(member["duration_ms"]) for member in members)),
            }
        )
    return experiments
