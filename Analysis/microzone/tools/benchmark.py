"""Cross-dataset CS microzone method benchmarking.

The module deliberately separates activity-defined clustering from spatial validation.
It supports datasets with different numbers of PCs and missing behavior modalities.  A
configuration is scored from resampling stability and cluster ambiguity, then selected
across datasets rather than by how attractive one heatmap looks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
import re
import warnings
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


@dataclass
class SessionRecord:
    name: str
    time_ms: np.ndarray
    cell_names: list[str]
    spike_times_cs: list[np.ndarray]
    behavior_time_ms: np.ndarray | None = None
    speed_cm_s: np.ndarray | None = None
    puff_times_ms: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))


@dataclass
class DatasetRecord:
    name: str
    root: Path
    sessions: list[SessionRecord]
    cell_names: list[str]
    coordinates_xy_um: np.ndarray | None
    inventory: dict[str, Any]
    cs_rate_hz: np.ndarray
    excluded_cell_names: list[str]
    all_cs_rate_hz: dict[str, float]
    roi_qc: pd.DataFrame = field(default_factory=pd.DataFrame)
    session_qc: pd.DataFrame = field(default_factory=pd.DataFrame)


class DatasetQCError(ValueError):
    """Too few qualified ROIs; preserve the complete QC audit for bank reports."""
    def __init__(self, message, roi_qc, session_qc):
        super().__init__(message)
        self.roi_qc = roi_qc
        self.session_qc = session_qc


@dataclass
class DatasetEvidence:
    dataset: DatasetRecord
    views: dict[str, np.ndarray]
    bootstrap_views: dict[str, np.ndarray]
    reliability: dict[str, float]
    metadata: dict[str, Any]


def _normal_key(value: str) -> str:
    stem = Path(str(value)).stem.lower()
    stem = re.sub(r'_analyzed(?:_temp_\d+)?$', '', stem)
    stem = re.sub(r'_munit_?\d+$', '', stem)
    stem = re.sub(r'^b\d+_', '', stem)
    stem = re.sub(r'_20\d{6}_\d{6}.*$', '', stem)
    return re.sub(r'[^a-z0-9]+', '_', stem).strip('_')


def _find_behavior_files(root: Path) -> list[Path]:
    files = list(root.glob('**/Behavior/*.csv')) + list(root.glob('**/behavior/*.csv'))
    # Default macOS volumes are case-insensitive.  A single ``Behavior`` folder
    # therefore satisfies both globs even though pathlib preserves the spelling
    # used by each pattern.  Deduplicate by the case-folded resolved path so an
    # otherwise exact session match is not incorrectly treated as ambiguous.
    unique: dict[str, Path] = {}
    for path in files:
        if not path.name.startswith('._'):
            resolved = path.resolve()
            unique.setdefault(str(resolved).casefold(), resolved)
    return sorted(unique.values())


def _match_behavior(session_name: str, candidates: Sequence[Path]) -> Path | None:
    key = _normal_key(session_name)
    exact = [path for path in candidates if _normal_key(path.name) == key]
    if len(exact) == 1:
        return exact[0]
    number_match = re.search(r'(?:puff|mz|microzone|nopuff)_?(\d+)', key)
    if number_match:
        token = number_match.group(1)
        possible = [path for path in candidates if re.search(rf'(?:puff|mz|microzone|nopuff)_?{token}(?:_|$)', _normal_key(path.name))]
        if len(possible) == 1:
            return possible[0]
    return None


def _column(frame: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    return next((lookup[value.lower()] for value in candidates if value.lower() in lookup), None)


def _load_behavior(path: Path | None) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    if path is None:
        return None, None, np.array([], dtype=float)
    frame = pd.read_csv(path)
    time_column = _column(frame, ['Time_ms', 'Time_s', 'time_ms', 'time_s'])
    speed_column = _column(frame, ['Smoothed_Vel_cm_s', 'Velocity_cm_s', 'velocity_cm_s'])
    state_column = _column(frame, ['Arduino_State', 'arduino_state', 'Arduino state'])
    if time_column is None:
        return None, None, np.array([], dtype=float)
    behavior_time = pd.to_numeric(frame[time_column], errors='coerce').to_numpy(float)
    if 'ms' not in time_column.lower():
        behavior_time = behavior_time * 1000.0
    behavior_speed = None
    if speed_column is not None:
        behavior_speed = np.abs(pd.to_numeric(frame[speed_column], errors='coerce').to_numpy(float))
    puff_times = np.array([], dtype=float)
    if state_column is not None:
        state = pd.to_numeric(frame[state_column], errors='coerce').fillna(0).to_numpy(float)
        rising = np.flatnonzero((state[1:] >= 0.5) & (state[:-1] < 0.5)) + 1
        if len(state) and state[0] >= 0.5:
            rising = np.r_[0, rising]
        puff_times = behavior_time[rising]
        puff_times = puff_times[np.isfinite(puff_times)]
    return behavior_time, behavior_speed, puff_times


def _coordinate_files(root: Path) -> list[Path]:
    """Find legacy and acquisition-named exports in natural recording order."""
    files = {
        path for pattern in ('**/*roi_coords.csv', '**/*coordinates.csv')
        for path in root.glob(pattern)
        if not any(part.startswith('.') for part in path.relative_to(root).parts)
    }
    def natural_key(path: Path):
        return tuple(
            (1, int(token)) if token.isdigit() else (0, token.casefold())
            for token in re.split(r'(\d+)', path.relative_to(root).as_posix())
        )
    return sorted(files, key=natural_key)


def _load_coordinates_with_source(
    root: Path, cell_names: Sequence[str]
) -> tuple[np.ndarray | None, Path | None]:
    """Use the first complete coordinate export for the experiment's cells."""
    keys = [re.sub(r'_(?:ug|ur)$', '', str(value).strip().lower()) for value in cell_names]
    for path in _coordinate_files(root):
        try:
            frame = pd.read_csv(path)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            warnings.warn(f'Skipping coordinate file {path.name}: {exc}', RuntimeWarning)
            continue
        if not {'ROI', 'Center_um_X', 'Center_um_Y'}.issubset(frame.columns):
            warnings.warn(f'Skipping coordinate file {path.name}: missing ROI/XY columns', RuntimeWarning)
            continue
        lookup = {re.sub(r'_(?:ug|ur)$', '', str(value).strip().lower()): row
                  for value, (_, row) in zip(frame['ROI'], frame.iterrows())}
        if all(key in lookup for key in keys):
            try:
                coordinates = np.asarray(
                    [[lookup[key]['Center_um_X'], lookup[key]['Center_um_Y']] for key in keys], float
                )
            except (TypeError, ValueError):
                coordinates = None
            if coordinates is not None and np.all(np.isfinite(coordinates)):
                return coordinates, path
            warnings.warn(f'Skipping coordinate file {path.name}: invalid XY values', RuntimeWarning)
        else:
            warnings.warn(f'Skipping coordinate file {path.name}: missing requested ROI names', RuntimeWarning)
    return None, None


def _load_coordinates(root: Path, cell_names: Sequence[str]) -> np.ndarray | None:
    return _load_coordinates_with_source(root, cell_names)[0]


def inventory_dataset(root: str | Path, name: str | None = None,
                      initial_blank_ms: float = 150.0, final_blank_ms: float = 50.0) -> dict[str, Any]:
    from spike_analysis.io import recording_observation_mask
    from spike_analysis.config import normalize_experiment_folder
    root = normalize_experiment_folder(root)
    if not root.is_dir():
        raise FileNotFoundError(f'Experiment folder does not exist: {root}. On macOS use /Volumes/... with forward slashes, then re-run the settings cell.')
    npz_files = sorted(path for path in root.glob('spike_detection/*_analyzed.npz') if not path.name.startswith('._'))
    behavior_files = _find_behavior_files(root)
    cell_counts = []
    durations = []
    total_cs = []
    matched_behavior = 0
    for path in npz_files:
        with np.load(path, allow_pickle=True) as data:
            t = np.asarray(data['time_ms'], float)
            observed = recording_observation_mask(data, len(t), float(data['fs']),
                                                   initial_blank_ms, final_blank_ms)
            t = t[observed]
            cell_counts.append(len(data['cell_names']))
            durations.append(float(t[-1] - t[0]) / 1000.0)
            total_cs.append(sum(np.sum((np.asarray(value, float) >= t[0]) &
                                       (np.asarray(value, float) <= t[-1]))
                                for value in data['spike_times_cs']))
        matched_behavior += int(_match_behavior(path.stem, behavior_files) is not None)
    return {
        'dataset': name or root.name,
        'root': str(root),
        'n_sessions': len(npz_files),
        'n_behavior_files': len(behavior_files),
        'n_behavior_matched': matched_behavior,
        'n_cells': cell_counts[0] if cell_counts and len(set(cell_counts)) == 1 else np.nan,
        'duration_s_total': float(np.sum(durations)),
        'total_cs_events': int(np.sum(total_cs)),
        'has_coordinates': bool(_coordinate_files(root)),
    }


def load_dataset(root: str | Path, name: str | None = None,
                 min_cs_rate_hz: float = 0.0,
                 initial_blank_ms: float = 150.0, final_blank_ms: float = 50.0,
                 min_cs_snr_mean: float | None = None) -> DatasetRecord:
    from spike_analysis.io import recording_observation_mask
    from spike_analysis.config import normalize_experiment_folder
    root = normalize_experiment_folder(root)
    if not root.is_dir():
        raise FileNotFoundError(f'Experiment folder does not exist: {root}. On macOS use /Volumes/... with forward slashes, then re-run the settings cell.')
    npz_files = sorted(path for path in root.glob('spike_detection/*_analyzed.npz') if not path.name.startswith('._'))
    if not npz_files:
        raise FileNotFoundError(f'No analyzed NPZ sessions in {root / "spike_detection"}')
    behavior_files = _find_behavior_files(root)
    sessions: list[SessionRecord] = []
    quality_rows = []
    observed_durations = []
    reference_cells: list[str] | None = None
    for path in npz_files:
        data = np.load(path, allow_pickle=True)
        t = np.asarray(data['time_ms'], float)
        observed = recording_observation_mask(data, len(t), float(data['fs']),
                                               initial_blank_ms, final_blank_ms)
        full_t = t.copy()
        observed_durations.append(float(np.sum(observed)) / float(data['fs']))
        t = t[observed]
        if t.size < 2:
            data.close()
            raise ValueError(f'{path.name}: fewer than two observed samples')
        cells = [str(value) for value in data['cell_names']]
        if reference_cells is None:
            reference_cells = cells
        elif cells != reference_cells:
            raise ValueError(f'{path.name}: cell names/order differ from the first session')
        behavior_path = _match_behavior(path.stem, behavior_files)
        behavior_time, behavior_speed, puff_times = _load_behavior(behavior_path)
        for i, cell in enumerate(cells):
            raw_events = np.asarray(data['spike_times_cs'][i], float).ravel()
            values = np.asarray(data['event_snr_cs'][i], float).ravel() if 'event_snr_cs' in data.files else np.array([])
            aligned = 'event_snr_cs' in data.files and len(values) == len(raw_events)
            finite = values[np.isfinite(values)] if aligned else np.array([])
            quality_rows.append(dict(session=path.stem,cell=cell,source_path=str(path),
                detected_CS_count=len(raw_events),cs_snr_sum=float(finite.sum()),cs_snr_n=len(finite),
                cs_snr_mean=float(finite.mean()) if len(finite) else np.nan,
                snr_export_aligned=aligned,cs_snr_source='event_snr_cs (detector export)',
                snr_export_complete=bool(aligned or not len(raw_events))))
        valid_trains = []
        for train in data['spike_times_cs']:
            train = np.asarray(train, float)
            index = np.searchsorted(full_t, train)
            in_bounds = np.isfinite(train) & (index < len(full_t)) & (train >= full_t[0])
            good = np.zeros(len(train), bool)
            good[in_bounds] = observed[index[in_bounds]]
            valid_trains.append(train[good])
        sessions.append(SessionRecord(
            name=path.stem.replace('_analyzed', ''),
            time_ms=t,
            cell_names=cells,
            spike_times_cs=valid_trains,
            behavior_time_ms=behavior_time,
            speed_cm_s=behavior_speed,
            puff_times_ms=puff_times,
        ))
        data.close()
    assert reference_cells is not None
    original_cells = list(reference_cells)
    coordinates, coordinate_file = _load_coordinates_with_source(root, original_cells)
    total_duration_s = float(np.sum(observed_durations))
    total_events = np.asarray([
        sum(len(session.spike_times_cs[index]) for session in sessions)
        for index in range(len(original_cells))
    ], dtype=float)
    rates = total_events / max(total_duration_s, np.finfo(float).eps)
    session_qc = pd.DataFrame(quality_rows)
    roi_qc = session_qc.groupby('cell', sort=False).agg(
        cs_snr_sum=('cs_snr_sum','sum'),cs_snr_n=('cs_snr_n','sum'),
        snr_exports_complete=('snr_export_complete','all'),n_sessions=('session','size'),
        snr_sessions=('cs_snr_n',lambda x:int(np.sum(x>0)))).reindex(original_cells).reset_index()
    roi_qc['cs_snr_mean'] = roi_qc.cs_snr_sum / roi_qc.cs_snr_n.replace(0,np.nan)
    roi_qc['CS_rate_hz'] = rates
    roi_qc['CS_count'] = total_events.astype(int)
    roi_qc['observed_duration_s'] = total_duration_s
    roi_qc['rate_pass'] = rates >= float(min_cs_rate_hz)
    roi_qc['snr_pass'] = True if min_cs_snr_mean is None else (
        roi_qc.snr_exports_complete & np.isfinite(roi_qc.cs_snr_mean) & (roi_qc.cs_snr_mean >= float(min_cs_snr_mean)))
    roi_qc['qualified'] = roi_qc.rate_pass & roi_qc.snr_pass
    roi_qc['exclusion_reason'] = [
        '; '.join(([f'CS rate < {min_cs_rate_hz:g} Hz'] if not r.rate_pass else []) +
            (['missing/misaligned saved CS SNR'] if min_cs_snr_mean is not None and
             (not r.snr_exports_complete or not np.isfinite(r.cs_snr_mean)) else
             [f'mean CS SNR < {min_cs_snr_mean:g}'] if not r.snr_pass else []))
        for r in roi_qc.itertuples()]
    roi_qc['min_cs_rate_hz'] = min_cs_rate_hz
    roi_qc['min_cs_snr_mean'] = min_cs_snr_mean
    keep = roi_qc.qualified.to_numpy(bool)
    excluded = [cell for cell, retained in zip(original_cells, keep) if not retained]
    if np.sum(keep) < 2:
        raise DatasetQCError(
            f'{root.name}: only {int(np.sum(keep))} PCs remain after the '
            f'{float(min_cs_rate_hz):g} Hz / mean CS SNR {min_cs_snr_mean} QC',roi_qc,session_qc)
    retained_indices = np.flatnonzero(keep)
    reference_cells = [original_cells[index] for index in retained_indices]
    for session in sessions:
        session.cell_names = list(reference_cells)
        session.spike_times_cs = [session.spike_times_cs[index] for index in retained_indices]
    if coordinates is not None:
        coordinates = coordinates[retained_indices]
    inventory = inventory_dataset(root, name=name)
    inventory.update({
        'min_cs_rate_hz': float(min_cs_rate_hz),
        'n_cells_before_rate_filter': len(original_cells),
        'n_cells_after_rate_filter': int(roi_qc.rate_pass.sum()),
        'n_cells_after_qc': len(reference_cells),
        'excluded_low_rate_cells': ', '.join(roi_qc.loc[~roi_qc.rate_pass,'cell']),
        'excluded_low_snr_cells': ', '.join(roi_qc.loc[~roi_qc.snr_pass,'cell']),
        'excluded_qc_cells': ', '.join(excluded),
        'has_coordinates': coordinates is not None,
        'coordinate_file': str(coordinate_file) if coordinate_file is not None else None,
        'coordinate_file_count': len(_coordinate_files(root)),
        'min_cs_snr_mean': min_cs_snr_mean,
    })
    return DatasetRecord(
        name=name or root.name,
        root=root,
        sessions=sessions,
        cell_names=reference_cells,
        coordinates_xy_um=coordinates,
        inventory=inventory,
        cs_rate_hz=rates[keep],
        excluded_cell_names=excluded,
        all_cs_rate_hz={cell: float(rate) for cell, rate in zip(original_cells, rates)},
        roi_qc=roi_qc,session_qc=session_qc,
    )


def _partner_fraction(source: np.ndarray, target: np.ndarray, dt_ms: float) -> float:
    source = np.sort(np.asarray(source, float)); target = np.sort(np.asarray(target, float))
    if source.size == 0 or target.size == 0:
        return 0.0
    index = np.searchsorted(target, source)
    left = np.where(index > 0, np.abs(source - target[np.maximum(index - 1, 0)]), np.inf)
    right_index = np.minimum(index, len(target) - 1)
    right = np.where(index < len(target), np.abs(source - target[right_index]), np.inf)
    return float(np.mean(np.minimum(left, right) <= dt_ms))


def _covered_fraction(events: np.ndarray, dt_ms: float, start_ms: float, stop_ms: float) -> float:
    events = np.sort(np.asarray(events, float))
    if events.size == 0 or stop_ms <= start_ms:
        return 0.0
    starts = np.maximum(start_ms, events - dt_ms); stops = np.minimum(stop_ms, events + dt_ms)
    valid = stops > starts; starts = starts[valid]; stops = stops[valid]
    if not starts.size:
        return 0.0
    total = 0.0; lo, hi = starts[0], stops[0]
    for next_lo, next_hi in zip(starts[1:], stops[1:]):
        if next_lo <= hi:
            hi = max(hi, next_hi)
        else:
            total += hi - lo; lo, hi = next_lo, next_hi
    return float(total + hi - lo) / float(stop_ms - start_ms)


def sttc(a: np.ndarray, b: np.ndarray, dt_ms: float, start_ms: float, stop_ms: float) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a) & (a >= start_ms) & (a <= stop_ms)]
    b = b[np.isfinite(b) & (b >= start_ms) & (b <= stop_ms)]
    if a.size == 0 or b.size == 0:
        return np.nan
    pa = _partner_fraction(a, b, dt_ms); pb = _partner_fraction(b, a, dt_ms)
    ta = _covered_fraction(a, dt_ms, start_ms, stop_ms)
    tb = _covered_fraction(b, dt_ms, start_ms, stop_ms)
    return float(np.clip(0.5 * ((pa - tb) / (1.0 - pa * tb + 1e-12) +
                               (pb - ta) / (1.0 - pb * ta + 1e-12)), -1.0, 1.0))


def _sttc_matrix(trains: Sequence[np.ndarray], dt_ms: float, start_ms: float, stop_ms: float) -> np.ndarray:
    n_cells = len(trains); matrix = np.eye(n_cells)
    for i, j in combinations(range(n_cells), 2):
        value = sttc(trains[i], trains[j], dt_ms, start_ms, stop_ms)
        matrix[i, j] = matrix[j, i] = 0.0 if not np.isfinite(value) else value
    return matrix


def _unmasked_intervals(start_ms: float, stop_ms: float, event_times_ms: np.ndarray,
                        mask_window_ms: tuple[float, float]) -> list[tuple[float, float]]:
    """Return non-overlapping recording intervals outside peri-event masks."""
    masks = []
    for event in np.asarray(event_times_ms, float):
        lo = max(float(start_ms), float(event) + float(mask_window_ms[0]))
        hi = min(float(stop_ms), float(event) + float(mask_window_ms[1]))
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            masks.append((lo, hi))
    if not masks:
        return [(float(start_ms), float(stop_ms))]
    masks.sort()
    merged = [masks[0]]
    for lo, hi in masks[1:]:
        if lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    intervals = []
    cursor = float(start_ms)
    for lo, hi in merged:
        if lo > cursor:
            intervals.append((cursor, lo))
        cursor = max(cursor, hi)
    if cursor < stop_ms:
        intervals.append((cursor, float(stop_ms)))
    return intervals


def _sttc_over_intervals(a: np.ndarray, b: np.ndarray, dt_ms: float,
                         intervals: Sequence[tuple[float, float]]) -> float:
    """Pool STTC coincidence/coverage components over disjoint intervals."""
    a = np.sort(np.asarray(a, float)); b = np.sort(np.asarray(b, float))
    matched_a = matched_b = count_a = count_b = 0.0
    covered_a_ms = covered_b_ms = retained_ms = 0.0
    for start_ms, stop_ms in intervals:
        if stop_ms <= start_ms:
            continue
        aa = a[(a >= start_ms) & (a < stop_ms)]
        bb = b[(b >= start_ms) & (b < stop_ms)]
        count_a += len(aa); count_b += len(bb)
        if len(aa) and len(bb):
            matched_a += _partner_fraction(aa, bb, dt_ms) * len(aa)
            matched_b += _partner_fraction(bb, aa, dt_ms) * len(bb)
        duration = float(stop_ms - start_ms)
        covered_a_ms += _covered_fraction(aa, dt_ms, start_ms, stop_ms) * duration
        covered_b_ms += _covered_fraction(bb, dt_ms, start_ms, stop_ms) * duration
        retained_ms += duration
    if count_a <= 0 or count_b <= 0 or retained_ms <= 0:
        return np.nan
    pa = matched_a / count_a; pb = matched_b / count_b
    ta = covered_a_ms / retained_ms; tb = covered_b_ms / retained_ms
    return float(np.clip(0.5 * ((pa - tb) / (1.0 - pa * tb + 1e-12) +
                               (pb - ta) / (1.0 - pb * ta + 1e-12)), -1.0, 1.0))


def _sttc_matrix_intervals(trains: Sequence[np.ndarray], dt_ms: float,
                           intervals: Sequence[tuple[float, float]]) -> np.ndarray:
    n_cells = len(trains); matrix = np.eye(n_cells)
    for i, j in combinations(range(n_cells), 2):
        value = _sttc_over_intervals(trains[i], trains[j], dt_ms, intervals)
        matrix[i, j] = matrix[j, i] = 0.0 if not np.isfinite(value) else value
    return matrix


def _safe_nanmean(values: Sequence[np.ndarray] | np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.asarray(values, float); finite = np.isfinite(values)
    total = np.nansum(values, axis=axis); count = np.sum(finite, axis=axis)
    return np.divide(total, count, out=np.full_like(total, np.nan, dtype=float), where=count > 0)


def _profile_similarity(profiles: np.ndarray) -> np.ndarray:
    profiles = np.asarray(profiles, float); n_cells = profiles.shape[0]; matrix = np.eye(n_cells)
    for i, j in combinations(range(n_cells), 2):
        valid = np.isfinite(profiles[i]) & np.isfinite(profiles[j])
        if np.sum(valid) >= 3 and np.nanstd(profiles[i, valid]) > 1e-12 and np.nanstd(profiles[j, valid]) > 1e-12:
            value = np.corrcoef(profiles[i, valid], profiles[j, valid])[0, 1]
        else:
            value = 0.0
        matrix[i, j] = matrix[j, i] = 0.0 if not np.isfinite(value) else value
    return matrix


def _trial_similarity(features: np.ndarray, session_ids: Sequence[str]) -> np.ndarray:
    features = np.asarray(features, float); session_ids = np.asarray(session_ids)
    residual = np.full_like(features, np.nan)
    for session in np.unique(session_ids):
        rows = session_ids == session
        block = features[rows]
        mean = _safe_nanmean(block, axis=0)
        sd = np.nanstd(block, axis=0); sd[~np.isfinite(sd) | (sd <= 1e-12)] = 1.0
        residual[rows] = (block - mean) / sd
    return _profile_similarity(residual.T)


def _align_speed(session: SessionRecord) -> np.ndarray | None:
    if session.behavior_time_ms is None or session.speed_cm_s is None:
        return None
    time = np.asarray(session.behavior_time_ms, float); speed = np.asarray(session.speed_cm_s, float)
    valid = np.isfinite(time) & np.isfinite(speed)
    if np.sum(valid) < 5:
        return None
    order = np.argsort(time[valid])
    return np.interp(session.time_ms, time[valid][order], np.abs(speed[valid][order]), left=np.nan, right=np.nan)


def _movement_onsets(time_ms: np.ndarray, speed: np.ndarray, threshold: float = 0.3,
                     min_rest_s: float = 0.5, min_run_s: float = 0.5) -> np.ndarray:
    dt_s = float(np.nanmedian(np.diff(time_ms))) / 1000.0
    if not np.isfinite(dt_s) or dt_s <= 0:
        return np.array([], dtype=float)
    rest_samples = max(1, int(round(min_rest_s / dt_s))); run_samples = max(1, int(round(min_run_s / dt_s)))
    moving = np.isfinite(speed) & (speed >= threshold)
    candidates = np.flatnonzero((~moving[:-1]) & moving[1:]) + 1
    accepted = [index for index in candidates
                if index >= rest_samples and index + run_samples < len(speed)
                and np.all(speed[index-rest_samples:index] < threshold)
                and np.nanmean(speed[index:index+run_samples]) >= threshold]
    return time_ms[np.asarray(accepted, int)] if accepted else np.array([], dtype=float)


def _event_trials(session: SessionRecord, events: np.ndarray, edges_ms: np.ndarray) -> np.ndarray:
    n_cells = len(session.cell_names); trials = np.empty((len(events), n_cells, len(edges_ms) - 1), float)
    for event_index, event in enumerate(events):
        for cell_index, train in enumerate(session.spike_times_cs):
            trials[event_index, cell_index] = np.histogram(np.asarray(train) - event, bins=edges_ms)[0] / (np.diff(edges_ms) / 1000.0)
    return trials


def _session_view_features(dataset: DatasetRecord, dt_ms: float, response_stop_ms: float,
                           rate_bin_ms: float = 100.0, rng_seed: int = 5921,
                           n_shift_null: int = 100,
                           puff_mask_window_ms: tuple[float, float] = (-100.0, 300.0)
                           ) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    rng = np.random.default_rng(rng_seed); n_cells = len(dataset.cell_names)
    session_views: dict[str, list[np.ndarray]] = {'baseline_sttc': []}
    view_session_ids = {'baseline_sttc': list(range(len(dataset.sessions)))}
    puff_ids = []; puff_trial_ids = []; move_ids = []; move_trial_ids = []
    speed_ids = []
    peth_profiles: list[np.ndarray] = []; puff_trials: list[np.ndarray] = []; puff_trial_sessions: list[str] = []
    speed_profiles: list[np.ndarray] = []; move_profiles: list[np.ndarray] = []
    movement_trial_blocks: list[np.ndarray] = []; movement_trial_sessions: list[str] = []
    baseline_matrices = []
    session_intervals = []
    for session in dataset.sessions:
        intervals = _unmasked_intervals(
            float(session.time_ms[0]), float(session.time_ms[-1]),
            session.puff_times_ms, puff_mask_window_ms)
        session_intervals.append(intervals)
        baseline_matrices.append(_sttc_matrix_intervals(session.spike_times_cs, dt_ms, intervals))
    null_matrices = []
    for _ in range(int(n_shift_null)):
        matrices = []
        for session, intervals in zip(dataset.sessions, session_intervals):
            start, stop = float(session.time_ms[0]), float(session.time_ms[-1]); duration = stop - start
            min_shift = min(1000.0, max(1.0, 0.25 * duration))
            shifted = [((train - start + rng.uniform(min_shift, max(min_shift + 1e-9, duration - min_shift))) % duration) + start
                       for train in session.spike_times_cs]
            matrices.append(_sttc_matrix_intervals(shifted, dt_ms, intervals))
        null_matrices.append(_safe_nanmean(matrices, axis=0))
    null95 = np.nanpercentile(np.asarray(null_matrices), 95, axis=0)
    upper = np.triu_indices(n_cells, 1)
    for matrix in baseline_matrices:
        excess = np.maximum(0.0, matrix - null95); scale = float(np.nanmax(excess[upper]))
        normalized = excess / scale if scale > 0 else np.eye(n_cells); np.fill_diagonal(normalized, 1.0)
        session_views['baseline_sttc'].append(normalized)

    # Count-correlation controls: fixed 100-ms bins, no puff-overlapping bins.
    for view in ['baseline_count', 'baseline_residual']:
        session_views[view] = []
        view_session_ids[view] = list(range(len(dataset.sessions)))
    for session, intervals in zip(dataset.sessions, session_intervals):
        edges = np.arange(session.time_ms[0], session.time_ms[-1], 100.0)
        keep = np.zeros(len(edges)-1, bool)
        for lo, hi in intervals:
            keep |= (edges[:-1] >= lo) & (edges[1:] <= hi)
        counts = np.asarray([np.histogram(train, edges)[0] for train in session.spike_times_cs], float)[:, keep]
        session_views['baseline_count'].append(_profile_similarity(counts))
        residual = counts.copy()
        if counts.shape[1] > 2 and n_cells > 2:
            for i in range(n_cells):
                population = (counts.sum(axis=0)-counts[i]) / (n_cells-1)
                design = np.column_stack([np.ones(len(population)), population])
                residual[i] -= design @ np.linalg.lstsq(design, counts[i], rcond=None)[0]
        session_views['baseline_residual'].append(_profile_similarity(residual))

    puff_edges = np.arange(-300.0, max(800.0, response_stop_ms) + 50.0, 50.0)
    move_edges = np.arange(-500.0, 1000.0 + 100.0, 100.0)
    speed_blocks: list[tuple[np.ndarray, np.ndarray, str]] = []
    all_moving_speed = []
    movement_counts = 0; puff_counts = 0
    for session_index, session in enumerate(dataset.sessions):
        # Complete event windows only: acquisition boundaries are not silence.
        events = session.puff_times_ms
        events = events[(events + puff_edges[0] >= session.time_ms[0]) &
                        (events + puff_edges[-1] <= session.time_ms[-1])]
        if len(events):
            trials = _event_trials(session, events, puff_edges)
            centers = puff_edges[:-1] + 25.0
            baseline_mask = (centers >= -300.0) & (centers < -50.0)
            response_mask = (centers >= 0.0) & (centers < response_stop_ms)
            profile = _safe_nanmean(trials, axis=0)
            profile -= _safe_nanmean(profile[:, baseline_mask], axis=1)[:, None]
            peth_profiles.append(profile[:, response_mask])
            puff_ids.append(session_index)
            if len(trials) >= 3:
                puff_trial_ids.append(session_index)
            response_counts = _safe_nanmean(trials[:, :, response_mask], axis=2)
            baseline_counts = _safe_nanmean(trials[:, :, baseline_mask], axis=2)
            puff_trials.append(response_counts - baseline_counts)
            puff_trial_sessions.extend([session.name] * len(trials)); puff_counts += len(trials)
        speed = _align_speed(session)
        if speed is not None:
            bin_edges = np.arange(float(session.time_ms[0]), float(session.time_ms[-1]) + rate_bin_ms, rate_bin_ms)
            centers = bin_edges[:-1] + 0.5 * rate_bin_ms
            binned_speed = np.interp(centers, session.time_ms, speed, left=np.nan, right=np.nan)
            rates = np.column_stack([np.histogram(train, bins=bin_edges)[0] / (rate_bin_ms / 1000.0)
                                     for train in session.spike_times_cs])
            valid = np.isfinite(binned_speed)
            for puff in session.puff_times_ms:
                valid &= ~((centers >= puff - 100.0) & (centers < puff + 300.0))
            speed_blocks.append((binned_speed[valid], rates[valid], session_index))
            all_moving_speed.append(binned_speed[valid & (binned_speed >= 0.3)])
            onsets = _movement_onsets(session.time_ms, speed)
            onsets = onsets[(onsets + move_edges[0] >= session.time_ms[0]) &
                            (onsets + move_edges[-1] <= session.time_ms[-1])]
            # An onset whose analysis window overlaps a puff response is not
            # independent locomotion evidence.
            for puff in session.puff_times_ms:
                onsets = onsets[~((onsets + move_edges[-1] > puff + puff_mask_window_ms[0]) &
                                  (onsets + move_edges[0] < puff + puff_mask_window_ms[1]))]
            if len(onsets):
                move_trials = _event_trials(session, onsets, move_edges)
                move_centers = move_edges[:-1] + 50.0
                baseline_mask = (move_centers >= -500.0) & (move_centers < -100.0)
                response_mask = (move_centers >= 0.0) & (move_centers < 500.0)
                profile = _safe_nanmean(move_trials, axis=0)
                profile -= _safe_nanmean(profile[:, baseline_mask], axis=1)[:, None]
                move_profiles.append(profile[:, response_mask])
                move_ids.append(session_index)
                if len(onsets) >= 3:
                    move_trial_ids.append(session_index)
                movement_trial_blocks.append(_safe_nanmean(move_trials[:, :, response_mask], axis=2) -
                                             _safe_nanmean(move_trials[:, :, baseline_mask], axis=2))
                movement_trial_sessions.extend([session.name] * len(move_trials)); movement_counts += len(move_trials)

    if peth_profiles:
        session_views['puff_peth'] = [_profile_similarity(profile) for profile in peth_profiles]
        view_session_ids['puff_peth'] = puff_ids
    if puff_trials:
        session_views['puff_trial'] = []
        for block in puff_trials:
            if len(block) >= 3:
                session_views['puff_trial'].append(_profile_similarity(block.T))
        view_session_ids['puff_trial'] = puff_trial_ids
    if speed_blocks and all_moving_speed:
        moving = np.concatenate(all_moving_speed)
        if len(moving):
            moving_edges = np.unique(np.quantile(moving, [0.0, 1/3, 2/3, 0.99]))
            if len(moving_edges) >= 4:
                speed_edges = np.unique(np.r_[0.0, 0.3, moving_edges[1:]])
                for speed, rates, session_index in speed_blocks:
                    curve = np.full((n_cells, 4), np.nan)
                    stationary = speed < 0.3
                    if np.sum(stationary) >= 5:
                        curve[:, 0] = np.nanmean(rates[stationary], axis=0)
                    for index in range(1, 4):
                        left, right = speed_edges[index:index+2]
                        rows = (speed >= left) & ((speed < right) if index < 3 else (speed <= right))
                        if np.sum(rows) >= 5:
                            curve[:, index] = np.nanmean(rates[rows], axis=0)
                    speed_profiles.append(curve)
                    speed_ids.append(session_index)
                session_views['locomotion_speed'] = [_profile_similarity(profile) for profile in speed_profiles]
                view_session_ids['locomotion_speed'] = speed_ids
    if move_profiles:
        session_views['locomotion_peth'] = [_profile_similarity(profile) for profile in move_profiles]
        view_session_ids['locomotion_peth'] = move_ids
    if movement_trial_blocks:
        session_views['locomotion_trial'] = [_profile_similarity(block.T) for block in movement_trial_blocks if len(block) >= 3]
        view_session_ids['locomotion_trial'] = move_trial_ids
    session_views = {name: matrices for name, matrices in session_views.items() if matrices}
    return session_views, {
        'n_puff_trials': puff_counts,
        'n_movement_onsets': movement_counts,
        'n_views': len(session_views),
        'available_views': list(session_views),
        'dt_ms': dt_ms,
        'response_stop_ms': response_stop_ms,
        'puff_mask_window_ms': tuple(float(value) for value in puff_mask_window_ms),
        'view_session_ids': {name: view_session_ids[name] for name in session_views},
    }


def _split_half_reliability(matrices: Sequence[np.ndarray], n_splits: int = 200,
                            rng_seed: int = 5921) -> float:
    """Balanced, non-overlapping randomized split-half rank reliability.

    Session matrices are the resampling units.  No matrix appears in both halves
    of a split, and the final value is the median Spearman correlation across
    deterministic random splits.  The raw correlation is retained rather than
    applying a Spearman-Brown inflation correction.
    """
    if len(matrices) < 2:
        return 0.0
    upper = np.triu_indices(matrices[0].shape[0], 1)
    values = []; rng = np.random.default_rng(rng_seed)
    n_left = len(matrices) // 2
    for _ in range(max(1, int(n_splits))):
        order = rng.permutation(len(matrices))
        left = _safe_nanmean([matrices[index] for index in order[:n_left]], axis=0)[upper]
        right = _safe_nanmean([matrices[index] for index in order[n_left:]], axis=0)[upper]
        if np.ptp(left) <= 1e-12 or np.ptp(right) <= 1e-12:
            continue
        rho = spearmanr(left, right).statistic
        if np.isfinite(rho):
            values.append(rho)
    return float(np.clip(np.nanmedian(values) if values else 0.0, 0.0, 1.0))


def build_dataset_evidence(dataset: DatasetRecord, dt_ms: float = 28.0,
                           response_stop_ms: float = 300.0, n_bootstrap: int = 200,
                           n_shift_null: int = 100, rng_seed: int = 5921,
                           puff_mask_window_ms: tuple[float, float] = (-100.0, 300.0)
                           ) -> DatasetEvidence:
    session_views, metadata = _session_view_features(dataset, dt_ms, response_stop_ms,
                                                     rng_seed=rng_seed, n_shift_null=n_shift_null,
                                                     puff_mask_window_ms=puff_mask_window_ms)
    full_views = {name: _safe_nanmean(matrices, axis=0) for name, matrices in session_views.items()}
    bootstrap_views = paired_session_bootstrap(
        session_views, metadata['view_session_ids'], len(dataset.sessions), n_bootstrap,
        rng_seed + int(dt_ms * 10) + int(response_stop_ms))
    reliability = {}
    for view_index, (name, matrices) in enumerate(session_views.items()):
        matrices = np.asarray(matrices, float)
        reliability[name] = _split_half_reliability(
            list(matrices), n_splits=200, rng_seed=rng_seed + 1009 * (view_index + 1))
    metadata['reliability'] = reliability
    metadata['n_sessions_by_view'] = {name: len(value) for name, value in session_views.items()}
    metadata['session_views'] = session_views
    return DatasetEvidence(dataset, full_views, bootstrap_views, reliability, metadata)


def paired_session_bootstrap(session_views, view_session_ids, n_sessions, n_bootstrap, seed):
    """One shared session draw per replicate; missing modalities retain session IDs.

    An absent modality in a replicate is NaN, never replaced by its full-data
    estimate. Such replicates are excluded and coverage is reported downstream.
    """
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_sessions, size=(n_bootstrap, n_sessions))
    counts = np.asarray([np.bincount(draw, minlength=n_sessions) for draw in draws])
    result = {}
    for name, matrices in session_views.items():
        matrices = np.asarray(matrices, float)
        ids = np.asarray(view_session_ids[name], int)
        weights = counts[:, ids]
        numerator = np.einsum('bs,sij->bij', weights, matrices)
        denominator = weights.sum(axis=1)[:, None, None]
        result[name] = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                                 where=denominator > 0)
    return result


def _rank_similarity(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, float); upper = np.triu_indices(len(matrix), 1)
    ranks = rankdata(matrix[upper], method='average') / max(1, len(matrix[upper]))
    result = np.eye(len(matrix)); result[upper] = ranks; result[(upper[1], upper[0])] = ranks
    return result


def _normalize_probability(matrix: np.ndarray) -> np.ndarray:
    matrix = np.nan_to_num(np.asarray(matrix, float), nan=0.0)
    minimum = np.min(matrix, axis=1, keepdims=True); shifted = matrix - minimum
    np.fill_diagonal(shifted, np.maximum(np.diag(shifted), np.nanmax(shifted, axis=1)))
    row_sum = shifted.sum(axis=1, keepdims=True)
    return np.divide(shifted, row_sum, out=np.full_like(shifted, 1.0 / len(shifted)), where=row_sum > 0)


def similarity_network_fusion(matrices: Sequence[np.ndarray], k_neighbors: int = 5,
                              iterations: int = 15) -> np.ndarray:
    matrices = [_rank_similarity(matrix) for matrix in matrices]
    if len(matrices) == 1:
        return matrices[0]
    n = len(matrices[0]); k_neighbors = max(2, min(int(k_neighbors), n - 1))
    transition = [_normalize_probability(matrix) for matrix in matrices]
    kernels = []
    for matrix in matrices:
        kernel = np.zeros_like(matrix)
        for row in range(n):
            neighbors = np.argsort(matrix[row])[-k_neighbors:]
            kernel[row, neighbors] = matrix[row, neighbors]
        kernels.append(_normalize_probability(kernel))
    for _ in range(int(iterations)):
        updated = []
        for index, kernel in enumerate(kernels):
            others = np.mean([transition[j] for j in range(len(transition)) if j != index], axis=0)
            value = kernel @ others @ kernel.T
            updated.append(_normalize_probability(0.5 * (value + value.T)))
        transition = updated
    fused = np.mean(transition, axis=0); fused = 0.5 * (fused + fused.T)
    upper = np.triu_indices(n, 1); values = fused[upper]
    if np.ptp(values) > 1e-12:
        values = (values - np.min(values)) / np.ptp(values)
    result = np.eye(n); result[upper] = values; result[(upper[1], upper[0])] = values
    return result


def _weights_for_views(view_names: Sequence[str], scheme: str,
                       reliability: Mapping[str, float]) -> np.ndarray:
    names = list(view_names); n = len(names)
    if n == 1:
        return np.ones(1)
    if scheme == 'equal':
        weights = np.ones(n)
    elif scheme in {'baseline50', 'baseline70'}:
        baseline_weight = 0.5 if scheme == 'baseline50' else 0.7
        weights = np.full(n, (1.0 - baseline_weight) / max(1, n - 1))
        weights[names.index('baseline_sttc')] = baseline_weight
    elif scheme == 'reliability':
        weights = np.asarray([max(0.05, reliability.get(name, 0.0)) for name in names])
    elif scheme == 'task70':
        weights = np.full(n, 0.7 / max(1, n - 1))
        weights[names.index('baseline_sttc')] = 0.3
    else:
        raise ValueError(f'Unknown weight scheme: {scheme}')
    return weights / weights.sum()


def fuse_views(view_matrices: Mapping[str, np.ndarray], fusion: str,
               weight_scheme: str, reliability: Mapping[str, float],
               snf_neighbors: int = 5) -> np.ndarray:
    names = list(view_matrices); matrices = [np.asarray(view_matrices[name], float) for name in names]
    weights = _weights_for_views(names, weight_scheme, reliability)
    if fusion == 'raw_positive':
        # Preserve effect sizes; do not force weak/noisy evidence to have a
        # uniform rank distribution. Negative similarity is not an affinity.
        result = np.average(np.clip(matrices, 0, 1), axis=0, weights=weights)
    elif fusion == 'weighted':
        ranked = [_rank_similarity(matrix) for matrix in matrices]
        result = np.average(ranked, axis=0, weights=weights)
    elif fusion == 'rank_median':
        result = np.nanmedian(np.asarray([_rank_similarity(matrix) for matrix in matrices]), axis=0)
    elif fusion == 'snf':
        result = similarity_network_fusion(matrices, k_neighbors=snf_neighbors)
    elif fusion == 'agreement':
        ranked = np.asarray([_rank_similarity(matrix) for matrix in matrices])
        support = np.mean(ranked >= 0.75, axis=0)
        strength = np.average(ranked, axis=0, weights=weights)
        result = support * strength
    elif fusion == 'geometric':
        ranked = np.clip(np.asarray([_rank_similarity(matrix) for matrix in matrices]), 1e-6, 1.0)
        result = np.exp(np.average(np.log(ranked), axis=0, weights=weights))
    elif fusion == 'minimum':
        # Conservative late fusion: a pair is strong only when every retained
        # evidence view ranks it strongly.
        result = np.min(np.asarray([_rank_similarity(matrix) for matrix in matrices]), axis=0)
    elif fusion in {'pca', 'pca2'}:
        # Each PC is represented by its similarity profile to all other PCs in
        # every retained evidence view.  Column standardization prevents one
        # matrix scale from dominating; sqrt(weights) gives reliability weights
        # the usual variance interpretation.  SVD retains 90% of profile variance.
        blocks = []
        for matrix, weight in zip(matrices, weights):
            block = _rank_similarity(matrix).copy()
            np.fill_diagonal(block, (block.sum(axis=1) - 1) / max(1, len(block)-1))
            mean = np.mean(block, axis=0, keepdims=True)
            scale = np.std(block, axis=0, keepdims=True)
            block = np.divide(block - mean, scale, out=np.zeros_like(block), where=scale > 1e-12)
            blocks.append(block * np.sqrt(weight))
        features = np.concatenate(blocks, axis=1)
        u, singular, _ = np.linalg.svd(features, full_matrices=False)
        variance = singular ** 2
        cumulative = np.cumsum(variance) / max(np.sum(variance), np.finfo(float).eps)
        components = max(1, min(len(singular), int(np.searchsorted(cumulative, 0.90) + 1)))
        if fusion == 'pca2':
            components = min(2, len(singular))
        scores = u[:, :components] * singular[:components]
        distance = squareform(pdist(scores, metric='euclidean'))
        maximum = float(np.max(distance))
        result = 1.0 - distance / maximum if maximum > 0 else np.eye(len(scores))
    else:
        raise ValueError(f'Unknown fusion: {fusion}')
    result = np.clip(0.5 * (result + result.T), 0.0, 1.0); np.fill_diagonal(result, 1.0)
    return result


def cluster_similarity(similarity: np.ndarray, k: int, algorithm: str = 'hierarchical',
                       rng_seed: int = 5921) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    similarity = np.clip(np.nan_to_num(np.asarray(similarity, float)), 0.0, 1.0)
    np.fill_diagonal(similarity, 1.0); distance = 1.0 - similarity; np.fill_diagonal(distance, 0.0)
    if algorithm in {'hierarchical', 'complete'}:
        condensed = squareform(distance, checks=False)
        tree = optimal_leaf_ordering(linkage(condensed, method='average' if algorithm == 'hierarchical' else 'complete'), condensed)
        labels = fcluster(tree, int(k), criterion='maxclust').astype(int)
        order = leaves_list(tree).astype(int)
    elif algorithm == 'spectral':
        # ``cluster_qr`` is deterministic and avoids dozens of redundant k-means
        # restarts for every outer bootstrap replicate.
        labels = SpectralClustering(n_clusters=int(k), affinity='precomputed',
                                    assign_labels='cluster_qr',
                                    random_state=int(rng_seed)).fit_predict(similarity) + 1
        order = np.argsort(labels, kind='stable')
    elif algorithm in {'profile_kmeans', 'profile_ward'}:
        # Correlation-profile clustering, inspired by publication approaches,
        # but not an exact reproduction of calcium-trace meta-k-means.
        features = similarity.copy()
        np.fill_diagonal(features, (features.sum(axis=1)-1) / max(1, len(features)-1))
        if algorithm == 'profile_kmeans':
            labels = KMeans(n_clusters=int(k), n_init=20, random_state=int(rng_seed)).fit_predict(features) + 1
        else:
            labels = fcluster(linkage(features, method='ward'), int(k), criterion='maxclust')
        order = np.argsort(labels, kind='stable')
    else:
        raise ValueError(f'Unknown clustering algorithm: {algorithm}')
    return labels, distance, order


def default_candidate_configurations(multimodal: bool) -> list[dict[str, Any]]:
    configurations = []
    dt_values = [10.0, 28.0, 50.0]
    response_values = [300.0, 500.0] if multimodal else [300.0]
    fusions = [('weighted', 'equal', 5), ('weighted', 'baseline50', 5),
               ('weighted', 'baseline70', 5), ('weighted', 'reliability', 5),
               ('rank_median', 'equal', 5), ('snf', 'equal', 3), ('snf', 'equal', 5),
               ('agreement', 'reliability', 5)] if multimodal else [('weighted', 'equal', 5)]
    for dt_ms in dt_values:
        for response_ms in response_values:
            for fusion, weights, neighbors in fusions:
                for algorithm in ['hierarchical', 'spectral']:
                    configurations.append({
                        'dt_ms': dt_ms, 'response_stop_ms': response_ms,
                        'fusion': fusion, 'weight_scheme': weights,
                        'snf_neighbors': neighbors, 'algorithm': algorithm,
                    })
    return configurations


def _configuration_id(config: Mapping[str, Any]) -> str:
    view_set = config.get('view_set', 'all')
    gate = config.get('min_reliability', 0.0)
    return (f"dt{config['dt_ms']:g}_resp{config['response_stop_ms']:g}_{view_set}_g{gate:g}_"
            f"{config['fusion']}_{config['weight_scheme']}_K{config['snf_neighbors']}_{config['algorithm']}")


def _view_subset(evidence: DatasetEvidence, multimodal: bool,
                 config: Mapping[str, Any] | None = None) -> list[str]:
    if not multimodal:
        return ['baseline_sttc']
    preferred = ['baseline_sttc', 'puff_peth', 'puff_trial', 'locomotion_speed',
                 'locomotion_peth', 'locomotion_trial']
    view_sets = {
        'baseline': ['baseline_sttc'],
        'count_baseline': ['baseline_count'],
        'residual_baseline': ['baseline_residual'],
        'count_puff': ['baseline_count', 'puff_peth'],
        'puff_shape': ['baseline_sttc', 'puff_peth'],
        'puff_full': ['baseline_sttc', 'puff_peth', 'puff_trial'],
        'locomotion': ['baseline_sttc', 'locomotion_speed', 'locomotion_peth', 'locomotion_trial'],
        'task_shape': ['baseline_sttc', 'puff_peth', 'locomotion_speed'],
        'all': preferred,
    }
    config = config or {}
    requested = view_sets.get(str(config.get('view_set', 'all')), preferred)
    names = [name for name in requested if name in evidence.views]
    gate = float(config.get('min_reliability', 0.0))
    if gate > 0:
        names = [name for name in names
                 if name == 'baseline_sttc' or evidence.reliability.get(name, 0.0) >= gate]
    return names or ['baseline_sttc']


def evaluate_configuration(evidence: DatasetEvidence, config: Mapping[str, Any],
                           multimodal: bool, k_values: Iterable[int] = range(2, 7),
                           rng_seed: int = 5921) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    view_names = _view_subset(evidence, multimodal, config)
    full_views = {name: evidence.views[name] for name in view_names}
    full_fused = fuse_views(full_views, config['fusion'], config['weight_scheme'], evidence.reliability,
                            config['snf_neighbors'])
    n_bootstrap = min(evidence.bootstrap_views[name].shape[0] for name in view_names)
    bootstrap_fused = []
    for bootstrap_index in range(n_bootstrap):
        bootstrap_matrices = {name: evidence.bootstrap_views[name][bootstrap_index] for name in view_names}
        if all(np.all(np.isfinite(matrix)) for matrix in bootstrap_matrices.values()):
            bootstrap_fused.append(fuse_views(
                bootstrap_matrices, config['fusion'], config['weight_scheme'],
                evidence.reliability, config['snf_neighbors']))
    valid_fraction = len(bootstrap_fused) / max(1, n_bootstrap)
    if not bootstrap_fused:
        return pd.DataFrame(), {}
    rows = []; solutions = {}
    for k in k_values:
        if k >= len(evidence.dataset.cell_names):
            continue
        full_labels, distance, order = cluster_similarity(full_fused, k, config['algorithm'], rng_seed)
        if not (2 <= len(np.unique(full_labels)) < len(full_labels)):
            # Tied/degenerate similarities can make maxclust return one group.
            # Such a result is not a candidate partition and must not be scored.
            continue
        coassignment = np.zeros_like(full_fused); ari = []
        for bootstrap_index, bootstrap_matrix in enumerate(bootstrap_fused):
            labels, _, _ = cluster_similarity(bootstrap_matrix, k, config['algorithm'], rng_seed + bootstrap_index + 1)
            coassignment += (labels[:, None] == labels[None, :]).astype(float)
            ari.append(adjusted_rand_score(full_labels, labels))
        coassignment /= float(len(bootstrap_fused)); np.fill_diagonal(coassignment, 1.0)
        upper = np.triu_indices(len(full_labels), 1); values = coassignment[upper]
        same = full_labels[upper[0]] == full_labels[upper[1]]
        within = float(np.mean(values[same])) if np.any(same) else np.nan
        between = float(np.mean(values[~same])) if np.any(~same) else np.nan
        gap = within - between; pac = float(np.mean((values > 0.10) & (values < 0.90)))
        silhouette = float(silhouette_score(distance, full_labels, metric='precomputed'))
        sizes = np.bincount(full_labels)[1:]; minimum = int(np.min(sizes)) if len(sizes) else 0
        proportions = sizes / sizes.sum(); entropy = float(-np.sum(proportions * np.log(proportions + 1e-12)) / np.log(len(sizes)))
        mean_ari = float(np.mean(ari)); minimum_required = 2
        # A singleton is an outlier, not a candidate microband.  Penalize it
        # strongly enough that a visually dramatic singleton split cannot win
        # the method search merely through high silhouette/stability.
        quality = silhouette + gap + mean_ari + 0.25 * entropy - pac - 2.0 * (minimum < minimum_required)
        supported = bool(silhouette >= 0.25 and pac <= 0.50 and mean_ari >= 0.60 and
                         minimum >= minimum_required and entropy >= 0.55 and valid_fraction >= 0.95)
        rows.append({
            'dataset': evidence.dataset.name, 'configuration': _configuration_id(config),
            **dict(config), 'multimodal': multimodal, 'n_views': len(view_names),
            'views': '+'.join(view_names), 'k': int(k), 'silhouette': silhouette,
            'PAC_0.1_0.9': pac, 'bootstrap_ARI': mean_ari,
            'within_between_gap': gap, 'min_cluster_size': minimum,
            'balance_entropy': entropy, 'quality': quality, 'supported': supported,
            'bootstrap_valid_fraction': valid_fraction,
        })
        solutions[int(k)] = {'labels': full_labels, 'order': order, 'similarity': full_fused,
                             'coassignment': coassignment, 'quality': quality}
    return pd.DataFrame(rows), solutions


def benchmark_configurations(evidence_by_parameter: Mapping[tuple[float, float], DatasetEvidence],
                             configurations: Sequence[Mapping[str, Any]], multimodal: bool,
                             k_values: Iterable[int] = range(2, 7)) -> tuple[pd.DataFrame, dict[str, dict[int, dict[str, Any]]]]:
    tables = []; solutions = {}
    for config_index, config in enumerate(configurations):
        evidence = evidence_by_parameter[(float(config['dt_ms']), float(config['response_stop_ms']))]
        table, config_solutions = evaluate_configuration(evidence, config, multimodal, k_values,
                                                         rng_seed=5921 + config_index * 1000)
        tables.append(table); solutions[_configuration_id(config)] = config_solutions
    return pd.concat(tables, ignore_index=True), solutions


def nested_dataset_selection(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select configuration+k on other datasets, then report its held-out performance."""
    results = results.copy()
    results['method_k'] = results['configuration'] + '|k=' + results['k'].astype(str)
    datasets = sorted(results['dataset'].unique()); held_out_rows = []
    for held_out in datasets:
        train = results.loc[results['dataset'] != held_out].copy()
        # A single canonical experiment folder is a valid interactive setup,
        # but it cannot support leave-one-dataset-out selection.  Still return
        # the within-dataset ranking below instead of failing on an empty train
        # table.
        if train.empty:
            continue
        train['quality_rank'] = train.groupby('dataset')['quality'].rank(ascending=False, method='average', pct=True)
        aggregate = train.groupby('method_k', as_index=False).agg(
            training_median_percentile=('quality_rank', 'median'),
            training_median_quality=('quality', 'median'),
            training_supported_fraction=('supported', 'mean'),
        ).sort_values(['training_supported_fraction', 'training_median_percentile', 'training_median_quality'],
                      ascending=[False, True, False])
        selected = aggregate.iloc[0]
        test = results.loc[(results['dataset'] == held_out) & (results['method_k'] == selected['method_k'])]
        if test.empty:
            continue
        row = test.iloc[0].to_dict(); row.update({
            'held_out_dataset': held_out,
            'training_supported_fraction': selected['training_supported_fraction'],
            'training_median_percentile': selected['training_median_percentile'],
            'training_median_quality': selected['training_median_quality'],
        }); held_out_rows.append(row)
    held_out = pd.DataFrame(held_out_rows)
    ranked = results.copy(); ranked['quality_rank'] = ranked.groupby('dataset')['quality'].rank(ascending=False, method='average', pct=True)
    overall = ranked.groupby('method_k', as_index=False).agg(
        median_quality_percentile=('quality_rank', 'median'), median_quality=('quality', 'median'),
        min_quality=('quality', 'min'), supported_fraction=('supported', 'mean'),
        median_silhouette=('silhouette', 'median'), median_PAC=('PAC_0.1_0.9', 'median'),
        median_bootstrap_ARI=('bootstrap_ARI', 'median'),
    ).sort_values(['supported_fraction', 'median_quality_percentile', 'median_quality'], ascending=[False, True, False])
    return held_out, overall


def plot_benchmark_summary(results: pd.DataFrame, overall: pd.DataFrame, title: str):
    top_methods = overall.head(12)['method_k']
    selected = results.assign(method_k=results['configuration'] + '|k=' + results['k'].astype(str))
    selected = selected.loc[selected['method_k'].isin(top_methods)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    sns.boxplot(data=selected, x='quality', y='method_k', order=list(top_methods), ax=axes[0], color='#56B4E9')
    axes[0].axvline(0, color='#9CA3AF', lw=1); axes[0].set(title='Cross-dataset quality', xlabel='Quality', ylabel='Configuration + k')
    pivot = selected.pivot(index='method_k', columns='dataset', values='quality').reindex(top_methods)
    sns.heatmap(pivot, ax=axes[1], cmap='vlag', center=0, annot=True, fmt='.2f', cbar_kws={'label': 'Quality'})
    axes[1].set(title='Generalization across datasets', xlabel='Dataset', ylabel='')
    metric = overall.set_index('method_k').loc[top_methods]
    axes[2].scatter(metric['median_bootstrap_ARI'], 1.0 - metric['median_PAC'],
                    s=80 + 180 * metric['supported_fraction'], c=metric['median_silhouette'], cmap='viridis', edgecolor='#111827')
    for method, row in metric.iterrows():
        axes[2].annotate(str(list(top_methods).index(method) + 1), (row['median_bootstrap_ARI'], 1.0-row['median_PAC']), fontsize=8)
    axes[2].set(xlabel='Median bootstrap ARI', ylabel='1 − median PAC', title='Stability versus unambiguity')
    fig.suptitle(title, fontsize=14)
    return fig


def plot_dataset_solution(evidence: DatasetEvidence, solution: Mapping[str, Any], title: str):
    order = np.asarray(solution['order'], int); labels = np.asarray(solution['labels'], int)
    fig, axes = plt.subplots(1, 3 if evidence.dataset.coordinates_xy_um is not None else 2,
                             figsize=(14 if evidence.dataset.coordinates_xy_um is not None else 10, 4.8),
                             constrained_layout=True)
    sns.heatmap(solution['similarity'][np.ix_(order, order)], ax=axes[0], cmap='rocket', vmin=0, vmax=1, square=True,
                xticklabels=[evidence.dataset.cell_names[i] for i in order],
                yticklabels=[evidence.dataset.cell_names[i] for i in order], cbar_kws={'label': 'Fused similarity'})
    axes[0].set_title('Full-data fused similarity'); axes[0].tick_params(labelsize=7)
    sns.heatmap(solution['coassignment'][np.ix_(order, order)], ax=axes[1], cmap='mako', vmin=0, vmax=1, square=True,
                xticklabels=[evidence.dataset.cell_names[i] for i in order],
                yticklabels=[evidence.dataset.cell_names[i] for i in order], cbar_kws={'label': 'Bootstrap co-assignment'})
    axes[1].set_title('Resampling stability'); axes[1].tick_params(labelsize=7)
    if evidence.dataset.coordinates_xy_um is not None:
        coordinates = evidence.dataset.coordinates_xy_um
        palette = sns.color_palette('colorblind', len(np.unique(labels)))
        for label in np.unique(labels):
            rows = labels == label
            axes[2].scatter(coordinates[rows, 0], coordinates[rows, 1], s=120,
                            color=palette[int(label)-1], edgecolor='#111827', label=f'CS{label}')
        for index, (x, y) in enumerate(coordinates):
            axes[2].text(x, y, re.sub(r'\D', '', evidence.dataset.cell_names[index]), ha='center', va='center', fontsize=7)
        axes[2].set_aspect('equal', adjustable='datalim'); axes[2].set(xlabel='X (µm)', ylabel='Y (µm)', title='Post-hoc XY validation')
        axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=14)
    return fig


def spatial_compactness_test(coordinates_xy_um: np.ndarray, labels: np.ndarray,
                             n_permutations: int = 10000,
                             rng_seed: int = 5921) -> dict[str, float]:
    """Post-hoc isotropic XY compactness test preserving cluster sizes.

    The clustering is not changed.  The test asks whether the mean distance of
    within-cluster pairs is smaller than expected after permuting the already
    selected labels over the observed ROI coordinates.
    """
    coordinates = np.asarray(coordinates_xy_um, float)
    labels = np.asarray(labels)
    distances = squareform(pdist(coordinates[:, :2], metric='euclidean'))
    upper = np.triu_indices(len(labels), 1)

    def statistic(candidate: np.ndarray) -> tuple[float, float, float]:
        same = candidate[upper[0]] == candidate[upper[1]]
        within = float(np.mean(distances[upper][same])) if np.any(same) else np.nan
        between = float(np.mean(distances[upper][~same])) if np.any(~same) else np.nan
        return within, between, within / between if np.isfinite(between) and between > 0 else np.nan

    observed_within, observed_between, ratio = statistic(labels)
    rng = np.random.default_rng(rng_seed)
    null = np.empty(int(n_permutations), float)
    for index in range(int(n_permutations)):
        null[index] = statistic(rng.permutation(labels))[0]
    p_compact = (1.0 + float(np.sum(null <= observed_within))) / (len(null) + 1.0)
    return {
        'mean_within_distance_um': observed_within,
        'mean_between_distance_um': observed_between,
        'within_between_distance_ratio': ratio,
        'spatial_permutation_p_compact': p_compact,
    }
