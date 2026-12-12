"""Sensor-specific event extraction, comparisons, and bootstrap figures.

The legacy ``minus_dff_percent`` column holds polarity-aligned amplitudes:
-dF/F for negative-going sensors and +dF/F for positive-going sensors.
Saved GUI event metrics are already oriented and must not be flipped again.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import median_filter
from scipy.signal import peak_widths
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

METRICS = [('minus_dff_percent', 'Spike amplitude (%)'),
           ('snr', 'Spike SNR'), ('fwhm_ms', 'Spike FWHM (ms)')]


def saved_negative_going(data):
    for key, field in [('analysis_settings_json', 'negative_going'),
                       ('detection_params_json', 'NEGATIVE_GOING')]:
        if key in data:
            metadata = json.loads(str(np.asarray(data[key]).item()))
            if field in metadata:
                return bool(metadata[field])
    return None


def find_analyzed_files(folder, *, recursive=False):
    """Discover final exports; autosave snapshots are repeated analyses, not cells."""
    folder = Path(folder)
    candidates = folder.rglob('*_analyzed.npz') if recursive else (
        list(folder.glob('*_analyzed.npz')) + list((folder / 'spike_detection').glob('*_analyzed.npz')))
    return sorted({p.resolve() for p in candidates
                   if not any(part.startswith(('.', '_')) for part in p.relative_to(folder).parts[:-1])})


def _trace_matrix(data, key):
    array = np.asarray(data.get(key, []), dtype=float)
    if not array.size:
        return np.empty((0, 0))
    if array.ndim == 1:
        array = array[:, None]
    n_time = np.asarray(data.get('time_ms', [])).size
    if array.ndim == 2 and n_time and array.shape[0] != n_time and array.shape[1] == n_time:
        array = array.T
    return array if array.ndim == 2 else np.empty((0, 0))


def _raw_matrix(data):
    processed = _trace_matrix(data, 'processed_raw_data')
    raw = processed if processed.size else _trace_matrix(data, 'raw_data')
    if raw.size and 'analysis_valid_mask' in data:
        valid = np.asarray(data['analysis_valid_mask'], dtype=bool)
        if valid.shape != (raw.shape[0],):
            raise ValueError('Recording observation mask does not match fluorescence samples.')
        raw = raw.copy(); raw[~valid] = np.nan
    return raw


def _cell_arrays(obj, n_cells=None):
    """Normalize ragged per-cell banks and legacy flat single-cell vectors."""
    array = np.asarray(obj, dtype=object)
    if not array.size:
        count = array.shape[0] if array.ndim >= 2 else (n_cells or 0)
        return [np.array([], dtype=float) for _ in range(count)]
    if array.ndim == 0:
        return [np.asarray(array.item(), dtype=float).ravel()]
    if array.ndim == 1 and all(np.isscalar(x) for x in array):
        # A numeric vector stores events for one cell, not one cell per event.
        return [np.asarray(array, dtype=float).ravel()]
    return [np.asarray(x, dtype=float).ravel() for x in array]


def _cell_count(data):
    counts = [_raw_matrix(data).shape[1], np.asarray(data.get('cell_names', [])).size]
    for st in ('ss', 'cs'):
        for key in (f'spike_times_{st}', f'event_minus_dff_percent_{st}',
                    f'event_snr_{st}', f'event_fwhm_{st}'):
            counts.append(len(_cell_arrays(data.get(key, []))))
    return max(counts)


DEFAULT_COMPARISON_SNR_POLICY = {
    'amplitude_baseline_interval_ms': [-25.0, -5.0],
    'noise_estimation_interval_ms': [-150.0, -5.0],
    'ss_exclusion_interval_ms': [-2.0, 4.0],
    'cs_exclusion_interval_ms': [-9.0, 18.0],
    'min_baseline_samples': 3,
    'noise_min_samples': 20,
    'noise_min_duration_ms': 5.0,
}


def comparison_snr_policy(config):
    policy = {**DEFAULT_COMPARISON_SNR_POLICY, **config.get('snr_policy', {})}
    for key in ('amplitude_baseline_interval_ms', 'noise_estimation_interval_ms'):
        interval = np.asarray(policy[key], dtype=float)
        if interval.shape != (2,) or not np.all(np.isfinite(interval)) or not interval[0] < interval[1] < 0:
            raise ValueError(f'snr_policy.{key} must be an ordered negative interval.')
    for key in ('ss_exclusion_interval_ms', 'cs_exclusion_interval_ms'):
        interval = np.asarray(policy[key], dtype=float)
        if interval.shape != (2,) or not np.all(np.isfinite(interval)) or not interval[0] < 0 < interval[1]:
            raise ValueError(f'snr_policy.{key} must straddle zero.')
    for key in ('min_baseline_samples', 'noise_min_samples'):
        if not isinstance(policy[key], int) or policy[key] < 1:
            raise ValueError(f'snr_policy.{key} must be a positive integer.')
    if not np.isfinite(policy['noise_min_duration_ms']) or policy['noise_min_duration_ms'] <= 0:
        raise ValueError('snr_policy.noise_min_duration_ms must be finite and positive.')
    return policy


def masked_event_snrs(trace, ss_peaks, cs_peaks, spike_type, fs, policy, exclusion=None):
    """GUI-equivalent SNR with shared masked windows and event-aligned diagnostics."""
    trace = np.asarray(trace, dtype=float).ravel()
    n = len(trace)
    peaks = np.asarray(cs_peaks if spike_type == 'CS' else ss_peaks, dtype=int)
    eligible = np.ones(n, dtype=bool) if exclusion is None else ~np.asarray(exclusion, dtype=bool)
    if eligible.shape != (n,):
        raise ValueError('SNR exclusion mask must match the trace length.')
    clean = eligible.copy()
    samples = lambda ms: max(1, int(round(abs(ms)*fs/1000)))
    for events, key in ((ss_peaks, 'ss_exclusion_interval_ms'), (cs_peaks, 'cs_exclusion_interval_ms')):
        before, after = map(samples, policy[key])
        for p in events:
            if 0 <= p < n:
                clean[max(0, p-before):min(n, p+after+1)] = False

    def sigma(values):
        values = _finite(values)
        estimate = 1.4826*np.median(abs(values-np.median(values))) if values.size else np.nan
        return float(estimate) if np.isfinite(estimate) and estimate > 0 else np.nan

    global_sigma = sigma(trace[clean])
    global_source = 'recording_masked'
    if not np.isfinite(global_sigma):
        global_sigma = sigma(trace[eligible])
        global_source = 'recording_detector_eligible'
    base_pre, base_gap = map(samples, policy['amplitude_baseline_interval_ms'])
    noise_pre, noise_gap = map(samples, policy['noise_estimation_interval_ms'])
    min_clean = max(policy['noise_min_samples'], samples(policy['noise_min_duration_ms']))
    results = []
    for p in peaks:
        result = dict(snr=np.nan, snr_baseline=np.nan, snr_amplitude=np.nan, snr_sigma=np.nan,
                      snr_baseline_n=0, snr_noise_n=0, snr_noise_source='unavailable',
                      snr_status='invalid_event')
        if not 0 <= p < n:
            results.append(result)
            continue
        b0, b1 = max(0, p-base_pre), max(0, p-base_gap)
        baseline = _finite(trace[b0:b1][clean[b0:b1]])
        n0, n1 = max(0, p-noise_pre), max(0, p-noise_gap)
        noise = _finite(trace[n0:n1][clean[n0:n1]])
        result.update(snr_baseline_n=len(baseline), snr_noise_n=len(noise))
        if len(baseline) < policy['min_baseline_samples']:
            result['snr_status'] = 'insufficient_clean_baseline'
        elif not np.isfinite(global_sigma):
            result['snr_status'] = 'unavailable_noise'
        else:
            local_sigma = sigma(noise) if len(noise) >= min_clean else np.nan
            noise_source = 'local_masked' if np.isfinite(local_sigma) else global_source
            noise_sigma = local_sigma if np.isfinite(local_sigma) else global_sigma
            amplitude_baseline = float(np.median(baseline))
            amplitude = float(trace[p]-amplitude_baseline)
            snr = amplitude/noise_sigma
            result.update(snr=snr if np.isfinite(snr) else np.nan,
                          snr_baseline=amplitude_baseline, snr_amplitude=amplitude,
                          snr_sigma=noise_sigma, snr_noise_source=noise_source,
                          snr_status='ok' if np.isfinite(snr) else 'nonfinite_amplitude')
        results.append(result)
    return results


def recompute_cell_snrs(data, ci, spike_type, config, negative):
    raw = _raw_matrix(data)
    if not raw.size or ci >= raw.shape[1] or f'spike_times_{spike_type.lower()}' not in data:
        return []
    trace = raw[:, ci]
    baseline = _trace_matrix(data, 'baseline_traces')
    if baseline.shape == raw.shape:
        baseline = baseline[:, ci]
    else:
        fs = float(np.asarray(data.get('fs', 1000.)).ravel()[0])
        cap = max(5, min(len(trace)//2, 5000))
        window = max(5, min(int(config['baseline_window_ms']*fs/1000), cap))
        baseline = median_filter(trace, size=window)
    fs = float(np.asarray(data.get('fs', 1000.)).ravel()[0])
    time_ms = np.asarray(data.get('time_ms', []), dtype=float).ravel()
    origin = time_ms[0] if len(time_ms) == len(trace) else 0.
    peaks = {}
    for st in ('SS', 'CS'):
        banks = _cell_arrays(data.get(f'spike_times_{st.lower()}', []), raw.shape[1])
        times = banks[ci] if ci < len(banks) else np.array([])
        indices = np.full(len(times), -1, dtype=int)
        finite = np.isfinite(times)
        indices[finite] = np.rint((times[finite]-origin)*fs/1000).astype(int)
        peaks[st] = indices
    exclusion = _trace_matrix(data, f'{spike_type.lower()}_exclusion_mask')
    mask = exclusion[:, ci].astype(bool) if exclusion.shape == raw.shape else None
    return masked_event_snrs((-1 if negative else 1)*(trace-baseline), peaks['SS'], peaks['CS'],
                             spike_type, fs, comparison_snr_policy(config), exclusion=mask)


def event_extractor(config, sensor):
    """Extract saved/legacy events and optionally report every source cell/type.

    Missing fields or shorter legacy banks may be recomputed from saved spike
    times and raw traces. Present NaNs remain NaNs (e.g. uncertain saved widths).
    Empty spike banks are never redetected or substituted with zero amplitude.
    """
    negative = sensor['polarity'] == 'negative'
    sign = -1. if negative else 1.

    def fwhm_ms(wave, fs):
        wave = np.asarray(wave, dtype=float)
        if wave.size < 5 or not np.all(np.isfinite(wave)):
            return np.nan
        peak = int(np.argmax(wave))
        baseline = np.median(wave[:max(3, min(peak, int(.1*wave.size)))]) if peak > 0 else 0.
        centered = wave - baseline
        if centered[peak] <= 0:
            return np.nan
        widths = peak_widths(centered, [peak], rel_height=.5)[0]
        return float(widths[0]*1000/fs) if widths.size and widths[0] > 0 else np.nan

    def recompute(data, ci, spike_type, times, fs):
        raw = _raw_matrix(data)
        if not raw.size or ci >= raw.shape[1]:
            return {}, []
        trace = raw[:, ci]
        baseline = _trace_matrix(data, 'baseline_traces')
        if baseline.shape == raw.shape:
            baseline = baseline[:, ci]
        else:
            cap = max(5, min(len(trace)//2, 5000))
            window = max(5, min(int(config['baseline_window_ms']*fs/1000), cap))
            baseline = median_filter(trace, size=window)
        corrected = sign*(trace-baseline)
        detection = _trace_matrix(data, f'{spike_type.lower()}_traces')
        width_trace = detection[:, ci] if detection.shape == raw.shape else corrected
        half = max(2, int(round(config['waveform_windows_ms'][spike_type]*fs/2000)))
        time_ms = np.asarray(data.get('time_ms', []), dtype=float).ravel()
        # Current exports preserve acquisition time origin, rather than zero.
        origin = time_ms[0] if time_ms.size == len(trace) else 0.
        metrics, waves = {}, []
        snrs = recompute_cell_snrs(data, ci, spike_type, config, negative)
        for j, timestamp in enumerate(times):
            if not np.isfinite(timestamp):
                continue
            peak = int(round((timestamp-origin)*fs/1000))
            if peak-half < 0 or peak+half+1 > len(trace):
                continue
            local_half = max(2, half//3)
            start, stop = max(0, peak-local_half), min(len(trace), peak+local_half)
            local = trace[start:stop]
            if not np.all(np.isfinite(local)):
                continue
            refined = start + (np.argmin(local) if negative else np.argmax(local))
            f0 = baseline[refined]
            amplitude = sign*100*(trace[refined]-f0)/abs(f0) if abs(f0) > 1e-12 else np.nan
            raw_wave = trace[peak-half:peak+half+1]
            base_wave = baseline[peak-half:peak+half+1]
            denom = np.where(abs(base_wave) > 1e-12, abs(base_wave), np.nan)
            wave = sign*100*(raw_wave-base_wave)/denom
            snr = snrs[j]['snr'] if j < len(snrs) else np.nan
            metrics[j] = {'minus_dff_percent': amplitude, 'snr': snr,
                          'fwhm_ms': fwhm_ms(width_trace[peak-half:peak+half+1], fs)}
            waves.append(wave)
        return metrics, waves

    def cell_waves(data, key, ci, n_cells):
        if key not in data:
            return []
        bank = np.asarray(data[key], dtype=object)
        if n_cells == 1 and bank.ndim == 2 and bank.dtype == object and all(np.isscalar(x) for x in bank.ravel()):
            values = bank  # legacy (event, sample) array without a cell dimension
        else:
            values = bank[ci] if bank.ndim and ci < len(bank) else []
        values = np.asarray(values, dtype=object)
        if values.ndim == 1 and values.size and all(np.isscalar(x) for x in values):
            values = [values]
        out = []
        for value in values:
            wave = np.asarray(value, dtype=float).ravel()
            if wave.size > 3 and np.all(np.isfinite(wave)):
                out.append(wave)
        return out

    def collect_group(folder, group_name, inventory=None):
        rows, waves = [], []
        files = find_analyzed_files(folder, recursive=config.get('recursive_file_search', False))
        if not files:
            raise FileNotFoundError(f'No final *_analyzed.npz files found in {folder}')
        for path in files:
            with np.load(path, allow_pickle=True) as archive:
                data = {k: archive[k] for k in archive.files}
            saved_polarity = saved_negative_going(data)
            if saved_polarity is not None and saved_polarity != negative:
                raise ValueError(f'{path}: saved detection polarity disagrees with sensor polarity; rerun Spike Detector with the correct polarity.')
            fs = float(np.asarray(data.get('fs', 1000.)).ravel()[0])
            if not np.isfinite(fs) or fs <= 0:
                raise ValueError(f'{path}: invalid sampling rate {fs}.')
            n_cells = _cell_count(data)
            names = np.asarray(data.get('cell_names', []), dtype=str).ravel()
            for st in config['spike_types']:
                suffix = st.lower()
                spike_key = f'spike_times_{suffix}'
                times_bank = _cell_arrays(data.get(spike_key, []), n_cells)
                keys = {'minus_dff_percent': f'event_minus_dff_percent_{suffix}',
                        'snr': f'event_snr_{suffix}', 'fwhm_ms': f'event_fwhm_{suffix}'}
                banks = {metric: _cell_arrays(data.get(key, []), n_cells) for metric, key in keys.items()}
                wave_key = f'event_waveforms_minus_dff_percent_{suffix}'
                for ci in range(n_cells):
                    times = times_bank[ci] if ci < len(times_bank) else np.array([])
                    saved = {metric: bank[ci] if ci < len(bank) else np.array([]) for metric, bank in banks.items()}
                    n = max(len(times), *(len(a) for a in saved.values()))
                    source_waves = cell_waves(data, wave_key, ci, n_cells)
                    missing = any(len(a) < n for a in saved.values())
                    fallback, fallback_waves = recompute(data, ci, st, times, fs) if missing or not source_waves else ({}, [])
                    if not source_waves:
                        source_waves = fallback_waves
                    name = str(names[ci]) if ci < len(names) else f'cell_{ci+1}'
                    cell_rows = []
                    recalculate_snr = config.get('snr_source', 'saved') == 'recompute'
                    snrs = recompute_cell_snrs(data, ci, st, config, negative) if recalculate_snr else []
                    for j in range(n):
                        values, sources = {}, set()
                        for metric, array in saved.items():
                            if j < len(array):
                                values[metric] = array[j]  # preserve explicitly saved NaNs
                                sources.add('saved')
                            else:
                                values[metric] = fallback.get(j, {}).get(metric, np.nan)
                                if j in fallback:
                                    sources.add('fallback')
                        saved_snr = saved['snr'][j] if j < len(saved['snr']) else np.nan
                        diagnostics = {}
                        if recalculate_snr:
                            diagnostics = snrs[j] if j < len(snrs) else dict(snr=np.nan, snr_status='missing_trace_or_event_times')
                            values['snr'] = diagnostics['snr']
                        source = ('saved_plus_fallback' if len(sources) > 1 else
                                  'saved_spike_detector' if 'saved' in sources else
                                  'fallback_recomputed' if 'fallback' in sources else 'unavailable')
                        cell_rows.append(dict(group=group_name, file=path.name, file_path=str(path),
                                              cell=ci, cell_name=name, spike_type=st, event_index=j,
                                              metric_source=source, saved_snr=saved_snr,
                                              snr_source='recomputed_shared_policy' if recalculate_snr else 'saved_or_fallback',
                                              **{k: v for k, v in diagnostics.items() if k != 'snr'}, **values))
                    rows.extend(cell_rows)
                    waves.extend(dict(group=group_name, spike_type=st, cell=ci, cell_name=name,
                                      file_path=str(path), waveform=w, sampling_rate_hz=fs,
                                      peak_index=len(w)//2,
                                      metric_source='saved_spike_detector' if wave_key in data else 'fallback_recomputed')
                                 for w in source_waves)
                    valid = {metric: sum(np.isfinite(r[metric]) for r in cell_rows) for metric in keys}
                    n_detected = int(np.isfinite(times).sum())
                    if n == 0:
                        status = 'no_detected_events' if spike_key in data and ci < len(times_bank) else 'missing_spike_times'
                        reason = 'Saved detection contains zero events; no amplitude/SNR/FWHM exists.' if status == 'no_detected_events' else 'No spike times or event metrics were exported for this cell/type.'
                    elif not any(valid.values()):
                        status = 'no_valid_metrics'
                        reason = 'Events exist, but metrics are unavailable/nonfinite or full windows lie outside the trace.'
                    elif missing:
                        status = 'compatibility_recomputed' if fallback else 'partial_saved_metrics'
                        reason = 'Missing/short saved banks were recomputed from existing event times.' if fallback else 'Incomplete saved metrics; raw traces/event windows unavailable for recomputation.'
                    else:
                        status, reason = 'ok', ''
                    if inventory is not None:
                        inventory.append(dict(group=group_name, experiment=str(Path(folder).resolve()),
                            file=path.name, file_path=str(path), cell=ci, cell_name=name, spike_type=st,
                            n_cells_in_file=n_cells, n_detected_events=n_detected, n_event_rows=n,
                            n_valid_amplitude=valid['minus_dff_percent'], n_valid_snr=valid['snr'],
                            n_valid_fwhm=valid['fwhm_ms'], n_waveforms=len(source_waves),
                            snr_source='recomputed_shared_policy' if recalculate_snr else 'saved_or_fallback',
                            n_unavailable_snr=n-valid['snr'], status=status, reason=reason))
        return rows, waves

    return collect_group


def comparison_config(settings):
    """Validate comparison options without changing another notebook's inputs."""
    config = settings['comparison']
    sensors = [s for s in config['sensors'] if s.get('enabled', True)]
    names = [s['name'] for s in sensors]
    if len(set(names)) != len(names):
        raise ValueError('Comparison sensor names must be unique.')
    for sensor in sensors:
        if sensor['polarity'] not in {'negative', 'positive'}:
            raise ValueError(f"{sensor['name']}: polarity must be negative or positive.")
        if not isinstance(sensor['folders'], list):
            raise ValueError('Sensor folders must be a list.')
    for option, allowed in [('datapoint_level', {'recording_cell', 'experiment', 'event'}),
                            ('plot_style', {'bar_scatter', 'box', 'violin'}),
                            ('p_value_test', {'bootstrap', 'ttest', 'mannwhitney'})]:
        if config[option] not in allowed:
            raise ValueError(f'Invalid comparison.{option}.')
    bootstrap = config['bootstrap']
    if bootstrap['unit'] not in {'recording_cell', 'experiment'}:
        raise ValueError('Bootstrap unit must be recording_cell or experiment; events are not independent replicates.')
    if bootstrap['direction'] not in {'two-sided', 'auto', 'greater', 'less'}:
        raise ValueError('Bootstrap direction must be two-sided, auto, greater or less.')
    if bootstrap['report'] not in {'p_raw', 'p_two_sided', 'p_one_sided', 'p_selection_adjusted', 'p_holm'}:
        raise ValueError('Invalid bootstrap report column.')
    if bootstrap['direction'] == 'two-sided' and bootstrap['report'] in {'p_one_sided', 'p_selection_adjusted'}:
        raise ValueError('Two-sided bootstrap report must be p_two_sided, p_raw or p_holm.')
    if bootstrap['direction'] != 'two-sided' and bootstrap['report'] == 'p_two_sided':
        raise ValueError('Set bootstrap direction to two-sided to report p_two_sided.')
    count = bootstrap['n_resamples']
    if not isinstance(count, int) or isinstance(count, bool) or count < 100:
        raise ValueError('Bootstrap n_resamples must be an integer >=100.')
    if not config['spike_types'] or any(s not in {'SS', 'CS'} for s in config['spike_types']):
        raise ValueError('Comparison spike_types must contain SS and/or CS.')
    for key in ('baseline_window_ms', 'dot_size'):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'comparison.{key} must be finite and positive.')
    if config.get('snr_source', 'saved') not in {'saved', 'recompute'}:
        raise ValueError('snr_source must be saved or recompute.')
    comparison_snr_policy(config)
    for st in config['spike_types']:
        scale = config.get('waveform_y_scale', {'SS': 10., 'CS': 20.}).get(st, 'auto')
        if scale != 'auto':
            upper = float(scale)
            lower = float(config.get('waveform_y_min', {'SS': -1.25, 'CS': -5.}).get(st, -upper/4))
            if not np.isfinite(upper) or upper <= 0 or not np.isfinite(lower) or lower >= upper:
                raise ValueError(f'waveform_y_scale[{st}] must be auto or a positive upper limit above waveform_y_min.')
    for st in config['spike_types']:
        window = config['waveform_windows_ms'][st]
        if not np.isfinite(window) or window <= 0:
            raise ValueError(f'Invalid measurement window for {st}.')
    return config


def collect_sensors(config, *, return_inventory=False):
    """Load any number of configured sensors with full session/experiment identity."""
    rows, waves, active, inventory = [], [], [], []
    used_folders = set()
    for sensor in config['sensors']:
        if not sensor.get('enabled', True):
            continue
        if not sensor['folders']:
            print(f"Skipped {sensor['name']}: no folders configured in the notebook settings.")
            continue
        extract = event_extractor(config, sensor)
        for folder in sensor['folders']:
            folder = Path(folder).expanduser().resolve()
            if folder in used_folders:
                raise ValueError(f'{folder}: an input folder is assigned more than once.')
            used_folders.add(folder)
            r, w = extract(folder, sensor['name'], inventory=inventory)
            for row in r:
                row.update(experiment=str(folder), polarity=sensor['polarity'])
            rows.extend(r)
            waves.extend(w)
        active.append(sensor)
    if len(active) < 2:
        raise ValueError('Configure folders for at least two enabled sensors in the notebook settings (COMPARE["sensors"]).')
    columns = ['group', 'experiment', 'file', 'file_path', 'cell', 'cell_name', 'spike_type',
               'event_index', 'metric_source', 'polarity', 'minus_dff_percent', 'snr', 'fwhm_ms',
               'saved_snr', 'snr_source', 'snr_baseline', 'snr_amplitude', 'snr_sigma',
               'snr_baseline_n', 'snr_noise_n', 'snr_noise_source', 'snr_status']
    events = pd.DataFrame(rows, columns=columns)
    result = (events, waves, active)
    return (*result, pd.DataFrame(inventory)) if return_inventory else result


def loading_summary(inventory):
    """Separate file/cell loading counts from finite metric inclusion counts."""
    out = []
    for (group, st), rows in inventory.groupby(['group', 'spike_type'], sort=False):
        out.append(dict(group=group, spike_type=st, analyzed_files=rows.file_path.nunique(),
                        loaded_trace_cells=len(rows),
                        cells_with_detected_events=int((rows.n_detected_events > 0).sum()),
                        cells_with_amplitude=int((rows.n_valid_amplitude > 0).sum()),
                        cells_with_snr=int((rows.n_valid_snr > 0).sum()),
                        cells_with_fwhm=int((rows.n_valid_fwhm > 0).sum()),
                        cells_without_detected_events=int((rows.status == 'no_detected_events').sum())))
    return pd.DataFrame(out)


def metric_datapoints(events, level='recording_cell'):
    """Pool events into recording-cell means, optionally experiment means.

    Experiment means weight recording-cell means equally, avoiding event-count
    weighting. No ROI identity is assumed to match between different files.
    """
    columns = [m for m, _ in METRICS]
    if level == 'event':
        return events.copy()
    cells = events.groupby(['group', 'spike_type', 'experiment', 'file_path', 'cell'],
                           as_index=False)[columns].mean()
    if level == 'recording_cell':
        return cells
    if level == 'experiment':
        return cells.groupby(['group', 'spike_type', 'experiment'], as_index=False)[columns].mean()
    raise ValueError('Unknown datapoint level.')


def _finite(values):
    array = np.asarray(values, dtype=float).ravel()
    return array[np.isfinite(array)]


def mean_difference_bootstrap(a, b, *, direction='two-sided', n_resamples=100000, seed=19021):
    """Independent mean-difference bootstrap under the equal-means null.

    Group residuals are resampled separately, preserving unequal variances.
    The statistic is mean(b)-mean(a). Two-sided tests count null differences
    whose absolute values are at least the absolute observed difference.
    Positive/negative observations select greater/less in legacy auto mode.
    Auto selection is exploratory; doubling the selected tail bounds the error
    from choosing between two directions. p_raw is the P before multiplicity
    correction (including direction-selection correction in auto mode).
    Percentile CIs describe the original signed mean difference, not the null.
    """
    if direction not in {'two-sided', 'auto', 'greater', 'less'}:
        raise ValueError('Unknown bootstrap direction.')
    if not isinstance(n_resamples, int) or isinstance(n_resamples, bool) or n_resamples < 100:
        raise ValueError('n_resamples must be an integer >=100.')
    a, b = _finite(a), _finite(b)
    effect = float(b.mean() - a.mean()) if a.size and b.size else np.nan
    alternative = ('greater' if effect >= 0 else 'less') if direction == 'auto' else direction
    result = dict(n_a=a.size, n_b=b.size, mean_a=a.mean() if a.size else np.nan,
                  mean_b=b.mean() if b.size else np.nan, difference_b_minus_a=effect,
                  alternative=alternative, direction_mode=direction,
                  p_raw=np.nan, p_two_sided=np.nan,
                  p_one_sided=np.nan, p_selection_adjusted=np.nan,
                  ci_low=np.nan, ci_high=np.nan, n_resamples=n_resamples, seed=seed,
                  status='insufficient independent units')
    if min(a.size, b.size) < 2:
        return result
    if np.var(a) + np.var(b) == 0:
        result['status'] = 'no within-group variation'
        return result
    rng = np.random.default_rng(seed)
    centered_a, centered_b = a - a.mean(), b - b.mean()
    null = np.empty(n_resamples)
    # Bound memory for large independent-unit counts.
    chunk = max(1, min(2048, 1000000 // max(a.size, b.size)))
    for start in range(0, n_resamples, chunk):
        count = min(chunk, n_resamples - start)
        null[start:start + count] = (
            centered_b[rng.integers(0, b.size, (count, b.size))].mean(axis=1)
            - centered_a[rng.integers(0, a.size, (count, a.size))].mean(axis=1))
    extreme = np.count_nonzero(np.abs(null) >= abs(effect))
    p_two_sided = (extreme + 1.0) / (n_resamples + 1.0)
    p_one_sided, p_selection_adjusted = np.nan, np.nan
    if direction != 'two-sided':
        extreme = np.count_nonzero(null >= effect if alternative == 'greater' else null <= effect)
        p_one_sided = (extreme + 1.0) / (n_resamples + 1.0)
        p_selection_adjusted = min(1.0, 2*p_one_sided) if direction == 'auto' else p_one_sided
    p_raw = p_two_sided if direction == 'two-sided' else p_selection_adjusted
    low, high = np.quantile(null + effect, [0.025, 0.975])
    result.update(p_raw=p_raw, p_two_sided=p_two_sided,
                  p_one_sided=p_one_sided, p_selection_adjusted=p_selection_adjusted,
                  ci_low=float(low), ci_high=float(high), status='ok')
    return result


def one_sided_bootstrap(a, b, *, direction='auto', n_resamples=100000, seed=19021):
    """Compatibility API for the earlier directional bootstrap analyses."""
    if direction not in {'auto', 'greater', 'less'}:
        raise ValueError('One-sided bootstrap direction must be auto, greater or less.')
    return mean_difference_bootstrap(a, b, direction=direction,
                                     n_resamples=n_resamples, seed=seed)


def comparison_pairs(sensors, pairs='all'):
    names = [s['name'] for s in sensors]
    if pairs == 'all':
        return list(combinations(names, 2))
    out = [tuple(pair) for pair in pairs]
    if any(len(p) != 2 or p[0] == p[1] or any(g not in names for g in p) for p in out):
        raise ValueError('Bootstrap pairs must name two loaded, distinct sensors.')
    if not out or len({frozenset(p) for p in out}) != len(out):
        raise ValueError('Bootstrap pairs must be nonempty and unique.')
    return out


def bootstrap_comparisons(events, sensors, config):
    bootstrap = config['bootstrap']
    points = metric_datapoints(events, bootstrap['unit'])
    rows = []
    rng = np.random.default_rng(bootstrap['seed'])
    for a, b in comparison_pairs(sensors, bootstrap['pairs']):
        for st in config['spike_types']:
            sub = points[points.spike_type == st]
            for metric, _ in METRICS:
                result = mean_difference_bootstrap(sub.loc[sub.group == a, metric],
                                                   sub.loc[sub.group == b, metric],
                                                   direction=bootstrap['direction'],
                                                   n_resamples=bootstrap['n_resamples'],
                                                   seed=int(rng.integers(0, 2**32)))
                relation = {'greater': '>', 'less': '<', 'two-sided': '≠'}[result['alternative']]
                rows.append(dict(group_a=a, group_b=b, spike_type=st, metric=metric,
                                 hypothesis=f'{b} {relation} {a}', unit=bootstrap['unit'], **result))
    table = pd.DataFrame(rows)
    table['p_holm'] = np.nan
    valid = table.p_raw.notna()
    index = table.loc[valid].sort_values('p_raw').index
    p = table.loc[index, 'p_raw'].to_numpy()
    if p.size:
        # Include unavailable planned tests in the family size conservatively.
        corrected = np.minimum(1, np.maximum.accumulate((len(table) - np.arange(p.size)) * p))
        table.loc[index, 'p_holm'] = corrected
    table['p_display'] = table[bootstrap['report']]
    table['display_statistic'] = bootstrap['report']
    return table, points


def rank_sum_comparisons(events, sensors, config):
    """Unpaired Wilcoxon rank-sum sensitivity check, never invented pairs."""
    options = config['rank_sum']
    if options['unit'] not in {'recording_cell', 'experiment'}:
        raise ValueError('Rank-sum unit must be recording_cell or experiment.')
    if options['method'] not in {'auto', 'exact', 'asymptotic'}:
        raise ValueError('Invalid rank-sum method.')
    if options['report'] not in {'p_raw', 'p_holm'}:
        raise ValueError('Rank-sum report must be p_raw or p_holm.')
    points = metric_datapoints(events, options['unit'])
    rows = []
    for a, b in comparison_pairs(sensors, options['pairs']):
        for st in config['spike_types']:
            sub = points[points.spike_type == st]
            for metric, _ in METRICS:
                va, vb = (_finite(sub.loc[sub.group == group, metric]) for group in (a, b))
                ties = np.unique(np.r_[va, vb]).size < va.size + vb.size
                method = options['method']
                if method == 'auto':
                    method = 'exact' if min(va.size, vb.size) <= 8 and not ties else 'asymptotic'
                if method == 'exact' and ties:
                    raise ValueError('Exact rank-sum calculation does not correct for ties; use auto or asymptotic.')
                u, p = np.nan, np.nan
                status = 'insufficient independent units'
                if min(va.size, vb.size) >= 2:
                    test = stats.mannwhitneyu(va, vb, alternative='two-sided', method=method,
                                              use_continuity=options['use_continuity'])
                    u, p, status = float(test.statistic), float(test.pvalue), 'ok'
                rows.append(dict(group_a=a, group_b=b, spike_type=st, metric=metric,
                                 test_name='Wilcoxon rank-sum (Mann–Whitney U)',
                                 alternative='two-sided', unit=options['unit'], n_a=va.size, n_b=vb.size,
                                 u_a=u, p_raw=p, method_used=method, ties=ties,
                                 use_continuity=bool(options['use_continuity']) if method == 'asymptotic' else False,
                                 status=status))
    table = pd.DataFrame(rows)
    table['p_holm'] = np.nan
    order = table.loc[table.p_raw.notna()].sort_values('p_raw').index
    p = table.loc[order, 'p_raw'].to_numpy()
    if p.size:
        table.loc[order, 'p_holm'] = np.minimum(1, np.maximum.accumulate(
            (len(table)-np.arange(p.size))*p))
    table['p_display'] = table[options['report']]
    table['display_statistic'] = options['report']
    return table, points


def probability_text(p):
    return 'P = n/a' if not np.isfinite(p) else ('P < 0.0001' if p < 1e-4 else f'P = {p:.4f}')


def style_axes(ax, config=None):
    config = config or {}
    ax.spines['top'].set_visible(plt.rcParams['axes.spines.top'])
    ax.spines['right'].set_visible(plt.rcParams['axes.spines.right'])
    ax.tick_params(direction='out', length=plt.rcParams['xtick.major.size'],
                   width=config.get('tick_line_width', plt.rcParams['axes.linewidth']), bottom=True, left=True)


def plot_metric(ax, data, metric, ylabel, sensors, config, annotations=(), style=None):
    """Mean bars and dots, with optional SEM and fixed panel geometry."""
    vals = [_finite(data.loc[data.group == s['name'], metric]) for s in sensors]
    x = np.arange(len(sensors))
    colors = [s['color'] for s in sensors]
    means = [v.mean() if v.size else np.nan for v in vals]
    show_sem = config.get('metric_show_sem', True)
    sems = [stats.sem(v) if show_sem and v.size > 1 else 0 for v in vals]
    style = style or config['plot_style']
    if style == 'box':
        boxes = ax.boxplot(vals, positions=x, widths=.55, patch_artist=True, showfliers=False)
        for patch, color in zip(boxes['boxes'], colors):
            patch.set_facecolor(color)
    elif style == 'violin':
        for i, (v, color) in enumerate(zip(vals, colors)):
            if v.size > 1 and np.ptp(v) > 0:
                violin = ax.violinplot([v], positions=[i], widths=.55, showmeans=True, showextrema=False)
                for body in violin['bodies']:
                    body.set_facecolor(color)
                    body.set_edgecolor('none')
    else:
        ax.bar(x, means, yerr=sems if show_sem else None, color=colors, width=config.get('metric_bar_width', .55),
               capsize=3, zorder=1,
               error_kw={'elinewidth': config.get('metric_error_line_width', 1.6),
                         'capthick': config.get('metric_error_line_width', 1.6)})
    rng = np.random.default_rng(1)
    for i, v in enumerate(vals):
        ax.scatter(i + rng.uniform(-.09, .09, v.size), v, s=config['dot_size'],
                   color='black', linewidth=0, zorder=3)
    ax.set_xticks(x, [s['name'] for s in sensors])
    for tick, color in zip(ax.get_xticklabels(), colors):
        tick.set_color(color)
        tick.set_fontweight('bold' if config.get('sensor_labels_bold', True) else 'normal')
    if metric == 'minus_dff_percent':
        polarities = {s['polarity'] for s in sensors}
        ylabel = '-dF/F (%)' if polarities == {'negative'} else ('dF/F (%)' if polarities == {'positive'} else ylabel)
    ax.set_ylabel(ylabel)
    style_axes(ax, config)
    extrema = np.concatenate([v for v in vals if v.size]) if any(v.size for v in vals) else np.array([1.])
    top = max(1e-6, np.max(extrema), max((m + e for m, e in zip(means, sems) if np.isfinite(m)), default=0))
    bottom = min(0, np.min(extrema) * 1.1)
    span = top - bottom
    # Keep data limits independent of statistical annotations.
    ax.set_ylim(bottom, top + span * config.get('metric_axis_headroom', .30))
    ax.set_xlim(-.55, len(sensors) - .45)
    if annotations:
        position = config.get('metric_annotation_position', 'auto')
        inside = position == 'inside' or (position == 'auto' and len(annotations) == 1)
        ax.text(.5, .94 if inside else 1.04, '\n'.join(annotations), transform=ax.transAxes,
                ha='center', va='top' if inside else 'bottom', fontsize=plt.rcParams['xtick.labelsize'],
                linespacing=1.3, clip_on=False)


def metric_figure(points, sensors, config, *, results=None):
    """Reference layout: SS/CS rows and amplitude/SNR/FWHM columns."""
    if results is None and config['p_value_test'] == 'bootstrap':
        raise ValueError('Bootstrap figures require precomputed bootstrap results.')
    annotation_lines = 1 if results is not None else len(list(combinations(sensors, 2)))
    fig, axes = plt.subplots(len(config['spike_types']), 3,
                             figsize=(max(6., 2.7*len(sensors)),
                                      (2.15 + (.19*annotation_lines if annotation_lines > 1 else 0))*len(config['spike_types'])),
                             squeeze=False, layout='constrained')
    for row, st in enumerate(config['spike_types']):
        sub = points[points.spike_type == st]
        for col, (metric, ylabel) in enumerate(METRICS):
            if results is not None:
                test = results[(results.spike_type == st) & (results.metric == metric)].iloc[0]
                annotations = [probability_text(test.p_display)]
            else:
                annotations = []
                for a, b in combinations(sensors, 2):
                    va, vb = (_finite(sub.loc[sub.group == s['name'], metric]) for s in (a, b))
                    p = np.nan
                    if min(len(va), len(vb)) >= 2:
                        p = (stats.ttest_ind(va, vb, equal_var=False).pvalue if config['p_value_test'] == 'ttest'
                             else stats.mannwhitneyu(va, vb, alternative='two-sided').pvalue)
                    prefix = f"{a['name']}/{b['name']}: " if len(sensors) > 2 else ''
                    annotations.append(prefix + probability_text(p))
            axes[row, col].set_box_aspect(config.get('metric_panel_box_aspect', 1.5))
            plot_metric(axes[row, col], sub, metric, ylabel, sensors, config, annotations,
                        style='bar_scatter' if results is not None else None)
        axes[row, 0].text(-.60, .5, st, transform=axes[row, 0].transAxes,
                          ha='right', va='center', fontsize=plt.rcParams['figure.titlesize'], fontweight='bold', rotation=90)
    if results is not None:
        if 'test_name' in results.columns:
            label = 'Holm-adjusted P' if config['rank_sum']['report'] == 'p_holm' else 'unadjusted P'
            fig.supxlabel(f"Two-sided Wilcoxon rank-sum (Mann–Whitney U); {label}; unit: {config['rank_sum']['unit']}", fontsize=8)
        else:
            automatic = config['bootstrap']['direction'] == 'auto'
            two_sided = config['bootstrap']['direction'] == 'two-sided'
            label = {'p_raw': 'raw two-sided P' if two_sided else ('direction-selection-adjusted P' if automatic else 'raw one-sided P'),
                     'p_two_sided': 'raw two-sided P',
                     'p_one_sided': 'raw one-sided P',
                     'p_selection_adjusted': 'direction-selection-adjusted P' if automatic else 'one-sided P',
                     'p_holm': 'direction-selection + Holm-adjusted P' if automatic else 'Holm-adjusted P'}[config['bootstrap']['report']]
            hypothesis = results.hypothesis.iloc[0]
            mode = (f'two-sided ({hypothesis})' if two_sided else
                    ('auto direction (exploratory)' if automatic else f'fixed direction ({hypothesis})'))
            # A layout-managed footer reserves space without changing data limits.
            fig.supxlabel(f"Bootstrap: {mode}; {label}; unit: {config['bootstrap']['unit']}", fontsize=8)
    return fig


def waveform_figure(waves, sensors, config):
    panel_size = float(config.get('waveform_panel_size_in', 3.0))
    line_width = float(config.get('waveform_line_width', 1.75))
    fig, axes = plt.subplots(len(config['spike_types']), 1,
                             figsize=(panel_size + 2.6, (panel_size + .65)*len(config['spike_types'])),
                             squeeze=False, constrained_layout=True)
    for row, (ax, st) in enumerate(zip(axes[:, 0], config['spike_types'])):
        for sensor in sensors:
            records = [w for w in waves if w['group'] == sensor['name'] and w['spike_type'] == st
                       and np.asarray(w['waveform']).size > 3
                       and np.all(np.isfinite(w['waveform']))]
            if not records:
                continue
            # The configured window is a display crop, not the source duration.
            # GUI exports can have different SS/CS windows and sampling rates.
            window = config['waveform_windows_ms'][st]
            x = np.linspace(-window/2, window/2, 301)
            interpolated = []
            for record in records:
                w = np.asarray(record['waveform'], dtype=float)
                rate = record.get('sampling_rate_hz')
                if rate is not None and np.isfinite(rate) and rate > 0:
                    times = (np.arange(w.size)-record.get('peak_index', w.size//2))*1000/rate
                else:
                    # Compatibility for externally constructed, untimed waveforms.
                    times = np.linspace(-window/2, window/2, w.size)
                interpolated.append(np.interp(x, times, w, left=np.nan, right=np.nan))
            stack = np.vstack(interpolated)
            supported = np.any(np.isfinite(stack), axis=0)
            x, stack = x[supported], stack[:, supported]
            mean = np.nanmean(stack, axis=0)
            ax.plot(x, mean, color=sensor['color'], lw=line_width, label=f"{sensor['name']} (n={len(records)})")
            if config.get('waveform_show_sem', True):
                sem = stats.sem(stack, axis=0, nan_policy='omit') if len(records) > 1 else np.zeros_like(mean)
                ax.fill_between(x, mean-sem, mean+sem, color=sensor['color'],
                                alpha=config.get('waveform_sem_alpha', .25), linewidth=0)
        polarities = {s['polarity'] for s in sensors}
        ylabel = '-dF/F (%)' if polarities == {'negative'} else ('dF/F (%)' if polarities == {'positive'} else 'Polarity-aligned dF/F (%)')
        ax.set(xlabel='Time (ms)', ylabel=ylabel, title='Spike waveform' if row == 0 else '')
        ax.set_box_aspect(1)
        window = config['waveform_windows_ms'][st]
        ax.set_xlim(-window*.55, window*.55)
        ax.set_xticks(config.get('waveform_x_ticks_ms', [-10., 0., 10.]))
        scale = config.get('waveform_y_scale', {'SS': 10., 'CS': 20.}).get(st, 'auto')
        if scale != 'auto':
            ymax = float(scale)
            ymin = float(config.get('waveform_y_min', {'SS': -1.25, 'CS': -5.}).get(st, -ymax/4))
            ax.set_ylim(ymin, ymax)
            ax.yaxis.set_major_locator(MultipleLocator(ymax/4))
            if st == 'SS':
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        if st == 'CS':
            # Keep rounded 5-percentage-point ticks for every fixed/auto scale.
            ax.yaxis.set_major_locator(MultipleLocator(5.0))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        style_axes(ax, config)
        ax.text(-.58, .5, st, transform=ax.transAxes, ha='right', va='center',
                fontsize=plt.rcParams['figure.titlesize'], fontweight='bold', rotation=90)
        if ax.lines:
            legend = ax.legend(loc='upper left', bbox_to_anchor=(1.04, 1.0), borderaxespad=0,
                               frameon=False, fontsize=plt.rcParams['legend.fontsize'])
            for handle in legend.get_lines():
                handle.set_linewidth(config.get('waveform_legend_line_width', 4.0))
                handle.set_solid_capstyle('butt')
    return fig


def save_comparison_figure(fig, output_dir, name, settings):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('svg', 'png'):
        if settings['plotting'].get(f'save_{ext}', True):
            fig.savefig(output_dir / f'{name}.{ext}', dpi=settings['plotting']['export_dpi'], bbox_inches='tight')
