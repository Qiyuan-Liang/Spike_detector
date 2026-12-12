"""Directed spike-triggered PC rates, retaining native-frame observation exposure."""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io import group_sessions_by_experiment
from .plotting import style_xy_axes


def _roi_index(names, role):
    exact = [i for i, name in enumerate(names) if str(name).casefold() == str(role).casefold()]
    matches = exact or [i for i, name in enumerate(names)
                        if str(name).split('_')[0].casefold() == str(role).casefold()]
    if len(matches) != 1:
        raise ValueError(f"ROI {role!r} must identify one saved channel; available: {names}")
    return matches[0]


def _sample_indices(time, spikes):
    right = np.clip(np.searchsorted(time, spikes), 0, len(time)-1)
    left = np.maximum(right-1, 0)
    return np.where(abs(time[left]-spikes) <= abs(time[right]-spikes), left, right)


def _observed_spikes(session, cell, spike_type):
    time = np.asarray(session['time_ms'], dtype=float)
    mask = session.get(f'{spike_type}_exclusion_mask')
    valid = np.ones(len(time), dtype=bool) if mask is None else ~np.asarray(mask, dtype=bool)[:, cell]
    spikes = np.sort(np.asarray(session[f'spike_times_{spike_type}'][cell], dtype=float))
    spikes = spikes[np.isfinite(spikes) & (spikes >= time[0]) & (spikes <= time[-1])]
    # Associate each timestamp with its nearest native sample for saved masks.
    nearest = _sample_indices(time, spikes)
    return spikes[valid[nearest]], time[valid], mask is not None


def _frame_bin(requested_ms, dt_ms):
    if not np.isfinite(requested_ms) or requested_ms <= 0:
        raise ValueError('PETH bin width must be finite and positive')
    frames = max(1, int(round(requested_ms / dt_ms)))
    candidates = [n for n in (max(1, frames-1), frames, frames+1) if n % 2]
    # Odd frame counts put zero at a bin center and edges between native lags.
    return min(candidates, key=lambda n: (abs(n*dt_ms-requested_ms), n)) * dt_ms


def gc_pc_triggered_rates(sessions, settings, pc_roi='ROI1', gc_roi='ROI2'):
    """Return four conditional-rate PETHs per experiment plus an exposure audit.

    Trigger half-windows follow the GC trigger type's CCG window; requested bin
    widths follow the PC target type's CCG bin setting. Actual bins use an odd
    number of frames of the slowest session. Exact observed-frame denominators
    also handle mixed native clocks, recording edges and detector mask gaps.
    Repeated trigger windows may overlap; they are not independent trials.
    """
    output, audits, skipped = [], [], []
    for experiment in group_sessions_by_experiment(sessions):
        try:
            pc = _roi_index(experiment['cell_names'], pc_roi)
            gc = _roi_index(experiment['cell_names'], gc_roi)
            if pc == gc:
                raise ValueError('PC and GC roles must identify different ROIs')
        except ValueError as error:
            skipped.append({'experiment': experiment['experiment_name'], 'reason': str(error)})
            continue
        members = experiment['sessions']
        slow_dt = max(float(np.median(np.diff(s['time_ms']))) for s in members)
        for trigger_type, target_type in product(('ss', 'cs'), repeat=2):
            requested = float(settings['synchrony'][target_type]['ccg_bin_ms'])
            width = _frame_bin(requested, slow_dt)
            window = float(settings['synchrony'][trigger_type]['ccg_window_ms'])
            if not np.isfinite(window) or window <= 0:
                raise ValueError('PETH half-window must be finite and positive')
            half_bins = int(np.floor(window / width))
            centers = np.arange(-half_bins, half_bins+1) * width
            edges = np.r_[centers-width/2, centers[-1]+width/2]
            counts = np.zeros(len(centers), dtype=np.int64)
            exposure_s = np.zeros(len(centers))
            contributing = np.zeros(len(centers), dtype=np.int64)
            n_triggers = n_sessions = target_n = 0
            target_seconds = 0.0
            for session in members:
                triggers, _, trigger_mask = _observed_spikes(session, gc, trigger_type)
                target, target_clock, target_mask = _observed_spikes(session, pc, target_type)
                dt = float(np.median(np.diff(session['time_ms'])))
                target_n += len(target)
                target_seconds += len(target_clock)*dt/1000
                session_counts = np.zeros(len(centers), dtype=np.int64)
                session_exposure = np.zeros(len(centers))
                for start in range(0, len(triggers), 256):
                    boundaries = triggers[start:start+256, None] + edges[None, :]
                    n = np.diff(np.searchsorted(target, boundaries, side='left'), axis=1)
                    frames = np.diff(np.searchsorted(target_clock, boundaries, side='left'), axis=1)
                    session_counts += n.sum(axis=0)
                    session_exposure += frames.sum(axis=0)*dt/1000
                    contributing += (frames > 0).sum(axis=0)
                counts += session_counts
                exposure_s += session_exposure
                n_triggers += len(triggers)
                n_sessions += bool(len(triggers))
                audits.append(dict(experiment=experiment['experiment_name'],
                    experiment_folder=experiment['experiment_folder'],
                    session=session['session_name'], pc_cell=experiment['cell_names'][pc],
                    gc_cell=experiment['cell_names'][gc], trigger_type=trigger_type.upper(),
                    target_type=target_type.upper(), n_triggers=len(triggers),
                    n_target_spikes=len(target), target_observed_s=len(target_clock)*dt/1000,
                    trigger_mask_available=trigger_mask, target_mask_available=target_mask))
            rate = np.divide(counts, exposure_s, out=np.full(len(counts), np.nan), where=exposure_s > 0)
            baseline = target_n/target_seconds if target_seconds > 0 else np.nan
            for index, lag in enumerate(centers):
                output.append(dict(experiment=experiment['experiment_name'],
                    experiment_folder=experiment['experiment_folder'], pc_cell=experiment['cell_names'][pc],
                    gc_cell=experiment['cell_names'][gc], trigger_type=trigger_type.upper(),
                    target_type=target_type.upper(), lag_ms=lag,
                    bin_left_ms=edges[index], bin_right_ms=edges[index+1],
                    requested_bin_ms=requested, actual_bin_ms=width,
                    count=int(counts[index]), exposure_s=exposure_s[index],
                    contributing_triggers=int(contributing[index]), n_triggers=n_triggers,
                    n_sessions=n_sessions, rate_hz=rate[index], baseline_rate_hz=baseline))
    columns = ['experiment', 'experiment_folder', 'pc_cell', 'gc_cell', 'trigger_type',
               'target_type', 'lag_ms', 'bin_left_ms', 'bin_right_ms', 'requested_bin_ms',
               'actual_bin_ms', 'count', 'exposure_s', 'contributing_triggers',
               'n_triggers', 'n_sessions', 'rate_hz', 'baseline_rate_hz']
    return pd.DataFrame(output, columns=columns), pd.DataFrame(audits), skipped


def plot_gc_pc_triggered_rates(table, settings):
    """One experiment: GC SS/CS rows and PC SS/CS target columns."""
    if table.empty or table['experiment_folder'].nunique() != 1:
        raise ValueError('Select one nonempty experiment for each GC-PC figure')
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), sharex='row')
    fig.subplots_adjust(left=.10, right=.985, bottom=.14, top=.84, hspace=.65, wspace=.25)
    fig.patch.set_alpha(0)
    for row, trigger in enumerate(('SS', 'CS')):
        for column, target in enumerate(('SS', 'CS')):
            ax = axes[row, column]
            ax.patch.set_alpha(0)
            part = table[(table.trigger_type == trigger) & (table.target_type == target)].sort_values('lag_ms')
            first = part.iloc[0]
            color = settings['colors'][target.lower()]
            if first.n_triggers:
                ax.stairs(part.rate_hz, np.r_[part.bin_left_ms, part.bin_right_ms.iloc[-1]],
                          color=color, linewidth=1.5)
            else:
                ax.text(.5, .5, f'No GC {trigger} triggers', transform=ax.transAxes,
                        ha='center', va='center')
            ax.axvline(0, color='.25', ls='--', lw=.9)
            if np.isfinite(first.baseline_rate_hz):
                ax.axhline(first.baseline_rate_hz, color='.5', ls=':', lw=1)
            ax.set_title(f'GC {trigger}-triggered PC {target}\n'
                         f'{int(first.n_triggers)} events | {int(first.n_sessions)} sessions | '
                         f'{first.actual_bin_ms:.2f}-ms bins', fontsize=10)
            ax.set(xlabel=f'Lag from GC {trigger} (ms)', ylabel=f'PC {target} rate (Hz)',
                   xlim=(part.bin_left_ms.min(), part.bin_right_ms.max()), ylim=(0, None))
            style_xy_axes(ax)
    first = table.iloc[0]
    fig.suptitle(f"{first.experiment}: GC {first.gc_cell} to PC {first.pc_cell}", fontsize=13, y=.985)
    fig.text(.5, .015, 'Positive lag: PC event after GC event. Dotted: overall observed PC rate.\n'
             'Descriptive associations; GC SS/CS are saved detector labels.',
             ha='center', va='bottom', fontsize=8)
    return fig, axes


def _pc_ss_cv2(session, pc):
    """CV2 at middle spikes; no triplet may bridge an unavailable sample."""
    spikes, _, _ = _observed_spikes(session, pc, 'ss')
    if len(spikes) < 3:
        return np.array([]), np.array([]), np.array([]), np.array([])
    time = np.asarray(session['time_ms'])
    mask = session.get('ss_exclusion_mask')
    invalid = np.zeros(len(time), dtype=int) if mask is None else np.asarray(mask, bool)[:, pc]
    cumulative = np.r_[0, np.cumsum(invalid)]
    indices = _sample_indices(time, spikes)
    isi = np.diff(spikes)
    valid = ((isi[:-1] > 0) & (isi[1:] > 0)
             & ((cumulative[indices[2:]+1]-cumulative[indices[:-2]]) == 0))
    values = 2*abs(isi[1:]-isi[:-1]) / np.maximum(isi[1:]+isi[:-1], 1e-12)
    return spikes[:-2][valid], spikes[1:-1][valid], spikes[2:][valid], values[valid]


def gc_pc_ss_regularity(sessions, settings, pc_roi='ROI1', gc_roi='ROI2',
                       window_ms=(-500., 500.), bin_ms=50.,
                       baseline_ms=(-500., -50.), response_ms=(50., 500.),
                       trigger_type='cs'):
    """GC SS or CS-labelled proxies trigger PC SS rate/CV2 descriptively.

    Curves assign CV2 to the middle PC spike (neighboring ISIs can extend beyond
    that bin). Before/after summaries require whole triplets inside each phase
    and complete recording coverage of both phases. Detector-mask gaps break
    triplets. Overlapping event windows remain repeated conditional observations.
    """
    trigger_type = str(trigger_type).lower()
    if trigger_type not in ('ss', 'cs'):
        raise ValueError('GC trigger_type must be ss or cs')
    start, end = map(float, window_ms)
    pre, post = tuple(map(float, baseline_ms)), tuple(map(float, response_ms))
    if not np.isfinite([start, end, bin_ms, *pre, *post]).all() or bin_ms <= 0 or start >= end:
        raise ValueError('Regularity window/bin must be finite and positive in duration')
    if not (start <= pre[0] < pre[1] <= 0 <= post[0] < post[1] <= end):
        raise ValueError('Baseline/response must be separate pre/post windows inside the plot window')
    n_bins = (end-start)/float(bin_ms)
    if not np.isclose(n_bins, round(n_bins)):
        raise ValueError('Regularity plot window must contain an integer number of bins')
    edges = np.linspace(start, end, int(round(n_bins))+1)
    centers = (edges[:-1]+edges[1:])/2
    curves, trials, summaries, skipped = [], [], [], []
    for experiment in group_sessions_by_experiment(sessions):
        try:
            pc = _roi_index(experiment['cell_names'], pc_roi)
            gc = _roi_index(experiment['cell_names'], gc_roi)
            if pc == gc:
                raise ValueError('PC and GC roles must identify different ROIs')
        except ValueError as error:
            skipped.append({'experiment': experiment['experiment_name'], 'reason': str(error)})
            continue
        counts, cv_n = np.zeros(len(centers)), np.zeros(len(centers))
        exposure, cv_sum = np.zeros(len(centers)), np.zeros(len(centers))
        triggers_total = target_total = cv_total = 0
        target_seconds = all_cv_sum = 0.
        for session in experiment['sessions']:
            trigger, _, _ = _observed_spikes(session, gc, trigger_type)
            target, clock, _ = _observed_spikes(session, pc, 'ss')
            triple_start, triple_center, triple_end, cv = _pc_ss_cv2(session, pc)
            dt = float(np.median(np.diff(session['time_ms'])))
            target_total += len(target); target_seconds += len(clock)*dt/1000
            cv_total += len(cv); all_cv_sum += cv.sum(); triggers_total += len(trigger)
            prefix = np.r_[0., np.cumsum(cv)]
            session_trials = []
            for event_index, event in enumerate(trigger):
                bounds = event + edges
                counts += np.diff(np.searchsorted(target, bounds, side='left'))
                exposure += np.diff(np.searchsorted(clock, bounds, side='left'))*dt/1000
                positions = np.searchsorted(triple_center, bounds, side='left')
                cv_n += np.diff(positions)
                cv_sum += np.diff(prefix[positions])
                row = dict(experiment=experiment['experiment_name'],
                    experiment_folder=experiment['experiment_folder'], session=session['session_name'],
                    pc_cell=experiment['cell_names'][pc], gc_cell=experiment['cell_names'][gc],
                    trigger_type=trigger_type.upper(), event_index=event_index,
                    gc_event_time_ms=event)
                for phase, relative in (('pre', pre), ('post', post)):
                    left, right = event + np.asarray(relative)
                    complete = left >= session['time_ms'][0]-dt/2 and right <= session['time_ms'][-1]+dt/2
                    take = (triple_start >= left) & (triple_end < right)
                    observed_s = np.diff(np.searchsorted(clock, [left, right]))[0]*dt/1000
                    row[f'{phase}_complete'] = bool(complete)
                    row[f'{phase}_n_cv2'] = int(take.sum()) if complete else 0
                    row[f'{phase}_cv2'] = float(cv[take].mean()) if complete and take.any() else np.nan
                    n = np.diff(np.searchsorted(target, [left, right]))[0]
                    row[f'{phase}_rate_hz'] = n/observed_s if complete and observed_s > 0 else np.nan
                trials.append(row); session_trials.append(row)
            paired = [r for r in session_trials if np.isfinite(r['pre_cv2']) and np.isfinite(r['post_cv2'])]
            pre_cv = np.mean([r['pre_cv2'] for r in paired]) if paired else np.nan
            post_cv = np.mean([r['post_cv2'] for r in paired]) if paired else np.nan
            summaries.append(dict(experiment=experiment['experiment_name'],
                experiment_folder=experiment['experiment_folder'], session=session['session_name'],
                trigger_type=trigger_type.upper(), n_triggers=len(trigger), n_paired_events=len(paired),
                pre_cv2=pre_cv, post_cv2=post_cv, delta_cv2=post_cv-pre_cv))
        for k, lag in enumerate(centers):
            curves.append(dict(experiment=experiment['experiment_name'],
                experiment_folder=experiment['experiment_folder'], lag_ms=lag,
                bin_left_ms=edges[k], bin_right_ms=edges[k+1],
                pre_start_ms=pre[0], pre_end_ms=pre[1], post_start_ms=post[0], post_end_ms=post[1],
                trigger_type=trigger_type.upper(), n_triggers=triggers_total,
                count=int(counts[k]), exposure_s=exposure[k],
                pc_ss_rate_hz=counts[k]/exposure[k] if exposure[k] else np.nan,
                n_cv2=int(cv_n[k]), cv2=cv_sum[k]/cv_n[k] if cv_n[k] else np.nan,
                baseline_rate_hz=target_total/target_seconds if target_seconds else np.nan,
                baseline_cv2=all_cv_sum/cv_total if cv_total else np.nan))
    return pd.DataFrame(curves), pd.DataFrame(trials), pd.DataFrame(summaries), skipped


def gc_burst_pc_regularity(sessions, settings, pc_roi='ROI1', gc_roi='ROI2',
                          window_ms=(-500., 500.), bin_ms=50.,
                          baseline_ms=(-500., -50.), response_ms=(50., 500.)):
    """Backward-compatible CS-labelled burst-proxy analysis and export columns."""
    curves, trials, summaries, skipped = gc_pc_ss_regularity(
        sessions, settings, pc_roi=pc_roi, gc_roi=gc_roi, window_ms=window_ms,
        bin_ms=bin_ms, baseline_ms=baseline_ms, response_ms=response_ms, trigger_type='cs')
    for table in (curves, summaries):
        if not table.empty:
            table['n_gc_cs_events'] = table['n_triggers']
    if not trials.empty:
        trials['gc_cs_time_ms'] = trials['gc_event_time_ms']
    return curves, trials, summaries, skipped


def plot_gc_pc_ss_regularity(curves, sessions, settings):
    if curves.empty or curves.experiment_folder.nunique() != 1:
        raise ValueError('Select one nonempty experiment for each regularity figure')
    if curves.trigger_type.nunique() != 1:
        raise ValueError('Select one GC trigger type for each regularity figure')
    curves = curves.sort_values('lag_ms')
    first = curves.iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    fig.subplots_adjust(left=.07, right=.985, bottom=.28, top=.77, wspace=.38)
    fig.patch.set_alpha(0)
    edges = np.r_[curves.bin_left_ms, curves.bin_right_ms.iloc[-1]]
    color = settings['colors']['ss']
    for ax, column, baseline, title, ylabel in (
        (axes[0], 'pc_ss_rate_hz', 'baseline_rate_hz', 'PC SS rate', 'Rate (Hz)'),
        (axes[1], 'cv2', 'baseline_cv2', 'PC SS local regularity', 'Local CV2'),
    ):
        if first.n_triggers and curves[column].notna().any():
            ax.stairs(curves[column], edges, color=color, lw=1.5)
        else:
            ax.text(.5, .5, 'No eligible observations', ha='center', va='center', transform=ax.transAxes)
        if np.isfinite(first[baseline]):ax.axhline(first[baseline], color='.5', ls=':', lw=1)
        ax.axvline(0, color='.3', ls='--', lw=.9)
        ax.set(title=title, xlabel=f'Time from GrC {first.trigger_type} event (ms)', ylabel=ylabel,
               xlim=(edges[0], edges[-1]), ylim=(0, None))
    paired = sessions.dropna(subset=['pre_cv2', 'post_cv2'])
    for row in paired.itertuples():
        axes[2].plot([0, 1], [row.pre_cv2, row.post_cv2], '-o', color=color, alpha=.7, lw=1, ms=3)
    if paired.empty:
        axes[2].text(.5, .5, 'No complete paired CV2 observations', ha='center', va='center',
                     transform=axes[2].transAxes, wrap=True)
    axes[2].set(xticks=[0, 1], xticklabels=['Before', 'After'], ylabel='Mean local CV2',
                title=f'Paired sessions (n={len(paired)})', xlim=(-.3, 1.3), ylim=(0, None))
    for ax in axes:
        ax.patch.set_alpha(0); style_xy_axes(ax)
    trigger_label = 'CS-labelled burst proxies' if first.trigger_type == 'CS' else 'SS events'
    fig.suptitle(f'{first.experiment}: PC SS regularity around GrC {trigger_label}\n'
                 f'{int(first.n_triggers)} GrC events; lower CV2 indicates more regular adjacent ISIs',
                 fontsize=12, y=.985)
    fig.text(.5, .025,
        f'Before: {first.pre_start_ms:g} to {first.pre_end_ms:g} ms; after: {first.post_start_ms:g} to {first.post_end_ms:g} ms. '
        'Dotted: overall PC baseline.\n'
        'CV2 curve uses the middle PC spike; paired phases require whole triplets. '
        'Sessions repeat the same cell; overlapping events are descriptive.',
        ha='center', va='bottom', fontsize=8)
    return fig, axes


def plot_gc_burst_pc_regularity(curves, sessions, settings):
    """Render legacy CS-only result tables as well as current typed tables."""
    curves = curves.copy()
    if 'trigger_type' not in curves:
        curves['trigger_type'] = 'CS'
        curves['n_triggers'] = curves['n_gc_cs_events']
    return plot_gc_pc_ss_regularity(curves, sessions, settings)
