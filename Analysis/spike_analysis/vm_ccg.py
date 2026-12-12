"""Experimental event-window Vm cross-correlations, with no cross-trial joins."""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .events import session_event_times
from .io import group_sessions_by_experiment
from .plotting import save_figure, style_xy_axes
from .ccg_nulls import draw_ccg_null, null_rng


def trial_ccg(a, b, lags):
    """Overlap-normalized Pearson r; positive lag means a leads b."""
    curves, predictors = [], []
    for lag in lags:
        x = a[:, :a.shape[1] - lag] if lag > 0 else a[:, -lag:]
        y = b[:, lag:] if lag > 0 else b[:, :b.shape[1] + lag]
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
        nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
        good = (nx > 1e-12) & (ny > 1e-12)
        x = np.divide(x, nx[:, None], out=np.zeros_like(x), where=nx[:, None] > 1e-12)
        y = np.divide(y, ny[:, None], out=np.zeros_like(y), where=ny[:, None] > 1e-12)
        matched = np.sum(x * y, axis=1)
        curves.append(np.where(good, matched, np.nan))
        # Exact mean of all different-trial pairings, within this session.
        count = np.sum(nx > 1e-12) * np.sum(ny > 1e-12) - good.sum()
        predictors.append((x.sum(axis=0) @ y.sum(axis=0) - matched.sum()) / count
                          if count > 0 else np.nan)
    return np.asarray(curves).T, np.asarray(predictors)


def _mean(values, axis=0):
    values = np.asarray(values, dtype=float)
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values, axis=axis), count,
                     out=np.full(np.shape(count), np.nan), where=count > 0)


def _interval(records, rng, repeats):
    mean = _mean([_mean(r) for r in records])
    if len(records) < 2 or repeats < 2:
        return mean, None
    draws = []
    for _ in range(repeats):
        selected = rng.integers(len(records), size=len(records))
        draws.append(_mean([_mean(records[i][rng.integers(len(records[i]), size=len(records[i]))])
                            for i in selected]))
    return mean, np.nanpercentile(draws, [2.5, 97.5], axis=0)


def vm_trial_null(trials, lags, settings, key):
    """Permute whole trials within sessions, with equal session weighting.

    Includes fixed points in random permutations; also applicable to residuals.
    No null is displayed when any contributing session has only one trial.
    """
    cfg = settings.get('ccg_null', {})
    if not cfg.get('enabled', False) or cfg.get('vm_method') != 'trial_shuffle':
        return None
    if not trials or any(len(a) < 2 for a, b in trials):
        return None
    rng = null_rng(settings, key)
    draws = []
    for _ in range(int(cfg['n_surrogates'])):
        draws.append(_mean([_mean(trial_ccg(a, b[rng.permutation(len(b))], lags)[0])
                            for a, b in trials]))
    return np.asarray(draws)


def run_event_vm_ccg(processed_sessions, settings, output_dir):
    """Plot top pairs; export descriptive curves and peaks for all eligible pairs.

    Equal session weights; trials are averaged within session. Bootstrap bands
    resample sessions then trials and are pointwise, conditional on pair selection.
    """
    cfg = settings['experimental_vm_ccg']
    if not cfg['enabled']:
        return pd.DataFrame(), pd.DataFrame()
    pre, post = np.asarray(cfg['pre_ms'], float), np.asarray(cfg['post_ms'], float)
    step, max_lag = float(cfg['step_ms']), float(cfg['max_lag_ms'])
    if (step <= 0 or max_lag <= 0 or pre[1] >= 0 or post[0] <= 0
            or pre[1] <= pre[0] or post[1] <= post[0]
            or not np.isclose(np.diff(pre)[0], np.diff(post)[0])
            or max_lag > 0.5 * np.diff(pre)[0]):
        raise ValueError('Vm CCG requires equal pre/post windows and max lag <= half their duration.')
    if int(cfg['top_pairs']) < 1:
        raise ValueError('experimental_vm_ccg.top_pairs must be positive')
    native_step = max((1000.0 / s['analysis_vm_fs'] for s in processed_sessions), default=step)
    if native_step > step:
        step = native_step
        print(f'Experimental Vm CCG: lag spacing increased to {step:g} ms to respect sampling.')
    if step > max_lag or np.diff(pre)[0] / step < 20:
        raise ValueError('Too few Vm samples for the requested CCG windows/lags.')
    lags = np.arange(-int(max_lag // step), int(max_lag // step) + 1)
    lag_ms = lags * step
    zero = int(np.flatnonzero(lags == 0)[0])
    rng = np.random.default_rng(int(settings['significance']['seed']))
    rows, curve_rows, skipped, null_rows = [], [], [], []
    for event_type in ('air_puff', 'locomotion'):
        if event_type == 'locomotion' and not settings['events']['locomotion']['enabled']:
            continue
        candidates = []
        for exp in group_sessions_by_experiment(processed_sessions):
            prepared = []
            for session in exp['sessions']:
                times = np.asarray(session['analysis_vm_time_ms'])
                vm = np.asarray(session['analysis_vm'])
                events = session_event_times(session, settings, event_type)
                valid = []
                for event in np.sort(np.unique(events)):
                    if event + pre[0] < times[0] or event + post[1] > times[-1]:
                        continue
                    # Prevent duplicate samples from overlapping event epochs.
                    if valid and event + pre[0] < valid[-1] + post[1]:
                        continue
                    valid.append(event)
                if not valid:
                    skipped.append(dict(session=session['session_name'], event=event_type,
                                        reason='No complete non-overlapping event epochs'))
                    continue
                phases = []
                for window in (pre, post):
                    offsets = np.arange(window[0], window[1], step)
                    phases.append(np.stack([np.column_stack([
                        np.interp(event + offsets, times, vm[:, c])
                        for c in range(vm.shape[1])]) for event in valid]))
                prepared.append(phases)
            for i, j in combinations(range(exp['n_cells']), 2):
                records = {mode: [[], []] for mode in ('total', 'residual')}
                trials = {mode: [[], []] for mode in ('total', 'residual')}
                predictors = [[], []]
                for phases in prepared:
                    keep = np.ones(len(phases[0]), dtype=bool)
                    for phase in phases:
                        keep &= np.isfinite(phase[:, :, [i, j]]).all(axis=(1, 2))
                    if not keep.any():
                        continue
                    for p, phase in enumerate(phases):
                        a, b = phase[keep, :, i], phase[keep, :, j]
                        curve, predictor = trial_ccg(a, b, lags)
                        records['total'][p].append(curve)
                        trials['total'][p].append((a, b))
                        if len(a) >= 2:
                            predictors[p].append(predictor)
                        if len(a) >= 3:
                            residual, _ = trial_ccg(a - a.mean(axis=0), b - b.mean(axis=0), lags)
                            records['residual'][p].append(residual)
                            trials['residual'][p].append((a - a.mean(axis=0), b - b.mean(axis=0)))
                if not records['total'][0]:
                    continue
                score = _mean([_mean([_mean(r)[zero] for r in phase])
                               for phase in records['total']])
                if not np.isfinite(score):
                    continue
                pair = dict(experiment=exp['experiment_name'], folder=exp['experiment_folder'],
                            cell_i=exp['cell_names'][i], cell_j=exp['cell_names'][j], event=event_type)
                candidates.append((score, pair, records, predictors, trials))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for rank, (score, pair, records, predictors, trials) in enumerate(candidates, 1):
            for mode, phases in records.items():
                for p, phase in enumerate(phases):
                    if not phase:
                        continue
                    curve = _mean([_mean(r) for r in phase])
                    if not np.isfinite(curve).any():
                        continue
                    peak = int(np.nanargmax(curve))
                    rows.append(dict(**pair, mode=mode, phase=('pre', 'post')[p], rank=rank,
                                     selection_r=score, zero_r=curve[zero], peak_r=curve[peak],
                                     peak_lag_ms=lag_ms[peak], peak_at_boundary=peak in (0, len(lags)-1),
                                     lag_step_ms=step,
                                     sessions=len(phase), trials=sum(len(r) for r in phase)))
                    predictor = _mean(predictors[p]) if predictors[p] and mode == 'total' else np.full(len(lags), np.nan)
                    curve_rows.extend(dict(**pair, mode=mode, phase=('pre', 'post')[p],
                                           lag_ms=lag, r=value, trial_shuffle_mean=shuffle)
                                      for lag, value, shuffle in zip(lag_ms, curve, predictor))
        top = candidates[:int(cfg['top_pairs'])]
        if not top:
            print(f'Experimental Vm CCG: {event_type} skipped (no eligible pairs).')
            continue
        for mode in ('total', 'residual'):
            fig, axes = plt.subplots((len(top)+2)//3, min(3, len(top)), squeeze=False,
                                     figsize=(min(3, len(top))*3.8, ((len(top)+2)//3)*3.4+1.1))
            for ax, (_, pair, records, predictors, trials) in zip(axes.flat, top):
                for p, color in enumerate((settings['colors']['vm'], settings['colors'][f'{event_type}_event'])):
                    phase = records[mode][p]
                    if not phase:
                        continue
                    curve, ci = _interval(phase, rng, int(cfg['bootstrap_n']))
                    ax.plot(lag_ms, curve, color=color, label=('Pre', 'Post')[p])
                    if ci is not None:
                        ax.fill_between(lag_ms, *ci, color=color, alpha=0.15)
                    if settings.get('ccg_null', {}).get('enabled', False) and settings['ccg_null']['vm_method'] != 'none':
                        null = vm_trial_null(trials[mode][p], lags, settings, (pair, mode, p))
                        draw_ccg_null(ax, lag_ms, null, settings, color=color,
                                      label=('Pre', 'Post')[p]+' trial shuffle')
                        if null is not None:
                            lo, hi = np.percentile(null, [2.5, 97.5], axis=0)
                            null_rows.extend(dict(**pair, mode=mode, phase=('pre', 'post')[p],
                                                  lag_ms=lag, null_mean=mean, null_lo=lower, null_hi=upper)
                                             for lag, mean, lower, upper in zip(lag_ms, null.mean(axis=0), lo, hi))
                ax.axvline(0, color='0.6', ls=':', lw=0.8)
                ax.set(xlim=(-max_lag, max_lag), xlabel='Lag (ms)', ylabel='Vm Pearson r')
                ax.set_title(f"{pair['experiment']}\n{pair['cell_i']} / {pair['cell_j']}")
                if not records[mode][0]:
                    ax.text(0.5, 0.5, 'Insufficient trials for residual CCG', transform=ax.transAxes,
                            ha='center', fontsize=8, wrap=True)
                style_xy_axes(ax)
            for ax in list(axes.flat)[len(top):]:
                ax.set_visible(False)
            extent = max((np.max(np.abs(ax.dataLim.intervaly)) for ax in axes.flat
                          if ax.get_visible() and np.isfinite(ax.dataLim.intervaly).all()), default=0.1)
            limit = min(1.0, max(0.1, np.ceil(extent * 1.1 * 10) / 10))
            for ax in axes.flat:
                ax.set_ylim(-limit, limit)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            legend = dict(zip(labels, handles))
            fig.legend(legend.values(), legend.keys(), loc='lower center', ncol=3, frameon=False,
                       fontsize=settings['plotting']['font_sizes']['note'])
            fig.suptitle(f"Experimental Vm CCG | {event_type.replace('_', ' ')} | {mode}\n"
                         f"Pre {pre[0]:g} to {pre[1]:g} ms; post {post[0]:g} to {post[1]:g} ms")
            fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.84,
                                hspace=0.65, wspace=0.35)
            null_on = settings.get('ccg_null', {}).get('enabled', False) and settings['ccg_null']['vm_method'] != 'none'
            footer = 'Positive lag: first cell leads second. Shading: pointwise 95% bootstrap CI.'
            if null_on:
                footer = ('Positive lag: first cell leads second. Solid: observed; dashed: trial null.\n'
                          'Shading: 95% pointwise bootstrap CI'
                          + (' / null envelope' if settings['ccg_null']['show_envelope'] else '')
                          + '; not lag significance.')
            fig.text(0.5, 0.11, footer,
                     ha='center', fontsize=settings['plotting']['font_sizes']['note'])
            if settings['outputs']['export_plots']:
                save_figure(fig, output_dir, f'experimental_vm_ccg_{event_type}_{mode}', settings)
            plt.show()
    summary, curves = pd.DataFrame(rows), pd.DataFrame(curve_rows)
    if settings['outputs']['export_tables']:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        summary.to_csv(Path(output_dir)/'experimental_vm_ccg_summary.csv', index=False)
        curves.to_csv(Path(output_dir)/'experimental_vm_ccg_curves.csv', index=False)
        pd.DataFrame(null_rows).to_csv(Path(output_dir)/'experimental_vm_ccg_null.csv', index=False)
        pd.DataFrame(skipped, columns=['session', 'event', 'reason']).to_csv(
            Path(output_dir)/'experimental_vm_ccg_skipped.csv', index=False)
    print('Experimental CCG: descriptive top-pair selection; no lag/peak significance tests. '
          'Residuals require >=3 trials/session; confidence bands require >=2 sessions. '
          'Displayed trial-permutation curves/envelopes are descriptive, not corrected lag tests.')
    return summary, curves
