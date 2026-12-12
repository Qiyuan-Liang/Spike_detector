"""Descriptive CCG surrogate controls, separate from scalar synchrony inference."""

import hashlib

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .synchrony import compute_segmented_correlogram


def null_rng(settings, key):
    """Reproducible per-pair streams, independent of plotting order."""
    digest = hashlib.sha256(str(key).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([
        int(settings['ccg_null']['seed']), int.from_bytes(digest[:8], 'little')]))


def interval_jitter(times, start, end, width, rng):
    """Preserve counts in fixed width intervals anchored at segment start.

    Width is the FULL interval, not a +/- displacement. The last interval is
    shortened to the recording boundary; sampling never clips spikes to edges.
    """
    times = np.asarray(times, dtype=float)
    if not np.isfinite([start, end, width]).all() or end <= start or width <= 0:
        raise ValueError('Jitter needs finite positive duration and interval width.')
    times = times[np.isfinite(times) & (times >= start) & (times < end)]
    left = start + np.floor((times - start) / width) * width
    return np.sort(left + rng.random(len(times)) * (np.minimum(left + width, end) - left))


def spike_ccg_null(segments, spike_type, settings, key='', trial_groups=None):
    """Return smoothed surrogate curves, never correlating across segments.

    trial_groups identifies sessions for event trials. Trial permutation includes
    identity pairings, as required for random permutations under exchangeability.
    Whole-recording segments are not exchangeable trials.
    """
    cfg = settings.get('ccg_null', {})
    if not cfg.get('enabled', False):
        return None
    method = cfg['spike_method']
    if method == 'trial_shuffle' and trial_groups is None:
        return None
    cleaned = []
    for a, b, start, end in segments:
        if end <= start:
            continue
        a, b = np.asarray(a, float), np.asarray(b, float)
        cleaned.append((a[np.isfinite(a) & (a >= start) & (a < end)] - start,
                        b[np.isfinite(b) & (b >= start) & (b < end)] - start,
                        float(end-start)))
    if len(cleaned) != len(segments):
        raise ValueError('CCG segments must have positive durations.')
    if not cleaned:
        return None
    groups = []
    if method == 'trial_shuffle':
        if len(trial_groups) != len(cleaned):
            raise ValueError('One trial group is required per segment.')
        groups = [np.flatnonzero(np.asarray(trial_groups) == g) for g in dict.fromkeys(trial_groups)]
        # Do not compare an observed all-trial curve to a subset-only predictor.
        if any(len(g) < 2 for g in groups):
            return None
        if any(not np.allclose([cleaned[i][2] for i in g], cleaned[g[0]][2]) for g in groups):
            raise ValueError('Trial shuffle requires equal durations within each session.')
    rng = null_rng(settings, (key, spike_type, method))
    sync = settings['synchrony'][spike_type]
    panel = settings['synchrony']['ccg']
    if not any(len(a) for a, b, d in cleaned) or not any(len(b) for a, b, d in cleaned):
        lag, _ = compute_segmented_correlogram([], [], sync['ccg_bin_ms'], sync['ccg_window_ms'])
        return np.zeros((int(cfg['n_surrogates']), len(lag)))
    draws = []
    for _ in range(int(cfg['n_surrogates'])):
        refs, targets = [], []
        order = np.arange(len(cleaned))
        for group in groups:
            order[group] = rng.permutation(group)
        for index, (a, b, duration) in enumerate(cleaned):
            if method == 'interval_jitter':
                width = float(cfg[f'{spike_type}_interval_ms'])
                a = interval_jitter(a, 0, duration, width, rng)
                b = interval_jitter(b, 0, duration, width, rng)
            elif method == 'circular_shift':
                b = np.sort((b + rng.uniform(0, duration)) % duration)
            elif method == 'trial_shuffle':
                b = cleaned[order[index]][1]
            else:
                raise ValueError(f'Unknown CCG spike null: {method}')
            refs.append(a); targets.append(b)
        _, curve = compute_segmented_correlogram(
            refs, targets, sync['ccg_bin_ms'], sync['ccg_window_ms'],
            normalization=panel['normalization'])
        sigma = float(panel['smooth_sigma_bins'])
        draws.append(gaussian_filter1d(curve, sigma) if sigma > 0 else curve)
    return np.asarray(draws)


def draw_ccg_null(ax, lag, draws, settings, pooled=False, color='0.25', label=None):
    """Pointwise bands are descriptive, not multiple-lag significance tests.

    Pooled pair controls display only the mean: pairs share cells, so independent
    pairwise surrogate draws cannot give a valid pooled uncertainty envelope.
    """
    if not settings.get('ccg_null', {}).get('enabled', False):
        return
    if draws is None:
        if not any(text.get_gid() == 'ccg_null_unavailable' for text in ax.texts):
            ax.text(0, -0.34, 'Null unavailable for this selection', transform=ax.transAxes,
                    fontsize=settings['plotting']['font_sizes']['note'], gid='ccg_null_unavailable')
        return
    draws = np.asarray(draws)
    ax.plot(lag, np.mean(draws, axis=0), '--', color=color, lw=1.2,
            label=label or 'Null mean')
    if settings['ccg_null']['show_envelope'] and not pooled:
        ax.fill_between(lag, *np.percentile(draws, [2.5, 97.5], axis=0),
                        color=color, alpha=0.12, label='95% pointwise null')


def pooled_null_draws(rows):
    values = list(rows)
    if not values or any(value is None for value in values):
        return None
    return np.mean(np.stack(values), axis=0)


def ccg_null_caption(settings, spike_type):
    cfg = settings.get('ccg_null', {})
    if not cfg.get('enabled', False):
        return ''
    method = cfg['spike_method'].replace('_', ' ')
    width = f" ({cfg[f'{spike_type}_interval_ms']:g}-ms intervals)" if cfg['spike_method'] == 'interval_jitter' else ''
    band = '\nGray: 95% pointwise null (not lag significance)' if cfg['show_envelope'] else ''
    return f'Dashed: {method}{width}{band}'


def null_curve_table(lag, draws, settings=None, spike_type=None):
    table = pd.DataFrame({'lag_ms': lag})
    if draws is None:
        table[['null_mean', 'null_lo', 'null_hi']] = np.nan
    else:
        table['null_mean'] = np.mean(draws, axis=0)
        table['null_lo'], table['null_hi'] = np.percentile(draws, [2.5, 97.5], axis=0)
    if settings is not None:
        cfg = settings['ccg_null']
        table['null_enabled'] = cfg['enabled']
        table['null_method'] = cfg['spike_method']
        table['n_surrogates'] = cfg['n_surrogates']
        table['seed'] = cfg['seed']
        table['interval_ms'] = (cfg[f'{spike_type.lower()}_interval_ms']
                                if spike_type and cfg['spike_method'] == 'interval_jitter' else np.nan)
    return table
