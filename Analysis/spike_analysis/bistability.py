"""Spike-masked optical state helpers complementing the shared 0.5–100 Hz Vm.

Adaptive decoding uses a low-pass and local baseline; legacy Gaussian decoding
uses a separate high-pass/low-pass branch. Callers select one configuration for
all cells and sessions rather than loading cell-specific parameter profiles.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.signal import find_peaks, peak_widths
from scipy.stats import median_abs_deviation
from sklearn.mixture import GaussianMixture

from .subthreshold import _sos_filter_with_padding, mask_and_interpolate


def adaptive_state_trace(
    normalized_dff: Any, fs: float, ss_times_ms: Any, cs_times_ms: Any, *,
    negative_going: bool, config: dict[str, Any],
    ss_mask_ms: tuple[float, float] = (-2.0, 3.0),
    cs_mask_ms: tuple[float, float] = (-8.0, 16.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Spike-interpolated local Vm contrast in percent dF/F, native sample rate.

    Event times are relative to the retained trace's first sample. A zero-phase
    low-pass precedes the 250-Hz local-baseline grid. Median/upper-quartile
    baseline subtraction follows slow drift while preserving brief down events.
    The optional session_median reference preserves long levels for Gaussian
    decoding, but does not remove within-session fluorescence drift.
    """
    values = np.asarray(normalized_dff, float).reshape(-1)
    if values.size < 4 or not np.isfinite(fs) or fs <= 0:
        raise ValueError('Adaptive state trace requires a valid recording and sample rate')
    window = float(config['window_ms'])
    cutoff = min(float(config['lp']), .45 * fs)
    if not np.isfinite([window, cutoff]).all() or window <= 0 or cutoff <= 0:
        raise ValueError('Adaptive baseline window and low-pass cutoff must be positive')
    signed = (-1.0 if negative_going else 1.0) * 100 * values
    clean, spike_mask = mask_and_interpolate(signed, fs, ss_times_ms, cs_times_ms,
                                             ss_mask_ms, cs_mask_ms)
    if not np.isfinite(clean).all():
        raise ValueError('Too few unmasked finite samples for adaptive state extraction')
    low = _sos_filter_with_padding(clean, fs, cutoff, 4, 'lowpass', 1000.)
    grid_fs = min(250., float(fs))
    native_t = np.arange(len(values)) * 1000 / fs
    grid_t = np.arange(0., native_t[-1] + 1e-8, 1000 / grid_fs)
    sampled = np.interp(grid_t, native_t, low)
    size = max(3, int(round(window * grid_fs / 1000)) // 2 * 2 + 1)
    baseline_kind = str(config.get('baseline', 'median'))
    if baseline_kind == 'median':
        baseline = median_filter(sampled, size=size, mode='reflect')
    elif baseline_kind == 'upper75':
        baseline = percentile_filter(sampled, percentile=75, size=size, mode='reflect')
    elif baseline_kind == 'session_median':
        # A constant reference preserves sustained levels for global Gaussian
        # state fitting. It does not correct bleaching or other baseline drift.
        baseline = np.full_like(sampled, np.median(sampled))
    else:
        raise ValueError('State baseline must be median, upper75 or session_median')
    return np.interp(native_t, grid_t, sampled - baseline), spike_mask


def _persistent_binary_runs(labels: np.ndarray, minimum: int) -> np.ndarray:
    out = np.asarray(labels, np.int8).copy()
    for _ in range(len(out)):
        cuts = np.r_[0, np.flatnonzero(np.diff(out)) + 1, len(out)]
        short = np.flatnonzero(np.diff(cuts) < minimum)
        if len(cuts) <= 2 or not len(short):
            break
        run = int(short[0]); start, stop = cuts[run:run+2]
        out[start:stop] = out[stop] if start == 0 else out[start-1]
    return out


def decode_adaptive_states(
    trace: Any, fs: float, config: dict[str, Any], *,
    min_state_ms: float = 50.0, threshold_scale: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode local down excursions without requiring two global amplitude modes.

    State 0 is down (negative on the depolarization proxy); 1 is up. Prominence
    uses a local contour and fractional-prominence boundaries. Hysteresis uses
    direct percentage amplitudes or robust-scale-relative entry/return levels.
    The threshold_scale multiplier applies only to noise-relative amplitudes.
    Both states have the requested
    duration floor; this is an optical state-candidate decoder, not a test of
    intrinsic bistability. Gaussian-distribution QC is computed separately.
    """
    x = np.asarray(trace, float).reshape(-1)
    if (x.size < 4 or not np.isfinite(x).all() or not np.isfinite(fs) or fs <= 0
            or not np.isfinite([min_state_ms, threshold_scale]).all()
            or min_state_ms <= 0 or threshold_scale <= 0):
        raise ValueError('Adaptive decoding requires finite trace, scale and duration')
    grid_fs = min(250., float(fs))
    native_t = np.arange(len(x)) * 1000 / fs
    grid_t = np.arange(0., native_t[-1] + 1e-8, 1000 / grid_fs)
    sampled = np.interp(grid_t, native_t, x)
    down_signal = -sampled
    noise_kind = str(config.get('noise', 'band'))
    if noise_kind == 'mad':
        noise = 1.4826 * float(median_abs_deviation(down_signal))
    elif noise_kind == 'lower':
        noise = float(np.median(down_signal) - np.percentile(down_signal, 16))
    elif noise_kind == 'band':
        residual = sampled - _sos_filter_with_padding(
            sampled, grid_fs, min(8., .4*grid_fs), 4, 'lowpass', 1000.)
        noise = 1.4826 * float(median_abs_deviation(residual))
    else:
        raise ValueError('Adaptive noise estimator must be mad, lower or band')
    noise = max(noise, 1e-9)
    units = str(config.get('threshold_units', 'noise'))
    if units not in {'noise', 'percent_dff'}:
        raise ValueError('Adaptive threshold_units must be noise or percent_dff')
    method = str(config.get('mode', 'hysteresis'))
    down = np.zeros(len(sampled), bool)
    segments = []
    lower, upper = np.nan, np.nan
    if method == 'hysteresis':
        if units == 'percent_dff':
            enter = float(config['down_entry_percent'])
            leave = float(config['up_return_percent'])
        else:
            enter = float(config['enter']) * threshold_scale * noise
            leave = float(config['leave']) * threshold_scale * noise
        if not np.isfinite([enter, leave]).all() or not 0 <= leave < enter:
            raise ValueError('Adaptive entry must exceed nonnegative return threshold')
        state = False
        for i, value in enumerate(down_signal):
            if not state and value >= enter:
                state = True
            elif state and value <= leave:
                state = False
            down[i] = state
        lower, upper = -enter, -leave
    elif method == 'prominence':
        required = (float(config['prominence_percent']) if units == 'percent_dff'
                    else float(config['threshold']) * threshold_scale * noise)
        relative = float(config['rel_height'])
        if not np.isfinite(required) or required <= 0 or not 0 < relative <= 1:
            raise ValueError('Prominence threshold and relative boundary height are invalid')
        peaks, _ = find_peaks(down_signal, prominence=required)
        if len(peaks):
            widths, heights, lefts, rights = peak_widths(down_signal, peaks, rel_height=relative)
            for width, height, left, right in zip(widths, heights, lefts, rights):
                if width * 1000 / grid_fs >= min_state_ms:
                    a, b = max(0, int(np.floor(left))), min(len(down), int(np.ceil(right))+1)
                    down[a:b] = True
                    segments.append((float(grid_t[a]),
                                     float(grid_t[min(b, len(grid_t)-1)]), -float(height)))
    else:
        raise ValueError('Adaptive mode must be hysteresis or prominence')
    candidates = int(np.sum(np.diff(np.r_[False, down].astype(int)) == 1))
    before_cleanup = int(np.count_nonzero(np.diff(down.astype(int))))
    labels = _persistent_binary_runs((~down).astype(np.int8),
                                     max(1, int(np.ceil(min_state_ms*grid_fs/1000))))
    native_idx = np.clip(np.searchsorted(grid_t, native_t, side='right')-1, 0, len(labels)-1)
    native_labels = _persistent_binary_runs(labels[native_idx],
                                            max(1, int(np.ceil(min_state_ms*fs/1000))))
    return native_labels, dict(method=method, noise_percent=noise, threshold_units=units,
                              lower_threshold=lower, upper_threshold=upper,
                              threshold_segments=segments, n_candidates=candidates,
                              n_transitions_before_cleanup=before_cleanup)


def fit_state_model(
    trace: Any, fs: float, fit_config: dict[str, Any], state_config: dict[str, Any], *,
    exclusion_mask: Any = None, method: str = 'gmm',
    decoder_config: dict[str, Any] | None = None, start_index: int = 0,
) -> dict[str, Any]:
    """Fit Gaussian distribution QC and decode persistent optical states.

    The adaptive decoder is deliberately independent of the global Gaussian
    screen: a rare, well-defined down excursion can be labeled even when the
    whole session does not support a bimodal amplitude distribution.
    """
    x = np.asarray(trace, float).reshape(-1)
    start = int(start_index)
    if start < 0 or len(x) <= start + 50:
        raise ValueError('Too few observed samples for state fitting')
    step = max(1, int(round(fs / float(fit_config.get('fit_max_hz', 80.)))))
    fit_idx = np.arange(start, len(x), step)
    valid = np.isfinite(x[fit_idx])
    if exclusion_mask is not None:
        mask = np.asarray(exclusion_mask, bool)
        if mask.shape != x.shape:
            raise ValueError('Fit-exclusion mask must match the state trace')
        valid &= ~mask[fit_idx]
    fit_idx = fit_idx[valid]
    fit_values = x[fit_idx]
    if len(fit_values) < 50 or np.std(fit_values) <= 1e-12:
        raise ValueError('Too few variable unmasked samples for state fitting')
    center = float(np.median(fit_values))
    scale = float(1.4826 * median_abs_deviation(fit_values))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.std(fit_values))
    z = ((fit_values-center)/scale)[:, None]
    models = [GaussianMixture(k, covariance_type='full',
                             n_init=int(fit_config.get('gmm_n_init', 3)),
                             random_state=int(state_config.get('random_seed', 1393))).fit(z)
              for k in (1, 2)]
    g1, g2 = models
    order = np.argsort(g2.means_.ravel())
    means = g2.means_.ravel()[order]*scale+center
    variances = g2.covariances_.reshape(2)[order]*scale**2
    weights = g2.weights_[order]
    gap = float(means[1]-means[0])
    separation = float(np.sqrt(2)*gap/np.sqrt(variances.sum()))
    labels = np.ones(len(x), np.int8)
    decoder = {}
    if method == 'gmm':
        lower = means[0] + float(fit_config['lower_mode_gap_fraction'])*gap
        upper = means[0] + float(fit_config['upper_mode_gap_fraction'])*gap
        labels[start] = int(x[start] > np.mean(means))
        for i in range(start+1, len(x)):
            labels[i] = labels[i-1]
            if labels[i-1] == 0 and x[i] >= upper:
                labels[i] = 1
            elif labels[i-1] == 1 and x[i] <= lower:
                labels[i] = 0
        labels[start:] = _persistent_binary_runs(labels[start:],
            max(1, int(round(float(state_config['min_state_ms'])*fs/1000))))
        before = int(np.count_nonzero(np.diff(labels[start:])))
        labels[start:], amounts, fractions = clean_state_switches(
            x[start:], labels[start:], gap,
            float(state_config['min_switch_amount_fraction']), fs)
    elif method == 'adaptive':
        if decoder_config is None:
            raise ValueError('Adaptive decoding requires its local settings')
        labels[start:], decoder = decode_adaptive_states(
            x[start:], fs, decoder_config,
            min_state_ms=float(state_config['min_state_ms']),
            threshold_scale=float(state_config.get('adaptive_threshold_scale', 1.)))
        lower, upper = decoder['lower_threshold'], decoder['upper_threshold']
        before = decoder['n_transitions_before_cleanup']
        boundaries = np.r_[start, start+np.flatnonzero(np.diff(labels[start:]))+1, len(x)]
        levels = []
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            margin = min(int(round(20*fs/1000)), max(0, (b-a-1)//5))
            levels.append(float(np.median(x[a+margin:b-margin])))
        amounts = np.asarray([(levels[i+1]-levels[i]) * (1 if labels[a] == 0 else -1)
                              for i, a in enumerate(boundaries[:-2])])
        fractions = amounts/gap
    else:
        raise ValueError('State method must be gmm or adaptive')
    labels[:start] = labels[start]
    cuts = np.r_[start, start+np.flatnonzero(np.diff(labels[start:]))+1, len(x)]
    values = labels[cuts[:-1]]
    transitions = cuts[1:-1]
    directions = np.asarray([f'{values[i-1]}->{values[i]}' for i in range(1,len(values))], object)
    occupancies = np.bincount(labels[start:], minlength=2)/(len(x)-start)
    dwell = {v: [(b-a)*1000/fs for a,b,value in zip(cuts[:-1],cuts[1:],values) if value==v]
             for v in (0,1)}
    bic_gain = float(g1.bic(z)-g2.bic(z))
    passes = dict(bic=bic_gain >= state_config['min_bic_gain'],
                  separation=separation >= state_config['min_mode_separation_d'],
                  weights=float(np.min(weights)) >= state_config['min_component_weight'],
                  occupancy=float(np.min(occupancies)) >= state_config['min_state_occupancy'],
                  transitions=len(transitions) >= state_config['min_transitions'])
    return dict(means=means, variances=variances, weights=weights, labels=labels,
                fit_idx=fit_idx, fit_center=center, fit_scale=scale,
                analysis_start_idx=start, analysis_stop_idx=len(x),
                lower_threshold=float(lower), upper_threshold=float(upper),
                bic_gain=bic_gain, separation_d=separation, occupancies=occupancies,
                transition_idx=transitions, transition_dir=directions,
                switch_amounts_percent=amounts, switch_amount_fractions=fractions,
                n_transitions_before_amount=before, dwell_ms=dwell,
                is_bistable_session=bool(all(passes.values())), passes=passes,
                decoder_method=method, decoder_info=decoder)


def state_detection_trace(
    normalized_dff: Any,
    fs: float,
    ss_times_ms: Any,
    cs_times_ms: Any,
    *,
    negative_going: bool,
    highpass_hz: float = 0.1,
    lowpass_hz: float = 10.0,
    clip_tail_percent: float = 0.5,
    padding_ms: float = 5000.0,
    exclude_initial_ms: float = 0.0,
    ss_mask_ms: tuple[float, float] = (-2.0, 3.0),
    cs_mask_ms: tuple[float, float] = (-8.0, 16.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sign-corrected percent dF/F, clipping mask, and SS/CS mask.

    The optional startup interval is removed before filtering, so scanner
    warmup cannot affect the retained slow trace. Its returned samples are NaN
    and masked. Detected SS/CS intervals are interpolated *before* either
    filter, preventing spike waveforms from ringing into nearby slow samples.
    Spike and amplitude-clipped samples can both be omitted from GMM fitting.
    """
    values = np.asarray(normalized_dff, dtype=float).reshape(-1)
    start = int(round(exclude_initial_ms * float(fs) / 1000.0))
    if values.size - start < 4 or start < 0 or not 0 <= clip_tail_percent < 50:
        raise ValueError("A trace with at least four samples and a valid clip percentile is required")
    if not (0 < highpass_hz < lowpass_hz < float(fs) / 2):
        raise ValueError("State cutoff frequencies must be ordered below Nyquist")
    sign = -1.0 if negative_going else 1.0
    signed = sign * 100.0 * values[start:]
    finite = np.isfinite(signed)
    if finite.sum() < 4:
        raise ValueError("Too few finite samples for state preprocessing")
    offset_ms = start * 1000.0 / float(fs)
    despiked, spike_mask = mask_and_interpolate(
        signed, fs,
        np.asarray(ss_times_ms, dtype=float) - offset_ms,
        np.asarray(cs_times_ms, dtype=float) - offset_ms,
        ss_mask_ms, cs_mask_ms,
    )
    fit_valid = finite & ~spike_mask & np.isfinite(despiked)
    if fit_valid.sum() < 4:
        raise ValueError("Too few unmasked samples for state preprocessing")
    lower, upper = np.percentile(
        despiked[fit_valid], [clip_tail_percent, 100.0 - clip_tail_percent]
    )
    clipped_mask = ~finite | (despiked < lower) | (despiked > upper)
    filled = np.clip(despiked, lower, upper)
    slow = _sos_filter_with_padding(filled, fs, highpass_hz, 2, "highpass", padding_ms)
    slow = _sos_filter_with_padding(slow, fs, lowpass_hz, 4, "lowpass", padding_ms)
    if start:
        slow = np.r_[np.full(start, np.nan), slow]
        clipped_mask = np.r_[np.ones(start, dtype=bool), clipped_mask]
        spike_mask = np.r_[np.zeros(start, dtype=bool), spike_mask]
    return slow, clipped_mask, spike_mask


def clean_state_switches(
    trace: Any,
    labels: Any,
    mode_gap: float,
    min_amount_fraction: float,
    fs: float,
    edge_ms: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove weak decoded switches, retaining short but large state changes.

    A switch amount is the direction-corrected difference between robust
    medians of the neighboring runs' interiors. It is divided by the fitted
    two-mode gap, making the threshold comparable across bright and dim ROIs.
    When a boundary is too small, a weak interior excursion (or otherwise the
    shorter adjacent run) is merged and boundary amounts are recalculated.
    A zero fraction disables amplitude cleanup, preserving all input labels.
    Duration cleanup is performed separately.
    Returns cleaned labels, switch amounts in trace units, and gap fractions.
    """
    x = np.asarray(trace, dtype=float).reshape(-1)
    out = np.asarray(labels, dtype=np.int8).reshape(-1).copy()
    gap = float(mode_gap)
    fraction = float(min_amount_fraction)
    if x.size != out.size or not np.isfinite(x).all():
        raise ValueError("Finite trace and equally sized labels are required")
    if gap <= 0 or not np.isfinite(gap) or not 0 <= fraction <= 1:
        raise ValueError("A positive fitted gap and a fraction in [0, 1] are required")
    if not np.isin(out, (0, 1)).all():
        raise ValueError("State labels must be binary")

    edge_samples = max(0, int(round(float(edge_ms) * float(fs) / 1000.0)))

    def runs() -> list[tuple[int, int, int]]:
        cuts = np.r_[0, np.flatnonzero(np.diff(out) != 0) + 1, len(out)]
        return [(int(cuts[i]), int(cuts[i + 1]), int(out[cuts[i]]))
                for i in range(len(cuts) - 1)]

    def boundary_amounts(current: list[tuple[int, int, int]]) -> np.ndarray:
        levels = []
        for start, stop, _ in current:
            margin = min(edge_samples, max(0, (stop - start - 1) // 5))
            levels.append(float(np.median(x[start + margin:stop - margin])))
        return np.asarray([
            (levels[i + 1] - levels[i]) * (1 if current[i][2] == 0 else -1)
            for i in range(len(current) - 1)
        ], dtype=float)

    for _ in range(max(0, len(runs()) - 1) if fraction > 0 else 0):
        current = runs()
        amounts = boundary_amounts(current)
        weak = np.flatnonzero(amounts < fraction * gap)
        if not len(weak):
            break
        boundary = int(weak[np.argmin(amounts[weak])])
        left, right = current[boundary:boundary + 2]
        # Prefer removing an interior excursion whose two neighbors already
        # share a label, even if that weak excursion is relatively long.
        left_is_excursion = boundary > 0 and current[boundary - 1][2] == right[2]
        right_is_excursion = boundary + 2 < len(current) and current[boundary + 2][2] == left[2]
        if right_is_excursion and not left_is_excursion:
            replace, neighbor = right, left
        elif left_is_excursion and not right_is_excursion:
            replace, neighbor = left, right
        else:
            replace, neighbor = ((left, right) if left[1] - left[0] <= right[1] - right[0]
                                 else (right, left))
        out[replace[0]:replace[1]] = neighbor[2]

    amounts = boundary_amounts(runs())
    return out, amounts, amounts / gap


def cs_transition_links(
    cs_times_ms: Any,
    transition_times_ms: Any,
    transition_directions: Any,
    *,
    start_ms: float,
    stop_ms: float,
    initial_state: int,
    window_ms: float = 100.0,
) -> dict[str, np.ndarray]:
    """Find directional CS-before-transition associations with complete windows.

    A transition is eligible only if its entire preceding window was recorded;
    a CS is eligible only if its entire following window was recorded. An event
    is linked when 0 < transition time - CS time <= window_ms. The closest
    preceding CS and first following transition supply the respective latency.
    Each event is counted at most once *within its own denominator*, though a
    burst of CS may link to the same later transition; this is not causal proof.
    State 0 is down and state 1 is up on the sign-corrected optical proxy.
    """
    cs = np.asarray(cs_times_ms, dtype=float).reshape(-1)
    transitions = np.asarray(transition_times_ms, dtype=float).reshape(-1)
    directions = np.asarray(transition_directions, dtype=object).reshape(-1)
    if directions.size != transitions.size or initial_state not in (0, 1):
        raise ValueError("Directions must match transitions; initial state must be 0 or 1")
    if not np.isfinite([start_ms, stop_ms, window_ms]).all() or not start_ms < stop_ms or window_ms <= 0:
        raise ValueError("Finite ordered recording bounds and a positive window are required")
    if (not np.isfinite(cs).all() or not np.isfinite(transitions).all()
            or np.any(np.diff(cs) < 0) or np.any(np.diff(transitions) < 0)):
        raise ValueError("Event times must be finite and sorted")
    if (np.any(cs < start_ms) or np.any(cs > stop_ms)
            or np.any(transitions < start_ms) or np.any(transitions > stop_ms)):
        raise ValueError("Events must be within the analyzed recording")
    if not np.isin(directions, ('0->1', '1->0')).all():
        raise ValueError("Directions must be '0->1' or '1->0'")
    if transitions.size:
        expected = np.where((initial_state + np.arange(transitions.size)) % 2 == 0,
                            '0->1', '1->0')
        if not np.array_equal(directions, expected):
            raise ValueError("Directions do not alternate from initial state")

    transition_eligible = transitions >= start_ms + window_ms
    cs_eligible = cs <= stop_ms - window_ms
    transition_lag = np.full(transitions.size, np.nan)
    cs_lag = np.full(cs.size, np.nan)
    if cs.size and transitions.size:
        prior = np.searchsorted(cs, transitions, side='left') - 1
        valid = prior >= 0
        transition_lag[valid] = transitions[valid] - cs[prior[valid]]
        subsequent = np.searchsorted(transitions, cs, side='right')
        valid = subsequent < transitions.size
        cs_lag[valid] = transitions[subsequent[valid]] - cs[valid]
        # Exact coincidences have unresolved event ordering at the sample scale.
        coincident = np.isin(cs, transitions)
        cs_eligible &= ~coincident
    transition_linked = transition_eligible & (transition_lag > 0) & (transition_lag <= window_ms)
    cs_linked = cs_eligible & (cs_lag > 0) & (cs_lag <= window_ms)
    # Count only transitions strictly before a CS to get its pre-event state.
    preceding_switches = np.searchsorted(transitions, cs, side='left')
    cs_pre_state = (initial_state + preceding_switches) % 2
    return {
        'transition_eligible': transition_eligible,
        'transition_linked': transition_linked,
        'transition_lag_ms': transition_lag,
        'cs_eligible': cs_eligible,
        'cs_linked': cs_linked,
        'cs_lag_ms': cs_lag,
        'cs_pre_state': cs_pre_state,
    }


def puff_switch_trials(
    puff_times_ms: Any,
    transition_times_ms: Any,
    transition_directions: Any,
    cs_times_ms: Any,
    *,
    start_ms: float,
    stop_ms: float,
    initial_state: int,
    baseline_ms: tuple[float, float] = (-300.0, 0.0),
    response_ms: tuple[float, float] = (0.0, 300.0),
    cs_response_ms: tuple[float, float] = (0.0, 150.0),
) -> list[dict[str, Any]]:
    """Classify full-window puff trials from one decoded cell/session.

    Both switch windows are half-open. A response is the *first* persistent
    decoded switch after puff onset; later switches are counted separately.
    Puff-associated CS are descriptive, not automatically stimulus-evoked.
    Trials without a full baseline and response window, or with a simultaneous
    puff/switch timestamp, are returned with an exclusion reason.
    """
    puffs = np.asarray(puff_times_ms, float).reshape(-1)
    transitions = np.asarray(transition_times_ms, float).reshape(-1)
    directions = np.asarray(transition_directions, object).reshape(-1)
    cs = np.asarray(cs_times_ms, float).reshape(-1)
    if initial_state not in (0, 1) or directions.size != transitions.size:
        raise ValueError("Initial state or transition directions are invalid")
    if any(np.any(np.diff(x) < 0) or not np.isfinite(x).all() for x in (puffs, transitions, cs)):
        raise ValueError("Puff, transition, and CS times must be finite and sorted")
    if np.any((transitions < start_ms) | (transitions > stop_ms)):
        raise ValueError("Transitions must lie within the analyzed recording")
    if not np.isfinite([start_ms, stop_ms]).all() or not start_ms < stop_ms:
        raise ValueError("Recording bounds must be finite and increasing")
    baseline_start, baseline_stop = map(float, baseline_ms)
    response_start, response_stop = map(float, response_ms)
    cs_start, cs_stop = map(float, cs_response_ms)
    if not (baseline_start < baseline_stop <= 0 <= response_start < response_stop
            and 0 <= cs_start < cs_stop <= response_stop):
        raise ValueError("Baseline, response, and CS windows are not ordered")
    if not np.isclose(baseline_stop - baseline_start, response_stop - response_start):
        raise ValueError("Baseline and response windows must have equal duration")
    expected = np.where((initial_state + np.arange(transitions.size)) % 2 == 0,
                        '0->1', '1->0')
    if not np.array_equal(directions, expected):
        raise ValueError("Transition directions must alternate from initial state")

    rows: list[dict[str, Any]] = []
    for puff in puffs:
        row: dict[str, Any] = {'puff_time_ms': float(puff), 'eligible': False,
                               'exclude_reason': '', 'pre_state': np.nan,
                               'baseline_switch': False, 'response_switch': False,
                               'n_baseline_switches': 0, 'n_response_switches': 0,
                               'first_switch_direction': None,
                               'first_switch_latency_ms': np.nan,
                               'puff_associated_cs': False, 'n_puff_associated_cs': 0}
        if puff + baseline_start < start_ms or puff + response_stop > stop_ms:
            row['exclude_reason'] = 'incomplete_baseline_or_response'
        elif np.any(transitions == puff):
            row['exclude_reason'] = 'simultaneous_puff_and_switch'
        else:
            row['eligible'] = True
            prior = int(np.searchsorted(transitions, puff, side='left'))
            row['pre_state'] = int((initial_state + prior) % 2)
            b0 = int(np.searchsorted(transitions, puff + baseline_start, side='left'))
            b1 = int(np.searchsorted(transitions, puff + baseline_stop, side='left'))
            r0 = int(np.searchsorted(transitions, puff + response_start, side='left'))
            r1 = int(np.searchsorted(transitions, puff + response_stop, side='left'))
            row['n_baseline_switches'] = b1 - b0
            row['n_response_switches'] = r1 - r0
            row['baseline_switch'] = b1 > b0
            row['response_switch'] = r1 > r0
            if r1 > r0:
                row['first_switch_direction'] = str(directions[r0])
                row['first_switch_latency_ms'] = float(transitions[r0] - puff)
            c0 = int(np.searchsorted(cs, puff + cs_start, side='left'))
            c1 = int(np.searchsorted(cs, puff + cs_stop, side='left'))
            row['n_puff_associated_cs'] = c1 - c0
            row['puff_associated_cs'] = c1 > c0
        rows.append(row)
    return rows


def paired_ss_state_rates(state_rates: Any) -> tuple[Any, dict[str, Any]]:
    """Pool SS counts/exposure within each cell, then compare its state rates.

    One two-sided Wilcoxon signed-rank test on finite cell pairs. This is a
    cell-level comparison, not independent-animal inference. Zero-rate states
    with positive observation time are retained; unobserved states are missing.
    """
    import pandas as pd
    from scipy.stats import wilcoxon

    frame = pd.DataFrame(state_rates).copy()
    required = {'dataset', 'cell', 'state', 'duration_s', 'ss_count'}
    if not required.issubset(frame.columns):
        raise ValueError('State rates require dataset, cell, state, duration_s and ss_count')
    if not frame['state'].isin(['down', 'up']).all():
        raise ValueError('State names must be down or up')
    values = frame[['duration_s', 'ss_count']].to_numpy(float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('State counts and durations must be finite and nonnegative')
    keys = (['experiment_folder'] if 'experiment_folder' in frame else []) + ['dataset', 'cell']
    pooled = frame.groupby(keys + ['state'], as_index=False, dropna=False).agg(
        duration_s=('duration_s', 'sum'), ss_count=('ss_count', 'sum'))
    pooled['rate_hz'] = pooled['ss_count'] / pooled['duration_s'].where(pooled['duration_s'] > 0)
    paired = pooled.pivot(index=keys, columns='state', values='rate_hz').reindex(
        columns=['down', 'up']).reset_index()
    paired.columns.name = None
    paired['up_minus_down_hz'] = paired['up'] - paired['down']
    diff = paired['up_minus_down_hz'].to_numpy(float)
    diff = diff[np.isfinite(diff)]
    summary = dict(test='Wilcoxon signed-rank', alternative='two-sided',
                   unit='cell; sessions pooled by SS count / state duration',
                   n_pairs=len(diff), n_nonzero_pairs=int(np.count_nonzero(diff)),
                   n_excluded_cells=len(paired)-len(diff),
                   median_up_minus_down_hz=float(np.median(diff)) if len(diff) else np.nan,
                   statistic=np.nan, p_value=np.nan, status='fewer than two complete cell pairs')
    if len(diff) >= 2:
        if np.all(diff == 0):
            summary.update(statistic=0., p_value=1., status='all paired differences are zero')
        else:
            result = wilcoxon(diff[diff != 0], alternative='two-sided', zero_method='wilcox', method='auto')
            summary.update(statistic=float(result.statistic), p_value=float(result.pvalue), status='ok')
    return paired, summary
