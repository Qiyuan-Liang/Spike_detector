"""Regression checks for CCG display controls."""

import copy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

from spike_analysis.config import load_settings, AnalysisConfigError
from spike_analysis.ccg_nulls import (
    interval_jitter, spike_ccg_null, draw_ccg_null, pooled_null_draws,
)
from spike_analysis.vm_ccg import vm_trial_null


@pytest.fixture
def settings():
    result = load_settings()
    result['ccg_null']['n_surrogates'] = 12
    return result


def test_fixed_interval_counts_and_edges():
    x = np.array([10, 11, 29.9, 30, 38, 50, 54.9])
    y = interval_jitter(x, 10, 55, 20, np.random.default_rng(3))
    assert len(y) == len(x)
    assert np.all((y >= 10) & (y < 55))
    np.testing.assert_array_equal(np.floor((x-10)/20), np.floor((y-10)/20))
    assert not np.any(y == 10) and not np.any(y == 55)


@pytest.mark.parametrize('method', ['interval_jitter', 'circular_shift', 'trial_shuffle'])
def test_reproducible_controls(settings, method):
    settings['ccg_null']['spike_method'] = method
    segments = [(np.array([10, 30]), np.array([11, 31]), 0, 100),
                (np.array([50, 70]), np.array([51, 71]), 0, 100)]
    first = spike_ccg_null(segments, 'ss', settings, key='pair', trial_groups=['a', 'a'])
    second = spike_ccg_null(segments, 'ss', settings, key='pair', trial_groups=['a', 'a'])
    np.testing.assert_array_equal(first, second)
    assert first.shape[0] == 12 and np.isfinite(first).all()


def test_trial_shuffle_no_cross_session_or_whole_recording(settings):
    settings['ccg_null']['spike_method'] = 'trial_shuffle'
    segments = [(np.array([1]), np.array([2]), 0, 100)] * 2
    assert spike_ccg_null(segments, 'ss', settings) is None
    assert spike_ccg_null(segments, 'ss', settings, trial_groups=['a', 'b']) is None


def test_off_does_not_generate_surrogates(settings):
    settings['ccg_null']['enabled'] = False
    assert spike_ccg_null(None, 'ss', settings) is None
    assert vm_trial_null(None, None, settings, 'test') is None


def test_vm_controls_and_pooled_display(settings):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(6, 40))
    lags = np.arange(-5, 6)
    values = vm_trial_null([(a, a.copy())], lags, settings, 'total')
    assert values.shape == (12, 11)
    assert values[:, 5].mean() < .7
    assert vm_trial_null([(a[:1], a[:1])], lags, settings, 'single') is None
    pooled = pooled_null_draws([values, values])
    np.testing.assert_allclose(pooled, values)
    fig, ax = plt.subplots()
    draw_ccg_null(ax, lags, values, settings, pooled=True)
    assert len(ax.lines) == 1 and len(ax.collections) == 0
    plt.close(fig)


def test_invalid_config(settings):
    from spike_analysis.config import validate_settings
    bad = copy.deepcopy(settings)
    bad['ccg_null']['ss_interval_ms'] = float('nan')
    with pytest.raises(AnalysisConfigError):
        validate_settings(bad)


def test_narrow_ss_peak_is_destroyed_by_interval_jitter(settings):
    from spike_analysis.synchrony import compute_segmented_correlogram
    a = np.arange(10., 1000., 20.)
    b = a + .1
    lag, curve = compute_segmented_correlogram([a], [b], 1., 100.)
    draws = spike_ccg_null([(a, b, 0., 1000.)], 'ss', settings, 'synchronous')
    zero = np.argmin(abs(lag))
    assert curve[zero] > np.percentile(draws[:, zero], 97.5)
