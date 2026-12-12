"""Regression checks for the experimental lag convention and trial control."""

import numpy as np

from .vm_ccg import trial_ccg


def test_delay_and_swapped_pair():
    rng = np.random.default_rng(13)
    a = rng.normal(size=(6, 125))
    b = np.roll(a, 7, axis=1)
    lags = np.arange(-50, 51)
    curves, _ = trial_ccg(a, b, lags)
    assert lags[np.argmax(curves.mean(axis=0))] == 7
    np.testing.assert_allclose(curves[:, lags == 7], 1)
    np.testing.assert_allclose(trial_ccg(b, a, lags)[0], curves[:, ::-1])


def test_predictor_matches_all_different_trial_pairs():
    rng = np.random.default_rng(9)
    a, b = rng.normal(size=(2, 6, 125))
    lags = np.array([-12, 0, 13])
    _, predictors = trial_ccg(a, b, lags)
    for lag, actual in zip(lags, predictors):
        x = a[:, :125-lag] if lag > 0 else a[:, -lag:]
        y = b[:, lag:] if lag > 0 else b[:, :125+lag]
        expected = np.mean([np.corrcoef(x[i], y[j])[0, 1]
                            for i in range(6) for j in range(6) if i != j])
        np.testing.assert_allclose(actual, expected)


def test_constant_trace_is_undefined():
    a = np.ones((3, 125))
    b = np.random.default_rng(1).normal(size=a.shape)
    curves, predictor = trial_ccg(a, b, [-1, 0, 1])
    assert np.isnan(curves).all()
    assert np.isnan(predictor).all()
