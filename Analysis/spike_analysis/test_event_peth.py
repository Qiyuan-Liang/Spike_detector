"""Checks for per-cell event heatmaps and native raw-SD normalization."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spike_analysis import load_settings, plot_event_peth_heatmap
from spike_analysis import workflows


def test_vm_heatmap_uses_native_trial_baseline_sd(monkeypatch):
    settings = load_settings()
    time = np.arange(0., 3000.)
    raw = np.sin(time / 13.)[:, None] * .02
    vm = .5 * raw
    session = {"time_ms": time, "event_vm_time_ms": time,
               "event_vm": vm, "normalized_dff": raw,
               "cell_names": ["A"], "experiment_folder": "/one", "experiment_name": "one"}
    monkeypatch.setattr(workflows, "session_event_times", lambda *args: np.array([1000.]))
    relative, curves = workflows.event_vm_standardized_curves_by_cell([session, session], settings)
    baseline = (time >= 600.) & (time <= 950.)
    native = np.interp(1000 + relative, time, vm[:, 0])
    mean = native[(relative >= -400) & (relative <= -50)].mean()
    expected = -(native - mean) / np.std(raw[baseline, 0], ddof=1)
    assert list(curves) == [("/one", "one", "A")]
    np.testing.assert_allclose(curves[("/one", "one", "A")], [expected, expected])


def test_cell_heatmap_averages_trials_sorts_and_aligns_colorbar():
    settings = load_settings()
    time = np.arange(-975., 1500., 50.)
    a = np.zeros(len(time)); a[(time >= 50) & (time <= 500)] = 1
    b = 3 * a
    trials = {("/one", "one", "A"): np.array([a, 3*a]),
              ("/two", "two", "A"): np.array([b])}
    fig, ax, rows = plot_event_peth_heatmap(time, trials, settings, "cs")
    assert list(rows.experiment) == ["two", "one"]
    assert list(rows.n_trials) == [1, 2]
    np.testing.assert_allclose(ax.images[0].get_array(), [b, 2*a])
    fig.canvas.draw()
    np.testing.assert_allclose(fig.axes[1].get_position().bounds[1::2],
                               ax.get_position().bounds[1::2])
    plt.close(fig)
