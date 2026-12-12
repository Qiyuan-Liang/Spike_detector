"""Focused tests for the shared analysis layer."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from spike_analysis.event_nulls import event_shift_null, event_shift_null_target  # noqa: E402
from spike_analysis.synchrony import _covered_fraction  # noqa: E402
from spike_analysis import workflows as analysis_workflows  # noqa: E402

from spike_analysis import (  # noqa: E402
    AnalysisConfigError,
    apply_plot_style,
    adaptive_state_trace,
    build_subthreshold_dataset,
    clean_state_switches,
    cs_transition_links,
    compute_correlogram,
    compute_segmented_correlogram,
    compute_synchrony_matrix,
    detect_locomotion_onsets,
    decode_adaptive_states,
    experiment_bootstrap_linear_band,
    format_probability,
    fit_state_model,
    group_sessions_by_experiment,
    load_experiments,
    load_session,
    load_settings,
    pair_axis_separations,
    pairwise_synchrony_table,
    plot_correlation_matrix,
    plot_cluster_feature_space,
    plot_grouped_effect_forest,
    plot_state_spike_raster,
    puff_switch_trials,
    resolve_data_folders,
    resolve_named_data_folders,
    rolling_average_for_display,
    save_figure,
    session_event_times,
    ss_rate_correlation_table,
    state_detection_trace,
    sttc,
    subthreshold_pair_table,
    vm_frequency_band_hz,
    validate_bistability_settings,
)


def _notebook_bistability_settings(filename: str = 'bistability.ipynb') -> dict:
    book = json.loads((Path(__file__).parent / filename).read_text())
    tree = ast.parse(''.join(book['cells'][1]['source']))
    # Settings derive their 100-ms windows from named constants. Evaluate only
    # the three pure assignments, never imports, paths or notebook execution.
    names = {'EVENT_RESPONSE_MS', 'EVENT_PETH_CONFIG', 'BISTABILITY_SETTINGS'}
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id in names
                           for target in node.targets)]
    namespace = {}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), '<notebook settings>', 'exec'),
         {'__builtins__': {'list': list}}, namespace)
    return namespace['BISTABILITY_SETTINGS']


def _write_session(root: Path, name: str, cell_names: list[str]) -> None:
    output = root / "spike_detection"
    output.mkdir(parents=True, exist_ok=True)
    time_ms = np.arange(0.0, 1000.0, 1.0)
    raw = np.column_stack([100.0 + np.sin(time_ms / 10.0 + i) for i in range(len(cell_names))])
    ss = np.asarray([np.array([210.0 + i, 230.0 + i, 250.0 + i]) for i in range(len(cell_names))], dtype=object)
    cs = np.asarray([np.array([220.0 + i, 270.0 + i]) for i in range(len(cell_names))], dtype=object)
    np.savez(
        output / f"{name}_analyzed.npz",
        time_ms=time_ms,
        raw_data=raw,
        spike_times_ss=ss,
        spike_times_cs=cs,
        cell_names=np.asarray(cell_names),
        fs=1000.0,
    )


def test_requested_timing_defaults() -> None:
    settings = load_settings()
    ss = settings["synchrony"]["ss"]
    cs = settings["synchrony"]["cs"]
    assert (ss["acg_bin_ms"], ss["ccg_bin_ms"], ss["ccg_window_ms"], ss["sttc_dt_ms"]) == (1.0, 1.0, 100.0, 1.0)
    assert (cs["acg_bin_ms"], cs["ccg_bin_ms"], cs["ccg_window_ms"], cs["sttc_dt_ms"]) == (10.0, 10.0, 500.0, 10.0)
    assert settings['data']['analysis_initial_blank_ms'] == 150.0
    assert settings['data']['analysis_final_blank_ms'] == 50.0


def test_event_shift_null_target_matches_pairwise_evaluator() -> None:
    rng = np.random.default_rng(76)
    records = []
    for n_samples in (240, 270):
        values = rng.normal(size=(n_samples, 4))
        values[:, 3] = np.round(values[:, 3], 1)
        records.append({"values": values, "indices": [np.arange(35, 85), np.arange(120, 190)]})
    shifts = [[int(rng.integers(25, len(record["values"]) - 25)) for record in records]
              for _ in range(31)]
    for metric in ("pearson", "spearman"):
        batched = event_shift_null_target(records, 3, metric, shifts, batch_size=9)
        for source in range(3):
            pair_records = [{"a": record["values"][:, source],
                             "b": record["values"][:, 3], "indices": record["indices"]}
                            for record in records]
            expected = event_shift_null(pair_records, metric, shifts, batch_size=9)
            np.testing.assert_allclose(batched[:, source], expected, rtol=0, atol=1e-12)

    records[0]["values"][40, 0] = np.nan
    batched = event_shift_null_target(records, 3, "spearman", shifts)
    expected = event_shift_null(
        [{"a": record["values"][:, 0], "b": record["values"][:, 3],
          "indices": record["indices"]} for record in records], "spearman", shifts)
    np.testing.assert_allclose(batched[:, 0], expected, equal_nan=True)


def test_vector_covered_fraction_matches_interval_union() -> None:
    rng = np.random.default_rng(3)
    for _ in range(80):
        spikes = np.sort(rng.uniform(0, 100, size=int(rng.integers(0, 35))))
        intervals = sorted((max(0.0, t - 8), min(100.0, t + 8)) for t in spikes)
        merged = []
        for left, right in intervals:
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        expected = sum(right - left for left, right in merged) / 100
        assert _covered_fraction(spikes, 0, 100, 8) == pytest.approx(expected)


def test_event_null_controls_skip_unused_trials_and_ccg_curves(monkeypatch) -> None:
    settings = load_settings(overrides={
        "events": {"pooled_ccg_n_null_shuffles": 5},
        "significance": {"n_null_shuffles": 5},
    })
    session = {
        "experiment_name": "synthetic", "experiment_folder": "/synthetic",
        "session_name": "recording", "n_cells": 2, "cell_names": ["A", "B"],
        "cell_ids": ["synthetic/A", "synthetic/B"],
        "time_ms": np.arange(0.0, 2000.0), "duration_ms": 1999.0,
        "spike_times_ss": [np.arange(100.0, 1900.0, 30.0), np.arange(102.0, 1900.0, 30.0)],
        "spike_times_cs": [np.arange(100.0, 1900.0, 100.0), np.arange(102.0, 1900.0, 100.0)],
    }
    monkeypatch.setattr(analysis_workflows, "session_event_times", lambda *args: np.array([1000.0]))
    trial, _ = analysis_workflows.event_window_synchrony_table([session], settings)
    assert len(trial) == 2
    assert trial["baseline_p"].isna().all()
    pooled, _ = analysis_workflows.event_pair_correlogram_table([session], settings)
    assert len(pooled) == 4
    assert pooled["ccg_null"].isna().all()
    assert pooled["p"].notna().any()
    settings["events"]["per_trial_synchrony_null"] = True
    trial_with_null, _ = analysis_workflows.event_window_synchrony_table([session], settings)
    assert trial_with_null["baseline_p"].notna().any()


def test_edge_blanks_protect_statistics_filters_and_spike_alignment(tmp_path: Path) -> None:
    t = 10000.0 + np.arange(3000.0)
    raw = np.column_stack([100 + np.sin(t / 70), 80 + np.cos(t / 100)])
    corrupted = raw.copy()
    corrupted[:150] = 1e8
    corrupted[-50:] = -1e8
    path = tmp_path / 'ao_analyzed.npz'
    events = np.asarray([np.array([10149., 10150., 10500., 12949., 12950.])]*2, dtype=object)
    np.savez(path, time_ms=t, raw_data=corrupted, cell_names=['A', 'B'], fs=1000.,
             spike_times_ss=events, spike_times_cs=np.empty((2, 0), dtype=object),
             analysis_valid_mask=np.ones(len(t), dtype=bool))
    session = load_session(path)
    expected = raw[150:-50]
    np.testing.assert_array_equal(session['time_ms'], t[150:-50])
    np.testing.assert_array_equal(session['raw_data'], expected)
    np.testing.assert_allclose(np.mean(session['raw_data'], axis=0), np.mean(expected, axis=0))
    np.testing.assert_allclose(np.median(session['raw_data'], axis=0), np.median(expected, axis=0))
    np.testing.assert_allclose(np.corrcoef(session['raw_data'].T), np.corrcoef(expected.T))
    np.testing.assert_array_equal(session['spike_times_ss'][0], [10150., 10500., 12949.])
    processed = build_subthreshold_dataset([session], load_settings())[0]
    expected_median = np.median(expected, axis=0)
    np.testing.assert_allclose(processed['normalized_dff'],
                               (expected - expected_median) / np.abs(expected_median))
    # Cropping preserves absolute event times; the SS mask must use the new sample origin.
    assert processed['spike_mask'][350, 0]
    assert not processed['spike_mask'][500, 0]


def test_saved_blanks_are_intersected_once_and_short_recordings_are_rejected(tmp_path: Path) -> None:
    _write_session(tmp_path, 'masked', ['A', 'B'])
    path = tmp_path / 'spike_detection/masked_analyzed.npz'
    with np.load(path, allow_pickle=True) as archive:
        values = {key: archive[key] for key in archive.files}
    saved = np.ones(1000, dtype=bool)
    saved[:200] = False
    saved[-100:] = False
    np.savez(path, **values, analysis_valid_mask=saved)
    session = load_session(path)
    np.testing.assert_array_equal(session['time_ms'], np.arange(200., 900.))
    with pytest.raises(ValueError, match='contiguous observed interval'):
        load_session(path, initial_blank_ms=950., final_blank_ms=50.)
    with pytest.raises(AnalysisConfigError, match='finite and nonnegative'):
        load_settings(overrides={'data': {'analysis_final_blank_ms': -1}})


def test_state_spike_raster_clips_states_and_assigns_boundary_events_once() -> None:
    t = np.arange(10000., 13000.)
    labels = np.ones(len(t), dtype=np.int8)
    labels[200:1200] = 0
    ss = [10149., 10150., 11149., 11150., 12150.]
    cs = [10650., 11650.]
    fig, ax, rows = plot_state_spike_raster(t, labels, ss, cs, start_ms=10150., n_rows=2)
    assert rows[0]['down_intervals_s'] == [(0.05, 1.0)]
    assert rows[1]['down_intervals_s'] == [(0.0, 0.05)]
    np.testing.assert_allclose(rows[0]['ss_times_s'], [0., .999])
    np.testing.assert_allclose(rows[1]['ss_times_s'], [0.])
    assert ax.get_xlim() == (0., 1.)
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ['Simple spikes', 'Down state']
    plt.close(fig)
    fig, ax, _ = plot_state_spike_raster(t, labels, ss, cs, start_ms=10150., n_rows=2,
                                        show_up=True, show_cs=True, figure_width_in=8.4)
    assert fig.get_figwidth() == pytest.approx(12.0 * .70)
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        'Simple spikes', 'Down state', 'Up state', 'Complex spikes']
    fig.canvas.draw()
    assert fig.legends[0].get_window_extent().y0 > ax.get_window_extent().y1
    plt.close(fig)


def test_cs_timing_modelling_settings() -> None:
    config = load_settings()["cs_timing_modelling"]
    assert config["sttc_dt_ms"] == [10.0, 100.0, 1000.0]
    assert config["ss_predictor_sttc_dt_ms"] == 1.0
    assert config["minimum_session_duration_s"] == 9.0
    assert config["minimum_sessions_per_pair"] == 3
    assert config["minimum_cs_spikes_per_cell"] == 5
    assert config["minimum_experiments_for_cluster_inference"] == 10


def test_pair_axis_separations_project_signed_xy_before_absolute_value() -> None:
    settings = load_settings()["spatial_axes"]
    angles = (settings["mediolateral_angle_deg"], settings["parasagittal_angle_deg"])
    assert angles == (45.0, 135.0)
    ml, ps = pair_axis_separations((10.0, 10.0), (0.0, 0.0), *angles)
    assert ml == pytest.approx(np.sqrt(200.0))
    assert ps == pytest.approx(0.0, abs=1e-12)
    ml, ps = pair_axis_separations((-10.0, 10.0), (0.0, 0.0), *angles)
    assert ml == pytest.approx(0.0, abs=1e-12)
    assert ps == pytest.approx(np.sqrt(200.0))
    with pytest.raises(ValueError, match="finite X and Y"):
        pair_axis_separations((np.nan, 1.0), (0.0, 0.0), *angles)


def test_experiment_bootstrap_linear_band_preserves_complete_groups() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y = 1.0 + 2.0 * x
    experiments = np.array(["A", "A", "B", "B", "C", "C"])
    grid = np.array([1.5, 3.5, 5.5])
    low, high, n_valid = experiment_bootstrap_linear_band(
        x, y, experiments, grid, 200, np.random.default_rng(19)
    )
    assert n_valid == 200
    assert np.allclose(low, 1.0 + 2.0 * grid)
    assert np.allclose(high, 1.0 + 2.0 * grid)

    low, high, n_valid = experiment_bootstrap_linear_band(
        x[:2], y[:2], experiments[:2], grid, 200, np.random.default_rng(19)
    )
    assert n_valid == 0
    assert np.isnan(low).all() and np.isnan(high).all()


def test_grouped_effect_forest_separates_outcome_and_predictor_labels() -> None:
    rows = [
        {'outcome': outcome, 'model': model, 'estimate': estimate,
         'ci_low': estimate - 0.1, 'ci_high': estimate + 0.1,
         'annotation': 'ns  q=0.2', 'refits': [estimate - 0.01, estimate + 0.01]}
        for outcome in ('SS 1 ms', 'SS 10 ms')
        for model, estimate in (('Vm', 0.2), ('Distance', -0.3))
    ]
    fig, ax = plot_grouped_effect_forest(
        rows, [('SS 1 ms', 'SS STTC\n(1 ms)'), ('SS 10 ms', 'SS STTC\n(10 ms)')],
        ['Vm', 'Distance'], {'Vm': 'Vm r', 'Distance': 'Transverse distance'},
        {'Vm': '#0072B2', 'Distance': '#D55E00'},
        title='Test associations', subtitle='Standalone linear regressions',
    )
    assert len(fig.axes) == 3
    assert len(fig.axes[0].texts) == 2
    assert [item.get_text() for item in fig.axes[1].texts] == [
        'Vm r', 'Transverse distance', 'Vm r', 'Transverse distance',
    ]
    assert ax.get_xlim()[0] < -0.4 and ax.get_xlim()[1] > 0.3
    assert ax.get_ylim()[0] > ax.get_ylim()[1]
    plt.close(fig)


def test_microzone_methods_are_centralized_and_validated() -> None:
    from spike_analysis.notebook_config import settings_from_notebook
    settings = settings_from_notebook(Path(__file__).parent/'explore_microzone.ipynb')
    assert settings["microzone"]["cs"]["method"] == "baseline_only"
    assert settings["microzone"]["cs"]["primary_model"] == "baseline_spectral"
    assert settings["microzone"]["cs"]["parallel"]["primary"] == "baseline"
    assert settings["microzone"]["vm"]["method"] == "baseline_only"
    assert settings["microzone"]["cs"]["puff_mask_window_ms"] == [-100.0, 300.0]
    subthreshold = settings["subthreshold"]
    assert subthreshold["highpass_cutoff_hz"] == 0.5
    assert subthreshold["highpass_order"] == 2
    assert subthreshold["lowpass_cutoff_hz"] == 100.0
    assert subthreshold["lowpass_order"] == 4
    assert subthreshold["downsample_target_hz"] == 500.0
    assert subthreshold["minimum_shift_ms"] == 500.0
    assert vm_frequency_band_hz(settings) == (0.5, 100.0)
    assert settings["vm_microzone_benchmark"]["frequency_bands_hz"] == [[0.5, 100.0]]
    assert "data_folder" not in settings["microzone"]
    assert "datasets" not in settings["microzone_benchmark"]
    assert "datasets" not in settings["microzone_timing_search"]
    assert "datasets" not in settings["vm_microzone_benchmark"]
    named_folders = resolve_named_data_folders(settings)
    assert list(named_folders.values()) == [
        str(path) for path in resolve_data_folders(settings)
    ]
    assert len(named_folders) == len(resolve_data_folders(settings))
    assert all(named_folders)
    assert settings["ss_rate_correlation"]["bin_ms"] == 100.0
    with pytest.raises(AnalysisConfigError, match="microzone.cs.method"):
        settings_from_notebook(overrides={"microzone": {"cs": {"method": "not_a_method"}}})
    with pytest.raises(AnalysisConfigError, match="must contain only the shared"):
        settings_from_notebook(Path(__file__).parent/'explore_microzone.ipynb',overrides={
            "vm_microzone_benchmark": {"frequency_bands_hz": [[1.0, 100.0]]}
        })
    assert settings["events"]["analysis_window_ms"] == settings["events"]["plot_window_ms"]
    assert settings["events"]["ss"]["peth_smoothing_ms"] == 0.0
    assert settings["events"]["cs"]["peth_smoothing_ms"] == 0.0
    assert settings["events"]["vm"]["peth_smoothing_ms"] == 0.0
    assert settings["events"]["locomotion"]["ss"]["peth_smoothing_ms"] == 0.0
    assert 'bistability' not in settings
    local = _notebook_bistability_settings()
    validate_bistability_settings(local)
    assert local['threshold_lower_fraction'] == 0.25
    assert local['threshold_upper_fraction'] == 0.75
    with pytest.raises(AnalysisConfigError, match="bistability thresholds"):
        validate_bistability_settings(dict(local, threshold_lower_fraction=0.8))


def test_microzone_cluster_ordered_coupling_preserves_pair_values_and_color_limits() -> None:
    from spike_analysis.microzone import plot_selected_matrices
    from spike_analysis.notebook_config import settings_from_notebook
    settings = settings_from_notebook()
    raw = np.asarray([
        [1.0, 0.11, 0.12, 0.13],
        [0.11, 1.0, 0.23, 0.24],
        [0.12, 0.23, 1.0, 0.34],
        [0.13, 0.24, 0.34, 1.0],
    ])
    result = {
        "settings": settings,
        "dataset": SimpleNamespace(cell_names=[f"ROI{i}" for i in range(1, 5)]),
        "cs_solution": {"order": np.arange(4), "labels": np.array([2, 1, 2, 1])},
        "vm_solution": {"order": np.arange(4), "labels": np.array([1, 2, 1, 2])},
        "cs_evidence": SimpleNamespace(metadata={"raw_baseline_matrix": raw}),
        "vm_evidence": SimpleNamespace(metadata={"raw_baseline_matrix": -raw}),
    }
    before = raw.copy()
    original = plot_selected_matrices(result)
    grouped = plot_selected_matrices(result, cluster_ordered=True)
    for panel, (signal, expected_order) in enumerate((("cs", [1, 3, 0, 2]), ("vm", [0, 2, 1, 3]))):
        axis = grouped.axes[panel]
        actual = np.ma.asarray(axis.collections[0].get_array()).reshape(4, 4)
        source = result[f"{signal}_evidence"].metadata["raw_baseline_matrix"]
        expected = source[np.ix_(expected_order, expected_order)].copy()
        np.fill_diagonal(expected, np.nan)
        np.testing.assert_allclose(actual.filled(np.nan), expected, equal_nan=True)
        assert axis.collections[0].get_clim() == original.axes[panel].collections[0].get_clim()
        assert [tick.get_text() for tick in axis.get_xticklabels()] == [f"ROI{i + 1}" for i in expected_order]
        assert [tick.get_text() for tick in axis.get_yticklabels()] == [f"ROI{i + 1}" for i in expected_order]
        # Current slide formatting labels cluster identity without counts.
        label = "CS" if signal == "cs" else "Vm"
        assert {text.get_text() for text in axis.texts if text.get_text().startswith(label+" ")} == {
            f"{label} 1", f"{label} 2"}
    np.testing.assert_array_equal(raw, before)
    plt.close(original)
    plt.close(grouped)


def test_microzone_feature_space_uses_affinity_graph_without_refitting() -> None:
    from spike_analysis.microzone import _spectral_feature_table

    names = ["ROI1_UR", "ROI2_UR", "ROI3_UR", "ROI4_UR"]
    affinity = np.asarray([
        [1.00, 0.90, 0.15, 0.10],
        [0.90, 1.00, 0.12, 0.15],
        [0.15, 0.12, 1.00, 0.88],
        [0.10, 0.15, 0.88, 1.00],
    ])
    labels = np.asarray([1, 1, 2, 2])
    table = _spectral_feature_table(names, affinity, labels, seed=7)
    assert list(table["cell"]) == names
    np.testing.assert_array_equal(table["cluster"], labels)
    assert np.all(np.isfinite(table[["spectral_coordinate_1", "spectral_coordinate_2"]]))

    solution = {"similarity": affinity, "labels": labels}
    result = {
        "dataset": SimpleNamespace(cell_names=names),
        "settings": {"microzone": {"clustering": {"seed": 7}}},
        "cs_solution": solution,
        "vm_solution": solution,
        "feature_spaces": {"CS": table, "Vm": table},
    }
    figure = plot_cluster_feature_space(result)
    titles = [axis.get_title() for axis in figure.axes]
    assert any("CS spectral feature space" in title for title in titles)
    assert any("Vm spectral feature space" in title for title in titles)
    plt.close(figure)


def test_puff_switch_trials_full_windows_direction_and_cs() -> None:
    rows = puff_switch_trials(
        [100.0, 1000.0, 2000.0, 2800.0],
        [900.0, 1250.0, 2100.0, 2400.0],
        ['0->1', '1->0', '0->1', '1->0'],
        [1050.0, 2050.0], start_ms=0.0, stop_ms=3000.0, initial_state=0,
    )
    assert [row['eligible'] for row in rows] == [False, True, True, False]
    assert rows[0]['exclude_reason'] == 'incomplete_baseline_or_response'
    assert rows[1]['pre_state'] == 1
    assert rows[1]['baseline_switch'] and rows[1]['response_switch']
    assert rows[1]['first_switch_direction'] == '1->0'
    assert rows[1]['first_switch_latency_ms'] == 250.0
    assert rows[1]['puff_associated_cs']
    assert rows[2]['pre_state'] == 0
    assert not rows[2]['baseline_switch'] and rows[2]['response_switch']
    assert rows[2]['first_switch_direction'] == '0->1'
    assert rows[2]['first_switch_latency_ms'] == 100.0
    assert rows[3]['exclude_reason'] == 'incomplete_baseline_or_response'
    coincident = puff_switch_trials(
        [900.0], [900.0], ['0->1'], [], start_ms=0.0,
        stop_ms=2000.0, initial_state=0,
    )
    assert coincident[0]['exclude_reason'] == 'simultaneous_puff_and_switch'


def test_locomotion_onset_detection_and_session_resolution(tmp_path: Path) -> None:
    time_ms = np.arange(0.0, 2100.0, 100.0)
    velocity = np.zeros_like(time_ms)
    velocity[time_ms >= 1000.0] = 1.0
    events = detect_locomotion_onsets(time_ms, velocity, 0.3, 0.5, 0.5)
    assert np.array_equal(events, np.array([1000.0]))

    root = tmp_path / "PairA"
    behavior = root / "Behavior"
    behavior.mkdir(parents=True)
    import pandas as pd
    pd.DataFrame({"Time_s": time_ms / 1000.0, "Velocity_cm_s": velocity}).to_csv(
        behavior / "session_1.csv", index=False
    )
    settings = load_settings(overrides={"data": {"experiment_folders": [str(root)]}})
    session = {
        "experiment_folder": str(root),
        "npz_path": str(root / "spike_detection" / "session_1_analyzed.npz"),
        "session_name": "session_1",
    }
    resolved = session_event_times(session, settings, "locomotion")
    assert np.array_equal(resolved, np.array([1000.0]))
    assert session["locomotion_event_source"].startswith("behavior_csv:")


def test_sttc_and_correlogram() -> None:
    identical = np.array([10.0, 30.0, 50.0])
    shifted = identical + 0.5
    assert sttc(identical, identical, 0.0, 100.0, 1.0) > 0.99
    assert sttc(identical, shifted, 0.0, 100.0, 1.0) > 0.99
    lag, values = compute_correlogram(identical, identical, 1.0, 100.0, is_acg=True)
    assert lag.shape == values.shape
    assert values[np.argmin(np.abs(lag))] == 0.0


def test_multi_experiment_loading_does_not_align_unrelated_cells(tmp_path: Path) -> None:
    first = tmp_path / "experiment_a"
    second = tmp_path / "experiment_b"
    _write_session(first, "first", ["A", "B"])
    _write_session(second, "second", ["X", "Y", "Z"])
    settings = load_settings(
        overrides={"data": {"experiment_folders": [str(first), str(second)]}}
    )
    result = load_experiments([first, second], settings)
    assert len(result.sessions) == 2
    assert result.pooled_only
    assert result.sessions[0]["cell_ids"][0].startswith("experiment_a/")
    assert result.sessions[1]["cell_ids"][0].startswith("experiment_b/")


def test_sessions_within_one_experiment_are_pooled_by_cell_identity(tmp_path: Path) -> None:
    root = tmp_path / "PairA"
    _write_session(root, "session_1", ["ROI1", "ROI2"])
    _write_session(root, "session_2", ["ROI1", "ROI2"])
    settings = load_settings(
        overrides={
            "data": {"experiment_folders": [str(root)]},
            "significance": {"n_null_shuffles": 10},
        }
    )
    result = load_experiments([root], settings)
    experiments = group_sessions_by_experiment(result.sessions)
    assert len(experiments) == 1
    assert experiments[0]["n_sessions"] == 2

    table = pairwise_synchrony_table(result.sessions, settings, include_null=False)
    assert len(table) == 2
    assert set(table["spike_type"]) == {"SS", "CS"}
    assert table["n_sessions"].eq(2).all()
    assert table["session"].eq("pooled_2_sessions").all()

    lag, pooled = compute_segmented_correlogram(
        [np.array([0.0]), np.array([100.0])],
        [np.array([100.0]), np.array([0.0])],
        bin_ms=10.0,
        window_ms=20.0,
    )
    assert lag.shape == pooled.shape
    assert np.sum(pooled) == 0.0


def test_state_trace_preserves_seconds_long_levels_despite_startup_artifact() -> None:
    fs = 500.0
    t = np.arange(0.0, 20.0, 1.0 / fs)
    up = (t >= 5.0) & (t < 10.0)
    normalized_dff = np.where(up, -0.08, 0.02) + 0.002 * np.sin(2 * np.pi * 2 * t)
    normalized_dff[:25] = -0.90  # camera startup transient, not a Vm state
    state, clipped, spike_mask = state_detection_trace(
        normalized_dff, fs, [], [], negative_going=True,
    )
    assert clipped[:25].all()
    assert not spike_mask.any()
    assert np.isfinite(state).all()
    assert np.median(state[6_000:7_000]) < np.median(state[3_000:4_000])
    assert np.median(state[(t >= 6) & (t < 8)]) > np.median(state[(t >= 2) & (t < 4)])


def test_state_trace_excludes_only_initial_scanner_warmup() -> None:
    fs = 500.0
    t = np.arange(0.0, 4.0, 1.0 / fs)
    signal = 0.03 * np.sin(2 * np.pi * 0.6 * t)
    signal[:150] = -0.9
    state, clipped, spike_mask = state_detection_trace(
        signal, fs, [], [], negative_going=True, exclude_initial_ms=300.0,
    )
    retained, retained_clipped, retained_spike_mask = state_detection_trace(
        signal[150:], fs, [], [], negative_going=True,
    )
    assert np.isnan(state[:150]).all()
    assert clipped[:150].all()
    assert np.isfinite(state[150:]).all()
    np.testing.assert_allclose(state[150:], retained)
    np.testing.assert_array_equal(clipped[150:], retained_clipped)
    np.testing.assert_array_equal(spike_mask[150:], retained_spike_mask)


def test_state_trace_masks_ss_and_cs_before_slow_filtering() -> None:
    fs = 1000.0
    t = np.arange(0.0, 4.0, 1.0 / fs)
    baseline = 0.02 * np.sin(2 * np.pi * 0.4 * t)
    with_spikes = baseline.copy()
    with_spikes[998:1004] += 0.8   # SS at 1000 ms
    with_spikes[1992:2017] -= 0.9  # CS at 2000 ms
    state, _, spike_mask = state_detection_trace(
        with_spikes, fs, [1000.0], [2000.0], negative_going=False,
    )
    clean, _, _ = state_detection_trace(
        baseline, fs, [], [], negative_going=False,
    )
    assert spike_mask[998:1004].all()
    assert spike_mask[1992:2017].all()
    assert np.max(np.abs(state - clean)) < 0.02


def test_adaptive_trace_masks_spikes_and_preserves_indicator_polarity() -> None:
    fs = 1000.
    t = np.arange(5000)/fs
    baseline = .002*np.sin(2*np.pi*.7*t) + .003*t
    contaminated = baseline.copy()
    contaminated[998:1004] += .8
    contaminated[2192:2217] -= .9
    config = dict(lp=30., baseline='median', window_ms=1000.)
    trace, mask = adaptive_state_trace(contaminated,fs,[1000.],[2200.],
                                        negative_going=False,config=config)
    clean, _ = adaptive_state_trace(baseline,fs,[],[],negative_going=False,config=config)
    inverted, invmask = adaptive_state_trace(-contaminated,fs,[1000.],[2200.],
                                             negative_going=True,config=config)
    assert mask[998:1004].all() and mask[2192:2217].all()
    assert np.max(np.abs(trace-clean)) < .03
    np.testing.assert_allclose(inverted,trace)
    np.testing.assert_array_equal(mask,invmask)


def test_display_rolling_mean_is_centered_and_does_not_mutate_analysis_trace() -> None:
    trace = np.zeros(21)
    trace[10] = 9.0
    original = trace.copy()
    displayed = rolling_average_for_display(trace, 1000., 3.)
    np.testing.assert_allclose(displayed[9:12], [3., 3., 3.])
    np.testing.assert_allclose(displayed[:9], 0., atol=1e-12)
    np.testing.assert_array_equal(trace, original)
    disabled = rolling_average_for_display(trace, 1000., 0.)
    disabled[10] = 0.
    np.testing.assert_array_equal(trace, original)
    # Reflected edges keep constant fluorescence constant, with no zero-padding dips.
    np.testing.assert_allclose(rolling_average_for_display(np.full(50, 600.), 1000., 11.), 600.)
    with_gap = np.ones(21)
    with_gap[10] = np.nan
    shown = rolling_average_for_display(with_gap, 1000., 3.)
    assert np.isnan(shown[10])
    np.testing.assert_allclose(shown[np.isfinite(shown)], 1.)


def test_display_frame_mean_uses_exact_frame_count_independent_of_sampling_rate() -> None:
    trace = np.zeros(21)
    trace[10] = 12.
    first = rolling_average_for_display(trace, 500., window_frames=3)
    second = rolling_average_for_display(trace, 5600., window_frames=3)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first[9:12], [4., 4., 4.])
    even = rolling_average_for_display(trace, 5600., window_frames=2)
    assert np.count_nonzero(even) == 2
    np.testing.assert_allclose(even[even != 0], [6., 6.])
    np.testing.assert_array_equal(rolling_average_for_display(trace, 5600., window_frames=0), trace)
    with pytest.raises(ValueError, match='frames'):
        rolling_average_for_display(trace, 5600., window_frames=2.5)


@pytest.mark.parametrize('scale', [0., -1., np.nan, np.inf])
def test_adaptive_sensitivity_scale_must_be_positive_finite(scale: float) -> None:
    local = _notebook_bistability_settings()
    with pytest.raises(AnalysisConfigError, match='threshold_scale'):
        validate_bistability_settings(dict(local, adaptive=dict(local['adaptive'], threshold_scale=scale)))


def test_direct_amplitude_thresholds_ignore_noise_scale_and_dimensionless_multiplier() -> None:
    fs = 1000.
    config = dict(mode='hysteresis', noise='mad', threshold_units='percent_dff',
                  down_entry_percent=3., up_return_percent=.5)
    results = []
    for noise_sd, multiplier in ((.05, .1), (.3, 50.)):
        x = np.random.default_rng(13).normal(0, noise_sd, 4000)
        x[1000:1100] = -4.
        x[2000:2100] = -2.5
        labels, info = decode_adaptive_states(x, fs, config, threshold_scale=multiplier)
        assert info['lower_threshold'] == -3.
        assert info['upper_threshold'] == -.5
        assert labels[1040] == 0 and labels[2040] == 1
        results.append(labels)
    np.testing.assert_array_equal(*results)


def test_direct_amplitude_settings_reject_reversed_hysteresis_thresholds() -> None:
    local = _notebook_bistability_settings()
    config = dict(local['adaptive'], threshold_units='percent_dff',
                  down_entry_percent=1., up_return_percent=2.)
    with pytest.raises(AnalysisConfigError, match='Direct amplitude entry'):
        validate_bistability_settings(dict(local, adaptive=config))


def test_adaptive_50_ms_floor_and_sensitivity_change_actual_labels() -> None:
    fs=1000.;rng=np.random.default_rng(12)
    trace=rng.normal(0,.10,5000)
    trace[1000:1080]-=4.0
    trace[2000:2030]-=4.0
    config=dict(mode='hysteresis',noise='mad',enter=3.,leave=1.)
    labels,_=decode_adaptive_states(trace,fs,config,min_state_ms=50.)
    assert labels[1040]==0
    assert labels[2015]==1
    cuts=np.r_[0,np.flatnonzero(np.diff(labels))+1,len(labels)]
    assert np.min(np.diff(cuts))*1000/fs >= 50.
    stricter,_=decode_adaptive_states(trace,fs,config,min_state_ms=50.,threshold_scale=30.)
    assert np.all(stricter==1)
    flat,_=decode_adaptive_states(np.zeros(1000),fs,config,min_state_ms=50.)
    assert np.all(flat==1)


def test_adaptive_rare_events_are_not_gated_by_global_gaussian_screen() -> None:
    rng=np.random.default_rng(17);fs=500.
    trace=rng.normal(0,.1,5000);trace[1000:1040]-=3.
    excluded=np.zeros(len(trace),bool);excluded[200:215]=True
    fit=dict(fit_max_hz=80.,gmm_n_init=1,lower_mode_gap_fraction=.25,upper_mode_gap_fraction=.75)
    screen=dict(min_state_ms=50.,random_seed=1393,min_bic_gain=10.,min_mode_separation_d=2.,
                min_component_weight=.1,min_state_occupancy=.05,min_transitions=2,
                min_switch_amount_fraction=.75,adaptive_threshold_scale=1.)
    state=fit_state_model(trace,fs,fit,screen,exclusion_mask=excluded,method='adaptive',
                          decoder_config=dict(mode='hysteresis',noise='mad',enter=3.,leave=1.))
    assert state['labels'][1020]==0
    assert not state['is_bistable_session']
    assert not excluded[state['fit_idx']].any()
    assert state['decoder_method']=='adaptive'


def test_switch_amount_preserves_short_large_changes_and_removes_long_weak_ones() -> None:
    labels = np.r_[np.zeros(400, dtype=np.int8), np.ones(150, dtype=np.int8),
                   np.zeros(450, dtype=np.int8)]
    strong = np.where(labels == 1, 5.0, 0.0)
    clean, amounts, fractions = clean_state_switches(
        strong, labels, mode_gap=5.0, min_amount_fraction=0.75, fs=1000.0,
    )
    np.testing.assert_array_equal(clean, labels)
    np.testing.assert_allclose(amounts, [5.0, 5.0])
    np.testing.assert_allclose(fractions, [1.0, 1.0])

    weak = np.where(labels == 1, 1.0, 0.0)
    clean, amounts, fractions = clean_state_switches(
        weak, labels, mode_gap=5.0, min_amount_fraction=0.75, fs=1000.0,
    )
    assert np.all(clean == 0)
    assert amounts.size == fractions.size == 0

    long_labels = np.r_[np.zeros(400, dtype=np.int8), np.ones(1000, dtype=np.int8),
                        np.zeros(450, dtype=np.int8)]
    long_weak = np.where(long_labels == 1, 1.0, 0.0)
    clean, _, _ = clean_state_switches(
        long_weak, long_labels, mode_gap=5.0, min_amount_fraction=0.75, fs=1000.0,
    )
    assert np.all(clean == 0)

    dim_clean, _, _ = clean_state_switches(
        strong * 0.1, labels, mode_gap=0.5, min_amount_fraction=0.75, fs=1000.0,
    )
    np.testing.assert_array_equal(dim_clean, labels)


def test_cs_transition_links_direction_and_recording_edges() -> None:
    linked = cs_transition_links(
        [20., 150., 195., 300., 870., 950.], [80., 200., 900.],
        ['0->1', '1->0', '0->1'], start_ms=0., stop_ms=1000.,
        initial_state=0, window_ms=100.,
    )
    np.testing.assert_array_equal(linked['transition_eligible'], [False, True, True])
    np.testing.assert_array_equal(linked['transition_linked'], [False, True, True])
    np.testing.assert_array_equal(linked['cs_eligible'], [True, True, True, True, True, False])
    np.testing.assert_array_equal(linked['cs_linked'], [True, True, True, False, True, False])
    np.testing.assert_array_equal(linked['cs_pre_state'], [0, 1, 1, 0, 0, 1])
    np.testing.assert_allclose(linked['transition_lag_ms'], [60., 5., 30.])


def test_cs_transition_links_excludes_simultaneous_and_invalid_direction() -> None:
    linked = cs_transition_links([200.], [200.], ['0->1'], start_ms=0.,
                                 stop_ms=400., initial_state=0, window_ms=100.)
    assert not linked['transition_linked'][0]
    assert not linked['cs_eligible'][0]
    assert not linked['cs_linked'][0]
    with pytest.raises(ValueError, match='Directions'):
        cs_transition_links([150.], [200.], ['1->0'], start_ms=0.,
                            stop_ms=400., initial_state=0)


def test_subthreshold_and_matrix_export(tmp_path: Path) -> None:
    root = tmp_path / "experiment"
    _write_session(root, "recording", ["A", "B"])
    settings = load_settings(overrides={"data": {"experiment_folders": [str(root)]}})
    result = load_experiments([root], settings)
    processed = build_subthreshold_dataset(result.sessions, settings)
    assert processed[0]["subthreshold"].shape == processed[0]["raw_data"].shape
    assert processed[0]["analysis_vm"].shape[0] < processed[0]["subthreshold"].shape[0]
    assert processed[0]["analysis_vm_time_ms"].shape[0] == processed[0]["analysis_vm"].shape[0]
    assert processed[0]["analysis_vm_fs"] == pytest.approx(500.0)
    assert processed[0]["spike_mask"].shape == processed[0]["raw_data"].shape
    assert processed[0]["spike_mask"].dtype == bool

    matrix = compute_synchrony_matrix(
        processed[0]["spike_times_ss"],
        float(processed[0]["time_ms"][0]),
        float(processed[0]["time_ms"][-1]),
        "ss",
        settings,
    )
    assert np.isnan(np.diag(matrix)).all()
    apply_plot_style(settings)
    q_values = np.array([[np.nan, 0.0009], [0.0009, np.nan]])
    fig, ax = plot_correlation_matrix(
        matrix, ["A", "B"], settings, "Test", q_values=q_values
    )
    fig.canvas.draw()
    diagonal_positions = {(0.5, 0.5), (1.5, 1.5)}
    assert not any(tuple(text.get_position()) in diagonal_positions for text in ax.texts)
    assert any("***" in text.get_text() for text in ax.texts)
    q_labels = [text for text in ax.texts if text.get_text().startswith("q")]
    star_labels = [text for text in ax.texts if text.get_text() == "***"]
    assert q_labels and star_labels
    assert all(
        q.get_position()[1] < star.get_position()[1]
        for q, star in zip(q_labels, star_labels)
    )
    assert len(fig.axes) == 2
    assert abs(fig.axes[0].get_position().height - fig.axes[1].get_position().height) < 1e-6
    paths = save_figure(fig, tmp_path / "figures", "matrix", settings)
    svg_path = next(path for path in paths if path.suffix == ".svg")
    svg = svg_path.read_text(encoding="utf-8")
    assert "<text" in svg
    assert format_probability(0.001, "q") == "q=0.00100"
    assert format_probability(0.01234, "q") == "q=0.0123"

    null_settings = load_settings(
        overrides={
            "data": {"experiment_folders": [str(root)]},
            "subthreshold": {"n_null_shuffles": 5},
        }
    )
    vm_table = subthreshold_pair_table(processed, null_settings)
    assert {
        "vm_pearson_r", "vm_spearman_rho", "pearson_p", "pearson_q",
        "spearman_p", "spearman_q", "p", "q", "z",
    }.issubset(vm_table.columns)


def test_ss_rate_correlation_uses_100_ms_spearman_bins() -> None:
    time_ms = np.arange(0.0, 5000.0, 1.0)
    common = np.arange(100.0, 4900.0, 200.0)
    session = {
        "experiment_name": "experiment",
        "experiment_folder": "/tmp/experiment",
        "session_name": "recording",
        "time_ms": time_ms,
        "duration_ms": float(time_ms[-1] - time_ms[0]),
        "n_cells": 2,
        "cell_names": ["A", "B"],
        "cell_ids": ["experiment/A", "experiment/B"],
        "spike_times_ss": [common, common + 5.0],
        "spike_times_cs": [np.array([]), np.array([])],
    }
    settings = load_settings(
        overrides={
            "data": {"experiment_folders": ["/tmp/experiment"]},
            "ss_rate_correlation": {"n_null_shuffles": 5},
        }
    )
    table = ss_rate_correlation_table([session], settings)
    assert len(table) == 1
    assert table.iloc[0]["bin_ms"] == 100.0
    assert table.iloc[0]["ss_spearman_rho"] > 0.9


def test_zero_switch_amount_disables_amplitude_cleanup() -> None:
    # Even a reversed run-level difference must not relabel a duration-cleaned
    # Gaussian sequence when the optional amplitude gate is explicitly off.
    labels = np.repeat([0, 1, 0], 100).astype(np.int8)
    trace = np.repeat([1., -1., 1.], 100)
    clean, amounts, fractions = clean_state_switches(trace, labels, 2., 0., 1000.)
    np.testing.assert_array_equal(clean, labels)
    np.testing.assert_allclose(amounts, [-2., -2.])
    np.testing.assert_allclose(fractions, [-1., -1.])


def test_gaussian_notebook_uses_same_preprocessing_and_valid_settings() -> None:
    gaussian = _notebook_bistability_settings('bistability_gaussian.ipynb')
    adaptive = _notebook_bistability_settings()
    validate_bistability_settings(gaussian)
    assert gaussian['decoder'] == 'gmm'
    for key in ('window_ms', 'lp', 'baseline'):
        assert gaussian['state_preprocessing'][key] == adaptive['adaptive'][key]
    assert gaussian['state_preprocessing']['window_ms'] == 5000.
    assert gaussian['puff'] == adaptive['puff']


def test_gaussian_decoder_recovers_known_states_and_rejects_brief_excursion() -> None:
    fs = 500.; rng = np.random.default_rng(43)
    trace = -2. + rng.normal(0., .08, 3000)
    trace[500:1000] += 4.; trace[1500:2250] += 4.; trace[2500:2525] += 4.
    excluded = np.zeros(len(trace), bool); excluded[505:515] = True
    fit = dict(fit_max_hz=80., gmm_n_init=3, lower_mode_gap_fraction=.25,
               upper_mode_gap_fraction=.75)
    config = dict(min_state_ms=100., random_seed=1393, min_switch_amount_fraction=0.,
                  min_bic_gain=10., min_mode_separation_d=2., min_component_weight=.1,
                  min_state_occupancy=.05, min_transitions=2)
    state = fit_state_model(trace, fs, fit, config, method='gmm', exclusion_mask=excluded)
    np.testing.assert_array_equal(state['transition_idx'], [500, 1000, 1500, 2250])
    np.testing.assert_array_equal(state['labels'][[250, 750, 1250, 2000, 2510]], [0, 1, 0, 1, 0])
    assert not excluded[state['fit_idx']].any()


def test_session_median_preserves_long_plateau_erased_by_local_baseline() -> None:
    fs = 100.; t = np.arange(3000)/fs
    # A 10-s level occupies the whole central rolling window. All other
    # filtering/masking is identical; only the baseline reference changes.
    dff = np.where((t >= 10.) & (t < 20.), -.10, 0.)
    common = dict(window_ms=5000., lp=10.)
    local, _ = adaptive_state_trace(dff, fs, [], [], negative_going=False,
                                    config=dict(common, baseline='median'))
    preserved, _ = adaptive_state_trace(dff, fs, [], [], negative_going=False,
                                        config=dict(common, baseline='session_median'))
    assert abs(np.median(local[(t > 14.) & (t < 16.)])) < .1
    assert np.median(preserved[(t > 14.) & (t < 16.)]) < -9.9
    # The alternative changes only the reference: both outer levels stay near 0.
    assert abs(np.median(preserved[(t > 3.) & (t < 5.)])) < .1
