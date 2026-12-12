"""Single-ROI recordings retain response analysis without inventing cell pairs."""

import numpy as np
import pytest

from spike_analysis import build_subthreshold_dataset, load_settings, resolve_data_folders
from spike_analysis import workflows
from spike_analysis.config import AnalysisConfigError


def test_single_roi_tables_and_event_responses(monkeypatch):
    settings = load_settings()
    time = np.arange(4000., dtype=float)
    session = dict(
        experiment_name='one', experiment_folder='/one', session_name='trial',
        cell_names=['A'], cell_ids=['one/A'], n_cells=1, duration_ms=3999.,
        time_ms=time, fs=1000., fs_from_time=1000.,
        raw_data=(100 + np.sin(time/75))[:, None],
        spike_times_ss=[np.arange(200., 3900., 30.)],
        spike_times_cs=[np.arange(500., 3500., 500.)],
    )
    monkeypatch.setattr(workflows, 'session_event_times', lambda *args: np.array([1000., 2200.]))
    sessions = [session]
    processed = build_subthreshold_dataset(sessions, settings)
    tables = [
        workflows.pairwise_synchrony_table(sessions, settings),
        workflows.ss_rate_correlation_table(sessions, settings),
        workflows.subthreshold_pair_table(processed, settings),
    ]
    for event in ('air_puff', 'locomotion'):
        for function, data in (
            (workflows.event_window_synchrony_table, sessions),
            (workflows.event_pair_correlogram_table, sessions),
            (workflows.event_ss_rate_correlation_table, sessions),
            (workflows.event_vm_correlation_table, processed),
        ):
            table, skipped = function(data, settings, event)
            assert not skipped
            tables.append(table)
        modulation, _ = workflows.event_modulation_table(sessions, settings, event)
        assert len(modulation) == 4
        for spike_type in ('ss', 'cs'):
            _, curves = workflows.event_rate_curves_by_cell(sessions, spike_type, settings, event)
            assert list(curves) == [('/one', 'one', 'A')]
            assert len(next(iter(curves.values()))) == 2
        _, curves = workflows.event_vm_curves_by_cell(processed, settings, event)
        assert len(next(iter(curves.values()))) == 2
    for table in tables:
        assert table.empty
        assert 'cell_i' in table and 'cell_j' in table
    assert tables[0].groupby('spike_type')['value'].count().empty
    assert tables[2]['vm_pearson_r'].empty


def test_notebook_paths_override_environment_without_yaml_paths(monkeypatch):
    monkeypatch.setenv('ANALYSIS_DATA_FOLDERS', '/wrong/input')
    settings = load_settings(overrides={
        '_input_source': 'notebook-local',
        'data': {'experiment_folders': ['/notebook/one', '/notebook/two']},
    })
    assert [str(p) for p in resolve_data_folders(settings)] == ['/notebook/one', '/notebook/two']
    monkeypatch.delenv('ANALYSIS_DATA_FOLDERS')
    with pytest.raises(AnalysisConfigError, match='select DATA_FOLDERS'):
        resolve_data_folders(load_settings())
