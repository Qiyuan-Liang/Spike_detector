"""Behavior matching must not cross acquisition-folder boundaries."""

import pytest

from spike_analysis import load_settings
from spike_analysis.events import find_behavior_csv


def _behavior(root, name):
    path = root / 'behavior' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('Time_s,Arduino_State\n0,0\n1,1\n')
    return path.resolve()


def _session(root):
    return dict(experiment_folder=str(root), session_name='puff_4',
                npz_path=str(root / 'PCs/spike_detection/puff_4_analyzed.npz'))


def test_source_folder_wins_over_parent_recursive_matches(tmp_path):
    _behavior(tmp_path / 'GrC3', 'B53_puff_4_20261203_105213.csv')
    expected = _behavior(tmp_path / 'PCs', 'B53_puff_4_20261203_155412.csv')
    _behavior(tmp_path, 'B53_puff_4_20261203_170000.csv')
    assert find_behavior_csv(_session(tmp_path), load_settings()) == expected


def test_missing_local_behavior_does_not_borrow_sibling_events(tmp_path):
    _behavior(tmp_path / 'GrC3', 'B53_puff_4_20261203_105213.csv')
    assert find_behavior_csv(_session(tmp_path), load_settings()) is None
    expected = _behavior(tmp_path, 'B53_puff_4_20261203_155412.csv')
    assert find_behavior_csv(_session(tmp_path), load_settings()) == expected


def test_ambiguity_inside_recording_still_reports_full_paths(tmp_path):
    first = _behavior(tmp_path / 'PCs', 'B53_puff_4_20261203_105213.csv')
    second = _behavior(tmp_path / 'PCs', 'B53_puff_4_20261203_155412.csv')
    with pytest.raises(RuntimeError) as error:
        find_behavior_csv(_session(tmp_path), load_settings())
    assert str(first) in str(error.value) and str(second) in str(error.value)


def test_metadata_sidecars_are_not_behavior_candidates(tmp_path):
    expected = _behavior(tmp_path / 'PCs', 'B53_puff_4_20261203_155412.csv')
    _behavior(tmp_path / 'PCs', '._B53_puff_4_20261203_155412.csv')
    assert find_behavior_csv(_session(tmp_path), load_settings()) == expected
