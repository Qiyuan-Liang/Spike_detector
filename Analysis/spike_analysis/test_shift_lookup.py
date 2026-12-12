import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from spike_analysis.shift_lookup import circular_pearson_lookup
from spike_analysis.config import load_settings
from spike_analysis import workflows


@pytest.mark.parametrize('n', [51, 64, 101, 1024])
@pytest.mark.parametrize('ranked', [False, True])
def test_lookup_matches_each_direct_shift(n, ranked):
    rng = np.random.default_rng(11)
    a, b = rng.integers(0, 8, size=(2, n)).astype(float)
    if ranked:
        a, b = rankdata(a), rankdata(b)
    expected = [np.corrcoef(a, np.roll(b, k))[0, 1] for k in range(n)]
    np.testing.assert_allclose(circular_pearson_lookup(a, b), expected, atol=2e-14)


def test_whole_table_preserves_inference(monkeypatch):
    rng = np.random.default_rng(19)
    sessions = []
    for index in range(2):
        values = rng.normal(size=(130, 3))
        values[5, 0] = np.nan
        sessions.append(dict(experiment_folder='test', experiment_name='test',
                             session_name=str(index), cell_names=['a', 'b', 'c'],
                             cell_ids=[0, 1, 2], n_cells=3, duration_ms=1300,
                             analysis_vm=values, subthreshold=values, fs=100,
                             analysis_vm_fs=100))
    settings = load_settings()
    settings['subthreshold']['n_null_shuffles'] = 100
    fast = workflows.subthreshold_pair_table(sessions, settings)
    monkeypatch.setattr(workflows, 'circular_pearson_lookup',
                        lambda a, b: np.array([np.corrcoef(a, np.roll(b, k))[0, 1]
                                              for k in range(len(a))]))
    direct = workflows.subthreshold_pair_table(sessions, settings)
    pd.testing.assert_frame_equal(fast, direct, atol=1e-12, rtol=1e-12)


def test_flat_and_invalid_inputs():
    assert np.isnan(circular_pearson_lookup(np.ones(50), np.arange(50))).all()
    with pytest.raises(ValueError):
        circular_pearson_lookup([1, np.nan], [1, 2])
