import numpy as np
import pytest

from spike_analysis.event_nulls import event_shift_null
from spike_analysis.workflows import _event_segment_pool


@pytest.mark.parametrize('metric', ['pearson', 'spearman'])
@pytest.mark.parametrize('missing', [False, True])
def test_batched_null_matches_direct(metric, missing):
    rng = np.random.default_rng(8)
    records = []
    for n in (111, 203):
        a, b = rng.integers(0, 7, size=(2, n)).astype(float)
        if missing:
            a[::5], b[::9] = np.nan, np.nan
        records.append(dict(a=a, b=b, indices=[np.arange(3), np.arange(10, 53), np.arange(n-20, n)]))
    shifts = [[None, None], [0, 0]] + [list(rng.integers(5, 100, size=2)) for _ in range(33)]
    expected = [_event_segment_pool(records, metric, True, row) for row in shifts]
    np.testing.assert_allclose(event_shift_null(records, metric, shifts, batch_size=7), expected,
                               atol=2e-14, equal_nan=True)


def test_degenerate_windows():
    records = [dict(a=np.ones(20), b=np.arange(20), indices=[np.arange(20)])]
    assert np.isnan(event_shift_null(records, 'spearman', [[1], [None]])).all()
    assert np.isnan(event_shift_null([], 'pearson', [[], []])).all()
