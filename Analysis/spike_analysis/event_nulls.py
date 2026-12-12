"""Memory-bounded evaluation of the existing event-window shift null."""

import numpy as np
from scipy.stats import rankdata


def event_shift_null(records, metric, shift_rows, batch_size=512):
    """Match _event_segment_pool for each prescribed set of full-session shifts.

    Rank within each extracted window, not across the full recording. Paired
    finite masks and the historical nominal-window Fisher weights are retained.
    """
    n = len(shift_rows)
    result = np.full(n, np.nan)
    for start in range(0, n, batch_size):
        rows = shift_rows[start:start + batch_size]
        sums, weights = np.zeros(len(rows)), np.zeros(len(rows))
        for r, record in enumerate(records):
            available = np.array([row[r] is not None for row in rows])
            if not available.any():
                continue
            shifts = np.array([row[r] if row[r] is not None else 0 for row in rows])
            for indices in record['indices']:
                if len(indices) < 4:
                    continue
                a = np.broadcast_to(record['a'][indices], (len(rows), len(indices)))
                b = record['b'][(indices[None, :] - shifts[:, None]) % len(record['b'])]
                good = np.isfinite(a) & np.isfinite(b)
                count = good.sum(axis=1)
                denom = np.maximum(count, 1)
                a, b = np.where(good, a, 0.), np.where(good, b, 0.)
                x = np.where(good, a - (a.sum(axis=1)/denom)[:, None], 0.)
                y = np.where(good, b - (b.sum(axis=1)/denom)[:, None], 0.)
                xx, yy = np.sum(x*x, axis=1), np.sum(y*y, axis=1)
                valid = available & (count >= 4) & (xx/denom > 1e-24) & (yy/denom > 1e-24)
                if metric == 'spearman':
                    if good.all():
                        # The unshifted reference window is identical in every draw.
                        x = np.broadcast_to(rankdata(a[0]), a.shape)
                        y = rankdata(b, axis=1)
                    else:
                        x = rankdata(np.where(good, a, np.nan), axis=1, nan_policy='omit')
                        y = rankdata(np.where(good, b, np.nan), axis=1, nan_policy='omit')
                    x = np.where(good, x - ((count+1)/2)[:, None], 0.)
                    y = np.where(good, y - ((count+1)/2)[:, None], 0.)
                    xx, yy = np.sum(x*x, axis=1), np.sum(y*y, axis=1)
                scale = np.sqrt(xx*yy)
                corr = np.divide(np.sum(x*y, axis=1), scale,
                                 out=np.zeros(len(rows)), where=scale > 0)
                weight = max(len(indices)-3, 1)
                sums += np.where(valid, np.arctanh(np.clip(corr, -.999999, .999999))*weight, 0.)
                weights += valid*weight
        result[start:start + len(rows)] = np.tanh(np.divide(
            sums, weights, out=np.full(len(rows), np.nan), where=weights > 0))
    return result


def event_shift_null_target(records, target, metric, shift_rows, batch_size=128):
    """Evaluate one target cell against all earlier cells using shared valid shifts.

    Every pair retains the same marginal full-recording circular-shift null.
    Reusing target windows across pairs avoids ranking the same shifted trace
    repeatedly. Nonfinite recordings use the established pairwise evaluator.
    """
    n_draws = len(shift_rows)
    if target < 1:
        return np.empty((n_draws, 0), dtype=float)
    if any(not np.isfinite(record['values']).all() for record in records):
        columns = []
        for source in range(target):
            pair_records = [
                {'a': record['values'][:, source], 'b': record['values'][:, target],
                 'indices': record['indices']}
                for record in records
            ]
            columns.append(event_shift_null(pair_records, metric, shift_rows, batch_size))
        return np.column_stack(columns)

    result = np.full((n_draws, target), np.nan, dtype=float)
    for start in range(0, n_draws, batch_size):
        rows = shift_rows[start:start + batch_size]
        sums = np.zeros((len(rows), target), dtype=float)
        weights = np.zeros((len(rows), target), dtype=float)
        for session_index, record in enumerate(records):
            available = np.array([row[session_index] is not None for row in rows])
            if not available.any():
                continue
            shifts = np.array([
                row[session_index] if row[session_index] is not None else 0
                for row in rows
            ], dtype=int)
            values = record['values']
            for indices in record['indices']:
                if len(indices) < 4:
                    continue
                reference = values[indices, :target]
                shifted = values[(indices[None, :] - shifts[:, None]) % len(values), target]
                if metric == 'spearman':
                    reference = rankdata(reference, axis=0)
                    shifted = rankdata(shifted, axis=1)
                x = reference - reference.mean(axis=0)
                y = shifted - shifted.mean(axis=1, keepdims=True)
                xx = np.sum(x*x, axis=0)
                yy = np.sum(y*y, axis=1)
                scale = np.sqrt(yy[:, None] * xx[None, :])
                corr = np.divide(y @ x, scale, out=np.zeros_like(scale), where=scale > 0)
                valid = (available[:, None] & (xx[None, :] / len(indices) > 1e-24)
                         & (yy[:, None] / len(indices) > 1e-24))
                weight = max(len(indices) - 3, 1)
                sums += np.where(valid, np.arctanh(np.clip(corr, -.999999, .999999))*weight, 0.)
                weights += valid * weight
        result[start:start + len(rows)] = np.tanh(np.divide(
            sums, weights, out=np.full_like(sums, np.nan), where=weights > 0))
    return result
