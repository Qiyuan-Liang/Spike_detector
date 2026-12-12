"""Amplitude-bimodality summaries and explicitly scoped cell-session selection."""
from __future__ import annotations
import numpy as np
import pandas as pd


def ashman_bimodality_tables(records, threshold=2.0):
    """Classify each whole cell-session fit with the strict rule D > threshold.

    Pool session counts within each experiment/cell, not across identically named
    ROIs from different experiments. Non-finite or negative D is unavailable,
    excluded from valid-session denominators and never counted as non-bimodal.
    No BIC, component weight, occupancy, duration or switch criterion is applied.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Ashman D threshold must be finite and positive')
    columns=['experiment_folder','dataset','session','cell','ashman_d']
    sessions=pd.DataFrame(records).copy()
    if sessions.empty:sessions=pd.DataFrame(columns=columns)
    missing=set(columns)-set(sessions)
    if missing:raise ValueError(f'Missing cell-session fields: {sorted(missing)}')
    if sessions.duplicated(['experiment_folder','session','cell']).any():
        raise ValueError('Cell-session records must be unique within each experiment')
    sessions['ashman_d']=pd.to_numeric(sessions.ashman_d,errors='coerce')
    valid=np.isfinite(sessions.ashman_d)&sessions.ashman_d.ge(0)
    bimodal=valid&sessions.ashman_d.gt(threshold)
    sessions['fit_available']=valid
    sessions['is_bimodal']=pd.array(np.where(valid,bimodal,None),dtype='boolean')
    sessions['bimodality_class']=np.where(~valid,'Unavailable',np.where(bimodal,'Bimodal','Does not meet D criterion'))
    sessions['ashman_d_threshold']=float(threshold)
    sessions['_bimodal']=bimodal.astype(int)
    sessions['_non_bimodal']=(valid&~bimodal).astype(int)
    cells=sessions.groupby(['experiment_folder','dataset','cell'],as_index=False).agg(
        n_sessions_total=('session','size'),n_sessions_valid=('fit_available','sum'),
        n_bimodal_sessions=('_bimodal','sum'),n_non_bimodal_sessions=('_non_bimodal','sum'))
    cells['n_unavailable_sessions']=cells.n_sessions_total-cells.n_sessions_valid
    den=cells.n_sessions_valid.replace(0,np.nan)
    cells['bimodal_session_fraction']=cells.n_bimodal_sessions/den
    cells['non_bimodal_session_fraction']=cells.n_non_bimodal_sessions/den
    cells['ashman_d_threshold']=float(threshold)
    total=int(valid.sum())
    counts=[('Bimodal',int(bimodal.sum())),
            ('Does not meet D criterion',int((valid&~bimodal).sum()))]
    summary=pd.DataFrame([
        dict(bimodality_class=name,n_cell_sessions=count,
             fraction_of_valid_sessions=count/total if total else np.nan,
             n_valid_cell_sessions=total,n_total_cell_sessions=len(sessions),
             n_unavailable_cell_sessions=int((~valid).sum()),ashman_d_threshold=float(threshold))
        for name,count in counts])
    return sessions.drop(columns=['_bimodal','_non_bimodal']),cells,summary


def select_ashman_analyses(analyses, threshold=2.0):
    """Return original analysis objects with finite D > threshold, without mutation.

    Apply this explicitly to requested summaries; never replace the caller's
    full analysis collection. Zero-switch recordings still qualify if D passes.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Ashman D threshold must be finite and positive')
    return [a for a in analyses
            if np.isfinite(a['state'].get('separation_d',np.nan))
            and a['state']['separation_d'] > threshold]
