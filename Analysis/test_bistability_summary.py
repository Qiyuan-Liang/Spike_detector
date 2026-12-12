"""Ashman-D-only classification, denominator and experiment identity checks."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spike_analysis.bistability_summary import ashman_bimodality_tables


def row(d,session='s1',cell='roi',experiment='e'):
    return dict(experiment_folder=experiment,dataset='same_display_name',session=session,cell=cell,ashman_d=d)


def test_strict_threshold_and_no_extra_gates():
    records=[row(2.,'a'),row(2.000001,'b'),row(1.9,'c')]
    records[1].update(bic_gain=-1000.,occupancy=.001,n_transitions=0)
    sessions,cells,summary=ashman_bimodality_tables(records)
    assert sessions.is_bimodal.tolist()==[False,True,False]
    assert cells.n_bimodal_sessions.item()==1 and cells.n_non_bimodal_sessions.item()==2
    assert cells.bimodal_session_fraction.item()==pytest.approx(1/3)
    assert summary.n_cell_sessions.tolist()==[1,2]


def test_missing_fits_excluded_from_valid_denominator():
    records=[row(3.,'a'),row(np.nan,'b'),row(np.inf,'c'),row(-1.,'d'),row(1.,'e')]
    sessions,cells,summary=ashman_bimodality_tables(records)
    assert cells.n_sessions_total.item()==5 and cells.n_sessions_valid.item()==2
    assert cells.n_unavailable_sessions.item()==3
    assert cells.bimodal_session_fraction.item()==.5
    assert sessions.is_bimodal.isna().sum()==3
    assert summary.n_unavailable_cell_sessions.unique().tolist()==[3]
    np.testing.assert_allclose(summary.fraction_of_valid_sessions,[.5,.5])


def test_same_roi_names_in_different_experiments_remain_separate():
    _,cells,_=ashman_bimodality_tables([row(3.,experiment='one'),row(1.,experiment='two')])
    assert len(cells)==2
    assert cells.set_index('experiment_folder').bimodal_session_fraction.to_dict()=={'one':1.,'two':0.}


def test_unavailable_only_and_empty_inputs_do_not_become_non_bimodal():
    _,cells,summary=ashman_bimodality_tables([row(np.nan)])
    assert cells.n_non_bimodal_sessions.item()==0 and np.isnan(cells.bimodal_session_fraction.item())
    assert summary.n_cell_sessions.sum()==0 and summary.fraction_of_valid_sessions.isna().all()
    sessions,cells,summary=ashman_bimodality_tables([])
    assert sessions.empty and cells.empty and summary.n_cell_sessions.sum()==0


def test_duplicate_cell_session_is_rejected():
    with pytest.raises(ValueError,match='unique'):
        ashman_bimodality_tables([row(3.),row(1.)])


def test_analysis_selection_is_strict_scoped_and_keeps_zero_switch_recording():
    from spike_analysis.bistability_summary import select_ashman_analyses
    a=[{'state':{'separation_d':d,'transition_idx':np.array([],int)}} for d in [2.,3.,np.nan,1.,np.inf]]
    before=list(a)
    selected=select_ashman_analyses(a)
    assert len(selected)==1 and selected[0] is a[1]
    assert len(a)==5 and all(x is y for x,y in zip(a,before))
    assert len(selected[0]['state']['transition_idx'])==0
    assert select_ashman_analyses([])==[]
