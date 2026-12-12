"""Paired SS-state inference: repeat-session pooling and missing/zero states."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from spike_analysis import paired_ss_state_rates


def test_session_pooling_and_same_name_cells_in_different_experiments():
    rows=[]
    for experiment, cell, up_counts in [('E1','A',10),('E2','A',20),('E1','B',30)]:
        rows.extend([dict(experiment_folder=experiment,dataset='same',cell=cell,state='down',duration_s=1.,ss_count=2),
                     dict(experiment_folder=experiment,dataset='same',cell=cell,state='up',duration_s=1.,ss_count=up_counts)])
    rows.append(dict(experiment_folder='E1',dataset='same',cell='A',state='down',duration_s=9.,ss_count=0))
    paired,test=paired_ss_state_rates(pd.DataFrame(rows))
    assert len(paired)==3 and test['n_pairs']==3
    assert paired.loc[(paired.experiment_folder=='E1')&(paired.cell=='A'),'down'].iloc[0]==.2
    expected=wilcoxon(paired.up-paired.down,alternative='two-sided',zero_method='wilcox',method='auto')
    assert test['p_value']==expected.pvalue


def test_zero_rates_retained_unobserved_states_excluded():
    rows=[]
    for cell,duration,count in [('zero',2.,0),('missing',0.,0),('equal',2.,4)]:
        rows.extend([dict(dataset='D',cell=cell,state='down',duration_s=duration,ss_count=count),
                     dict(dataset='D',cell=cell,state='up',duration_s=2.,ss_count=4)])
    paired,test=paired_ss_state_rates(pd.DataFrame(rows))
    assert test['n_pairs']==2 and test['n_excluded_cells']==1
    assert test['n_nonzero_pairs']==1 and test['p_value']==1.
    assert paired.loc[paired.cell=='zero','down'].iloc[0]==0
    assert np.isnan(paired.loc[paired.cell=='missing','down'].iloc[0])


def test_all_equal_pairs_report_p_one_without_rank_error():
    rows=[dict(dataset='D',cell=c,state=s,duration_s=2.,ss_count=4) for c in ['A','B'] for s in ['up','down']]
    _,test=paired_ss_state_rates(pd.DataFrame(rows))
    assert test['p_value']==1. and test['n_nonzero_pairs']==0
