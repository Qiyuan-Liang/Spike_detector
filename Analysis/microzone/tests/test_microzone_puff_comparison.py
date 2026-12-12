"""Checks for unit-invariant, independent-session response quantification."""
import numpy as np
import pandas as pd
from microzone.microzone_puff_comparison import profile_statistics,exact_block_signflip
from microzone.microzone_pooled import crossvalidated_partial_r2


def test_shape_agreement_is_not_amplitude_equivalence():
    labels=np.repeat([1,2],4);a=np.tile(np.array([0.,1.,2.,1.]),(8,1));a[4:]*=3
    stats=profile_statistics(a,labels)
    assert np.isclose(stats['shape_r'],1.) and np.isclose(stats['eta_squared'],1.)
    assert stats['raw_RMS']>1


def test_profile_variance_explained_is_unit_invariant():
    rng=np.random.default_rng(91);labels=np.repeat([1,2],10);y=rng.normal(size=(20,10))+labels[:,None]
    first=profile_statistics(y,labels);second=profile_statistics(200*y,labels)
    assert np.isclose(first['eta_squared'],second['eta_squared'])
    assert np.isclose(first['shape_r'],second['shape_r'])
    assert np.isclose(first['raw_RMS']*200,second['raw_RMS'])


def test_exact_test_uses_folders_not_matching_bcode():
    from microzone.microzone_pooled import subject_block,POOLED_DEFAULTS
    roots=[f'/data/B1/day{i}' for i in range(8)]
    frame=pd.DataFrame(dict(subject_block=[subject_block('x',p,POOLED_DEFAULTS) for p in roots],effect=[1.]*8))
    result=exact_block_signflip(frame,'effect')
    assert result['n_blocks']==8 and result['p_two_sided']==2/256


def test_exact_test_does_not_duplicate_same_experiment_folder():
    frame=pd.DataFrame(dict(subject_block=['/data/B1/day1']*2+['/data/B1/day2'],effect=[1.,1.,1.]))
    result=exact_block_signflip(frame,'effect')
    assert result['n_blocks']==2 and result['p_two_sided']==.5


def test_cv_prediction_can_fail_despite_perfect_in_sample_groups():
    labels=np.repeat([1,2],5);a=np.tile(labels[:,None],(1,5)).astype(float)
    b=-a
    score,status=crossvalidated_partial_r2(a,b,labels,np.zeros(10))
    assert status=='valid' and score<0
    perfect,status=crossvalidated_partial_r2(a,a,labels,np.zeros(10))
    assert status=='valid' and np.isclose(perfect,1.)
