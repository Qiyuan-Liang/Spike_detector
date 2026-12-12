from types import SimpleNamespace
import numpy as np
import pandas as pd
from microzone.microzone_pooled import (
    group_rms,crossvalidated_partial_r2,block_bootstrap,POOLED_DEFAULTS,
    subset_views,recording_stability,STABILITY_DEFAULTS,subject_block,_natural_order,
    pool_behavior_divergence)
from microzone.microzone import _make_evidence,_normalize_above_null
from microzone.microzone_pooled import matched_stability_summary
from microzone.notebook_config import settings_from_notebook
from microzone.tools.benchmark import DatasetEvidence


def test_raw_difference_keeps_units_and_is_label_invariant():
    y=np.array([[0,0]]*4+[[3,4]]*4);labels=np.repeat([1,2],4)
    assert np.isclose(group_rms(y,labels),np.sqrt(12.5))
    assert group_rms(y,labels)==group_rms(y,np.where(labels==1,99,-4))


def test_crossvalidated_increment_controls_other_partition_and_is_label_invariant():
    rng=np.random.default_rng(1);cs=np.tile([1,1,2,2],8);vm=np.tile([1,2,1,2],8)
    a=cs+vm+rng.normal(0,.02,32);bb=cs+vm+rng.normal(0,.02,32)
    score,status=crossvalidated_partial_r2(a,bb,cs,vm)
    assert status=='valid' and score>.99
    reverse,_=crossvalidated_partial_r2(a,bb,np.where(cs==1,88,-10),vm)
    assert np.isclose(reverse,score)
    assert crossvalidated_partial_r2(a,bb,cs,cs)[1]=='confounded_partitions'


def test_negative_crossvalidated_separation_is_not_clipped():
    cs=np.tile([1,1,2,2],8);vm=np.tile([1,2,1,2],8)
    a=cs.astype(float);bb=-a
    value,status=crossvalidated_partial_r2(a,bb,cs,vm)
    assert status=='valid' and value<0


def test_pooled_mean_weights_each_folder_even_with_matching_b_codes():
    roots=['/data/B6/day1','/data/B6/day2','/data/B6/day3','/data/B8/day1']
    frame=pd.DataFrame(dict(subject_block=[subject_block('x',root,POOLED_DEFAULTS) for root in roots],value=[3.,3.,3.,0.]))
    result=block_bootstrap(frame,'value',POOLED_DEFAULTS)
    assert result['mean']==2.25 and result['n_experiments']==4 and result['n_recordings']==4
    assert np.isfinite(result['CI_low'])


def evidence():
    names=list('abcdefgh');raw=np.full((8,8),.1);raw[:4,:4]=.9;raw[4:,4:]=.9;np.fill_diagonal(raw,1)
    sessions=[SimpleNamespace(name=f'puff_{i+1}',puff_times_ms=np.array([1000.,2000.]),
        time_ms=np.arange(0,3000,5)) for i in range(6)]
    dataset=SimpleNamespace(cell_names=names,sessions=sessions)
    rng=np.random.default_rng(1);null=rng.uniform(-.02,.02,(6,8,8,8))
    null=(null+null.transpose(0,1,3,2))/2
    for matrix in null.reshape(-1,8,8):np.fill_diagonal(matrix,1)
    raw=np.asarray([raw.copy() for _ in range(6)]);cut=np.percentile(null.mean(axis=0),95,axis=0)
    normalized=_normalize_above_null(raw,cut);peth=np.asarray([raw[i].copy() for i in range(6)])
    meta=dict(baseline_raw_session_matrices=raw,baseline_null_session_draws=null,
        session_views={'puff_peth':peth},view_session_ids={'puff_peth':list(range(6))})
    return DatasetEvidence(dataset,{'baseline_sttc':np.mean(normalized,axis=0),'puff_peth':peth.mean(axis=0)}, {},{},meta)


def test_subset_refits_null_without_using_held_out_sessions():
    e=evidence();left=subset_views(e,[0,1]);full=subset_views(e,list(range(6)))
    np.testing.assert_allclose(full['baseline_sttc'],e.views['baseline_sttc'])
    e.metadata['baseline_raw_session_matrices'][2:]=123
    e.metadata['baseline_null_session_draws'][2:]=234
    e.metadata['session_views']['puff_peth'][2:]=345
    again=subset_views(e,[0,1])
    for key in left:np.testing.assert_allclose(left[key],again[key])


def test_primary_bootstrap_recalibrates_with_paired_session_draws():
    e=evidence();meta=e.metadata
    views={'baseline_sttc':_normalize_above_null(meta['baseline_raw_session_matrices'],
            np.percentile(meta['baseline_null_session_draws'].mean(axis=0),95,axis=0)),
           'puff_peth':meta['session_views']['puff_peth']}
    result=_make_evidence(e.dataset,views,{'baseline_sttc':list(range(6)),'puff_peth':list(range(6))},4,99,meta)
    draws=np.random.default_rng(99).integers(0,6,size=(4,6))
    for i,draw in enumerate(draws):
        expected=subset_views(e,draw)
        for key in expected:np.testing.assert_allclose(result.bootstrap_views[key][i],expected[key])


def test_trial_stability_reports_fixed_reselected_and_nonoverlapping_sessions():
    e=evidence();settings=settings_from_notebook();result=dict(settings=settings,cs_evidence=e,vm_evidence=e,
        summary=pd.DataFrame(dict(signal=['CS','Vm'],k=[2,2])))
    cfg=dict(STABILITY_DEFAULTS,bootstrap_replicates=4,disjoint_splits=3)
    prefix,disjoint,trajectory=recording_stability(result,'test',cfg)
    assert set(prefix['mode'])=={'fixed k','reselected k'}
    assert prefix.loc[prefix.n_sessions<3,'bootstrap_ARI_median'].isna().all()
    for row in disjoint.itertuples():assert not set(row.sessions_left.split(';'))&set(row.sessions_right.split(';'))
    assert set(prefix.loc[prefix.n_sessions==6,'n_trials'])=={12}


def test_natural_chronology_and_folder_identity_override_legacy_bcode_grouping():
    assert sorted(['puff_10','puff_2','puff_1'],key=_natural_order)==['puff_1','puff_2','puff_10']
    assert subject_block('x','/data/20261029_B25_MZ_Day1',POOLED_DEFAULTS)=='/data/20261029_B25_MZ_Day1'
    cfg=dict(POOLED_DEFAULTS,block_by_B_code=True,subject_blocks={'x':'animalA','y':'animalA'})
    assert subject_block('x','/data/B25/day1',cfg)!=subject_block('y','/data/B25/day2',cfg)
    assert subject_block('alias','/data/B25/day1/.',cfg)==subject_block('x','/data/B25/day1',cfg)


def test_cached_stability_repool_keeps_session_fits_unchanged(tmp_path):
    from microzone.microzone_pooled import summarize_trial_stability_frames
    p=pd.DataFrame([dict(dataset=f'day{i}',subject_block=f'/data/B6/day{i}',signal='CS',mode='fixed k',
        n_trials=20,n_sessions=4,bootstrap_ARI_median=.1*i,PAC=.2) for i in range(4)])
    d=pd.DataFrame([dict(dataset=f'day{i}',subject_block=f'/data/B6/day{i}',signal='CS',mode='fixed k',
        n_trials=10,ARI=.15*i) for i in range(4)])
    result=summarize_trial_stability_frames(p,d,tmp_path,dict(STABILITY_DEFAULTS,
        bootstrap_pool_replicates=50,matched_prefix_trials=[],matched_disjoint_trials=[]))
    pd.testing.assert_frame_equal(result['disjoint'][d.columns],d)
    assert set(result['summary'].n_experiments)=={4}


def test_pooled_reports_do_not_duplicate_same_recording_under_an_alias(tmp_path):
    member=pd.DataFrame(dict(cell=list('abcdefgh'),CS_cluster=[1]*4+[2]*4,Vm_cluster=[1,2]*4))
    rows=[]
    for session in ['a','b']:
        for cell,cs,vm in member.itertuples(index=False,name=None):
            rows.append(dict(session=session,cell=cell,probability_change=.1 if cs==1 else .7,first_CS_latency_ms=50 if cs==1 else 70))
    report=dict(tables={'membership':member,'puff_trials':pd.DataFrame(rows)},manifest=dict(
        source_recording='/data/B25',settings={},train_sessions=['train'],test_sessions=['a','b']))
    bank={'reports':{'recording':report,'alias':report}}
    result=pool_behavior_divergence({'combined_spectral':bank},tmp_path)
    assert len(result['inventory'])==1
    frame=result['per_recording'];row=frame[(frame.metric=='CS puff probability change')&(frame.partition=='CS')].iloc[0]
    assert np.isclose(row.raw_RMS_divergence,60)
    assert row.CV_partial_R2>.99


def test_baseline_default_and_explicit_combined_option(monkeypatch,tmp_path):
    import pytest
    from spike_analysis import microzone as m
    from microzone.tests.test_cs_parallel import dataset
    data=dataset();data.root=tmp_path;cfg=settings_from_notebook()
    assert cfg['microzone']['cs']['primary_model']=='baseline_spectral'
    assert cfg['microzone']['cs']['method']=='baseline_only'
    assert cfg['microzone']['vm']['method']=='baseline_only'
    cfg['microzone']['exports']['save_standard_figures_on_run']=False
    monkeypatch.setattr(m,'resolve_data_folders',lambda _:[tmp_path])
    affinity=np.full((6,6),.1);affinity[:3,:3]=.9;affinity[3:,3:]=.9;np.fill_diagonal(affinity,1)
    ev=DatasetEvidence(data,{}, {},{},dict(raw_baseline_matrix=affinity))
    calls=[]
    monkeypatch.setattr(m,'_build_cs_evidence',lambda *a:ev)
    monkeypatch.setattr(m,'_build_vm_evidence',lambda *a:ev)
    def cluster(e,method,k,cluster_cfg,signal,scfg):
        calls.append((signal,method,cluster_cfg['algorithm']))
        return (dict(labels=np.array([1,1,1,2,2,2]),order=np.arange(6),similarity=affinity,coassignment=affinity),
            dict(signal=signal,method=method,algorithm=cluster_cfg['algorithm'],k=2,silhouette=.4,
                 bootstrap_ARI_median=.8,PAC=.2),pd.DataFrame())
    monkeypatch.setattr(m,'_cluster_evidence',cluster)
    for method,primary in [('baseline_only','baseline_spectral'),('combined','combined_spectral')]:
        calls.clear();cfg['microzone']['cs'].update(primary_model=primary,method=method)
        cfg['microzone']['vm']['method']=method
        result=m.run_microzone_analysis(cfg,dataset=data,output_dir=tmp_path)
        assert calls==[('CS',method,'spectral'),('Vm',method,'spectral')]
        assert result['cs_parallel'] is None
        assert result['summary'].set_index('signal').loc['CS','primary_model']==primary


def test_matched_stability_does_not_change_recording_cohort_between_counts():
    rows=[]
    for name,counts in [('a',[30,40]),('b',[30]),('c',[30,40])]:
        for n in counts:rows.append(dict(dataset=name,subject_block=name,signal='CS',mode='fixed k',
            n_trials=n,bootstrap_ARI_median=.5,PAC=.4))
    summary,chosen=matched_stability_summary(pd.DataFrame(rows),pd.DataFrame(),STABILITY_DEFAULTS)
    assert set(chosen.dataset)=={'a','c'}
    assert set(summary.n_recordings)=={2}
    assert set(summary.trial_bin)=={30,40}


def test_fixed_and_reselected_prefix_bootstraps_use_identical_session_draws(monkeypatch):
    import microzone.microzone_pooled as m
    e=evidence();settings=settings_from_notebook();calls=[]
    monkeypatch.setattr(m,'subset_views',lambda ev,ids:dict(ids=tuple(sorted(map(int,ids)))))
    def fit(views,requested,*args):
        calls.append((views['ids'],requested))
        return dict(labels=np.array([1]*4+[2]*4),k=2,silhouette=.5)
    monkeypatch.setattr(m,'fit_affinity',fit)
    result=dict(settings=settings,cs_evidence=e,vm_evidence=e,
        summary=pd.DataFrame(dict(signal=['CS','Vm'],k=[2,2])))
    cfg=dict(STABILITY_DEFAULTS,bootstrap_replicates=20,disjoint_splits=1,minimum_bootstrap_sessions=6)
    recording_stability(result,'test',cfg)
    fixed={ids for ids,k in calls if k==2 and len(ids)==6}
    adaptive={ids for ids,k in calls if k=='auto' and len(ids)==6}
    assert fixed==adaptive and len(fixed)>2
