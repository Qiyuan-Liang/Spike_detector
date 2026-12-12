from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from spike_analysis.pooled_recovery import coordinate_table, lag_counts, centered_fit, signflip_p
from spike_analysis.synchrony import compute_correlogram


def test_event_time_ccg_matches_shared_method():
    rng = np.random.default_rng(9)
    a, b = np.sort(rng.uniform(0, 10000, 200)), np.sort(rng.uniform(0, 10000, 300))
    for width in (.9, 10):
        actual_x, actual_y = lag_counts(a, b, width, 100)
        expected_x, expected_y = compute_correlogram(a, b, width, 100, normalization='count')
        np.testing.assert_allclose(actual_x, expected_x, atol=1e-10)
        np.testing.assert_array_equal(actual_y, expected_y)


def test_shared_roi_coordinates_allow_missing_z_and_validate_identities(tmp_path):
    pd.DataFrame({'ROI':['ROI2','ROI1'], 'Center_um_X':[30.,0.], 'Center_um_Y':[40.,0.],
                  'Center_um_Z':[np.nan,0.]}).to_csv(tmp_path/'trial_1_coordinates.csv', index=False)
    xyz, path, status, reason = coordinate_table(tmp_path,'trial_9',['ROI1_UG','ROI2_UG'])
    assert status == 'shared_coordinates'
    assert np.linalg.norm(xyz[1,:2]-xyz[0,:2]) == pytest.approx(50)
    assert np.isnan(xyz[1,2])
    unavailable, _, status, _ = coordinate_table(tmp_path,'trial_9',['ROI3_UG'])
    assert status == 'unavailable'
    assert np.isnan(unavailable).all()


def test_standardized_slope_and_cluster_degrees_of_freedom():
    rng=np.random.default_rng(42)
    x=rng.normal(size=100)
    data=pd.DataFrame({'x':x,'y':.3*x+rng.normal(size=100),'experiment':np.repeat(np.arange(10),10)})
    fit, frame=centered_fit(data,'y','x')
    assert fit.params.iloc[0] == pytest.approx(np.corrcoef(x,data.y)[0,1])
    assert fit.use_t
    assert fit.df_resid_inference == 9


def test_signflip_exact_distribution():
    assert signflip_p([1.,2.,3.], np.random.default_rng(1)) == pytest.approx(1/8)
    assert signflip_p([1.,2.,3.], np.random.default_rng(1), two_sided=True) == pytest.approx(2/8)


def test_duplicate_acquisition_exclusion_is_scoped_to_exact_folder(tmp_path, monkeypatch):
    from spike_analysis import pooled_recovery as pool
    for name in ('PairB','PairC'):
        root=tmp_path/name/'spike_detection'
        root.mkdir(parents=True)
        (root/'._PairC_puff_3_analyzed.npz').write_bytes(b'AppleDouble metadata, not a recording')
        trains=np.empty(2,dtype=object)
        trains[:]=[np.array([100.,400.]),np.array([200.,500.])]
        np.savez(root/'PairC_puff_3_analyzed.npz', time_ms=np.arange(1000.),
                 raw_data=np.ones((1000,2)), fs=1000., cell_names=['ROI1','ROI2'],
                 spike_times_ss=trains,spike_times_cs=trains)
    def fake_process(sessions, settings):
        return [{'analysis_vm_time_ms':s['time_ms'],'analysis_vm':s['raw_data'],
                 'normalized_dff':s['raw_data']} for s in sessions]
    monkeypatch.setattr(pool,'build_subthreshold_dataset',fake_process)
    monkeypatch.setattr(pool,'session_event_times',lambda *args:np.array([]))
    config={'vm_band_hz':[2.,100.],'initial_blank_ms':0.,'final_blank_ms':0.,
            'excluded_session_paths':[tmp_path/'PairB/spike_detection/PairC_puff_3_analyzed.npz']}
    sessions,report,_,_=pool.load_bank([tmp_path/'PairB',tmp_path/'PairC'],{'subthreshold':{}},config)
    assert len(sessions)==1
    assert sessions[0]['experiment_name']=='PairC'
    assert report.status.tolist()==['excluded','loaded']


def test_rate_counts_exclude_incomplete_tail_and_constant_trains():
    from spike_analysis.pooled_recovery import binned_pair_rate_metrics
    result=binned_pair_rate_metrics([10,110,111,220,450],[20,120,121,230,455],0,450,100)
    assert result['n_bins']==4
    assert result['count_i']==4 and result['count_j']==4
    assert result['r']==pytest.approx(1)
    assert np.isnan(binned_pair_rate_metrics([],[],0,1000,100)['r'])


def test_paired_rate_models_center_matched_sessions_and_suppress_few_cluster_inference():
    from spike_analysis.pooled_recovery import paired_rate_models
    rng=np.random.default_rng(56)
    rows=[]
    for e in range(6):
        for session in range(5):
            vm=rng.uniform(-.3,.3)
            rows.append(dict(experiment=str(e),pair_id=str(e),session=str(session),bin_ms=100.,
                             duration_s=10.,vm_r=np.tanh(vm),ss_r=np.tanh(.5*e+.6*vm+rng.normal(0,.01)),
                             cs_r=np.tanh(rng.normal(0,.1)),transverse_um=10+e,parasagittal_um=20-e,
                             **{f'{kind}_{key}':value for kind in ('ss','cs') for key,value in
                                {'n_bins':100,'count_i':20,'count_j':20,'zero_i':.8,'zero_j':.8,'jointly_occupied_bins':3}.items()}))
    config={'bins_ms':[100.],'min_ss_events':20,'min_cs_events':5,'min_bins':10,
            'min_session_duration_s':9.,'min_sessions_per_pair':3,
            'perfect_correlation_tolerance':1e-10,'min_inference_experiments':10}
    effects,refits,_=paired_rate_models(pd.DataFrame(rows),config)
    vm=effects[(effects.kind=='ss')&(effects.model=='Vm r')].iloc[0]
    assert vm.estimate>.9
    assert vm.status=='descriptive_few_experiments'
    assert np.isnan(vm.p) and np.isnan(vm.q) and np.isnan(vm.ci_low)
    assert vm.n_observations==30
    assert len(refits)==6*8
    # Uncertainty display can be restored without enabling low-cluster p/q.
    restored,_,_=paired_rate_models(pd.DataFrame(rows),{**config,'min_ci_experiments':3})
    assert restored[['ci_low','ci_high']].notna().all().all()
    assert restored.ci_exploratory.all()
    assert restored.p.isna().all() and restored.q.isna().all()
    assert restored.loc[(restored.kind=='ss')&(restored.model=='Vm r'),'estimate'].iloc[0]==pytest.approx(vm.estimate)


def test_selected_rate_scales_match_counterpart_by_pair_and_session():
    from spike_analysis.pooled_recovery import matched_rate_block,selected_rate_bins
    table=pd.DataFrame([
        dict(experiment='e',pair_id='p',session=session,bin_ms=width,
             ss_r=width/10000+index/100,cs_r=width/2000+index/100)
        for index,session in enumerate(('s1','s2')) for width in (100.,1000.)
    ]).iloc[::-1]
    config={'bins_ms':[100.,1000.],'outcome_bins_ms':{'ss':[100.],'cs':[1000.]}}
    ss,cs_width=matched_rate_block(table,'ss',100.,config)
    assert selected_rate_bins('cs',config)==[1000.]
    assert cs_width==1000
    ss=ss.set_index('session')
    assert ss.loc['s1','ss_r']==pytest.approx(.01)
    assert ss.loc['s1','cs_r']==pytest.approx(.5)
    assert ss.loc['s2','cs_r']==pytest.approx(.51)
    cs,ss_width=matched_rate_block(table,'cs',1000.,config)
    assert ss_width==100
    assert cs.set_index('session').loc['s2','ss_r']==pytest.approx(.02)


def test_vm_outcome_has_six_selected_factors_with_clustered_inference():
    from spike_analysis.pooled_recovery import vm_association_models
    rng=np.random.default_rng(91)
    sessions=[]; rates=[]
    for e in range(12):
        for s in range(4):
            ss=rng.uniform(-.1,.3)
            row=dict(experiment=str(e),pair_id=str(e),session=str(s),duration_s=12.,
                     vm_r=np.tanh(.6*ss+rng.normal(0,.015)),ss_1ms=ss,cs_10ms=rng.uniform(-.1,.3),
                     ss_count_i=50,ss_count_j=50,cs_count_i=10,cs_count_j=10,
                     transverse_um=e+1,parasagittal_um=e**2+1)
            sessions.append(row)
            for width in (100.,1000.):
                r={k:row[k] for k in ('experiment','pair_id','session')}
                r.update(bin_ms=width,ss_r=rng.uniform(-.3,.3),cs_r=rng.uniform(-.3,.3))
                for kind in ('ss','cs'):
                    r.update({f'{kind}_n_bins':int(12000/width),f'{kind}_count_i':50,f'{kind}_count_j':50})
                rates.append(r)
    rate_cfg={'bins_ms':[100.,1000.],'outcome_bins_ms':{'ss':[100.],'cs':[1000.]},
              'min_ss_events':20,'min_cs_events':5,'min_bins':8,'min_session_duration_s':9.,
              'min_sessions_per_pair':3,'min_inference_experiments':10,'perfect_correlation_tolerance':1e-10}
    effects,refits=vm_association_models(pd.DataFrame(sessions),pd.DataFrame(rates),
                                        {'ss_predictor_ms':1.,'cs_predictor_ms':10.},rate_cfg)
    assert effects.model.tolist()==['SS STTC (1 ms)','CS STTC (10 ms)','SS rate r (100 ms)',
                                   'CS rate r (1000 ms)','Transverse distance','Parasagittal distance']
    assert effects.status.eq('fit').all()
    assert effects[effects.model=='SS STTC (1 ms)'].estimate.iloc[0]>.9
    assert effects.n_experiments.eq(12).all()
    assert len(refits)==12*6
    # Current notebook: no rate table or rate factors, with consistent computable
    # clustered p/q values rather than folder-count replacement annotations.
    config={**rate_cfg,'ss_predictor_ms':1.,'cs_predictor_ms':10.,
            'ss_sttc_ms':[1.],'cs_sttc_ms':[10.],
            'include_rate_predictors':False,'min_inference_experiments':3,'min_ci_experiments':3}
    small=pd.DataFrame(sessions).query('experiment in ["0","1","2","3","4","5"]')
    minimal,_=vm_association_models(small,None,config)
    assert minimal.model.tolist()==['SS STTC (1 ms)','CS STTC (10 ms)','Transverse distance','Parasagittal distance']
    assert minimal[['p','q','ci_low','ci_high']].notna().all().all()
    from spike_analysis.pooled_recovery import association_models,effect_annotation
    timing,_,_=association_models(small,pd.DataFrame(),pd.DataFrame(),'ss',config)
    assert len(timing)==4 and timing[['p','q']].notna().all().all()
    assert not any('rate' in value for value in minimal.model)
    assert all('G=' not in effect_annotation(row) for row in timing.to_dict('records'))


def test_timing_forests_include_matched_selected_rate_factors():
    from spike_analysis.pooled_recovery import association_models, timing_rate_frame
    rng=np.random.default_rng(102)
    sessions=[]; rates=[]
    for e in range(12):
        for s in range(4):
            ss,cs=rng.uniform(-.1,.3,2)
            row=dict(experiment=str(e),pair_id=str(e),session=str(s),duration_s=12.,
                     vm_r=rng.uniform(-.2,.3),ss_1ms=ss,cs_10ms=cs,cs_coverage_10ms=.1,
                     ss_count_i=50,ss_count_j=50,cs_count_i=10,cs_count_j=10,
                     transverse_um=e+1,parasagittal_um=e**2+1)
            sessions.append(row)
            for width in (100.,1000.):
                r={key:row[key] for key in ('experiment','pair_id','session')}
                # Only the requested scales carry the true association.
                r.update(bin_ms=width,ss_r=np.tanh(ss if width==100 else -ss),
                         cs_r=np.tanh(cs if width==1000 else -cs))
                for kind in ('ss','cs'):
                    r.update({f'{kind}_n_bins':int(12000/width),f'{kind}_count_i':50,f'{kind}_count_j':50})
                rates.append(r)
    rate_cfg={'bins_ms':[100.,1000.],'outcome_bins_ms':{'ss':[100.],'cs':[1000.]},
              'min_ss_events':20,'min_cs_events':5,'min_bins':8,'min_session_duration_s':9.,
              'min_sessions_per_pair':3,'min_inference_experiments':10,'perfect_correlation_tolerance':1e-10}
    config={'ss_sttc_ms':[1.],'cs_sttc_ms':[10.],'ss_predictor_ms':1.,'cs_predictor_ms':10.,
            'min_cs_events':5,'min_cs_sessions':3,'min_cs_duration_s':9.,'min_inference_experiments':10}
    session_table=pd.DataFrame(sessions)
    rate_table=pd.DataFrame(rates).sample(frac=1,random_state=2)
    for kind in ('ss','cs'):
        # A stale short-window table must never influence any main forest row.
        effects,refits,_=association_models(session_table,pd.DataFrame({'stale_5s_values':[999]}),pd.DataFrame(),kind,config,rate_table,rate_cfg)
        assert len(effects)==6
        assert len(refits)==12*6
        matched=effects[effects.model==f'{kind.upper()} rate r ({100 if kind=="ss" else 1000} ms)'].iloc[0]
        assert matched.estimate==pytest.approx(1)
        assert matched.n_observations==48  # session rows, not replicated 5-s windows
        assert matched.unit=='within_pair_session'
        assert effects.fdr_family.str.startswith('6 ').all()
        assert effects.analysis_window.eq('whole_session').all()
        assert effects.loc[effects.model=='Vm r','n_observations'].iloc[0]==48
    from spike_analysis.pooled_recovery import ridge_prediction
    config.update(seed=731,ridge_alphas=[1.])
    scores,predicted=ridge_prediction(pd.DataFrame({'stale_5s_values':[999]}),session_table,'ss',config)
    assert scores.n_observations.eq(48).all()
    assert scores.analysis_window.eq('whole_session').all()
    assert not predicted.duplicated(['model','experiment','pair_id','session']).any()
    # Pair means must be computed after dropping a missing matched rate session.
    rate_table.loc[(rate_table.session=='0')&(rate_table.bin_ms==1000),'cs_r']=np.nan
    frame,_=timing_rate_frame(session_table,rate_table,'ss_1ms','ss','cs',rate_cfg)
    assert len(frame)==36
    np.testing.assert_allclose(frame.groupby('pair_id')[['target','predictor']].mean(),0,atol=1e-14)


def test_whole_session_pair_table_reuses_exact_session_vm_and_sttc():
    from spike_analysis.pooled_recovery import pair_tables
    time=np.arange(150.,9951.,2.)
    rng=np.random.default_rng(9)
    session=dict(cell_names=['ROI1','ROI2'],experiment_folder='/test/e',experiment_name='e',
                 session_name='s',fs=1000.,start=150.,end=9950.,
                 xyz=np.array([[0.,0.,0.],[30.,40.,0.]]),coordinate_path='/test/c.csv',
                 vm_time=time,vm=rng.normal(size=(len(time),2)),
                 spike_times_ss=[np.arange(200.,9900.,40.),np.arange(201.,9901.,41.)],
                 spike_times_cs=[np.arange(300.,9500.,1000.),np.arange(305.,9505.,1100.)])
    config={'main_analysis_window':'session','ss_sttc_ms':[1.],'cs_sttc_ms':[10.],
            'cs_predictor_ms':10.,'rate_bins_ms':[100.,1000.],
            'transverse_deg':45.,'parasagittal_deg':135.}
    sessions,model_rows,_=pair_tables([session],config)
    assert len(sessions)==len(model_rows)==1
    assert model_rows.analysis_window.eq('whole_session').all()
    for metric in ('vm_r','ss_1ms','cs_10ms'):
        assert model_rows.iloc[0][metric]==sessions.iloc[0][metric]
    assert model_rows.end_ms.iloc[0]-model_rows.start_ms.iloc[0]==9800


def test_fixed_window_rates_and_timing_use_the_same_interval_without_session_replication():
    from spike_analysis import pooled_recovery as pool
    from spike_analysis.synchrony import sttc
    rng=np.random.default_rng(64)
    sessions=[]
    for e in range(4):
        for s in range(3):
            time=np.arange(150.,15150.,2.)
            sessions.append(dict(cell_names=['ROI1','ROI2'],experiment_folder=f'/test/{e}',experiment_name=str(e),
                                 session_name=str(s),fs=1000.,start=150.,end=15149.,
                                 xyz=np.array([[0.,0.,0.],[30.+e,40.,0.]]),coordinate_path='/test/c.csv',
                                 vm_time=time,vm=rng.normal(size=(len(time),2)),
                                 spike_times_ss=[np.sort(rng.uniform(150,15149,500)) for _ in range(2)],
                                 spike_times_cs=[np.sort(rng.uniform(150,15149,35)) for _ in range(2)]))
    cfg={'main_analysis_window':'fixed','model_window_ms':5000.,'model_step_ms':5000.,
         'ss_sttc_ms':[1.],'cs_sttc_ms':[10.],'ss_predictor_ms':1.,'cs_predictor_ms':10.,
         'rate_bins_ms':[100.,1000.],'transverse_deg':45.,'parasagittal_deg':135.,
         'min_session_duration_s':9.,'min_window_duration_s':5.,'min_ss_events':20,'min_cs_events':5,
         'min_sessions_per_pair':3,'min_inference_experiments':10,'seed':7,'ridge_alphas':[1.]}
    rate_cfg={**cfg,'bins_ms':[100.,1000.],'outcome_bins_ms':{'ss':[100.],'cs':[1000.]},
              'min_bins':5,'perfect_correlation_tolerance':1e-10}
    rounded=pd.DataFrame({'duration_s':[5.-1e-14,4.99],'session_duration_s':[9.8,9.8]})
    assert pool.observation_duration_mask(rounded,cfg).tolist()==[True,False]
    whole,windows,pairs=pool.pair_tables(sessions,cfg)
    rates=pool.session_rate_table(sessions,windows,rate_cfg)
    assert len(windows)==24 and windows.analysis_window.eq('5s').all()
    assert windows.duration_s.eq(5.).all() and windows.session_duration_s.gt(14).all()
    assert rates.loc[rates.bin_ms==1000,'cs_n_bins'].eq(5).all()
    assert not rates.duplicated(pool.observation_keys(rates)+['bin_ms']).any()
    w=windows.iloc[0];source=sessions[0]
    a,b=[t[(t>=w.start_ms)&(t<w.end_ms)] for t in source['spike_times_ss']]
    assert w.ss_count_i==len(a) and w.ss_count_j==len(b)
    assert w.ss_1ms==pytest.approx(sttc(a,b,w.start_ms,w.end_ms,1.))
    effects,_,_=pool.association_models(whole,windows,pairs,'ss',cfg,rates,rate_cfg)
    assert effects.analysis_window.eq('5s').all()
    assert effects.loc[effects.model=='Vm r','n_observations'].iloc[0]==24
    vm,_=pool.vm_association_models(windows,rates,cfg,rate_cfg)
    assert vm.analysis_window.eq('5s').all() and len(vm)==6
    rates_effects,_,_=pool.paired_rate_models(rates,rate_cfg)
    assert rates_effects.analysis_window.eq('5s').all()
    scores,prediction=pool.ridge_prediction(windows,whole,'ss',cfg)
    assert scores.analysis_window.eq('5s').all() and scores.q.isna().all()
    assert not prediction.duplicated(['model',*pool.observation_keys(prediction)]).any()
    assert (prediction.end_ms-prediction.start_ms).eq(5000.).all()
    # A changed CS rate in window 2 must not contaminate window 1 in the same session.
    rates.loc[(rates.bin_ms==1000)&(rates.start_ms==5150.),'cs_r']=.777
    matched,_=pool.matched_rate_block(rates,'ss',100.,rate_cfg)
    assert matched.loc[matched.start_ms==5150.,'cs_r'].eq(.777).all()
    assert not matched.loc[matched.start_ms==150.,'cs_r'].eq(.777).any()
    summary=pool.model_distance_summary(windows,cfg)
    assert len(summary)==4 and summary.ss_1ms.notna().all()
    descriptive=pool.distance_statistics(summary,cfg)
    assert descriptive.p.isna().all() and descriptive.ci_low.isna().all()
