import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV,GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spike_analysis.pooled_recovery import centered_fit
from spike_analysis.pooled_vm_sensitivity import intervals,nested_ridge,fit,mask_first_dataset


def test_complete_intervals_and_session_origin():
    assert intervals(150.,9950.,5.)==[(150.,5150.)]
    assert intervals(150.,9950.,'session')==[(150.,9950.)]
    assert intervals(150.,9950.,10.)==[]


def test_mask_first_control_removes_spike_before_filtering():
    from spike_analysis import load_settings
    settings=load_settings(__import__('pathlib').Path(__file__).parent/'settings.yaml')
    fs=1000.;time=np.arange(4000.)
    raw=100+np.sin(2*np.pi*15*time/1000)
    a=raw.copy();a[2000]+=1000
    base=dict(raw_data=raw[:,None],time_ms=time,fs=fs,spike_times_ss=[np.array([2000.])],spike_times_cs=[np.array([])])
    spike={**base,'raw_data':a[:,None]}
    clean=mask_first_dataset(base,settings)['analysis_vm']
    masked=mask_first_dataset(spike,settings)['analysis_vm']
    np.testing.assert_allclose(masked,clean,atol=1e-12)


def test_vectorized_nested_ridge_matches_training_only_sklearn_pipeline():
    rng=np.random.default_rng(81)
    groups=np.repeat(np.arange(6),6)
    x=rng.normal(size=(36,2));y=.4*x[:,0]+rng.normal(size=36)
    alphas=[.1,1.,10.]
    prediction,baseline,_=nested_ridge(x,y,groups,alphas)
    for experiment in range(6):
        train=groups!=experiment;test=~train
        for column in range(2):
            search=GridSearchCV(make_pipeline(SimpleImputer(),StandardScaler(),Ridge()),
                                {'ridge__alpha':alphas},cv=GroupKFold(5),scoring='neg_mean_squared_error')
            search.fit(x[train,column,None],y[train],groups=groups[train])
            np.testing.assert_allclose(prediction[test,column],search.predict(x[test,column,None]),atol=1e-12)
        np.testing.assert_allclose(baseline[test],y[train].mean())
    altered=y.copy();altered[groups==0]+=100
    altered_prediction,_,_=nested_ridge(x,altered,groups,alphas)
    np.testing.assert_allclose(altered_prediction[groups==0],prediction[groups==0])


def test_fixed_units_refits_do_not_rescale_away_influence():
    data=pd.DataFrame({'x':[0.,1,2,3,8,10], 'y':[0.,2,1,3,1,2],
                       'experiment':['a','b','c','d','e','f']})
    scale=(data.x.std(ddof=1),data.y.std(ddof=1))
    sub=data.iloc[:4]
    fixed,_=centered_fit(sub,'y','x',reference_scale=scale)
    raw=np.cov(sub.x,sub.y)[0,1]/sub.x.var(ddof=1)
    assert fixed.params.iloc[0]==pytest.approx(raw*scale[0]/scale[1])


def test_sweep_common_cohort_and_short_rate_windows_are_explicit(tmp_path):
    rng=np.random.default_rng(12)
    rows=[]
    for e in range(4):
        for session in range(3):
            for window,duration in [('1 s',1),('whole session',10)]:
                a=rng.uniform(-.3,.3)
                rows.append(dict(experiment=str(e),pair_id=str(e),session=str(session),window=window,
                                 duration_s=duration,session_duration_s=10.,ss_count=50,cs_count=10,
                                 ss_rate_count=50,cs_rate_count=10,ss_bins=duration*10,cs_bins=duration,
                                 ss_sttc=.2*a+rng.normal(0,.03),cs_sttc=rng.uniform(-.1,.2),
                                 ss_rate=rng.uniform(-.3,.3),cs_rate=rng.uniform(-.3,.3),
                                 **{'0.5–100 Hz':a,'2–100 Hz':a+.01}))
    table=pd.DataFrame(rows)
    table.loc[0,'2–100 Hz']=np.nan
    sweep={'bands_hz':[[.5,100],[2,100]],'windows_s':[1,'session'],
           'ridge_alphas':[.1,1.],'bootstrap_draws':10,'seed':3}
    cfg={'min_session_duration_s':9.,'min_ss_events':20,'min_cs_events':5,
         'min_bins':8,'min_sessions_per_pair':3,'min_inference_experiments':10,
         'perfect_correlation_tolerance':1e-10}
    results,coverage=fit(table,sweep,cfg,tmp_path)
    assert results.groupby(['outcome','window']).n_observations.nunique().eq(1).all()
    assert results.query('outcome=="cs_rate" and window=="1 s"').n_observations.eq(0).all()
    assert results.query('outcome=="cs_rate" and window=="1 s"').oof_r2.isna().all()
    assert results.q.isna().all()  # fewer than ten independent folders
    assert coverage.reason.str.contains('full rate bins').any()
