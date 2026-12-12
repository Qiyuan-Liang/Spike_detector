"""Baseline spectral must never use puff-response features or held-out outcomes."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from microzone.notebook_config import settings_from_notebook
from microzone.microzone import _method_configuration,_build_cs_evidence
from microzone.microzone_behavior import _training_methods
from microzone.microzone_pooled import fit_affinity
from microzone.microzone_baseline_comparison import baseline_evidence
from microzone.microzone_puff_comparison import plot_puff_response_comparison


def test_both_notebooks_default_to_baseline_and_behavior_follows_selection():
    from pathlib import Path
    from microzone.microzone_baseline_comparison import model_settings
    for name in ['microzone.ipynb','explore_microzone.ipynb']:
        s=settings_from_notebook(Path(__file__).resolve().parents[2]/name)
        cfg=s['microzone']
        assert cfg['cs']['primary_model']=='baseline_spectral'
        assert cfg['cs']['method']==cfg['vm']['method']=='baseline_only'
        assert cfg['clustering']['algorithm']=='spectral'
        selected=dict(cs_training_method='configured',vm_training_method='configured')
        assert _training_methods(s,selected)==('baseline_only','baseline_only')
        assert _training_methods(model_settings(s,'combined'),selected)==('historical_combined','combined')
        assert cfg['min_cs_rate_hz']==.2 and cfg['min_cs_snr_mean']==4.5


def test_rebuild_defaults_are_baseline_without_forcing_explicit_combined():
    import ast
    from microzone.microzone_notebook_v103 import _settings_source
    for cs,vm,expected in [({'method':'puff_masked'},{'method':'combined'},'baseline_only'),
        ({'method':'combined','primary_model':'combined_spectral'},{'method':'combined'},'combined')]:
        source='MICROZONE_SETTINGS = '+repr(dict(cs=cs,vm=vm))
        updated=_settings_source(source,False)
        cfg=ast.literal_eval(ast.parse(updated).body[0].value)
        assert cfg['cs']['method']==cfg['vm']['method']==expected
        assert cfg['cs']['primary_model']==('baseline_spectral' if expected=='baseline_only' else 'combined_spectral')


def settings():
    return settings_from_notebook(overrides={'microzone':{'cs':{'primary_model':'baseline_spectral','method':'baseline_only',
        'parallel':{'enabled':False}},'vm':{'method':'baseline_only'},
        'clustering':{'bootstrap_replicates':8,'shift_null_draws':6}}})


def test_baseline_method_config_and_behavior_selectors():
    s=settings();c=_method_configuration('baseline_only','spectral',s['microzone']['cs'])
    assert c['view_set']=='baseline' and c['fusion']=='geometric'
    assert _training_methods(s,dict(cs_training_method='configured',vm_training_method='configured'))==('baseline_only','baseline_only')


def test_baseline_fit_ignores_arbitrary_puff_matrix():
    rng=np.random.default_rng(3);base=rng.uniform(.1,.2,(8,8));base=(base+base.T)/2
    base[:4,:4]+=.6;base[4:,4:]+=.6;np.fill_diagonal(base,1.)
    first=fit_affinity(dict(baseline_sttc=base,puff_peth=np.eye(8)),2,settings(),'CS')
    second=fit_affinity(dict(baseline_sttc=base,puff_peth=rng.random((8,8))),2,settings(),'CS')
    np.testing.assert_allclose(first['affinity'],second['affinity'])
    assert adjusted_rand_score(first['labels'],second['labels'])==1.


def test_baseline_evidence_strips_all_puff_interfaces():
    from microzone.tools.benchmark import DatasetEvidence
    b=np.eye(4);p=np.ones((4,4))
    ev=DatasetEvidence(None,dict(baseline_sttc=b,puff_peth=p),
        dict(baseline_sttc=b[None],puff_peth=p[None]),dict(baseline_sttc=.4,puff_peth=.9),
        dict(session_views=dict(baseline_sttc=[b],puff_peth=[p]),
             view_session_ids=dict(baseline_sttc=[0],puff_peth=[0]),
             n_sessions_by_view=dict(baseline_sttc=1,puff_peth=1)))
    result=baseline_evidence(ev)
    for obj in [result.views,result.bootstrap_views,result.reliability,result.metadata['session_views']]:
        assert set(obj)=={'baseline_sttc'}
    assert 'puff_peth' in ev.views


def test_cs_baseline_builder_never_computes_puff_peth(monkeypatch):
    import microzone.microzone as m
    from microzone.tests.test_cs_parallel import dataset
    monkeypatch.setattr(m,'_event_profile_views',lambda *a:(_ for _ in ()).throw(AssertionError('Puff response was used')))
    s=settings();ev=_build_cs_evidence(dataset(),s['microzone']['cs'],s['microzone']['clustering'])
    assert set(ev.views)=={'baseline_sttc'}


def test_cs_baseline_null_cannot_receive_added_puff_spikes():
    from microzone.tests.test_cs_parallel import dataset
    first=dataset();second=deepcopy(first)
    for session in second.sessions:
        session.spike_times_cs[0]=np.sort(np.r_[session.spike_times_cs[0],np.linspace(2450.,2750.,100)])
    s=settings();cfg=s['microzone'];a=_build_cs_evidence(first,cfg['cs'],cfg['clustering'])
    b=_build_cs_evidence(second,cfg['cs'],cfg['clustering'])
    np.testing.assert_allclose(a.metadata['baseline_null_session_draws'],b.metadata['baseline_null_session_draws'])
    np.testing.assert_allclose(a.views['baseline_sttc'],b.views['baseline_sttc'])


def test_vm_baseline_null_uses_only_unmasked_samples(monkeypatch):
    import microzone.microzone as m
    from microzone.tests.test_cs_parallel import dataset
    d=dataset();rng=np.random.default_rng(90);t=d.sessions[0].time_ms
    values=rng.normal(size=(len(t),6));processed={}
    def prepare(poison):
        for session in d.sessions:
            x=values.copy()
            if poison:x[(t>=2400)&(t<2800)]+=10000
            processed[session.name]=dict(analysis_vm=x,analysis_vm_time_ms=t,analysis_vm_fs=200.)
    monkeypatch.setattr(m,'_match_raw_sessions',lambda *a:processed)
    s=settings();cfg=s['microzone'];prepare(False)
    a=m._build_vm_evidence(d,s,cfg['vm'],cfg['clustering']);prepare(True)
    b=m._build_vm_evidence(d,s,cfg['vm'],cfg['clustering'])
    np.testing.assert_allclose(a.metadata['baseline_null_session_draws'],b.metadata['baseline_null_session_draws'])
    np.testing.assert_allclose(a.views['baseline_sttc'],b.views['baseline_sttc'])


def test_response_comparison_violin_has_y_ruler_without_outer_box_and_labels_ns():
    rows=[]
    for i in range(5):
        for signal,offset in [('CS',0.),('Vm',.15)]:
            rows.append(dict(dataset=str(i),signal=signal,response_start_ms=0.,response_stop_ms=500.,
                shape_r=.5+i*.03+offset,eta_squared=.1+i*.02+offset,CV_R2=-.05+i*.02+offset))
    paired=pd.DataFrame([dict(response_start_ms=0.,response_stop_ms=500.,metric=m,
        p_two_sided=.125,BH_q_across_reported_contrasts=.156) for m in ['shape_r','eta_squared','CV_R2']])
    fig=plot_puff_response_comparison(dict(per_recording=pd.DataFrame(rows),paired=paired))
    for ax in fig.axes:
        assert ax.spines['left'].get_visible()
        assert all(not ax.spines[key].get_visible() for key in ['top','right','bottom'])
        assert len(ax.get_yticks())>=3
        assert all(tick.tick1line.get_visible() and tick.tick1line.get_markersize()>=5 for tick in ax.yaxis.get_major_ticks())
        assert any('p=0.125' in t.get_text() and '(ns)' in t.get_text() for t in ax.texts)
        assert len(ax.collections)>=2
    plt.close(fig)
