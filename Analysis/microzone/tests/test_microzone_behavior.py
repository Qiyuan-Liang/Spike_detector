"""Small deterministic checks for behavioral analysis and notebook rendering."""
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
from microzone.microzone_behavior import (DEFAULTS,cs_puff_tables,conditional_group_test,
    _behavior_at,vm_behavior_tables,summarize_state_pairs)


def test_probability_latency_and_no_response():
    r=SimpleNamespace(name='s',time_ms=np.arange(3000.),puff_times_ms=np.array([1000.,2000.]),
        spike_times_cs=[np.array([1020.,1030.,2050.]),np.array([800.,1800.])])
    rows,peth=cs_puff_tables(r,['a','b'],[1,2],[1,1],DEFAULTS)
    assert [x['response_probability'] for x in rows]==[1,1,0,0]
    assert [x['first_CS_latency_ms'] for x in rows[:2]]==[20,50]
    assert all(np.isnan(x['first_CS_latency_ms']) for x in rows[2:])
    assert max(x['CS_probability'] for x in peth)<=1


def test_movement_response_panels_have_visible_xy_tick_marks():
    import pandas as pd
    import matplotlib.pyplot as plt
    from microzone.microzone_movement import plot_movement_stratified
    report=dict(tables={},manifest=dict(settings=DEFAULTS))
    with plt.rc_context({'xtick.bottom':False,'ytick.left':False}):
        fig=plot_movement_stratified(report);fig.canvas.draw()
        assert len(fig.axes)==9
        for ax in fig.axes:
            for axis in [ax.xaxis,ax.yaxis]:
                ticks=axis.get_major_ticks()
                assert len(ticks)>=3
                assert all(t.tick1line.get_visible() and t.tick1line.get_markersize()==4 for t in ticks)
                assert all(t.label1.get_visible() and not t.tick2line.get_visible() for t in ticks)
        plt.close(fig)


def test_confounded_partitions_are_not_claimed_independent():
    labels=np.repeat([1,2],6);y=np.r_[np.zeros(6),np.ones(6)]
    r=conditional_group_test(y,labels,labels,99)
    assert np.isnan(r['p']) and r['status']=='not_identifiable_or_too_few_cells'


def test_all_missing_state_effects_skip_without_crash():
    r=conditional_group_test([np.nan]*8,[1,2]*4,[1,1,2,2]*2,19)
    assert np.isnan(r['p']) and r['n_cells']==0


def test_conditional_effect_detected_with_crossed_partition():
    rng=np.random.default_rng(31);cs=np.tile([1,1,2,2],8);vm=np.tile([1,2,1,2],8)
    result=conditional_group_test(cs+2*vm+rng.normal(0,.03,32),cs,vm,499)
    assert result['p']<.01 and result['partial_R2']>.95


def test_behavior_gaps_not_bridged():
    t=np.array([-1,5,500,1000,1001]);bt=np.array([0,10,990,1000]);v=np.ones(4)
    result=_behavior_at(t,bt,v,100)
    assert np.isnan(result[[0,2,4]]).all() and np.isfinite(result[[1,3]]).all()
    assert np.isnan(_behavior_at(t,bt,None,100)).all()


def test_puff_associated_onsets_included_but_separately_labelled(monkeypatch):
    import pandas as pd
    import spike_analysis.events as events
    import microzone.microzone_behavior as behavior
    from microzone.microzone_movement import movement_catalog,cs_movement_tables
    monkeypatch.setattr(events,'detect_locomotion_onsets',lambda *a:np.array([2100.,6000.,9500.]))
    monkeypatch.setattr(behavior,'_motor_onsets',lambda *a:(np.array([6000.]),None,None))
    record=SimpleNamespace(name='s',behavior_time_ms=np.arange(10000.),speed_cm_s=np.ones(10000),
        puff_times_ms=np.array([2000.]),spike_times_cs=[np.array([2150.,6050.])])
    catalog=movement_catalog(record,np.arange(10000.),DEFAULTS)
    assert catalog.event_ms.tolist()==[2100.,6000.]  # Exclude incomplete edge, not puff movement.
    assert catalog.movement_class.tolist()==['puff-associated','puff-free']
    trials,peth=cs_movement_tables(record,['a'],[1],[2],catalog,DEFAULTS)
    assert len(trials)==2 and all(r['response_probability']==1 for r in trials)
    f=pd.DataFrame(peth)
    assert set(f.movement_class)=={'all movements','puff-associated','puff-free'}
    assert f.loc[f.movement_class=='all movements','n_trials'].eq(2).all()
    # Two events each with one spike in a 50-ms bin: 20 Hz, NOT 2 Hz/counts.
    assert f.CS_rate_hz.max()==20.


def test_pooled_clean_movement_metric_does_not_silently_include_puffs():
    import pandas as pd
    from microzone.microzone_pooled import behavior_measurements
    clean=pd.DataFrame(dict(session=['s'],cell=['a'],time_ms=[25.],depolarization_SD=[1.]))
    all_events=clean.assign(depolarization_SD=8.)
    measures=behavior_measurements(dict(tables=dict(Vm_onset=all_events,
        Vm_onset_puff_free=clean,Vm_onset_all=all_events)))
    assert measures['Vm clean-onset profile'][0].value.iloc[0]==1.
    assert measures['Vm all-movement onset profile'][0].value.iloc[0]==8.


def test_shared_evoked_waveform_is_not_noise_coupling():
    rng=np.random.default_rng(7);t=np.arange(0,14000,2.5)
    events=np.arange(2000,13000,1000);values=rng.normal(0,.1,(len(t),2))
    for e in events:
        idx=(t>=e)&(t<e+200);wave=np.sin(np.linspace(0,np.pi,idx.sum()))*3
        values[idx]+=wave[:,None]
    record=SimpleNamespace(name='s',behavior_time_ms=None,speed_cm_s=None,puff_times_ms=events)
    _,_,pairs,_=vm_behavior_tables(record,dict(analysis_vm_time_ms=t,analysis_vm=values),
                                  ['a','b'],[1,2],[1,1],DEFAULTS)
    post={r['correlation_kind']:r['r'] for r in pairs if r['state']=='post_puff'}
    assert post['total']>.95 and abs(post['trial_mean_removed'])<.15


def test_no_behavior_still_has_puff_correlation_without_fake_movement():
    t=np.arange(0,10000,2.5);rng=np.random.default_rng(2)
    record=SimpleNamespace(name='s',behavior_time_ms=None,speed_cm_s=None,
                           puff_times_ms=np.array([2000,4000,6000,8000]))
    values=rng.normal(size=(len(t),4));processed=dict(analysis_vm_time_ms=t,analysis_vm=values)
    rows,traces,pairs,coverage=vm_behavior_tables(record,processed,list('abcd'),[1,1,2,2],[1,2,1,2],DEFAULTS)
    assert not rows and not traces and coverage[0]['locomotion_onsets']==0
    assert set(x['state'] for x in pairs)=={'pre_puff','post_puff'}
    assert set(x['correlation_kind'] for x in pairs)=={'total','trial_mean_removed'}


def test_figure_display_emits_png_even_under_agg(monkeypatch):
    import matplotlib.pyplot as plt
    import IPython.display
    from spike_analysis.notebook_display import display_figure
    captured=[];monkeypatch.setattr(IPython.display,'display',captured.append)
    fig=plt.figure();display_figure(fig)
    assert captured[0].data[:8]==b'\x89PNG\r\n\x1a\n'
    assert not plt.fignum_exists(fig.number)


def test_import_analysis_does_not_change_selected_backend(monkeypatch):
    import importlib
    before=matplotlib.get_backend()
    calls=[];monkeypatch.setattr(matplotlib,'use',lambda *a,**k:calls.append((a,k)))
    import microzone.mz_refinement as module
    import microzone.tools.updated_bank as updated
    importlib.reload(module)
    importlib.reload(updated)
    assert matplotlib.get_backend()==before
    assert not calls


def test_state_plot_is_chronological_and_single_speed_bin_visible():
    import pandas as pd
    import matplotlib.pyplot as plt
    from microzone.microzone_behavior import plot_behavioral_recording
    tables=dict(CS_PETH=pd.DataFrame(),Vm_onset=pd.DataFrame(),coverage=pd.DataFrame(),
        Vm_epochs=pd.DataFrame({'session':['s']*2,'Vm_cluster':[1,1],
            'speed_cm_s':[0.,0.],'power_session_variance':[1.,1.]}),
        state_summary=pd.DataFrame({'correlation_kind':['total','total'],
            'state':['post_puff','pre_puff'],'module_segregation_z':[.2,.1],'cross_CS_z':[.02,.01]}))
    fig=plot_behavioral_recording(dict(tables=tables,manifest=dict(settings=DEFAULTS),dataset='test'))
    assert [t.get_text() for t in fig.axes[4].get_xticklabels()]==['Pre-puff','Post-puff']
    assert np.allclose(fig.axes[4].lines[0].get_ydata(),[.1,.2])
    assert fig.axes[3].lines[0].get_marker()=='o'
    plt.close(fig)


def test_state_plot_has_no_filesystem_side_effect(monkeypatch):
    import pandas as pd
    import matplotlib.pyplot as plt
    from microzone.microzone_behavior import plot_state_matrices
    monkeypatch.setattr(pd.DataFrame,'to_csv',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Unexpected write')))
    report=dict(tables={'Vm_state_pairs':pd.DataFrame(),
        'membership':pd.DataFrame(dict(cell=['a','b'],CS_cluster=[1,2],Vm_cluster=[1,1]))})
    fig=plot_state_matrices(report);plt.close(fig)


def test_notebook_sources_and_display_validator_compile():
    import ast,json
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]
    ast.parse((root/'microzone/scripts/validate_microzone_display.py').read_text())
    ast.parse((root/'microzone/scripts/validate_microzone_pooled_display.py').read_text())
    for name in ['microzone.ipynb','explore_microzone.ipynb']:
        nb=json.loads((root/name).read_text())
        for cell in nb['cells']:
            if cell['cell_type']=='code':ast.parse(''.join(cell['source']))


def test_training_fit_never_receives_heldout_sessions(monkeypatch):
    import microzone.microzone_behavior as m
    from dataclasses import dataclass
    @dataclass
    class Dataset:
        sessions:list
        cell_names:list
    sessions=[SimpleNamespace(name=str(i),puff_times_ms=[100.]) for i in range(8)]
    dataset=Dataset(sessions,list('abcdef'))
    seen=[]
    monkeypatch.setattr(m,'_pack',lambda d,s:(seen.append(d) or {},{'baseline':{}}))
    monkeypatch.setattr(m,'_cfg',lambda s:({},dict(clusters='auto'),{},{}))
    import microzone.cs_parallel as cs
    monkeypatch.setattr(cs,'_core',lambda:SimpleNamespace(eligible=lambda p,c:np.arange(4)))
    monkeypatch.setattr(m,'_fit',lambda *a:dict(labels=np.array([0,0,0,1,1,1])))
    monkeypatch.setattr(m,'_build_vm_evidence',lambda d,*a:seen.append(d) or None)
    monkeypatch.setattr(m,'_cluster_evidence',lambda *a:({'labels':np.array([1,1,2,2,2,1])},{},{}))
    settings={'microzone':{'clustering':{'vm_clusters':2},'vm':{}}}
    _,_,test=m._heldout_labels(dataset,settings,DEFAULTS)
    assert all(len(d.sessions)==4 for d in seen)
    assert {r.name for r in seen[0].sessions}.isdisjoint({sessions[i].name for i in test})
