"""Puff-event classification, units, holdout isolation and plotting checks."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from microzone.microzone_behavior import DEFAULTS
from microzone.microzone_puff import (puff_catalog,puff_response_tables,augment_puff_report,
    plot_puff_stratified,experiment_day_label)


def test_puff_movement_classes_preserve_unknown_and_complete_windows(monkeypatch):
    import spike_analysis.events as events
    monkeypatch.setattr(events,'detect_locomotion_onsets',lambda *a:np.array([2100.,4500.]))
    bt=np.r_[np.arange(0.,5500.,10.),np.arange(7000.,10001.,10.)]
    record=SimpleNamespace(name='s',puff_times_ms=np.array([2000.,4000.,6000.,9500.]),
        behavior_time_ms=bt,speed_cm_s=np.zeros(len(bt)))
    catalog=puff_catalog(record,np.array([0.,10000.]),DEFAULTS)
    assert catalog.event_ms.tolist()==[2000.,4000.,6000.]
    assert catalog.puff_class.tolist()==['followed by movement','no new movement onset','behavior unknown']
    assert catalog.first_movement_latency_ms.iloc[0]==100.
    # Exactly +500 ms is outside the explicitly half-open association window.
    assert catalog.movement_onsets_after_puff.iloc[1]==0


def test_puffs_without_behavior_not_fabricated_as_stationary():
    record=SimpleNamespace(name='s',puff_times_ms=np.array([2000.]),behavior_time_ms=None,speed_cm_s=None)
    catalog=puff_catalog(record,np.array([0.,10000.]),DEFAULTS)
    assert catalog.puff_class.tolist()==['behavior unknown']
    assert not catalog.behavior_association_coverage.any()


def test_rate_normalization_and_vm_polarity():
    time=np.arange(0.,10000.,2.5);values=np.zeros((len(time),1))
    values[((time>=2000)&(time<2100))|((time>=6000)&(time<6100)),0]=-1.
    record=SimpleNamespace(name='s',spike_times_cs=[np.array([2025.,6025.])])
    catalog=pd.DataFrame(dict(event_ms=[2000.,6000.],puff_class=['followed by movement','no new movement onset']))
    cs,vm=puff_response_tables(record,dict(analysis_vm_time_ms=time,analysis_vm=values),
        ['a'],[1],[2],catalog,DEFAULTS)
    cs=pd.DataFrame(cs);vm=pd.DataFrame(vm)
    assert cs.query("puff_class == 'all puffs' and time_ms == 25").CS_rate_hz.iloc[0]==20.
    assert cs.query("puff_class == 'all puffs' and time_ms == 25").CS_probability.iloc[0]==1.
    assert vm.query('time_ms == 25').depolarization_SD.gt(0).all()
    assert vm.query('time_ms < -100').depolarization_SD.eq(0).all()
    assert set(cs.Vm_cluster)=={2} and set(vm.CS_cluster)=={1}


def test_puff_augmentation_is_holdout_only_and_keeps_original_tests(tmp_path):
    time=np.arange(10000.);values=np.sin(time[:,None]/100.)
    def record(name):return SimpleNamespace(name=name,time_ms=time,puff_times_ms=np.array([2000.,6000.]),
        spike_times_cs=[np.array([2025.,6025.])],behavior_time_ms=None,speed_cm_s=None)
    dataset=SimpleNamespace(cell_names=['a'],sessions=[record('train'),record('test')])
    membership=pd.DataFrame(dict(cell=['a'],CS_cluster=[1],Vm_cluster=[2]))
    original=pd.DataFrame({'probability_change':[.42]})
    report=dict(dataset='test',output_dir=tmp_path,tables=dict(membership=membership.copy(),puff_trials=original.copy()),
        manifest=dict(settings=DEFAULTS,train_sessions=['train'],test_sessions=['test']))
    processed={name:dict(analysis_vm_time_ms=time,analysis_vm=values) for name in ['train','test']}
    augment_puff_report(report,dataset,{},processed=processed)
    assert set(report['tables']['Vm_puff_onset'].session)=={'test'}
    assert len(report['tables']['puff_onset_catalog'])==2
    pd.testing.assert_frame_equal(report['tables']['membership'],membership)
    pd.testing.assert_frame_equal(report['tables']['puff_trials'],original)
    assert (tmp_path/'CS_puff_stratified_PETH.csv').is_file()


def test_puff_plot_averages_sessions_not_number_of_trials():
    # Session 1 has three observations at 1, session 2 has one at 3: mean is 2.
    frame=pd.DataFrame(dict(session=['s1']*3+['s2'],cell=['a']*4,CS_cluster=[1]*4,Vm_cluster=[1]*4,
        time_ms=[25.]*4,puff_class=['all puffs']*4,CS_rate_hz=[1.,1.,1.,3.]))
    report=dict(dataset='example',manifest=dict(settings=DEFAULTS,
        source_recording='/Volumes/T7 Shield/data/20261029_B25_MZ_Day1'),
        tables=dict(CS_puff_stratified_PETH=frame))
    fig=plot_puff_stratified(report)
    assert fig.axes[0].lines[0].get_ydata().tolist()==[2.]
    assert len(fig.axes)==6
    assert all('followed by movement' not in ax.get_title() for ax in fig.axes)
    assert fig.axes[0].get_xlabel()=='Time from puff onset (ms)'
    assert experiment_day_label(report)=='2026-10-29 | B25'
    plt.close(fig)


def test_invalid_puff_display_settings_rejected(tmp_path):
    report=dict(manifest=dict(settings=dict(DEFAULTS,puff_display_baseline_ms=[2000.,3000.])))
    import pytest
    with pytest.raises(ValueError,match='baseline'):
        augment_puff_report(report,None,{},processed={})
