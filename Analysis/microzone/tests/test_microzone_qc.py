"""ROI qualification uses the detector's event-weighted mean, never session medians."""
from pathlib import Path
import json
import numpy as np
import pytest
from microzone.tools.benchmark import load_dataset, DatasetQCError
from spike_analysis import load_settings
from spike_analysis.config import resolve_data_folders, AnalysisConfigError
from microzone.notebook_config import settings_from_notebook


def recordings(root, missing=False, misaligned=False):
    folder=root/'spike_detection';folder.mkdir()
    names=['A','B','C','D','E','F']
    for i in [0,1]:
        events=[np.array([1000.]) if i==0 else np.array([1000.,2000.,3000.]) for _ in names]
        if i==1:events[3]=np.array([])
        snr=[[6.,8.,4.5,9.,10.,np.nan][j:j+1] if i==0 else
             [[4.,4.,4.],[1.,1.,1.],[4.5,4.5,4.5],[],[4.,4.,4.],[4.5,4.5,4.5]][j] for j in range(6)]
        if misaligned and i==1:snr[4]=[]
        data=dict(time_ms=np.arange(10000.),fs=1000.,cell_names=names,
            spike_times_cs=np.array(events,dtype=object))
        if not missing:data['event_snr_cs']=np.array([np.array(v) for v in snr],dtype=object)
        np.savez(folder/f'puff_{i+1}_analyzed.npz',**data)


def test_event_weighted_snr_and_both_inclusive_qc_boundaries(tmp_path):
    recordings(tmp_path)
    d=load_dataset(tmp_path,min_cs_rate_hz=.2,min_cs_snr_mean=4.5,initial_blank_ms=0,final_blank_ms=0)
    assert d.cell_names==['A','C','E','F']
    q=d.roi_qc.set_index('cell')
    assert q.loc['A','cs_snr_mean']==4.5  # not mean([6,4]) = 5
    assert q.loc['B','cs_snr_mean']==2.75
    assert q.loc['A','CS_rate_hz']==.2
    assert q.loc['F','cs_snr_n']==3  # NaN values omitted exactly as the GUI mean
    assert 'rate' in q.loc['D','exclusion_reason']
    assert 'SNR' in q.loc['B','exclusion_reason']
    assert all(s.cell_names==d.cell_names and len(s.spike_times_cs)==4 for s in d.sessions)


def test_misaligned_snr_cannot_qualify_from_only_the_good_session(tmp_path):
    recordings(tmp_path,misaligned=True)
    d=load_dataset(tmp_path,min_cs_rate_hz=.2,min_cs_snr_mean=4.5,initial_blank_ms=0,final_blank_ms=0)
    q=d.roi_qc.set_index('cell')
    assert 'E' not in d.cell_names
    assert q.loc['E','cs_snr_mean']==10
    assert 'misaligned' in q.loc['E','exclusion_reason']


def test_missing_snr_is_unknown_and_complete_qc_is_preserved_on_failure(tmp_path):
    recordings(tmp_path,missing=True)
    with pytest.raises(DatasetQCError) as caught:
        load_dataset(tmp_path,min_cs_rate_hz=.2,min_cs_snr_mean=4.5,initial_blank_ms=0,final_blank_ms=0)
    q=caught.value.roi_qc
    assert q.cs_snr_mean.isna().all()
    assert not q.qualified.any()
    assert len(caught.value.session_qc)==12


def test_rate_uses_observed_sample_exposure_not_endpoint_span(tmp_path):
    folder=tmp_path/'spike_detection';folder.mkdir()
    observed=np.zeros(1000,bool);observed[400:900]=True
    train=np.array([100.,400.,800.])
    np.savez(folder/'one_analyzed.npz',time_ms=np.arange(1000.),fs=1000.,cell_names=['A','B'],
        spike_times_cs=np.array([train,train]),event_snr_cs=np.full((2,3),5.),analysis_valid_mask=observed)
    d=load_dataset(tmp_path,initial_blank_ms=0,final_blank_ms=0,min_cs_snr_mean=4.5)
    np.testing.assert_allclose(d.cs_rate_hz,[4.,4.])
    np.testing.assert_array_equal(d.sessions[0].spike_times_cs[0],[400,800])


def test_yaml_has_no_microzone_scientific_settings_or_recording_bank():
    shared=load_settings()
    assert not [key for key in shared if 'microzone' in key]
    assert shared['data'].get('experiment_folders',[])==[]
    with pytest.raises(AnalysisConfigError,match='No experiment folders'):
        resolve_data_folders(shared)
    single=settings_from_notebook()
    bank=settings_from_notebook(Path(__file__).resolve().parents[2]/'explore_microzone.ipynb')
    assert len(single['data']['experiment_folders'])==1
    assert single['microzone']['cs']['parallel']['compare_methods'] is False
    assert len(bank['data']['experiment_folders'])==8
    for settings in [single,bank]:
        assert settings['microzone']['min_cs_rate_hz']==.2
        assert settings['microzone']['min_cs_snr_mean']==4.5
        assert settings['_input_source']=='notebook-local'


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf')])
def test_invalid_snr_threshold_rejected(value):
    with pytest.raises(AnalysisConfigError,match='SNR|snr'):
        settings_from_notebook(overrides={'microzone':{'min_cs_snr_mean':value}})


def test_notebook_input_is_not_silently_replaced_by_a_stale_environment(monkeypatch):
    monkeypatch.setenv('ANALYSIS_DATA_FOLDERS','/old/unrelated/experiment')
    settings=settings_from_notebook()
    assert resolve_data_folders(settings)==[Path(settings['data']['experiment_folders'][0]).resolve()]
