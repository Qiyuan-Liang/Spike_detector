from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from spike_analysis.config import normalize_experiment_folder, AnalysisConfigError
from microzone.microzone_audit import audit_recording_bank
from microzone.tools.benchmark import load_dataset


@pytest.mark.parametrize('text',[
    '/Volumes/T7 Shield/data/20261007_B25_3PCs_MZ/MZ',
    'Volumes/T7 Shield/data/20261007_B25_3PCs_MZ/MZ',
    r'Volumes\T7 Shield\data\20261007_B25_3PCs_MZ\MZ',
    r'/Volumes\T7 Shield\data\20261007_B25_3PCs_MZ\MZ',
    "  '/Volumes/T7 Shield/data/20261007_B25_3PCs_MZ/MZ'\u00a0",
    r'/Volumes/T7 Shield/data/20261007\_B25\_3PCs\_MZ/MZ',
])
def test_mount_paths_normalize_without_requiring_a_leading_slash(text):
    assert normalize_experiment_folder(text)==Path('/Volumes/T7 Shield/data/20261007_B25_3PCs_MZ/MZ').resolve()


def test_already_interpreted_octal_escape_is_not_silently_guessed():
    bad='Volumes\\T7 Shield\\data'+chr(0o202)+'61007_B25_3PCs_MZ\\MZ'
    with pytest.raises(AnalysisConfigError,match='interpreted Python escape'):
        normalize_experiment_folder(bad)


def test_relative_paths_use_notebook_directory_not_launch_directory(tmp_path):
    assert normalize_experiment_folder('recording',tmp_path)==tmp_path/'recording'


def fixture(root,missing_snr=False,behavior=True):
    folder=root/'spike_detection';folder.mkdir(parents=True)
    contents=dict(time_ms=np.arange(1000.),fs=1000.,raw_data=np.zeros((1000,2)),
        cell_names=['A','B'],spike_times_cs=np.array([[250.,700.],[300.,750.]]),
        spike_times_ss=np.array([np.array([400.]),np.array([])],dtype=object))
    if not missing_snr:contents['event_snr_cs']=np.array([[5.,5.],[6.,6.]])
    np.savez(folder/'puff_1_analyzed.npz',**contents)
    if behavior:
        d=root/'behavior';d.mkdir()
        pd.DataFrame(dict(Time_s=[0,.25,.5,.75,1],Arduino_State=[0,1,0,1,0],
            Smoothed_Vel_cm_s=[0,0,1,0,0])).to_csv(d/'B8_puff_1_20261124_101010.csv',index=False)


def test_audit_distinguishes_missing_behavior_from_complete_spike_statistics(tmp_path):
    a=tmp_path/'A';b=tmp_path/'B';fixture(a);fixture(b,behavior=False)
    report=audit_recording_bank([a,b],output_dir=tmp_path/'audit')
    table=report['recordings'].set_index('root')
    assert table.loc[str(a),'matched_behavior_sessions']==1
    assert table.loc[str(a),'puff_events']==2
    assert table.loc[str(b),'matched_behavior_sessions']==0
    assert table.loc[str(b),'sessions_with_required_spike_statistics']==1
    assert (tmp_path/'audit'/'session_completeness.csv').is_file()


def test_behavior_audit_still_runs_when_required_snr_export_is_missing(tmp_path):
    fixture(tmp_path,missing_snr=True)
    report=audit_recording_bank([tmp_path])
    row=report['sessions'].iloc[0]
    assert not row.required_spike_statistics_complete
    assert row.behavior_matched
    assert 'event_snr_cs' in row.missing_keys


def test_matched_behavior_without_usable_time_is_reported_not_called_complete(tmp_path):
    fixture(tmp_path)
    csv_path=next((tmp_path/'behavior').glob('*.csv'))
    pd.DataFrame(dict(Unrecognized_clock=[0,1],Arduino_State=[0,1])).to_csv(csv_path,index=False)
    row=audit_recording_bank([tmp_path])['sessions'].iloc[0]
    assert row.behavior_matched
    assert not row.behavior_time_valid
    assert row.behavior_status=='invalid_or_missing_behavior_time'


def test_direct_loader_accepts_backslash_path_and_reports_missing_root_clearly(tmp_path):
    fixture(tmp_path)
    d=load_dataset(str(tmp_path).replace('/','\\'),min_cs_rate_hz=.2,min_cs_snr_mean=4.5)
    assert d.root==tmp_path
    assert len(d.cell_names)==2
    with pytest.raises(FileNotFoundError,match='Experiment folder does not exist'):
        load_dataset(tmp_path/'absent')
