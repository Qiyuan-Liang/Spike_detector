"""Read-only session-level completeness checks using the actual analysis matcher."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spike_analysis.config import normalize_experiment_folder
from microzone.tools import benchmark as b

REQUIRED = ('time_ms','raw_data','fs','cell_names','spike_times_cs','spike_times_ss','event_snr_cs')


def audit_recording_bank(folders,output_dir=None,base_dir=None):
    records=[];sessions=[];behavior_inventory=[];raw_inventory=[]
    for folder in folders:
        root=normalize_experiment_folder(folder,base_dir);name=f'{root.parent.name}_{root.name}'
        files=sorted(p for p in root.glob('spike_detection/*_analyzed.npz') if not p.name.startswith('._'))
        raw_files=[p for p in root.glob('*.csv') if not p.name.startswith('._') and not
            any(token in p.stem.lower() for token in ('coordinates','time_offsets','roi_coords'))]
        exported_keys={b._normal_key(p.stem) for p in files}
        missing_raw=[p for p in raw_files if b._normal_key(p.stem) not in exported_keys]
        raw_inventory.extend(dict(dataset=name,path=str(p),has_analyzed_export=b._normal_key(p.stem) in exported_keys) for p in raw_files)
        behavior=b._find_behavior_files(root);matched=set();local=[];reference=None
        for path in files:
            row=dict(dataset=name,root=str(root),session=path.stem,NPZ_path=str(path),
                required_spike_statistics_complete=False,missing_keys='',CS_SNR_aligned=False,
                behavior_file='',behavior_matched=False,behavior_time_valid=False,
                puff_state_present=False,velocity_present=False,puff_events=0,puffs_in_imaging=0)
            t=np.array([],float)
            try:
                with np.load(path,allow_pickle=True) as z:
                    missing=[k for k in REQUIRED if k not in z.files]
                    row['missing_keys']='; '.join(missing)
                    if missing:raise ValueError('Missing required NPZ keys: '+row['missing_keys'])
                    cells=list(map(str,z['cell_names']));n=len(cells);t=np.asarray(z['time_ms'],float)
                    raw=np.asarray(z['raw_data']);fs=float(z['fs'])
                    snr=[np.asarray(x,float).ravel() for x in z['event_snr_cs']]
                    cs=[np.asarray(x,float).ravel() for x in z['spike_times_cs']]
                    ss=[np.asarray(x,float).ravel() for x in z['spike_times_ss']]
                    aligned=len(snr)==n and len(cs)==n and all(len(a)==len(c) for a,c in zip(snr,cs))
                    if reference is None:reference=cells
                    dimensions=raw.shape==(len(t),n) and len(ss)==n
                    valid_time=len(t)>1 and np.isfinite(t).all() and np.all(np.diff(t)>0) and np.isfinite(fs) and fs>0
                    same_cells=cells==reference
                    row.update(n_cells=n,CS_events=sum(map(len,cs)),SS_events=sum(map(len,ss)),
                        CS_SNR_aligned=aligned,CS_SNR_finite_events=sum(np.isfinite(x).sum() for x in snr),
                        raw_dimensions_valid=dimensions,timestamps_valid=valid_time,cell_ids_consistent=same_cells,
                        required_spike_statistics_complete=bool(aligned and dimensions and valid_time and same_cells),
                        saved_CS_FWHM_present='event_fwhm_cs' in z.files,
                        saved_CS_dFF_present='event_minus_dff_percent_cs' in z.files)
                    meta=json.loads(str(z['analysis_settings_json'].item())) if 'analysis_settings_json' in z.files else {}
                    row.update(detector_version=meta.get('app_version'),frame_processing_mode=meta.get('frame_processing_mode'),
                        avg_frames=meta.get('avg_frames'),SNR_policy=json.dumps(meta.get('event_snr_policy',{}),sort_keys=True))
            except Exception as exc:
                row['statistics_audit_error']=f'{type(exc).__name__}: {exc}'
            try:
                csv_path=b._match_behavior(path.stem,behavior)
                if csv_path is None:
                    row['behavior_status']='no_behavior_files' if not behavior else 'no_unique_matching_behavior_file'
                else:
                    matched.add(csv_path);row.update(behavior_matched=True,behavior_file=str(csv_path))
                    header=pd.read_csv(csv_path,nrows=0)
                    bt,speed,events=b._load_behavior(csv_path)
                    has_time=bt is not None and len(bt)>1 and np.isfinite(bt).all() and np.all(np.diff(bt)>0)
                    has_speed=speed is not None and np.any(np.isfinite(speed))
                    has_state=b._column(header,['Arduino_State','Arduino state']) is not None
                    row.update(behavior_time_valid=bool(has_time),velocity_present=bool(has_speed),
                        puff_state_present=has_state,puff_events=len(events),
                        puffs_in_imaging=int(np.sum((events>=t[0]) & (events<=t[-1]))) if len(t) else 0,
                        behavior_status='matched' if has_time else 'invalid_or_missing_behavior_time')
            except Exception as exc:
                row['behavior_audit_error']=f'{type(exc).__name__}: {exc}'
            local.append(row);sessions.append(row)
        coordinate_file=None
        if reference:
            _,coordinate_file=b._load_coordinates_with_source(root,reference)
        records.append(dict(dataset=name,root=str(root),folder_exists=root.is_dir(),NPZ_sessions=len(files),
            raw_trace_CSVs=len(raw_files),raw_trace_CSVs_without_export=len(missing_raw),
            missing_analyzed_exports='; '.join(p.name for p in missing_raw),
            sessions_with_required_spike_statistics=sum(r['required_spike_statistics_complete'] for r in local),
            behavioral_CSV_files=len(behavior),matched_behavior_sessions=sum(r['behavior_matched'] for r in local),
            valid_behavior_time_sessions=sum(r['behavior_time_valid'] for r in local),
            velocity_sessions=sum(r['velocity_present'] for r in local),puff_state_sessions=sum(r['puff_state_present'] for r in local),
            sessions_with_puff_events=sum(r['puff_events']>0 for r in local),puff_events=sum(r['puff_events'] for r in local),
            coordinate_file=str(coordinate_file) if coordinate_file else '',
            missing_behavior_sessions='; '.join(r['session'] for r in local if not r['behavior_matched'])))
        behavior_inventory.extend(dict(dataset=name,path=str(p),matched_to_imaging=p in matched) for p in behavior)
    result=dict(recordings=pd.DataFrame(records),sessions=pd.DataFrame(sessions),
        behavior_files=pd.DataFrame(behavior_inventory,columns=['dataset','path','matched_to_imaging']),
        raw_files=pd.DataFrame(raw_inventory,columns=['dataset','path','has_analyzed_export']))
    if output_dir is not None:
        out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
        for key,filename in [('recordings','recording_completeness.csv'),('sessions','session_completeness.csv'),
                ('behavior_files','behavior_file_inventory.csv'),('raw_files','raw_trace_export_inventory.csv')]:result[key].to_csv(out/filename,index=False)
    return result
