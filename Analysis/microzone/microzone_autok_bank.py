"""Explicit bank audit: activity selects K; raw XY ranks descriptive examples only."""

from microzone.paths import load_cache
from copy import deepcopy
from pathlib import Path
import json,pickle,html
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from scipy.sparse.csgraph import connected_components
from joblib import Parallel,delayed
from microzone.tools import benchmark as b
from .microzone import run_microzone_analysis,export_microzone_figures
from .microzone_baseline_comparison import _full_baseline_result
from .microzone_pooled import subset_views,fit_affinity
from .microzone_autok import band_permutation_test
from spike_analysis.synchrony import bh_fdr
from spike_analysis.plotting import apply_plot_style


def _fresh_cache(root,name,cache_folder,settings):
    cache=Path(cache_folder)/name/'result_cache.pkl'
    if not cache.is_file():return None,'no completed cache'
    with cache.open('rb') as stream:source=load_cache(stream)
    # Detection/QC provenance comes from the separately saved source-NPZ manifest.
    manifest=Path(cache_folder).parent/'behavior_baseline_only'/name/'split_and_settings.json'
    if not manifest.is_file():return None,'no detection provenance manifest'
    info=json.loads(manifest.read_text());listed=info.get('source_NPZ',[])
    actual=sorted(str(p.resolve()) for p in root.glob('spike_detection/*_analyzed.npz') if not p.name.startswith('._'))
    if sorted(str(Path(x['path']).resolve()) for x in listed)!=actual:return None,'detection file set changed'
    for entry in listed:
        stat=Path(entry['path']).stat()
        if stat.st_size!=entry['size'] or stat.st_mtime_ns!=entry['mtime_ns']:return None,'detection provenance changed'
    for signal in ['cs','vm']:
        if source['settings']['microzone'][signal]['method']!='baseline_only':return None,'not clean baseline-only evidence'
        for field in ['puff_mask_window_ms']+(['sttc_dt_ms'] if signal=='cs' else []):
            if source['settings']['microzone'][signal][field]!=settings['microzone'][signal][field]:return None,'baseline parameters changed'
        evidence=source[signal+'_evidence']
        if len(evidence.bootstrap_views['baseline_sttc'])!=settings['microzone']['clustering']['bootstrap_replicates']:return None,'bootstrap count changed'
    for field in ['min_cs_rate_hz','min_cs_snr_mean']:
        if source['settings']['microzone'][field]!=settings['microzone'][field]:return None,'QC changed'
    for field in ['seed','shift_null_draws','bootstrap_replicates']:
        if source['settings']['microzone']['clustering'][field]!=settings['microzone']['clustering'][field]:return None,'null/bootstrap settings changed'
    for field in ['analysis_initial_blank_ms','analysis_final_blank_ms']:
        if source['settings']['data'][field]!=settings['data'][field]:return None,'source-edge mask changed'
    if source['settings']['subthreshold']!=settings['subthreshold']:return None,'Vm preprocessing changed'
    # Raw/behavior modifications newer than the cache invalidate evidence reuse.
    paths=list(root.glob('*.csv'))+b._find_behavior_files(root)
    if any(p.stat().st_mtime_ns>cache.stat().st_mtime_ns for p in paths if 'coordinates' not in p.name.lower()):return None,'raw or behavior file newer than cache'
    return source,'verified 500-bootstrap/null-refitted baseline evidence'


def _disjoint(result,signal,repeats,seed):
    evidence=result[signal.lower()+'_evidence'];settings=result['settings'];n=len(evidence.dataset.sessions)
    rng=np.random.default_rng(seed);rows=[];k=int(result['summary'].set_index('signal').loc[signal,'k'])
    for repeat in range(repeats):
        p=rng.permutation(n);left=p[:n//2];right=p[n//2:2*(n//2)]
        if len(left)<2:break
        views=[subset_views(evidence,ids) for ids in [left,right]]
        for mode,requested in [('fixed k',k),('reselected k','auto')]:
            fits=[fit_affinity(v,requested,settings,signal) for v in views]
            valid=all(f is not None for f in fits)
            rows.append(dict(signal=signal,repeat=repeat,mode=mode,ARI=adjusted_rand_score(fits[0]['labels'],fits[1]['labels']) if valid else np.nan,
                k_left=fits[0]['k'] if fits[0] else 0,k_right=fits[1]['k'] if fits[1] else 0,
                n_sessions_left=len(left),n_sessions_right=len(right),
                n_trials_left=sum(len(evidence.dataset.sessions[i].puff_times_ms) for i in left),
                n_trials_right=sum(len(evidence.dataset.sessions[i].puff_times_ms) for i in right),
                sessions_left=';'.join(evidence.dataset.sessions[i].name for i in left),
                sessions_right=';'.join(evidence.dataset.sessions[i].name for i in right)))
    return pd.DataFrame(rows)


def _one(root,settings,out,cache_folder,options,condition):
    root=Path(root).resolve();name=f'{root.parent.name}_{root.name}'.replace(' ','_');dest=out/name;dest.mkdir(parents=True,exist_ok=True)
    local=deepcopy(settings);local['data']['experiment_folders']=[str(root)]
    cfg=local['microzone'];cfg['clustering'].update(cs_clusters='auto',vm_clusters='auto',maximum_clusters=options['maximum_clusters'])
    cfg['cs']['parallel'].update(enabled=False,compare_methods=False)
    cfg['exports']['save_standard_figures_on_run']=False
    print('Automatic K:',name,flush=True)
    try:
        source,provenance=_fresh_cache(root,name,cache_folder,local) if condition=='puff' else (None,'separate no-puff control, fresh fit')
        if source is None:
            result=run_microzone_analysis(local,output_dir=dest)
        else:
            source=dict(source);source['settings']=local
            source['coordinates'],coord_file=b._load_coordinates_with_source(root,source['dataset'].cell_names)
            result=_full_baseline_result(source,dest,model='baseline_only')
        if not result['dataset'].roi_qc.empty:
            result['dataset'].roi_qc.to_csv(dest/'ROI_quality_control.csv',index=False)
            result['dataset'].session_qc.to_csv(dest/'session_ROI_quality_control.csv',index=False)
        records=[];all_splits=[]
        for signal in ['CS','Vm']:
            key=signal.lower();result[key+'_candidates'].to_csv(dest/f'{signal}_K_candidates.csv',index=False)
            diag=result[key+'_solution'].get('automatic_k')
            if diag is not None:diag['draws'].to_csv(dest/f'{signal}_K_reselected_bootstrap.csv',index=False)
            splits=_disjoint(result,signal,options['disjoint_splits'],cfg['clustering']['seed']);all_splits.append(splits)
            record=result['summary'].set_index('signal').loc[signal].to_dict()
            affinity=np.asarray(result[key+'_solution']['similarity']).copy();np.fill_diagonal(affinity,0)
            record['graph_connected_components']=int(connected_components(affinity>0,directed=False,return_labels=False))
            record['search_K_max']=min(options['maximum_clusters'],len(affinity)//cfg['clustering']['support_thresholds']['minimum_cluster_size'])
            for mode in ['fixed k','reselected k']:
                f=splits[splits['mode']==mode];fraction=f.ARI.notna().mean() if len(f) else 0.
                prefix='disjoint_fixed' if mode=='fixed k' else 'disjoint_reselected'
                record[prefix+'_valid_fraction']=fraction
                record[prefix+'_median_ARI']=float(f.ARI.median()) if fraction>=.8 else np.nan
            if result['coordinates'] is not None:
                axes=local['spatial_axes']
                record.update(band_permutation_test(result['coordinates'],result[key+'_solution']['labels'],
                    options['spatial_permutations'],cfg['clustering']['seed'],axes['mediolateral_angle_deg'],axes['parasagittal_angle_deg']))
            records.append(dict(record,signal=signal,dataset=name,root=str(root),condition=condition,
                n_cells=len(result['dataset'].cell_names),n_sessions=len(result[key+'_evidence'].dataset.sessions),
                n_sessions_loaded=len(result['dataset'].sessions),evidence_provenance=provenance))
        split=pd.concat(all_splits,ignore_index=True);split.to_csv(dest/'disjoint_session_K_validation.csv',index=False)
        table=pd.DataFrame(records);table.to_csv(dest/'automatic_K_summary.csv',index=False)
        apply_plot_style(local);export_microzone_figures(result)
        with (dest/'result_cache.pkl').open('wb') as stream:pickle.dump(result,stream)
        print(name,[(r['signal'],r['k'],r['activity_gate_pass']) for r in records],flush=True)
        return dict(status=dict(dataset=name,root=str(root),condition=condition,status='complete'),summary=table)
    except (ValueError,RuntimeError,FileNotFoundError) as exc:
        status=dict(dataset=name,root=str(root),condition=condition,status='skipped',reason=str(exc))
        (dest/'error.json').write_text(json.dumps(status,indent=2));print(status,flush=True)
        return dict(status=status,summary=pd.DataFrame())


def run_auto_k_bank(settings,folders,output_dir,cache_folder,options,control_folders=()):
    settings=deepcopy(settings)
    settings['microzone']['clustering'].update(cs_clusters='auto',vm_clusters='auto',maximum_clusters=options['maximum_clusters'])
    out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    jobs=[(Path(root),'puff') for root in folders]+[(Path(root),'no-puff control') for root in control_folders]
    results=Parallel(n_jobs=options.get('workers',1),backend='loky')(
        delayed(_one)(root,settings,out,cache_folder,options,condition) for root,condition in jobs)
    status=pd.DataFrame([r['status'] for r in results]);status.to_csv(out/'recording_status.csv',index=False)
    frames=[r['summary'] for r in results if not r['summary'].empty]
    summary=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    if summary.empty:return dict(status=status,summary=summary,output_dir=out,representative=None)
    return write_auto_k_report(summary,status,out,settings,folders,options,control_folders)


def write_auto_k_report(summary,status,out,settings,folders,options,control_folders=()):
    """Regenerate presentation artifacts without rerunning or modifying fits."""
    out=Path(out);summary=summary.copy()
    cs=(summary.signal=='CS')&(summary.condition=='puff')
    summary.loc[cs,'CS_band_BH_q']=bh_fdr(summary.loc[cs,'band_permutation_p'].to_numpy())
    summary.to_csv(out/'automatic_K_all_recordings.csv',index=False)
    eligible=summary[cs&summary.activity_gate_pass.astype(bool)&(summary.disjoint_reselected_valid_fraction>=.8)&
        (summary.disjoint_reselected_median_ARI>=options['representative_disjoint_ARI_min'])].copy()
    if eligible.empty:
        eligible=summary[cs].copy();qualification='UNSUPPORTED exploratory illustration: no recording met activity and independent-session criteria'
    else:qualification='Meets activity and independent-session criteria; spatial appearance selected post hoc'
    representative=eligible.sort_values(['band_score','disjoint_reselected_median_ARI'],ascending=False).iloc[0].dataset if len(eligible) else None
    selection=dict(dataset=representative,qualification=qualification,
        rule='Among activity-supported puff experiments with valid disjoint-session recovery, maximize ML eta² minus parasagittal eta² on raw ROI coordinates. Never changes K or labels.',
        fallback_rule='If none qualifies, maximize the same spatial score among all puff candidates and explicitly label the illustration unsupported.',
        warning='Descriptive selected example, not independent confirmation or evidence that other recordings are canonical. FOV axes are assumed, not anatomical registration.')
    (out/'representative_selection.json').write_text(json.dumps(selection,indent=2))
    (out/'run_settings.json').write_text(json.dumps(dict(settings=settings,options=options,folders=list(map(str,folders)),control_folders=list(map(str,control_folders))),indent=2,default=str))
    cells=['dataset','signal','condition','n_cells','k','silhouette','bootstrap_ARI_median','PAC','reselected_bootstrap_ARI_median','reselected_PAC',
           'selected_K_bootstrap_fraction','disjoint_reselected_median_ARI','activity_gate_pass','band_score','CS_band_BH_q']
    body='<html><head><meta charset="utf-8"><title>Automatic K audit</title></head><body style="font-family:Arial;max-width:1600px;margin:30px auto">'
    body+=f'<h1>Automatic K: all experiments</h1><p>Activity alone selects K=2…min({options["maximum_clusters"]}, floor(N/2)), subject to group size ≥2. This spans every feasible K in the present bank. Unsupported means no supported subdivision, not proof of K=1. Baseline parameters/QC unchanged. The no-puff control uses its explicit whole-recording fallback and is reported separately; disconnected resampled graphs can inflate apparent bootstrap stability.</p>'
    body+=summary[[c for c in cells if c in summary]].to_html(index=False,float_format=lambda x:f'{x:.3f}')
    body+='<h2>Selected descriptive example: '+html.escape(str(representative))+'</h2><p>'+html.escape(qualification)+'</p>'
    body+='<p>Canonical reference: <a href="https://www.jneurosci.org/content/29/34/10463">Ozden et al. 2009</a>: sagittally organized coactive microbands. Geometry is post-hoc; 45° mediolateral / 135° parasagittal are assumed FOV axes. Soma voltage recordings are not identical to dendritic calcium imaging.</p>'
    if representative is not None:body+=f'<img style="width:100%;background:white" src="{representative}/04_CS_Vm_spatial_clustering_raw_XY.png">'
    body+='<h2>Full audit: every experiment</h2>'
    for name in status.loc[status.status=='complete','dataset']:
        body+='<h2>'+html.escape(name)+'</h2>'
        for stem in ['02c_CS_Vm_automatic_K_selection','02_CS_Vm_clustering_stability','04_CS_Vm_spatial_clustering_raw_XY']:
            body+=f'<img style="width:100%;background:white" src="{name}/{stem}.png">'
    (out/'automatic_K_report.html').write_text(body+'</body></html>')
    return dict(status=status,summary=summary,output_dir=out,representative=representative,selection=selection)
