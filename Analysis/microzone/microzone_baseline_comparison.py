"""Matched baseline-only versus combined spectral grouping; no outcome tuning.

Reuse per-session observed/null components, not full-data fitted thresholds, for
train-only readouts. Both models share the same folds, baseline data, ranks, k
and algorithm. The sole matched ablation is removing puff-profile similarity.
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from .microzone import (_cluster_evidence,_spectral_feature_table,_build_cs_evidence,
    _build_vm_evidence,export_microzone_figures)
from .microzone_pooled import subset_views,fit_affinity,export_pooled_figure
from .microzone_puff_comparison import quantify_puff_response_separation,plot_puff_response_comparison
from spike_analysis.synchrony import bh_fdr


def baseline_evidence(evidence):
    """Discard puff evidence at every interface, including subset/bootstrap metadata."""
    meta=dict(evidence.metadata)
    for field in ['session_views','view_session_ids','n_sessions_by_view']:
        meta[field]={'baseline_sttc':meta[field]['baseline_sttc']}
    meta.update(method='baseline_only',puff_response_similarity_used=False)
    return replace(evidence,views={'baseline_sttc':evidence.views['baseline_sttc']},
        bootstrap_views={'baseline_sttc':evidence.bootstrap_views['baseline_sttc']},
        reliability={'baseline_sttc':evidence.reliability.get('baseline_sttc',np.nan)},metadata=meta)


def model_settings(settings,model,mask=None):
    local=deepcopy(settings);cfg=local['microzone']
    cfg['cs']['primary_model']='baseline_spectral' if model=='baseline_only' else 'combined_spectral'
    cfg['clustering']['algorithm']='spectral'
    for signal in ['cs','vm']:
        cfg[signal]['method']=model
        if mask is not None:cfg[signal]['puff_mask_window_ms']=list(mask)
    cfg['cs']['parallel']['enabled']=False
    return local


def _full_baseline_result(source,output_dir,evidences=None,model='baseline_only'):
    """Same complete result shape as microzone.ipynb, using baseline-only evidence."""
    settings=model_settings(source['settings'],model);cfg=settings['microzone']
    result=dict(source);result.update(settings=settings,output_dir=Path(output_dir),cs_parallel=None)
    rows=[]
    for signal in ['CS','Vm']:
        key=signal.lower();ev=(evidences or {}).get(signal,baseline_evidence(source[key+'_evidence']) if model=='baseline_only' else source[key+'_evidence'])
        solution,summary,candidates=_cluster_evidence(ev,model,cfg['clustering'][key+'_clusters'],
            cfg['clustering'],signal,cfg[key])
        summary.update(primary_model=('baseline_spectral' if model=='baseline_only' else 'combined_spectral') if signal=='CS' else 'configured',requested_method=model)
        result.update({key+'_evidence':ev,key+'_solution':solution,key+'_candidates':candidates})
        rows.append(summary)
    # Fresh spatial tests use new labels, never copied inference from combined groups.
    spatial=[]
    if result['coordinates'] is not None:
        from microzone.tools.benchmark import spatial_compactness_test
        for i,signal in enumerate(['CS','Vm']):
            row=spatial_compactness_test(result['coordinates'],result[signal.lower()+'_solution']['labels'],
                n_permutations=cfg['spatial']['spatial_permutations'],rng_seed=cfg['clustering']['seed']+i)
            spatial.append(dict(row,signal=signal))
    else:spatial=[dict(signal=s,spatial_permutation_p_compact=np.nan) for s in ['CS','Vm']]
    spatial=pd.DataFrame(spatial);spatial['spatial_BH_q']=bh_fdr(spatial.spatial_permutation_p_compact.to_numpy())
    result['summary']=pd.DataFrame(rows).merge(spatial,on='signal');result['spatial']=spatial
    result['membership']=pd.DataFrame(dict(cell=result['dataset'].cell_names,
        CS_cluster=result['cs_solution']['labels'],Vm_cluster=result['vm_solution']['labels'],CS_rate_hz=result['dataset'].cs_rate_hz))
    result['feature_spaces']={signal:_spectral_feature_table(result['dataset'].cell_names,
        result[signal.lower()+'_solution']['similarity'],result[signal.lower()+'_solution']['labels'],
        cfg['clustering']['seed']+(0 if signal=='CS' else 100000)) for signal in ['CS','Vm']}
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    result['summary'].to_csv(out/'microzone_cluster_summary.csv',index=False)
    result['membership'].to_csv(out/'microzone_membership.csv',index=False)
    for signal in ['CS','Vm']:
        ev=result[signal.lower()+'_evidence'];solution=result[signal.lower()+'_solution']
        for label,matrix in [('clustering_matrix',solution['similarity']),('coupling_matrix',ev.metadata['raw_baseline_matrix']),
                             ('bootstrap_coassignment',solution['coassignment'])]:
            pd.DataFrame(matrix,index=result['dataset'].cell_names,columns=result['dataset'].cell_names).to_csv(out/(signal+'_'+label+'.csv'))
    return result


def relabel_response_report(report,cs,vm,output_dir,model,baseline_mask=None):
    """Outcome values unchanged; update local labels, never copy old label-dependent tests."""
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    member=report['tables']['membership'][['cell']].copy();member['CS_cluster']=cs;member['Vm_cluster']=vm
    lookup=member.set_index('cell');tables={'membership':member}
    keys=['CS_puff_stratified_PETH','Vm_puff_onset','puff_onset_catalog','movement_catalog',
          'CS_movement_PETH','Vm_onset_all']
    for key in keys:
        frame=report['tables'].get(key,pd.DataFrame()).copy()
        if 'cell' in frame:
            for signal in ['CS','Vm']:frame[signal+'_cluster']=frame.cell.map(lookup[signal+'_cluster'])
        tables[key]=frame
        frame.to_csv(out/(key+'.csv'),index=False)
    member.to_csv(out/'membership.csv',index=False)
    manifest=deepcopy(report['manifest'])
    manifest.update(response_grouping_model=model,
        label_fit_note='Recalibrated null/rank affinity using exactly the original training session names; no held-out response tuning.')
    effective='baseline_only' if model.startswith('baseline_only') else 'combined'
    manifest['CS_training_evidence']=effective
    manifest['vm_training_effective_method']=effective
    manifest['settings']['cs_training_method']='baseline_only' if effective=='baseline_only' else 'historical_combined'
    manifest['settings']['vm_training_method']=effective
    manifest['baseline_null_scope']='retained baseline activity only'
    if baseline_mask is not None:manifest['clustering_puff_mask_ms']=list(baseline_mask)
    manifest['full_recording_fit_quality']=[]  # Do not attach stale combined support gates.
    (out/'split_and_settings.json').write_text(json.dumps(manifest,indent=2,default=str))
    return dict(tables=tables,manifest=manifest,output_dir=out,dataset=report['dataset'])


def _combined_with_clean_baseline(clean,old):
    """Keep original per-session PETHs, with the SAME clean baseline for both fits."""
    if clean.dataset.cell_names!=old.dataset.cell_names or [s.name for s in clean.dataset.sessions]!=[s.name for s in old.dataset.sessions]:
        raise ValueError('Clean baseline and puff views must have identical cell/session ordering')
    meta=dict(clean.metadata)
    for field in ['session_views','view_session_ids','n_sessions_by_view']:
        meta[field]=dict(meta[field],puff_peth=old.metadata[field]['puff_peth'])
    meta['method']='combined'
    return replace(clean,views=dict(clean.views,puff_peth=old.views['puff_peth']),
        bootstrap_views=dict(clean.bootstrap_views,puff_peth=old.bootstrap_views['puff_peth']),
        reliability=dict(clean.reliability,puff_peth=old.reliability.get('puff_peth',np.nan)),metadata=meta)


def compare_baseline_models(bank,behavior,output_dir,comparison_settings=None,export_primary=True):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    baseline_bank=dict(results={},output_dir=out/'baseline_full_recordings')
    matched_bank=dict(results={},output_dir=out/'matched_combined_full_recordings')
    reports={model:dict(reports={}) for model in ['baseline_only','combined']};rows=[];status=[]
    for name,source in bank['results'].items():
        print('Baseline-only comparison:',name,flush=True)
        dest=out/'baseline_full_recordings'/name
        try:
            clean_settings=model_settings(source['settings'],'baseline_only');cfg=clean_settings['microzone']
            clean={'CS':_build_cs_evidence(source['dataset'],cfg['cs'],cfg['clustering']),
                   'Vm':_build_vm_evidence(source['dataset'],clean_settings,cfg['vm'],cfg['clustering'])}
            matched_source=dict(source)
            for signal in ['CS','Vm']:
                matched_source[signal.lower()+'_evidence']=_combined_with_clean_baseline(clean[signal],source[signal.lower()+'_evidence'])
            fitted=_full_baseline_result(source,dest,clean);baseline_bank['results'][name]=fitted
            matched=_full_baseline_result(matched_source,out/'matched_combined_full_recordings'/name,model='combined')
            matched_bank['results'][name]=matched
            if export_primary:export_microzone_figures(fitted)
            report=behavior['reports'][name];train=set(report['manifest']['train_sessions'])
            if report['tables']['membership'].cell.tolist()!=source['dataset'].cell_names:
                raise ValueError('Behavioral cell order does not match clustering evidence')
            labels={model:{} for model in reports}
            for signal in ['CS','Vm']:
                key=signal.lower();original=matched_source[key+'_evidence']
                ids=[i for i,s in enumerate(original.dataset.sessions) if s.name in train]
                if len(ids)<2:raise ValueError('Too few training sessions with known puff timing')
                # Both train fits use the same selected raw/null session components.
                for model in reports:
                    evidence=baseline_evidence(original) if model=='baseline_only' else original
                    settings=model_settings(source['settings'],model)
                    fit=fit_affinity(subset_views(evidence,ids),settings['microzone']['clustering'][key+'_clusters'],settings,signal)
                    if fit is None:raise ValueError(f'{model} {signal}: no supported training partition')
                    labels[model][signal]=fit['labels']
                base=fitted['summary'].set_index('signal').loc[signal]
                old=matched['summary'].set_index('signal').loc[signal]
                rows.append(dict(dataset=name,signal=signal,n_cells=len(source['dataset'].cell_names),
                    full_recording_ARI=adjusted_rand_score(matched[key+'_solution']['labels'],fitted[key+'_solution']['labels']),
                    historical_combined_vs_baseline_ARI=adjusted_rand_score(source[key+'_solution']['labels'],fitted[key+'_solution']['labels']),
                    historical_vs_matched_combined_full_ARI=adjusted_rand_score(source[key+'_solution']['labels'],matched[key+'_solution']['labels']),
                    matched_training_ARI=adjusted_rand_score(labels['combined'][signal],labels['baseline_only'][signal]),
                    historical_vs_matched_combined_training_ARI=adjusted_rand_score(report['tables']['membership'][signal+'_cluster'],labels['combined'][signal]),
                    baseline_silhouette=base.silhouette,combined_silhouette=old.silhouette,
                    baseline_bootstrap_ARI=base.bootstrap_ARI_median,combined_bootstrap_ARI=old.bootstrap_ARI_median,
                    baseline_PAC=base.PAC,combined_PAC=old.PAC))
            for model in reports:
                reports[model]['reports'][name]=relabel_response_report(report,labels[model]['CS'],labels[model]['Vm'],
                    out/model/'heldout_responses'/name,model,source['settings']['microzone']['cs']['puff_mask_window_ms'])
            status.append(dict(dataset=name,status='complete'))
        except (ValueError,RuntimeError) as exc:status.append(dict(dataset=name,status='skipped',reason=str(exc)))
        pd.DataFrame(rows).to_csv(out/'baseline_vs_combined_membership_and_stability.csv',index=False)
        pd.DataFrame(status).to_csv(out/'status.csv',index=False)
        with (out/'incremental_cache.pkl').open('wb') as handle:pickle.dump(dict(bank=baseline_bank,reports=reports),handle)
    comparisons={model:quantify_puff_response_separation(reports[model],out/model/'puff_response_comparison',comparison_settings) for model in reports}
    family=pd.concat([r['paired'].assign(model=model) for model,r in comparisons.items()],ignore_index=True)
    family['BH_q_across_model_window_metric_contrasts']=bh_fdr(family.p_two_sided.to_numpy())
    family.to_csv(out/'all_model_puff_contrasts.csv',index=False)
    for model,result in comparisons.items():
        result['paired']=family[family.model==model].copy()
        result['paired'].to_csv(result['output_dir']/'paired.csv',index=False)
        export_pooled_figure(plot_puff_response_comparison(result,model_label=model),result['output_dir'],'CS_vs_Vm_puff_response_violin')
    baseline_bank['summary']=pd.concat([r['summary'].assign(dataset=name) for name,r in baseline_bank['results'].items()],ignore_index=True)
    result=dict(baseline_bank=baseline_bank,matched_combined_bank=matched_bank,behavior_models=reports,comparisons=comparisons,
        membership_comparison=pd.DataFrame(rows),status=pd.DataFrame(status),output_dir=out)
    with (out/'baseline_comparison_cache.pkl').open('wb') as handle:pickle.dump(result,handle)
    return result


def strict_mask_sensitivity(bank,behavior,output_dir,mask=(-100.,1500.),comparison_settings=None):
    """Long-exclusion baseline-only sensitivity; new baseline nulls, no puff profiles."""
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);reports=dict(reports={});rows=[];status=[]
    for name,source in bank['results'].items():
        print('Long-mask baseline sensitivity:',name,flush=True)
        try:
            settings=model_settings(source['settings'],'baseline_only',mask)
            cfg=settings['microzone'];cluster=cfg['clustering']
            evidence={'CS':_build_cs_evidence(source['dataset'],cfg['cs'],cluster),
                      'Vm':_build_vm_evidence(source['dataset'],settings,cfg['vm'],cluster)}
            report=behavior['reports'][name];train=set(report['manifest']['train_sessions']);labels={}
            for signal in ['CS','Vm']:
                ev=evidence[signal];ids=[i for i,s in enumerate(ev.dataset.sessions) if s.name in train]
                fit=fit_affinity(subset_views(ev,ids),cluster[signal.lower()+'_clusters'],settings,signal)
                if fit is None:raise ValueError(f'No valid {signal} training partition after longer exclusion')
                labels[signal]=fit['labels']
                rows.append(dict(dataset=name,signal=signal,mask_start_ms=mask[0],mask_stop_ms=mask[1],
                    historical_combined_training_ARI=adjusted_rand_score(report['tables']['membership'][signal+'_cluster'],fit['labels'])))
            reports['reports'][name]=relabel_response_report(report,labels['CS'],labels['Vm'],out/'responses'/name,'baseline_only_long_mask',mask)
            status.append(dict(dataset=name,status='complete'))
        except (ValueError,RuntimeError) as exc:status.append(dict(dataset=name,status='skipped',reason=str(exc)))
        pd.DataFrame(status).to_csv(out/'status.csv',index=False)
    comparison=quantify_puff_response_separation(reports,out/'puff_response_comparison',comparison_settings)
    export_pooled_figure(plot_puff_response_comparison(comparison,model_label='Baseline only; −100…1500-ms puff mask'),
        comparison['output_dir'],'CS_vs_Vm_puff_response_violin')
    result=dict(reports=reports,comparison=comparison,membership=pd.DataFrame(rows),status=pd.DataFrame(status),output_dir=out)
    with (out/'strict_mask_cache.pkl').open('wb') as handle:pickle.dump(result,handle)
    return result
