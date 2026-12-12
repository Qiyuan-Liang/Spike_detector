"""Notebook-driven bank reports; never combine neurons from different experiments."""
from __future__ import annotations

from .slide_style import slide_plot,format_figure,plot_format
import copy
import json
import pickle
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .microzone import run_microzone_analysis
from spike_analysis.config import normalize_experiment_folder
from microzone.tools.benchmark import load_dataset, DatasetQCError


def _name(root):
    return f'{root.parent.name}_{root.name}'.replace(' ','_')


def run_bank(settings, folders, output_dir, sensitivity=None):
    folders=[normalize_experiment_folder(p,settings.get('_notebook_dir')) for p in folders]
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    results={};rows=[];qc=[];members=[];variants=[];search=[];status=[]
    for folder in folders:
        root=Path(str(folder).strip());name=_name(root);dest=out/name;dest.mkdir(exist_ok=True)
        local=copy.deepcopy(settings);local['data']['experiment_folders']=[str(root)]
        local['microzone']['exports']['save_standard_figures_on_run']=False
        local['microzone']['cs']['parallel']['export_figures']=False
        start=perf_counter()
        print(f'Analyzing {name}',flush=True)
        try:
            dataset=load_dataset(root,min_cs_rate_hz=local['microzone']['min_cs_rate_hz'],
                min_cs_snr_mean=local['microzone'].get('min_cs_snr_mean'),
                initial_blank_ms=local['data']['analysis_initial_blank_ms'],final_blank_ms=local['data']['analysis_final_blank_ms'])
            quality=dataset.roi_qc.assign(dataset=name);qc.append(quality)
            result=run_microzone_analysis(local,output_dir=dest,dataset=dataset)
            with (dest/'result_cache.pkl').open('wb') as handle:pickle.dump(result,handle)
            results[name]=result;rows.extend(result['summary'].assign(dataset=name).to_dict('records'))
            members.extend(result['membership'].assign(dataset=name).to_dict('records'))
            if result.get('cs_parallel') is not None:
                variants.extend(result['cs_parallel']['summary'].assign(dataset=name).to_dict('records'))
            if sensitivity and sensitivity.get('enabled'):
                search.extend(search_cs(dataset,local,sensitivity).assign(dataset=name).to_dict('records'))
            status.append(dict(dataset=name,status='complete',sessions=len(dataset.sessions),original_cells=len(quality),
                qualified_cells=len(dataset.cell_names),puff_events=sum(len(s.puff_times_ms) for s in dataset.sessions),
                coordinate_file=dataset.inventory.get('coordinate_file'),seconds=perf_counter()-start))
        except (FileNotFoundError,ValueError,RuntimeError) as exc:
            if isinstance(exc,DatasetQCError):
                quality=exc.roi_qc.assign(dataset=name);qc.append(quality)
                quality.to_csv(dest/'ROI_quality_control.csv',index=False)
            status.append(dict(dataset=name,status='skipped',reason=str(exc),seconds=perf_counter()-start))
        print(status[-1],flush=True)
        # Save incremental reports so completed experiments survive interruption.
        for filename,records in [('recording_status.csv',status),('CS_Vm_cluster_summary.csv',rows),
                ('CS_method_comparison.csv',variants),('ROI_quality_control.csv',pd.concat(qc,ignore_index=True) if qc else []),
                ('cluster_membership.csv',members),('CS_parameter_sensitivity.csv',search)]:
            pd.DataFrame(records).to_csv(out/filename,index=False)
    bank=dict(results=results,summary=pd.DataFrame(rows),qc=pd.concat(qc,ignore_index=True) if qc else pd.DataFrame(),
        membership=pd.DataFrame(members),comparison=pd.DataFrame(variants),search=pd.DataFrame(search),status=pd.DataFrame(status),output_dir=out)
    detector_snr_provenance(folders,out)
    bank['matched_comparison']=finalize_bank_reports(bank,out)
    (out/'run_settings.json').write_text(json.dumps(dict(settings=settings,folders=list(map(str,folders)),sensitivity=sensitivity),indent=2,default=str))
    return bank


def search_cs(dataset,settings,cfg):
    """Clearly labeled one-factor sensitivities; primary 500-bootstrap fit is untouched."""
    from .cs_parallel import _pack,_partition
    local=copy.deepcopy(settings)
    local['microzone']['clustering']['bootstrap_replicates']=cfg['bootstrap_replicates']
    local['microzone']['cs']['parallel']['disjoint_splits']=cfg['disjoint_splits']
    pack,configs=_pack(dataset,local)
    trials=[('combined_weight_'+str(w),dict(configs['combined'],weight=w)) for w in cfg['baseline_weights']]
    trials += [('combined_PCA_'+str(d),dict(configs['combined'],dim=d)) for d in cfg['pca_dimensions']]
    trials += [('baseline_kmeans',dict(configs['baseline'],algorithm='kmeans'))]
    records=[]
    for name,c in trials:
        here=copy.deepcopy(local);here['microzone']['cs']['parallel']['algorithm']=c['algorithm']
        r=_partition(pack,c,here)
        if 'summary' in r:records.append(dict(r['summary'],candidate=name,dimensions=c['dim'],baseline_weight=c['weight'],
            sensitivity_only=True,bootstrap_replicates=cfg['bootstrap_replicates']))
        else:records.append(dict(candidate=name,status=r['status'],sensitivity_only=True))
    # Matched puff-ignorant baseline control, not a mixture of unrelated recordings.
    whole=copy.deepcopy(local);whole['microzone']['cs']['parallel']['baseline_scope']='puff_ignorant'
    whole_pack,whole_c=_pack(dataset,whole)
    r=_partition(whole_pack,whole_c['baseline'],whole)
    if 'summary' in r:records.append(dict(r['summary'],candidate='baseline_puff_ignorant',sensitivity_only=True,
        bootstrap_replicates=cfg['bootstrap_replicates']))
    return pd.DataFrame(records)


@slide_plot
def plot_bank(bank):
    fig,axes=plt.subplots(1,4,figsize=(15,4.5),layout='constrained')
    q=bank['qc'];a=axes[0]
    for keep,color,label in [(False,'#9CA3AF','Excluded'),(True,'#009E73','Qualified')]:
        v=q[q.qualified==keep];a.scatter(v.CS_rate_hz,v.cs_snr_mean,s=45,c=color,label=label,alpha=.8)
    a.axvline(float(q.min_cs_rate_hz.iloc[0]),ls='--',c='k')
    a.axhline(float(q.min_cs_snr_mean.iloc[0]),ls='--',c='k')
    a.set(xlabel='Pooled CS rate (Hz)',ylabel='Mean detector CS event SNR',title='ROI quality control');a.legend(frameon=False)
    for ax,metric in zip(axes[1:],['silhouette','bootstrap_ARI_median','PAC']):
        for x,(signal,color) in enumerate([('CS','#009E73'),('Vm','#4C72B0')]):
            frame=bank['summary'];v=frame.loc[frame.signal==signal,metric].dropna().to_numpy()
            ax.scatter(x+np.linspace(-.09,.09,len(v)),v,c=color,s=50)
            if len(v):ax.plot([x-.2,x+.2],[np.median(v)]*2,c=color,lw=2)
        ax.set(xticks=[0,1],xticklabels=['CS','Vm'],title=metric)
    fig.suptitle('Updated recording bank — each dot is one experiment; no pooled neuron matrix')
    return fig


def detector_snr_provenance(folders, output_dir):
    """Document saved averaging/SNR policy without recomputing detector metrics."""
    records=[]
    for folder in folders:
        root=normalize_experiment_folder(folder)
        for path in sorted(root.glob('spike_detection/*_analyzed.npz')):
            if path.name.startswith('._'):continue
            with np.load(path,allow_pickle=True) as archive:
                meta=json.loads(str(archive['analysis_settings_json'].item())) if 'analysis_settings_json' in archive.files else {}
                records.append(dict(dataset=_name(root),session=path.stem,path=str(path),
                    size_bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,
                    app_version=meta.get('app_version'),frame_processing_mode=meta.get('frame_processing_mode'),
                    avg_frames=meta.get('avg_frames'),CS_stats_window_ms=meta.get('stats_windows_ms',{}).get('CS'),
                    SNR_policy=json.dumps(meta.get('event_snr_policy',{}),sort_keys=True),
                    SNR_metric='finite event_snr_cs arithmetic mean, event-weighted across sessions',
                    saved_SNR_present='event_snr_cs' in archive.files))
    frame=pd.DataFrame(records)
    frame.to_csv(Path(output_dir)/'detector_SNR_provenance.csv',index=False)
    return frame


@slide_plot
def plot_cs_comparison(bank):
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    table=bank['comparison']
    if table.empty:
        for ax in axes:ax.set_axis_off()
        axes[0].text(0,.5,'Optional feature-Ward comparison is disabled.')
        return fig
    eligible=set(table.loc[(table.variant=='puff') & (table.n_sessions>0),'dataset'])
    table=table[table.dataset.isin(eligible)]
    for ax,metric in zip(axes,['silhouette','bootstrap_ARI_median','PAC']):
        for x,method in enumerate(['baseline','puff','combined']):
            v=table.loc[table.variant==method,metric].dropna().to_numpy()
            ax.scatter(x+np.linspace(-.1,.1,len(v)),v,s=45,c='#009E73')
            if len(v):ax.plot([x-.2,x+.2],[np.median(v)]*2,c='#006D2C',lw=2)
        labels=[]
        for method in ['baseline','puff','combined']:
            subset=table[table.variant==method]
            labels.append(f'{method}\nfit {int((subset.k>0).sum())}/{len(subset)}')
        ax.set(xticks=[0,1,2],xticklabels=labels,title=metric)
    fig.suptitle('Feature-Ward sensitivities (not primary geometric/spectral); failed fits remain counted')
    return fig


def finalize_bank_reports(bank,output_dir):
    """Keep undefined fits visible and correct spatial checks across the bank."""
    from spike_analysis.synchrony import bh_fdr
    out=Path(output_dir);summary=bank['summary']
    if not summary.empty:
        summary['spatial_bank_BH_q']=bh_fdr(summary.spatial_permutation_p_compact.to_numpy())
        summary.to_csv(out/'CS_Vm_cluster_summary.csv',index=False)
    table=bank['comparison']
    if table.empty:
        result=pd.DataFrame(columns=['method','eligible_recordings','fitted_recordings'])
        result.to_csv(out/'CS_method_matched_summary.csv',index=False)
        return result
    eligible=set(table.loc[(table.variant=='puff') & (table.n_sessions>0),'dataset'])
    matched=table[table.dataset.isin(eligible)]
    rows=[]
    for method,frame in matched.groupby('variant'):
        rows.append(dict(method=method,eligible_recordings=len(frame),fitted_recordings=int((frame.k>0).sum()),
            activity_gate_pass_recordings=int(frame.activity_gate_pass.sum()),
            defined_ARI_recordings=int(frame.bootstrap_ARI_median.notna().sum()),
            median_silhouette=frame.silhouette.median(),median_bootstrap_ARI=frame.bootstrap_ARI_median.median(),
            median_PAC=frame.PAC.median(),median_reselected_disjoint_ARI=frame.split_reselected_ARI.median()))
    result=pd.DataFrame(rows);result.to_csv(out/'CS_method_matched_summary.csv',index=False)
    return result


def compare_reference_recording(settings, folder, output_dir):
    """Same-data comparison; historical combined evidence is NOT baseline-only.

    Never overwrite historical output or select a method for prettiest XY maps.
    Legacy silhouettes describe different feature distances, not one common score.
    """
    from .microzone import _build_cs_evidence, _cluster_evidence
    from .cs_parallel import run_cs_parallel
    from .microzone import _square_limits, _roi_text
    from microzone.tools.benchmark import spatial_compactness_test
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits
    local=copy.deepcopy(settings);folder=normalize_experiment_folder(folder)
    local['data']['experiment_folders']=[str(folder)]
    local['microzone']['exports']['save_standard_figures_on_run']=False
    out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=local['microzone'];dataset=load_dataset(folder,min_cs_rate_hz=cfg['min_cs_rate_hz'],
        min_cs_snr_mean=cfg.get('min_cs_snr_mean'),
        initial_blank_ms=local['data']['analysis_initial_blank_ms'],final_blank_ms=local['data']['analysis_final_blank_ms'])
    historical_path=folder/'microzone_output/microzone_membership.csv'
    historical=pd.read_csv(historical_path).set_index('cell') if historical_path.exists() else None
    partitions={};rows=[]
    with threadpool_limits(limits=3):
        primary=run_cs_parallel(dataset,local,variants=('baseline',))['variants']['baseline']
        partitions['baseline_Ward']=primary['solution'];rows.append(dict(primary['summary'],candidate='baseline_Ward'))
        for method in ['puff_masked','combined']:
            scfg=dict(cfg['cs'],method=method)
            evidence=_build_cs_evidence(dataset,scfg,cfg['clustering'])
            sol,summary,_=_cluster_evidence(evidence,method,2,cfg['clustering'],'CS',scfg)
            label=method+'_spectral';partitions[label]=sol;rows.append(dict(summary,candidate=label))
        for row in rows:
            labels=partitions[row['candidate']]['labels']
            if dataset.coordinates_xy_um is not None and len(np.unique(labels))>1:
                row.update(spatial_compactness_test(dataset.coordinates_xy_um,labels,
                    n_permutations=cfg['spatial']['spatial_permutations'],rng_seed=cfg['clustering']['seed']))
            if historical is not None and all(c in historical.index for c in dataset.cell_names):
                row['ARI_vs_historical_common_cells']=adjusted_rand_score(historical.loc[dataset.cell_names,'CS_cluster'],labels)
                row['historical_n_cells']=len(historical)
            row['n_cells_current_QC']=len(dataset.cell_names)
            pd.DataFrame(dict(cell=dataset.cell_names,cluster=labels)).to_csv(out/(row['candidate']+'_membership.csv'),index=False)
    summary=pd.DataFrame(rows);summary.to_csv(out/'same_data_CS_method_comparison.csv',index=False)
    dataset.roi_qc.to_csv(out/'ROI_quality_control.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    from matplotlib.lines import Line2D
    for column,(name,sol) in enumerate(partitions.items()):
        order=np.argsort(sol['labels'],kind='stable');matrix=sol['similarity'][np.ix_(order,order)]
        image=axes[0,column].imshow(matrix,vmin=0,vmax=1,cmap='magma',interpolation='nearest')
        axes[0,column].set_title(name+'\nclustering affinity (not raw STTC)')
        axes[0,column].set(xticks=[],yticks=[])
        for boundary in np.flatnonzero(np.diff(sol['labels'][order]))+.5:
            axes[0,column].axhline(boundary,c='white',lw=1)
            axes[0,column].axvline(boundary,c='white',lw=1)
        xy=dataset.coordinates_xy_um;ax=axes[1,column]
        if xy is not None:
            groups=np.unique(sol['labels']);palette=['#FC8D62','#66C2A5','#8DA0CB','#E78AC3','#A6D854','#FFD92F']
            colors={g:palette[i%len(palette)] for i,g in enumerate(groups)}
            ax.scatter(xy[:,0],xy[:,1],c=[colors[x] for x in sol['labels']],s=plot_format()['node_area_pt2'],edgecolors='none')
            for i,cell in enumerate(dataset.cell_names):ax.annotate(_roi_text(cell),xy[i],fontsize=plot_format()['roi_pt'],ha='center',va='center',gid='roi-label')
            ax.set_aspect('equal',adjustable='box')
            xlim,ylim=_square_limits(xy,.1);ax.set(xlim=xlim,ylim=ylim)
            ax.legend(handles=[Line2D([],[],marker='o',ls='',mfc=colors[g],mec='k',
                label=f'CS {g} (n={int(np.sum(sol["labels"]==g))})') for g in groups],frameon=False,fontsize=9)
        ax.set(xlabel='X (µm)',ylabel='Y (µm)')
    fig.colorbar(image,ax=axes[0,:].tolist(),label='Clustering affinity',shrink=.6)
    fig.suptitle('Same recording / same ROI QC — baseline-only versus historical combined CS evidence')
    format_figure(fig)
    with plt.rc_context({'svg.fonttype':'none'}):
        for ext in ['png','svg']:fig.savefig(out/('CS_same_data_comparison.'+ext),dpi=180,transparent=True)
    (out/'comparison_settings.json').write_text(json.dumps(local,indent=2,default=str))
    return dict(summary=summary,partitions=partitions,figure=fig,output_dir=out,dataset=dataset)
