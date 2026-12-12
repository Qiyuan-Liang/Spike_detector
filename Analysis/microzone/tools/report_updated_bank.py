"""Finish updated-bank controls, disjoint-session checks, and human-readable report."""

from microzone.paths import managed_output_dir

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
import json
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from spike_analysis import load_settings, apply_plot_style
from microzone.microzone import CS_COLORS, VM_COLORS
from . import benchmark as b
from .updated_bank import assess, partition, method_id, evidence


def split_check(comp,c,cfg):
    keys={'baseline_sttc':c['baseline']}
    if c['peth']: keys['puff_peth']=c['peth']
    ids=sorted(set.intersection(*(set(comp['view_session_ids'][v]) for v in keys.values())))
    if c['baseline'].startswith('baseline|') and '|none|' not in c['baseline']:
        ids=[i for i in ids if len(comp['dataset'].sessions[i].puff_times_ms)]
    if len(ids)<4: return np.nan,0
    rng=np.random.default_rng(cfg['seed']+129); aris=[]
    for _ in range(100):
        shuffled=rng.permutation(ids); halves=np.array_split(shuffled,2); labels=[]
        for half in halves:
            views={}
            for key,source in keys.items():
                matrices=comp['session_views'][source]; session_ids=comp['view_session_ids'][source]
                views[key]=b._safe_nanmean([matrices[i] for i,s in enumerate(session_ids) if s in half],axis=0)
            fit=partition(b.fuse_views(views,c['fusion'],c['weights'],{}),c['algorithm'],cfg['seed'])
            if fit is not None: labels.append(fit[1])
        if len(labels)==2: aris.append(adjusted_rand_score(*labels))
    return float(np.median(aris)) if aris else np.nan,len(aris)


def short(name):
    match=re.search(r'(\d{8})_(B\d+)',name)
    label=f'{match[1]} {match[2]}' if match else name
    if 'Microzone_nonpuff' in name: label+=' nonpuff'
    elif 'Microzone_puff' in name: label+=' puff'
    return label


def run(controls_only=False,dataset=None):
    threadpool_limits(limits=1)
    s=load_settings(); cfg=s['microzone_updated_bank']; apply_plot_style(s)
    out=managed_output_dir(ANALYSIS_DIR / cfg['output_folder'])
    table=pd.DataFrame() if controls_only else pd.read_csv(out/'final_validation.csv')
    methods=pd.DataFrame(columns=['signal']) if controls_only else pd.read_csv(out/'selected_methods.csv')
    inv=pd.read_csv(out/'path_inventory.csv'); qc=pd.read_csv(out/'recording_QC.csv'); cells=pd.read_csv(out/'cell_QC.csv')
    control_path=out/'current_method_controls.csv'
    fresh=control_path.exists() and control_path.stat().st_mtime>=max(p.stat().st_mtime for p in out.glob('*_components.pkl'))
    controls=pd.read_csv(control_path).to_dict('records') if fresh else []
    control_keys={(r['dataset'],r['signal'],r['method']) for r in controls}
    splits=[]; cluster_qc=[]
    names=inv.loc[inv.status=='available','dataset'].tolist()
    if not controls_only and dataset is None:
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(_report_record,names))
    for name in ([dataset] if dataset else (names if controls_only else [])):
        with (out/f'{name}_components.pkl').open('rb') as f: bank=load_cache(f)
        for signal in ('CS','Vm'):
            comp=bank[signal]
            if signal=='CS':
                baseline='base_dt10.0_maskNone'; masked='base_dt10.0_mask[-100.0, 300.0]'; peth='peth_bin50.0_response[0.0, 300.0]'
            else:
                baseline='baseline|0.5-100Hz|none|pearson|null_excess'; masked='baseline|0.5-100Hz|-100to300ms|pearson|null_excess'; peth='peth|0.5-100Hz|pearson_0to300ms'
            for method,base,task in [('current_puff_ignorant',baseline,None),('current_puff_masked',masked,None),('current_combined',masked,peth)]:
                if (name,signal,method) in control_keys: continue
                if base not in comp['session_views'] or (task and task not in comp['session_views']): continue
                c=dict(baseline=base,peth=task,fusion='geometric' if task else 'raw_positive',weights='equal',algorithm='spectral')
                row,_=assess(comp,c,cfg,cfg['final_bootstraps'],fixed_k=2)
                if row:
                    row.update(dataset=name,signal=signal,method=method)
                    row['disjoint_half_ARI'],row['valid_splits']=split_check(comp,c,cfg)
                    controls.append(row)
            chosen=methods[methods.signal==signal]
            for item in chosen.itertuples():
                c=json.loads(item.configuration)
                if c['baseline'] not in comp['session_views'] or (c['peth'] and c['peth'] not in comp['session_views']): continue
                ari,valid=split_check(comp,c,cfg)
                splits.append(dict(dataset=name,signal=signal,kind=item.kind,rank=item.rank,disjoint_half_ARI=ari,valid_splits=valid))
                if item.rank==1:
                    full,_=evidence(comp,c,0,cfg['seed'])
                    affinity=b.fuse_views(full,c['fusion'],c['weights'],{})
                    membership=pd.read_csv(out/f'{name}_{signal}_{item.kind}_rank1_membership.csv')
                    labels=membership.set_index('cell').loc[comp['dataset'].cell_names,'cluster'].to_numpy(int)
                    joined=membership.merge(cells[cells.dataset==name],on='cell',how='left')
                    for group,part in joined.groupby('cluster'):
                        cluster_qc.append(dict(dataset=name,signal=signal,kind=item.kind,cluster=group,n_cells=len(part),
                            cs_rate_median=part.cs_rate_hz.median(),cs_snr_median=part.cs_snr_median.median(),cs_dff_percent_median=part.cs_dff_percent_median.median()))
                    order=np.argsort(labels,kind='stable')
                    fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
                    import seaborn as sns
                    sns.heatmap(affinity[np.ix_(order,order)],ax=axes[0],cmap='Greens' if signal=='CS' else 'Blues',vmin=0,vmax=1,square=True,
                                xticklabels=[comp['dataset'].cell_names[i] for i in order],yticklabels=[comp['dataset'].cell_names[i] for i in order],cbar_kws={'label':'Fitted affinity'})
                    axes[0].tick_params(labelsize=6); axes[0].set_title('Cluster-ordered fitted affinity')
                    coords=comp['dataset'].coordinates_xy_um
                    if coords is not None:
                        palette=CS_COLORS if signal=='CS' else VM_COLORS
                        for group in np.unique(labels):
                            selected=labels==group
                            axes[1].scatter(coords[selected,0],coords[selected,1],color=palette[(group-1)%len(palette)],s=110,edgecolor='black',label=f'{signal} {group} (n={selected.sum()})')
                        axes[1].legend(frameon=False,loc='upper left',bbox_to_anchor=(1,1),fontsize=8)
                        for i,(x,y) in enumerate(coords): axes[1].text(x,y,comp['dataset'].cell_names[i].split('_')[0].removeprefix('ROI'),ha='center',va='center',fontsize=7)
                        axes[1].set_aspect('equal',adjustable='datalim'); axes[1].set(xlabel='X (µm)',ylabel='Y (µm)',title='Raw XY; post-hoc only')
                    fig.suptitle(f'{short(name)} | {signal} | {item.kind} rank 1')
                    for ext in ('png','svg'): fig.savefig(out/f'{name}_{signal}_{item.kind}_rank1.{ext}',dpi=160,bbox_inches='tight',transparent=True)
                    plt.close(fig)
        print('CONTROLS/SPLITS',name,flush=True)
    if dataset is not None:
        pd.DataFrame(splits).to_csv(out/f'{dataset}_disjoint_checks.csv',index=False)
        pd.DataFrame(cluster_qc).to_csv(out/f'{dataset}_cluster_quality.csv',index=False)
        return
    if controls_only:
        pd.DataFrame(controls).to_csv(out/'current_method_controls.csv',index=False)
        return
    splits=pd.concat([pd.read_csv(out/f'{name}_disjoint_checks.csv') for name in names],ignore_index=True).to_dict('records')
    cluster_qc=pd.concat([pd.read_csv(out/f'{name}_cluster_quality.csv') for name in names],ignore_index=True).to_dict('records')
    pd.DataFrame(cluster_qc).to_csv(out/'cluster_quality_summary.csv',index=False)
    paired=table[table['rank']==1].merge(pd.DataFrame(controls),on=['dataset','signal'],suffixes=('_searched','_control'))
    for metric in ['silhouette','ARI_median','PAC']:
        paired['delta_'+metric]=paired[metric+'_searched']-paired[metric+'_control']
    paired.to_csv(out/'searched_vs_current_paired.csv',index=False)
    split=pd.DataFrame(splits); split.to_csv(out/'disjoint_session_validation.csv',index=False)
    table=table.merge(split,on=['dataset','signal','kind','rank'],how='left'); table.to_csv(out/'final_validation.csv',index=False)
    summary=table.groupby(['signal','kind','rank'],as_index=False).agg(recordings=('dataset','nunique'),silhouette=('silhouette','median'),ARI=('ARI_median','median'),PAC=('PAC','median'),adaptive_ARI=('adaptive_ARI_median','median'),split_half_ARI=('disjoint_half_ARI','median'),activity_pass=('activity_gate','sum'))
    summary.to_csv(out/'final_summary.csv',index=False)
    parameters=[]
    for item in methods.itertuples():
        parameters.append(dict(signal=item.signal,kind=item.kind,rank=item.rank,**json.loads(item.configuration)))
    parameter_table=pd.DataFrame(parameters)
    parameter_table.to_csv(out/'method_parameters.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    datasets=qc.dataset.tolist()
    for ax,col,label in zip(axes,['cs_rate_hz','cs_snr_median','cs_dff_percent_median'],['CS rate (Hz)','Saved CS SNR','Saved CS amplitude (% dF/F)']):
        values=[cells.loc[cells.dataset==n,col].dropna().values for n in datasets]
        ax.boxplot(values,showfliers=False)
        for i,vals in enumerate(values,1): ax.scatter(np.full(len(vals),i),vals,s=14,color='#009E73',alpha=.7)
        ax.set_xticks(range(1,len(datasets)+1),[short(n) for n in datasets],rotation=55,ha='right',fontsize=7); ax.set_ylabel(label)
        if col=='cs_rate_hz': ax.axhline(.1,color='red',linestyle='--',lw=1)
    for ext in ('png','svg'): fig.savefig(out/f'recording_QC.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    n_available=int((inv.status=='available').sum()); n_puff=int((inv.puff_sessions.fillna(0)>0).sum())
    lines=['# Updated microzone recording bank — 2026-11-04','',
           f'All nine requested paths exist. {n_available} contain analyzed sessions; {n_puff} have matched puff events. This is an exploratory optimization on the available recordings. No spike events were redetected and raw data were not rewritten.','',
           '## Data completeness','',inv[['dataset','npz_sessions','behavior_files','coordinate_files','status']].to_markdown(index=False),'',
           'The initially missing B8 and B9 analyzed exports were supplied during this run and are included in the final benchmark. B10 20260903/MZ has nine analyzed sessions but no behavior CSVs, so only puff-ignorant clustering is eligible. B6 20260817 puff_1 has no matched behavior file; puff-dependent candidates exclude it. The nonpuff recording is intentionally baseline-only. All analyzed datasets have matching ROI coordinates, taken from the first complete export in natural recording order. See path_inventory.csv and session_inventory.csv for exact paths and unmatched files.','',
           '## Recording QC','',qc.to_markdown(index=False),'',
           'CS rates use detected CS counts divided by observed recording duration after saved-mask and 150/50-ms source-edge exclusions. Cells below 0.1 Hz are excluded from both CS and Vm clustering. SNR and dF/F are saved GUI CS-event metrics: first take a within-session median for each cell, then a median across sessions, then a recording median across cells. They are descriptive and may be selection-biased by detection thresholds; no new SNR/dF/F exclusion is imposed. Missing event metrics remain NaN. Low rate alone does not establish noisy recording. See cell_QC.csv and cell_session_QC.csv for individual cells and metric coverage.','',
           '## Search and validation','',
           f"100 session-shift null draws; {cfg['screen_bootstraps']} session bootstraps for screening; {cfg['final_bootstraps']} for final stability. CS STTC half-windows 5/10/28/50 ms; puff masks −100…300/500 ms; CS PETH bins 25/50/100 ms and response 0…300/500 ms. Vm bands 0.5–100, 2–20, 2–100 Hz; Pearson/Spearman, positive correlation/null excess, PETH Pearson/Spearman. Spectral, average-linkage, complete-linkage, Ward-on-affinity-profiles and k-means-on-affinity-profiles; geometric/weighted/minimum/PCA2 fusion plus 70/30 baseline/task weighting. PCA2 is explicitly a two-component affinity-profile reduction before clustering. Production Vm preprocessing settings are unchanged; band variations are isolated benchmark settings.", '',
           'Candidate k is selected by full-data silhouette from 2…min(6, floor(n/2)), requiring at least two cells per group. The fixed-k bootstrap recomputes fusion and labels from jointly resampled session matrices. Adaptive ARI also reselects k in each final bootstrap. Disjoint-half ARI compares independently fitted, nonoverlapping session halves, reselecting k (100 splits). These checks condition on full-bank rate QC and shift-null preprocessing; they do not establish independent animal replication. Preprocessing includes each source archive’s observation mask. Same-animal B6 and B25 recordings are not independent animals. Coordinates enter only post-hoc compactness permutations, with BH correction over final tests.','',
           'Methods are shortlisted separately for baseline-only and combined evidence. Full-data separation prescreens candidates; within-recording bootstrap screening then shortlists three distinct combined algorithm/fusion/weight families plus the leading baseline control by coverage, activity-gate frequency and median quality. All baseline alternatives remain in the screening CSVs. This is bank-wide selection, not nested external cross-validation. Missing modalities are not scored as zero or replaced by assumed puffs. Some search candidates pair whole-recording coupling with PETHs; these double-use puff-related activity and should be treated as sensitivity models rather than independent baseline/task evidence.','',
           'Activity gate: silhouette ≥0.25, median ARI ≥0.60, PAC ≤0.50, minimum group size 2 and ≥95% valid bootstrap replicates. Higher silhouette/ARI and lower PAC favor separation/stability. Adaptive and disjoint-half ARI reveal whether fixed-k stability overstates reproducibility. No ground-truth microband labels are available, and spatial stripes are never imposed.','',
           '## Top three combined methods and leading baseline controls','',summary.round(3).to_markdown(index=False),'',
           'Exact winning parameters are in method_parameters.csv and selected_methods.csv; per-recording metrics, adaptive bootstrap results, disjoint-half checks and spatial q values are in final_validation.csv. Current default timing/fusion/algorithm controls retain the notebook’s fixed k=2 and use 500 bootstraps in current_method_controls.csv. Searched candidates select k automatically, so improvements can reflect both representation/algorithm and cluster-count selection.','',
           '## Individual-recording results for rank-1 candidates','',
           table[table['rank']==1][['dataset','signal','kind','k','silhouette','ARI_median','PAC','adaptive_ARI_median','disjoint_half_ARI','activity_gate','spatial_BH_q']].round(3).to_markdown(index=False),'',
           '## Interpretation and recommendation','',
           f'Prefer the method supported across recordings and disjoint-session checks, rather than the highest silhouette in one recording. Compare baseline and combined methods on the common {n_puff} puff-eligible recordings; baseline-only summaries include {n_available}. The two different denominators must not be interpreted as a direct method comparison. An apparently stable partition remains a functional candidate group, not an established anatomical microzone. Shared settings keep existing production clustering defaults pending review of this exploratory search.','']
    (out/'REPORT.md').write_text('\n'.join(lines))
    print(summary.to_string(index=False)); print('REPORT',out/'REPORT.md',flush=True)


def _report_record(name):
    s=load_settings(); out=managed_output_dir(ANALYSIS_DIR / s['microzone_updated_bank']['output_folder'])
    result=out/f'{name}_disjoint_checks.csv'
    epoch=max((out/'selected_methods.csv').stat().st_mtime,(out/f'{name}_components.pkl').stat().st_mtime)
    if result.exists() and result.stat().st_mtime>=epoch: return
    run(False,name)


def recommendations():
    """Interpret final validation and render the strongest combined candidate."""
    s=load_settings(); apply_plot_style(s)
    out=managed_output_dir(ANALYSIS_DIR / s['microzone_updated_bank']['output_folder'])
    summary=pd.read_csv(out/'final_summary.csv'); methods=pd.read_csv(out/'selected_methods.csv')
    final=pd.read_csv(out/'final_validation.csv'); controls=pd.read_csv(out/'current_method_controls.csv')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    labels=[f'{r.signal}\n{r.kind} #{r.rank}\nn={r.recordings}' for r in summary.itertuples()]
    colors=['#009E73' if r.signal=='CS' else '#4C72B0' for r in summary.itertuples()]
    for ax,metric,title,threshold in zip(axes,['silhouette','ARI','PAC'],['Silhouette ↑','Median bootstrap ARI ↑','PAC ↓'],[.25,.60,.50]):
        ax.bar(np.arange(len(summary)),summary[metric],color=colors)
        ax.set_xticks(np.arange(len(summary)),labels,fontsize=7)
        ax.set_ylim(0,1); ax.set_title(title)
        ax.axhline(threshold,color='#333333',linestyle='--',linewidth=.8)
    fig.suptitle('Eligible-recording medians | 500 session bootstraps | # = screening rank')
    for ext in ('png','svg'): fig.savefig(out/f'benchmark_summary.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    chosen=[]; sections=['# Recommendations after internal validation','',
        'Screening ranks are retained in filenames. The final 500-bootstrap/disjoint-session results can favor a different screening rank. These are exploratory selections on this same bank, not held-out-animal validation.','']
    for signal in ('CS','Vm'):
        candidates=summary[(summary.signal==signal)&(summary.kind=='combined')]
        best=candidates.sort_values(['activity_pass','ARI','PAC'],ascending=[False,False,True]).iloc[0]
        rank=int(best['rank']); config=json.loads(methods[(methods.signal==signal)&(methods.kind=='combined')&(methods['rank']==rank)].iloc[0].configuration)
        chosen.append(dict(signal=signal,screening_rank=rank,parameters=config,activity_pass=int(best.activity_pass),n_recordings=int(best.recordings)))
        sections += [f'## {signal}: strongest combined candidate (screening rank {rank})','',
                     f"Passes the activity gate in {int(best.activity_pass)}/{int(best.recordings)} recordings. Median silhouette {best.silhouette:.3f}; fixed-k ARI {best.ARI:.3f}; PAC {best.PAC:.3f}; adaptive-k ARI {best.adaptive_ARI:.3f}; disjoint-half ARI {best.split_half_ARI:.3f}.",'',
                     '```json',json.dumps(config,indent=2),'```','']
        rows=final[(final.signal==signal)&(final.kind=='combined')&(final['rank']==rank)]
        sections += [rows[['dataset','k','silhouette','ARI_median','PAC','disjoint_half_ARI','valid_splits','activity_gate','spatial_BH_q']].round(3).to_markdown(index=False),'',
                     'valid_splits counts usable fits out of 100 disjoint-session splits; a high ARI based on few valid splits is weak evidence.','']
        baseline=controls[(controls.signal==signal)&(controls.method=='current_combined')]
        paired=rows.merge(baseline,on='dataset',suffixes=('_searched','_current'))
        sections += ['Matched current combined, fixed k=2: median silhouette '
                     f"{paired.silhouette_current.median():.3f}, ARI {paired.ARI_median_current.median():.3f}, PAC {paired.PAC_current.median():.3f}; "
                     f"{int(paired.activity_gate_current.sum())}/{len(paired)} activity-gate passes.",'']
        # Rank 1 maps already exist; render a final winner if its screening rank differs.
        if rank!=1:
            for row in rows.itertuples():
                with (out/f'{row.dataset}_components.pkl').open('rb') as f: comp=load_cache(f)[signal]
                views,_=evidence(comp,config,0,s['microzone_updated_bank']['seed'])
                affinity=b.fuse_views(views,config['fusion'],config['weights'],{})
                members=pd.read_csv(out/f'{row.dataset}_{signal}_combined_rank{rank}_membership.csv')
                labels=members.set_index('cell').loc[comp['dataset'].cell_names,'cluster'].to_numpy(int); order=np.argsort(labels,kind='stable')
                fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
                import seaborn as sns
                sns.heatmap(affinity[np.ix_(order,order)],ax=axes[0],cmap='Blues' if signal=='Vm' else 'Greens',vmin=0,vmax=1,square=True,
                    xticklabels=[comp['dataset'].cell_names[i] for i in order],yticklabels=[comp['dataset'].cell_names[i] for i in order],cbar_kws={'label':'Fitted affinity'})
                axes[0].tick_params(labelsize=6); axes[0].set_title('Cluster-ordered fitted affinity')
                coords=comp['dataset'].coordinates_xy_um; palette=VM_COLORS if signal=='Vm' else CS_COLORS
                if coords is not None:
                    for group in np.unique(labels):
                        pick=labels==group; axes[1].scatter(coords[pick,0],coords[pick,1],s=130,color=palette[(group-1)%len(palette)],edgecolor='black',label=f'{signal} {group}')
                    for i,(x,y) in enumerate(coords): axes[1].text(x,y,comp['dataset'].cell_names[i].split('_')[0].removeprefix('ROI'),ha='center',va='center',fontsize=8)
                    axes[1].set_aspect('equal',adjustable='datalim'); axes[1].set(xlabel='X (µm)',ylabel='Y (µm)',title='Raw XY; post-hoc only')
                    axes[1].legend(frameon=False,loc='upper left',bbox_to_anchor=(1,1))
                fig.suptitle(f'{short(row.dataset)} | {signal} final candidate (screening rank {rank})')
                for ext in ('png','svg'): fig.savefig(out/f'{row.dataset}_{signal}_combined_rank{rank}.{ext}',dpi=170,bbox_inches='tight',transparent=True)
                plt.close(fig)
    sections += ['## Recommendation','',
        'The profile_kmeans stage clusters rows of the PCA-derived affinity matrix with 20 k-means starts. It does not directly fit k-means to raw spike times or to XY coordinates.','',
        'Vm: the PCA2/profile-k-means candidate is a useful sensitivity analysis, but it does not pass in every recording. Baseline-only 2–20 Hz Pearson/null-excess complete-linkage is the leading baseline control, particularly when puff information is unavailable. CS: do not promote the higher silhouette alone into a definitive microzone assignment; its median reproducibility remains weak, and no CS candidate passing the activity gate also passes spatial BH q<0.05 in this bank. Prefer continuous pairwise CS evidence and mark categorical CS partitions exploratory.','',
        'PCA2 concatenates rank-normalized baseline and PETH affinity profiles, column-standardizes them with equal view weights, retains two SVD components, and converts their Euclidean distances to a similarity before clustering. Its silhouette is measured in this changed representation and is not a common-scale accuracy score against the original STTC or Pearson matrices. The 100-ms CS PETH uses just three response bins in 0–300 ms, making its shape correlations especially coarse. Several alternate CS candidates use puff-ignorant baseline plus PETH and therefore reuse puff-related information.','',
        'Production preprocessing/clustering defaults are retained: this bank supports candidate functional modules, not a universally validated microzone classifier. The nine recordings include repeated B6/B25 measurements; use independent animal/field validation before adopting the selected settings as a biological classification rule.','']
    (out/'RECOMMENDATIONS.md').write_text('\n'.join(sections))
    (out/'candidate_recommendations.json').write_text(json.dumps(chosen,indent=2))
    report=out/'REPORT.md'
    footer='See [RECOMMENDATIONS.md](RECOMMENDATIONS.md) for the final candidate settings and their limitations.'
    if footer not in report.read_text(): report.write_text(report.read_text()+'\n'+footer+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--controls-only',action='store_true')
    controls_only=parser.parse_args().controls_only
    run(controls_only)
    if not controls_only: recommendations()
