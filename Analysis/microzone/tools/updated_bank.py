"""Reproducible updated-bank QC and activity-only clustering search.

Run with PYTHONPATH=Analysis python -m microzone.tools.updated_bank.
Raw recordings are read only. All derived artifacts stay under Analysis.
"""
from __future__ import annotations

from microzone.paths import managed_output_dir

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
import copy
import json
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, adjusted_rand_score
from threadpoolctl import threadpool_limits
from . import benchmark as b
from . import vm_benchmark as v
from spike_analysis import load_settings, apply_plot_style
from spike_analysis.config import resolve_named_data_folders
from spike_analysis.io import recording_observation_mask
from microzone.microzone import _normalize_above_null, _event_profile_views, _shifted_spike_trains


def fast_sttc(trains, dt, intervals):
    """Exact interval-pooled STTC; reuse each cell's coverage across pairs."""
    n=len(trains); counts=np.zeros(n); covered=np.zeros(n); matched=np.zeros((n,n)); duration=0.
    trains=[np.sort(np.asarray(t,float)) for t in trains]
    for lo,hi in intervals:
        if hi<=lo: continue
        cut=[t[(t>=lo)&(t<hi)] for t in trains]
        sizes=np.array([len(t) for t in cut]); counts+=sizes; duration+=hi-lo
        covered+=np.array([b._covered_fraction(t,dt,lo,hi)*(hi-lo) for t in cut])
        sources=np.concatenate(cut); ids=np.repeat(np.arange(n),sizes)
        for j,target in enumerate(cut):
            if not len(target): continue
            pos=np.searchsorted(target,sources)
            left=np.where(pos>0,np.abs(sources-target[np.maximum(pos-1,0)]),np.inf)
            right=np.where(pos<len(target),np.abs(sources-target[np.minimum(pos,len(target)-1)]),np.inf)
            matched[:,j]+=np.bincount(ids[np.minimum(left,right)<=dt],minlength=n)
    pa=np.divide(matched,counts[:,None],out=np.zeros_like(matched),where=counts[:,None]>0)
    ta=covered/max(duration,1e-12)
    term=(pa-ta[None,:])/(1-pa*ta[None,:]+1e-12)
    matrix=np.clip(.5*(term+term.T),-1,1)
    matrix[(counts[:,None]==0)|(counts[None,:]==0)]=0
    np.fill_diagonal(matrix,1)
    return matrix


def audit(settings,out):
    cfg=settings['microzone_updated_bank']; inventory=[]; cell_sessions=[]; sessions=[]; raw_export_rows=[]
    for name,root_str in resolve_named_data_folders(settings).items():
        root=Path(root_str); files=sorted(p for p in root.glob('spike_detection/*_analyzed.npz') if not p.name.startswith('._'))
        behavior=b._find_behavior_files(root); coords=b._coordinate_files(root)
        row=dict(dataset=name,path=str(root),exists=root.exists(),npz_sessions=len(files),behavior_files=len(behavior),coordinate_files=len(coords))
        raw_csvs=[p for p in root.glob('*.csv') if not p.name.startswith('._') and
                  not any(token in p.name.lower() for token in ('coordinates','time_offsets','roi_coords'))]
        exported={b._normal_key(p.stem) for p in files}
        matched={b._match_behavior(p.stem,behavior) for p in files}
        row['unmatched_behavior_files']='; '.join(p.name for p in behavior if p not in matched)
        row['raw_trace_csvs']=len(raw_csvs)
        row['raw_without_npz']='; '.join(p.name for p in raw_csvs if b._normal_key(p.stem) not in exported)
        raw_export_rows.extend(dict(dataset=name,raw_csv=str(p),has_matching_analyzed_npz=b._normal_key(p.stem) in exported) for p in raw_csvs)
        try:
            d=b.load_dataset(root,name,min_cs_rate_hz=cfg['min_cs_rate_hz'],min_cs_snr_mean=cfg.get('min_cs_snr_mean'))
            row.update(status='available',cells=len(d.cell_names),excluded_low_rate=len(d.excluded_cell_names),
                       coordinate_file=d.inventory['coordinate_file'],matched_behavior=d.inventory['n_behavior_matched'],
                       puff_sessions=sum(bool(len(s.puff_times_ms)) for s in d.sessions),puffs=sum(len(s.puff_times_ms) for s in d.sessions))
        except Exception as exc:
            row.update(status='unavailable',reason=str(exc))
        for file in files:
            try:
                with np.load(file,allow_pickle=True) as data:
                    t=np.asarray(data['time_ms'],float); mask=recording_observation_mask(data,len(t),float(data['fs']))
                    lo,hi=t[mask][[0,-1]]; duration=(hi-lo)/1000
                    match=b._match_behavior(file.stem,behavior)
                    sessions.append(dict(dataset=name,session=file.stem,path=str(file),duration_s=duration,
                                         behavior=str(match) if match else '',cells=len(data['cell_names'])))
                    for ci,cell in enumerate(data['cell_names']):
                        events=np.asarray(data['spike_times_cs'][ci],float); keep=(events>=lo)&(events<=hi)
                        q=dict(dataset=name,session=file.stem,cell=str(cell),duration_s=duration,cs_count=int(keep.sum()),cs_rate_hz=keep.sum()/duration)
                        for key,label in [('event_snr_cs','saved_cs_snr'),('event_minus_dff_percent_cs','saved_cs_dff_percent')]:
                            values=np.asarray(data[key][ci],float).ravel() if key in data.files else np.array([])
                            values=values[keep] if len(values)==len(keep) else np.array([])
                            values=values[np.isfinite(values)]
                            q[label]=float(np.median(values)) if len(values) else np.nan
                            q[label+'_n']=len(values)
                        q['metric_source']='saved GUI event metrics; session medians'
                        cell_sessions.append(q)
            except Exception as exc:
                sessions.append(dict(dataset=name,session=file.stem,error=str(exc)))
        inventory.append(row)
        print('AUDIT',name,row['status'],row.get('puff_sessions'),flush=True)
    inv=pd.DataFrame(inventory); inv.to_csv(out/'path_inventory.csv',index=False)
    pd.DataFrame(raw_export_rows).to_csv(out/'raw_trace_export_inventory.csv',index=False)
    pd.DataFrame(sessions).to_csv(out/'session_inventory.csv',index=False)
    q=pd.DataFrame(cell_sessions); q.to_csv(out/'cell_session_QC.csv',index=False)
    cells=q.groupby(['dataset','cell'],as_index=False).agg(cs_count=('cs_count','sum'),duration_s=('duration_s','sum'),
        cs_snr_median=('saved_cs_snr','median'),cs_dff_percent_median=('saved_cs_dff_percent','median'),
        snr_session_coverage=('saved_cs_snr','count'),n_sessions=('session','size'))
    cells['cs_rate_hz']=cells.cs_count/cells.duration_s
    cells['included']=cells.cs_rate_hz>=cfg['min_cs_rate_hz']; cells.to_csv(out/'cell_QC.csv',index=False)
    summary=cells.groupby('dataset',as_index=False).agg(cells=('cell','size'),included=('included','sum'),
        cs_rate_median=('cs_rate_hz','median'),cs_snr_median=('cs_snr_median','median'),cs_dff_percent_median=('cs_dff_percent_median','median'))
    summary.to_csv(out/'recording_QC.csv',index=False)
    return inv


def cs_components(d,cfg):
    views={}; ids={}; has=any(len(s.puff_times_ms) for s in d.sessions)
    for dt in cfg['cs_dt_ms']:
        for mask in [None]+(cfg['mask_windows_ms'] if has else []):
            eligible=[i for i,s in enumerate(d.sessions) if mask is None or len(s.puff_times_ms)]
            intervals=[b._unmasked_intervals(s.time_ms[0],s.time_ms[-1],s.puff_times_ms,tuple(mask)) if mask else [(s.time_ms[0],s.time_ms[-1])] for s in [d.sessions[i] for i in eligible]]
            observed=[fast_sttc(d.sessions[i].spike_times_cs,dt,iv) for i,iv in zip(eligible,intervals)]
            rng=np.random.default_rng(cfg['seed']); null=[]
            for _ in range(cfg['shift_null_draws']):
                null.append(b._safe_nanmean([fast_sttc(_shifted_spike_trains(d.sessions[i],rng),dt,iv) for i,iv in zip(eligible,intervals)],axis=0))
            key=f'base_dt{dt}_mask{mask}'; views[key]=_normalize_above_null(observed,np.percentile(null,95,axis=0)); ids[key]=eligible
        print(d.name,'CS dt',dt,'done',flush=True)
    if has:
        for bin_ms,response in product(cfg['cs_peth_bins_ms'],cfg['response_windows_ms']):
            if (response[1]-response[0])/bin_ms<3: continue
            matrices,indices,_=_event_profile_views(d,bin_ms,(-300.,-50.),tuple(response))
            if matrices:
                key=f'peth_bin{bin_ms}_response{response}'; views[key]=matrices; ids[key]=indices
    return dict(dataset=d,session_views=views,view_session_ids=ids)


def worker(name,root,settings,out):
    warnings.filterwarnings('ignore',message='Graph is not fully connected')
    threadpool_limits(limits=1)
    cfg=settings['microzone_updated_bank']; out=Path(out); cache=out/f'{name}_components.pkl'
    dependencies=[p for p in Path(root).glob('spike_detection/*_analyzed.npz') if not p.name.startswith('._')]
    dependencies+=b._find_behavior_files(Path(root))+b._coordinate_files(Path(root))
    if cache.exists() and all(p.stat().st_mtime<=cache.stat().st_mtime for p in dependencies): return name
    d=b.load_dataset(root,name,min_cs_rate_hz=cfg['min_cs_rate_hz'],min_cs_snr_mean=cfg.get('min_cs_snr_mean'))
    cs=cs_components(d,cfg)
    vc=copy.deepcopy(settings['vm_microzone_benchmark'])
    vc.update(baseline_metrics=cfg['metrics'],baseline_transforms=['null_excess','positive_r'],puff_mask_windows_ms=cfg['mask_windows_ms'],
              peth_variants=[dict(metric=m,response_ms=r) for m,r in product(cfg['metrics'],cfg['response_windows_ms'])],seed=cfg['seed'])
    vm=v.build_components(d,settings,vc,cfg['vm_bands_hz'],cfg['shift_null_draws'])
    with cache.open('wb') as f: pickle.dump(dict(CS=cs,Vm=vm),f)
    print('COMPONENTS COMPLETE',name,flush=True)
    return name


def configs(components,cfg):
    keys=list(components['session_views']); baselines=[k for k in keys if k.startswith(('base','baseline|'))]; peths=[k for k in keys if k.startswith('peth')]
    for baseline in baselines:
        for algorithm in cfg['algorithms']:
            yield dict(baseline=baseline,peth=None,fusion='raw_positive',weights='equal',algorithm=algorithm)
            for peth in peths:
                # A Vm response is compared only to its own filter band.
                if baseline.startswith('baseline|') and baseline.split('|')[1]!=peth.split('|')[1]: continue
                for fusion in cfg['fusions']:
                    yield dict(baseline=baseline,peth=peth,fusion=fusion,weights='equal',algorithm=algorithm)
                for weight in ('baseline70','task70'):
                    yield dict(baseline=baseline,peth=peth,fusion='weighted',weights=weight,algorithm=algorithm)


def method_id(c): return json.dumps(c,sort_keys=True,separators=(',',':'))


def evidence(comp,c,boot,seed):
    mapping={'baseline_sttc':c['baseline']}
    if c['peth']: mapping['puff_peth']=c['peth']
    views={k:comp['session_views'][v] for k,v in mapping.items()}
    ids={k:comp['view_session_ids'][v] for k,v in mapping.items()}
    if c['baseline'].startswith('baseline|') and '|none|' not in c['baseline']:
        observed_events={i for i,s in enumerate(comp['dataset'].sessions) if len(s.puff_times_ms)}
        selected=[i for i,s in enumerate(ids['baseline_sttc']) if s in observed_events]
        views['baseline_sttc']=[views['baseline_sttc'][i] for i in selected]
        ids['baseline_sttc']=[ids['baseline_sttc'][i] for i in selected]
    # For puff-dependent candidates, align all views to sessions with complete
    # response evidence. Never count eventless sessions as masked baseline.
    if c['peth']:
        common=set.intersection(*(set(v) for v in ids.values()))
        for k in views:
            selected=[i for i,s in enumerate(ids[k]) if s in common]
            views[k]=[views[k][i] for i in selected]; ids[k]=[ids[k][i] for i in selected]
    full={k:b._safe_nanmean(v,axis=0) for k,v in views.items()}
    bank=b.paired_session_bootstrap(views,ids,len(comp['dataset'].sessions),boot,seed) if boot else {}
    return full,bank


def partition(matrix,algorithm,seed):
    candidates=[]; n=len(matrix)
    for k in range(2,min(6,n//2)+1):
        labels,dist,order=b.cluster_similarity(matrix,k,algorithm,seed)
        sizes=np.unique(labels,return_counts=True)[1]
        if len(sizes)<2 or sizes.min()<2: continue
        candidates.append((float(silhouette_score(dist,labels,metric='precomputed')),labels,order))
    return max(candidates,key=lambda x:x[0]) if candidates else None


def assess(comp,c,cfg,boot=0,fixed_k=None):
    full,bank=evidence(comp,c,boot,cfg['seed'])
    fused=b.fuse_views(full,c['fusion'],c['weights'],{})
    fit=partition(fused,c['algorithm'],cfg['seed'])
    if fixed_k is not None:
        labels,dist,order=b.cluster_similarity(fused,int(fixed_k),c['algorithm'],cfg['seed'])
        fit=(float(silhouette_score(dist,labels,metric='precomputed')),labels,order) if 2<=len(np.unique(labels))<len(labels) else None
    if fit is None: return None,None
    silhouette,labels,order=fit; k=len(np.unique(labels))
    row=dict(configuration=method_id(c),silhouette=silhouette,k=k,min_cluster_size=int(np.unique(labels,return_counts=True)[1].min()))
    solution=dict(labels=labels,similarity=fused,order=order)
    if boot:
        ari=[]; adaptive=[]; co=np.zeros_like(fused)
        for i in range(boot):
            sample={key:bank[key][i] for key in bank}
            if not all(np.isfinite(x).all() for x in sample.values()): continue
            mat=b.fuse_views(sample,c['fusion'],c['weights'],{})
            candidate=b.cluster_similarity(mat,k,c['algorithm'],cfg['seed']+i+1)[0]
            ari.append(adjusted_rand_score(labels,candidate)); co+=candidate[:,None]==candidate[None,:]
            if boot>=cfg['final_bootstraps']:
                auto=partition(mat,c['algorithm'],cfg['seed']+i+1)
                adaptive.append(adjusted_rand_score(labels,auto[1]) if auto else np.nan)
        if not ari: return None,None
        co/=len(ari); pair=co[np.triu_indices(len(labels),1)]
        row.update(ARI_median=float(np.median(ari)),ARI_mean=float(np.mean(ari)),PAC=float(np.mean((pair>.1)&(pair<.9))),valid_fraction=len(ari)/boot,
                   adaptive_ARI_median=float(np.nanmedian(adaptive)) if adaptive else np.nan)
        row['activity_gate']=bool(silhouette>=.25 and row['ARI_median']>=.6 and row['PAC']<=.5 and row['valid_fraction']>=.95)
        row['quality']=silhouette+row['ARI_median']-row['PAC']
        solution['coassignment']=co
    return row,solution


def search_one(name,out,cfg):
    threadpool_limits(limits=1); warnings.filterwarnings('ignore',message='Graph is not fully connected')
    out=Path(out); path=out/f'{name}_screen.csv'
    if path.exists() and path.stat().st_mtime >= (out/f'{name}_components.pkl').stat().st_mtime: return name
    with (out/f'{name}_components.pkl').open('rb') as f: cache=load_cache(f)
    rows=[]
    for signal,comp in cache.items():
        full=[]
        for c in configs(comp,cfg):
            row,_=assess(comp,c,cfg)
            if row: row.update(dataset=name,signal=signal); full.append(row)
        pd.DataFrame(full).to_csv(out/f'{name}_{signal}_full_screen.csv',index=False)
        ranked=pd.DataFrame(full).sort_values('silhouette',ascending=False)
        # Retain both baseline and puff-informed families for bootstrap screening.
        selected=[]
        for combined in (False,True):
            sub=ranked[ranked.configuration.map(lambda s: bool(json.loads(s)['peth'])==combined)]
            if sub.empty: continue
            for algorithm in cfg['algorithms']:
                selected.extend(sub[sub.configuration.map(lambda s:json.loads(s)['algorithm']==algorithm)].head(4).configuration)
        for mid in dict.fromkeys(selected):
            row,_=assess(comp,json.loads(mid),cfg,cfg['screen_bootstraps'])
            if row: row.update(dataset=name,signal=signal); rows.append(row)
        print('SCREEN COMPLETE',name,signal,len(full),'candidates',flush=True)
    pd.DataFrame(rows).to_csv(path,index=False)
    return name


def validate_job(out,cfg,name,signal,kind,rank,mid):
    threadpool_limits(limits=1)
    warnings.filterwarnings('ignore',message='Graph is not fully connected')
    out=Path(out); cached=out/f'{name}_{signal}_{kind}_rank{rank}_validation.json'
    component_file=out/f'{name}_components.pkl'
    if cached.exists() and cached.stat().st_mtime>=component_file.stat().st_mtime:
        row=json.loads(cached.read_text())
        if row.get('configuration')==mid: return row
    with component_file.open('rb') as f: comp=load_cache(f)[signal]
    c=json.loads(mid); identity=dict(dataset=name,signal=signal,kind=kind,rank=rank,configuration=mid)
    if c['baseline'] not in comp['session_views'] or (c['peth'] and c['peth'] not in comp['session_views']):
        return dict(**identity,reason='required view unavailable')
    row,solution=assess(comp,c,cfg,cfg['final_bootstraps'])
    if row is None: return dict(**identity,reason='no valid partition/bootstraps')
    row.update(identity); coords=comp['dataset'].coordinates_xy_um
    if coords is not None:
        row.update(b.spatial_compactness_test(coords,solution['labels'],cfg['spatial_permutations'],cfg['seed']))
    pd.DataFrame(dict(cell=comp['dataset'].cell_names,cluster=solution['labels'])).to_csv(out/f'{name}_{signal}_{kind}_rank{rank}_membership.csv',index=False)
    cached.write_text(json.dumps(row))
    print('FINAL',name,signal,kind,rank,'sil',round(row['silhouette'],3),'ARI',round(row['ARI_median'],3),'PAC',round(row['PAC'],3),flush=True)
    return row


def finalize(out,cfg,names):
    screens=pd.concat([pd.read_csv(out/f'{n}_screen.csv') for n in names],ignore_index=True)
    screens.to_csv(out/'bootstrap_screen.csv',index=False)
    final=[]; choices=[]; skipped=[]; jobs=[]
    # Shortlisting is learned on the bank; final bootstrap is internal stability,
    # not held-out evidence of generalization to new animals.
    for signal in ('CS','Vm'):
        sub=screens[screens.signal==signal]
        for kind in ('baseline','combined'):
            subkind=sub[sub.configuration.map(lambda s: bool(json.loads(s)['peth'])==(kind=='combined'))]
            if subkind.empty: continue
            ranked=subkind.groupby('configuration').agg(coverage=('dataset','nunique'),quality=('quality','median'),supported=('activity_gate','mean')).reset_index()
            ranked=ranked.sort_values(['coverage','supported','quality'],ascending=False)
            ranked.to_csv(out/f'{signal}_{kind}_ranking.csv',index=False)
            mids=[]; families=set()
            for mid in ranked.configuration:
                c=json.loads(mid); family=(c['algorithm'],c['fusion'],c['weights'])
                if family in families: continue
                families.add(family); mids.append(mid)
                if len(mids)>=(cfg.get('baseline_top_methods',1) if kind=='baseline' else cfg['top_methods']): break
            for rank,mid in enumerate(mids,1):
                choices.append(dict(signal=signal,kind=kind,rank=rank,configuration=mid))
                for name in names:
                    jobs.append((str(out),cfg,name,signal,kind,rank,mid))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(validate_job,*job) for job in jobs]):
            row=future.result()
            (skipped if 'reason' in row else final).append(row)
    table=pd.DataFrame(final)
    from spike_analysis.synchrony import bh_fdr
    table['spatial_BH_q']=bh_fdr(table.get('spatial_permutation_p_compact',pd.Series(np.nan,index=table.index)).to_numpy())
    table.to_csv(out/'final_validation.csv',index=False); pd.DataFrame(choices).to_csv(out/'selected_methods.csv',index=False)
    pd.DataFrame(skipped).to_csv(out/'final_skipped.csv',index=False)
    summary=table.groupby(['signal','kind','rank'],as_index=False).agg(recordings=('dataset','nunique'),silhouette=('silhouette','median'),ARI=('ARI_median','median'),PAC=('PAC','median'),adaptive_ARI=('adaptive_ARI_median','median'),activity_pass=('activity_gate','sum'))
    summary.to_csv(out/'final_summary.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    groups=list(summary.itertuples()); x=np.arange(len(groups)); colors=['#009E73' if g.signal=='CS' else '#4C72B0' for g in groups]
    for ax,col in zip(axes,['silhouette','ARI','PAC']):
        ax.bar(x,summary[col],color=colors); ax.set_xticks(x,[f'{g.signal}\n{g.kind}\n#{g.rank}' for g in groups],fontsize=7); ax.set_title(col); ax.set_ylim(0,1)
    fig.suptitle('Updated bank: 500-session-bootstrap validation (selection is exploratory)')
    for ext in ('png','svg'): fig.savefig(out/f'benchmark_summary.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def run(components_only=False, contains=None):
    settings=load_settings(); cfg=settings['microzone_updated_bank']; apply_plot_style(settings)
    out=managed_output_dir(ANALYSIS_DIR / cfg['output_folder']); out.mkdir(exist_ok=True)
    manifest=dict(settings=cfg,folders=resolve_named_data_folders(settings),subthreshold=settings['subthreshold'])
    mp=out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest: raise RuntimeError('Configuration differs from cached run; choose a new output folder')
    mp.write_text(json.dumps(manifest,indent=2))
    inv=audit(settings,out); usable=inv[inv.status=='available']; names=usable.dataset.tolist()
    if contains:
        usable=usable[usable.dataset.map(lambda name:any(token in name for token in contains))]
        names=usable.dataset.tolist()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(worker,row.dataset,row.path,settings,str(out)) for row in usable.itertuples()]): print('BUILT',future.result(),flush=True)
    if components_only: return
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(search_one,n,str(out),cfg) for n in names]): print('SCREENED',future.result(),flush=True)
    finalize(out,cfg,names)
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--components-only',action='store_true')
    parser.add_argument('--filter',action='append')
    args=parser.parse_args()
    run(args.components_only,args.filter)
