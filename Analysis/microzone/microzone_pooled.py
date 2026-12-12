"""Label-invariant behavioral divergence and session-block trial stability.

No cross-recording neuron matrices, no alignment of arbitrary group numbers.
Uncertainty resamples experiment folders, never B-codes or individual neuron pairs.
Trial accumulation is evaluated at whole-session boundaries to avoid pretending
correlated puffs from one session are independent longitudinal replications.
"""
from __future__ import annotations

from .slide_style import slide_plot
from itertools import combinations
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, silhouette_score
from microzone.tools import benchmark as b
from .microzone import _normalize_above_null, _safe_mean


POOLED_DEFAULTS=dict(seed=19021,bootstrap_replicates=2000,minimum_blocks_for_CI=3,
    minimum_cells=6,maximum_behavior_splits=20,experimental_unit='folder',subject_blocks={},block_by_B_code=False)
STABILITY_DEFAULTS=dict(seed=19021,bootstrap_replicates=100,disjoint_splits=100,
    minimum_bootstrap_sessions=3,minimum_valid_fraction=.8,
    trial_bins=[5,10,20,30,40,50,60,80,100],experimental_unit='folder',subject_blocks={},block_by_B_code=False,
    bootstrap_pool_replicates=2000,minimum_blocks_for_CI=3,
    matched_prefix_trials=[30,40],matched_disjoint_trials=[10,20])


def subject_block(name, root, cfg):
    """One canonical folder = one experiment, including under legacy settings.

    ``subject_block`` is a compatibility column name. B-code and subject_blocks
    fields are retained for reading old settings but cannot merge folders.
    """
    return str(Path(root).expanduser().resolve())


def block_bootstrap(frame,value,cfg):
    """Equal experiment weight; input IDs represent canonical experiment folders."""
    v=frame[np.isfinite(pd.to_numeric(frame[value],errors='coerce'))]
    groups=[g[value].to_numpy(float) for _,g in v.groupby('subject_block')]
    n=len(groups)
    if not n:return dict(mean=np.nan,CI_low=np.nan,CI_high=np.nan,n_recordings=0,n_blocks=0,n_experiments=0)
    rng=np.random.default_rng(cfg['seed']);reps=cfg.get('bootstrap_replicates',cfg.get('bootstrap_pool_replicates',2000))
    samples=np.column_stack([rng.choice(a,size=(reps,len(a)),replace=True).mean(axis=1) for a in groups])
    index=rng.integers(0,n,size=(reps,n));draws=np.take_along_axis(samples,index,axis=1).mean(axis=1)
    enough=n>=cfg.get('minimum_blocks_for_CI',3)
    return dict(mean=float(np.mean([x.mean() for x in groups])),
        CI_low=float(np.quantile(draws,.025)) if enough else np.nan,
        CI_high=float(np.quantile(draws,.975)) if enough else np.nan,n_recordings=len(v),n_blocks=n,n_experiments=n)


def _design(labels):
    labels=np.asarray(labels)
    return (labels[:,None]==np.unique(labels)[None,1:]).astype(float)


def crossvalidated_partial_r2(a,bb,labels,nuisance,minimum_cells=6):
    """Symmetric A->B/B->A incremental prediction, controlling other partition.

    Negative values are retained: they indicate extra group means did not predict
    the other session half. Outcomes are centered within half to remove global
    recording offsets. Groups/neurons are not reselected using outcomes.
    """
    a=np.asarray(a,float);bb=np.asarray(bb,float)
    if a.ndim==1:a=a[:,None];bb=bb[:,None]
    good=np.all(np.isfinite(a)&np.isfinite(bb),axis=1)
    a=a[good];bb=bb[good];labels=np.asarray(labels)[good];nuisance=np.asarray(nuisance)[good]
    x0=np.column_stack([np.ones(len(a)),_design(nuisance)]);x=np.column_stack([x0,_design(labels)])
    if len(a)<max(minimum_cells,x.shape[1]+2) or len(np.unique(labels))<2:
        return np.nan,'insufficient_common_cells'
    if np.linalg.matrix_rank(x)<x.shape[1]:return np.nan,'confounded_partitions'
    if min(np.sum(labels==g) for g in np.unique(labels))<2:return np.nan,'undersized_group'
    a=a-a.mean(axis=0);bb=bb-bb.mean(axis=0);scores=[]
    for train,test in [(a,bb),(bb,a)]:
        r0=test-x0@np.linalg.lstsq(x0,train,rcond=None)[0]
        r1=test-x@np.linalg.lstsq(x,train,rcond=None)[0]
        den=float(np.sum(r0*r0))
        if den<=1e-12:return np.nan,'constant_or_perfect_reduced_prediction'
        scores.append(1-float(np.sum(r1*r1))/den)
    return float(np.mean(scores)),'valid'


def group_rms(y,labels):
    """Mean pairwise centroid separation; scalar case is the absolute difference."""
    y=np.asarray(y,float)
    if y.ndim==1:y=y[:,None]
    good=np.isfinite(y).all(axis=1);y=y[good];labels=np.asarray(labels)[good]
    groups=np.unique(labels)
    if len(groups)<2 or any(np.sum(labels==g)<2 for g in groups):return np.nan
    means=[y[labels==g].mean(axis=0) for g in groups]
    return float(np.sqrt(np.mean([np.mean((x-z)**2) for x,z in combinations(means,2)])))


def _balanced_splits(ids,limit,seed):
    ids=tuple(ids);n=len(ids)
    if n<2:return []
    rng=np.random.default_rng(seed);pairs={}
    for _ in range(max(50,limit*20)):
        order=rng.permutation(n);a=tuple(sorted(ids[i] for i in order[:n//2]));bb=tuple(sorted(set(ids)-set(a)))
        key=tuple(sorted((a,bb)))
        pairs[key]=(a,bb)
        if len(pairs)>=limit:break
    return list(pairs.values())


def behavior_measurements(report):
    """One cell/session measurement, or a multi-bin response vector."""
    t=report['tables'];measurements={}
    def add(frame,column,name,unit,scale=1.,feature=None):
        if frame.empty:return
        cols=['session','cell']+([feature] if feature else [])
        f=frame.groupby(cols,as_index=False)[column].mean().rename(columns={column:'value'})
        if feature:f=f.rename(columns={feature:'feature'});f['feature']=f.feature.astype(str)
        else:f['feature']='scalar'
        f['value']*=scale;measurements[name]=(f,unit)
    p=t.get('puff_trials',pd.DataFrame())
    if not p.empty:
        add(p,'probability_change','CS puff probability change','percentage points',100)
        add(p,'first_CS_latency_ms','CS first latency (responders)','ms')
    peth=t.get('CS_PETH',pd.DataFrame())
    if not peth.empty:
        base=peth[(peth.time_ms>=-200)&(peth.time_ms<0)].groupby(['session','cell']).CS_rate_hz.mean()
        f=peth[(peth.time_ms>=0)&(peth.time_ms<300)].copy()
        f['response_Hz']=[r.CS_rate_hz-base.get((r.session,r.cell),np.nan) for r in f.itertuples()]
        add(f,'response_Hz','CS puff profile (0–300 ms)','Hz RMS',feature='time_ms')
    vm=t.get('Vm_cell_effects',pd.DataFrame())
    if not vm.empty:
        for metric,label,unit in [('depolarization_SD','Vm depolarization','session SD'),
                                  ('power_session_variance','Vm power','relative variance')]:
            frame=vm[vm.metric==metric]
            add(frame,'locomotion_minus_rest',label+' run–quiet',unit)
            add(frame,'speed_slope',label+' speed slope',unit+' / (cm/s)')
    onset=t.get('Vm_onset_puff_free',t.get('Vm_onset',pd.DataFrame()))
    if not onset.empty:
        f=onset[(onset.time_ms>=0)&(onset.time_ms<500)]
        add(f,'depolarization_SD','Vm clean-onset profile','session SD RMS',feature='time_ms')
    onset=t.get('Vm_onset_all',pd.DataFrame())
    if not onset.empty:
        f=onset[(onset.time_ms>=0)&(onset.time_ms<500)]
        add(f,'depolarization_SD','Vm all-movement onset profile','session SD RMS',feature='time_ms')
    onset=t.get('CS_movement_PETH',pd.DataFrame())
    if not onset.empty:
        f=onset[(onset.movement_class=='all movements')&(onset.time_ms>=0)&(onset.time_ms<500)]
        base=onset[(onset.movement_class=='all movements')&(onset.time_ms>=-600)&(onset.time_ms<-100)]
        base=base.groupby(['session','cell']).CS_rate_hz.mean()
        f=f.copy();f['response_Hz']=[r.CS_rate_hz-base.get((r.session,r.cell),np.nan) for r in f.itertuples()]
        add(f,'response_Hz','CS all-movement onset profile','Hz RMS',feature='time_ms')
    return measurements


def recording_divergence(report,name,cfg):
    member=report['tables']['membership'].set_index('cell');rows=[]
    for metric,(table,unit) in behavior_measurements(report).items():
        mean=table.groupby(['cell','feature']).value.mean().unstack('feature').reindex(member.index)
        sessions=sorted(table.session.unique());splits=_balanced_splits(sessions,cfg['maximum_behavior_splits'],cfg['seed'])
        matrices={s:table[table.session==s].pivot(index='cell',columns='feature',values='value').reindex(
            index=member.index,columns=mean.columns).to_numpy() for s in sessions}
        for target,other in [('CS','Vm'),('Vm','CS')]:
            lab=member[target+'_cluster'].to_numpy();nuisance=member[other+'_cluster'].to_numpy();scores=[];reasons=[];common_cells=[]
            for a,bb in splits:
                # Means omit a cell only when it has no observation in that half.
                def mean_half(ids):
                    data=np.asarray([matrices[s] for s in ids]);count=np.isfinite(data).sum(axis=0)
                    return np.divide(np.nansum(data,axis=0),count,out=np.full(data.shape[1:],np.nan),where=count>0)
                aa,bbb=mean_half(a),mean_half(bb)
                common_cells.append(int(np.all(np.isfinite(aa)&np.isfinite(bbb),axis=1).sum()))
                score,reason=crossvalidated_partial_r2(aa,bbb,lab,nuisance,cfg['minimum_cells'])
                scores.append(score);reasons.append(reason)
            finite=np.asarray(scores,float);finite=finite[np.isfinite(finite)]
            rows.append(dict(dataset=name,metric=metric,partition=target,controlled_partition=other,unit=unit,
                raw_RMS_divergence=group_rms(mean.to_numpy(),lab),CV_partial_R2=float(np.mean(finite)) if len(finite) else np.nan,
                valid_behavior_splits=len(finite),attempted_behavior_splits=len(splits),n_test_sessions=len(sessions),
                n_cells=len(member),n_groups=member[target+'_cluster'].nunique(),
                measurement_cells=int(np.all(np.isfinite(mean.to_numpy()),axis=1).sum()),
                CV_common_cells_min=min(common_cells) if common_cells else 0,
                CV_common_cells_max=max(common_cells) if common_cells else 0,
                status='valid' if len(finite) else ('no_disjoint_behavior_sessions' if not splits else ';'.join(sorted(set(reasons))))))
    return pd.DataFrame(rows)


def pool_behavior_divergence(behavior_banks,output_dir,cfg=None):
    cfg=dict(POOLED_DEFAULTS,**(cfg or {}));out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    rows=[];inventory=[]
    for model,bank in behavior_banks.items():
        seen=set()
        for name,report in bank['reports'].items():
            root=str(Path(report['manifest'].get('source_recording',name)).resolve())
            if root in seen:continue
            seen.add(root);block=subject_block(name,root,cfg)
            condition='no-puff control' if report['manifest']['settings'].get('known_no_puff_control',False) else 'puff recordings'
            frame=recording_divergence(report,name,cfg)
            quality={r['signal']:r.get('activity_gate_pass') for r in report['manifest'].get('full_recording_fit_quality',[])}
            if not frame.empty:rows.append(frame.assign(model=model,subject_block=block,condition=condition,
                CS_full_fit_gate=quality.get('CS'),Vm_full_fit_gate=quality.get('Vm')))
            inventory.append(dict(model=model,dataset=name,root=root,subject_block=block,condition=condition,
                train_sessions=';'.join(report['manifest']['train_sessions']),test_sessions=';'.join(report['manifest']['test_sessions'])))
    per=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame();summary=[]
    if not per.empty:
        for key,frame in per.groupby(['model','condition','metric','partition','unit']):
            for value in ['raw_RMS_divergence','CV_partial_R2']:
                summary.append(dict(zip(['model','condition','metric','partition','unit'],key),quantity=value,
                    **block_bootstrap(frame,value,cfg)))
    summary=pd.DataFrame(summary);per.to_csv(out/'behavior_divergence_per_recording.csv',index=False)
    summary.to_csv(out/'behavior_divergence_pooled.csv',index=False)
    pd.DataFrame(inventory).to_csv(out/'pooled_recording_inventory.csv',index=False)
    (out/'settings_and_interpretation.json').write_text(json.dumps(dict(settings=cfg,
        note='One canonical experiment folder is one inferential unit. Matching B-codes never merge folders. No neuron or numeric cluster-label pooling.',
        uncertainty='Pointwise exploratory 95% intervals across metrics, not multiplicity-corrected significance or a formal double-dissociation interaction.',
        raw='RMS group-centroid difference is descriptive and positive-biased. Units are retained.',
        CV='Symmetric prediction between disjoint held-out session halves, controlling the other partition; negative R² is retained.'),indent=2))
    return dict(per_recording=per,summary=summary,inventory=pd.DataFrame(inventory),output_dir=out)


@slide_plot
def plot_pooled_divergence(result,quantity='CV_partial_R2',model='combined_spectral',condition='puff recordings'):
    frame=result['per_recording'];summary=result['summary']
    if frame.empty:
        fig,ax=plt.subplots();ax.text(.5,.5,'No valid behavioral measurements',ha='center');ax.set_axis_off();return fig
    frame=frame[(frame.model==model)&(frame.condition==condition)]
    if frame.empty:
        fig,ax=plt.subplots();ax.text(.5,.5,'No valid measurements for this model/condition',ha='center');ax.set_axis_off();return fig
    metrics=list(frame.metric.unique());cols=3;rows=max(1,int(np.ceil(len(metrics)/cols)))
    fig,axes=plt.subplots(rows,cols,figsize=(14,3.5*rows),layout='constrained',squeeze=False)
    for ax,metric in zip(axes.flat,metrics):
        any_value=False
        for x,(signal,color) in enumerate([('CS','#009E73'),('Vm','#4C72B0')]):
            f=frame[(frame.metric==metric)&(frame.partition==signal)];vals=f[quantity].dropna()
            any_value|=len(vals)>0
            ax.scatter(x+np.linspace(-.09,.09,len(vals)),vals,s=35,c=color,alpha=.65)
            s=summary[(summary.model==model)&(summary.condition==condition)&
                (summary.metric==metric)&(summary.partition==signal)&(summary.quantity==quantity)]
            if not s.empty and np.isfinite(s['mean'].iloc[0]):
                r=s.iloc[0];ax.plot([x-.18,x+.18],[r['mean']]*2,c=color,lw=3)
                if np.isfinite(r.CI_low):ax.vlines(x,r.CI_low,r.CI_high,color=color,lw=2)
                ax.text(x,.98,f'{r.n_blocks:g} experiments',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8)
        if quantity=='CV_partial_R2':ax.axhline(0,c='gray',ls=':',lw=1)
        unit=frame.loc[frame.metric==metric,'unit'].iloc[0]
        ax.set(title=metric,xticks=[0,1],xticklabels=['CS groups','Vm modules'],
            ylabel='Cross-validated partial R²' if quantity=='CV_partial_R2' else 'Group difference ('+unit+')')
        ax.margins(y=.2,x=.2)
        if not any_value:ax.text(.5,.45,'Insufficient valid\ndisjoint-session measurements',transform=ax.transAxes,ha='center',fontsize=10)
    for ax in list(axes.flat)[len(metrics):]:ax.set_visible(False)
    fig.suptitle('Pooled behavioral divergence — one dot/experiment folder; mean ± pointwise 95% CI\n'+
        ('Negative values mean extra groups did not improve prediction of another session half' if quantity=='CV_partial_R2'
         else 'Descriptive RMS difference; not noise-corrected, and not signed group-label alignment'),fontsize=13)
    return fig


def subset_views(evidence,ids):
    """Refit null normalization using ONLY the selected (possibly repeated) sessions."""
    ids=np.asarray(ids,int);meta=evidence.metadata
    if not len(ids):raise ValueError('Empty session selection')
    raw=np.asarray(meta['baseline_raw_session_matrices'])[ids]
    null=np.asarray(meta['baseline_null_session_draws'])[ids]
    cutoff=np.nanpercentile(np.mean(null,axis=0),95,axis=0)
    result={'baseline_sttc':_safe_mean(_normalize_above_null(raw,cutoff))}
    if 'puff_peth' in evidence.views:
        matrices=meta['session_views']['puff_peth'];session_ids=meta['view_session_ids']['puff_peth']
        lookup=dict(zip(session_ids,matrices));selected=[lookup[i] for i in ids if i in lookup]
        if not selected:raise ValueError('No complete puff profiles in selected sessions')
        result['puff_peth']=_safe_mean(selected)
    return result


def fit_affinity(views,requested,settings,signal):
    """Same geometric rank fusion/spectral estimator; no PCA/spatial information."""
    cfg=settings['microzone']['clustering'];method=settings['microzone'][signal.lower()]['method']
    if method=='baseline_only':views={'baseline_sttc':views['baseline_sttc']}
    fusion='geometric' if method in {'combined','baseline_only'} else 'raw_positive'
    affinity=b.fuse_views(views,fusion,'equal',{},5)
    upper=affinity[np.triu_indices(len(affinity),1)]
    if not np.isfinite(affinity).all() or len(upper)<2 or np.ptp(upper)<=1e-10:return None
    candidates=range(max(2,cfg['minimum_clusters']),min(cfg['maximum_clusters'],len(affinity)-1,
        len(affinity)//cfg['support_thresholds']['minimum_cluster_size'])+1) if requested=='auto' else [int(requested)]
    results=[];minimum=cfg['support_thresholds']['minimum_cluster_size']
    for k in candidates:
        if k>=len(affinity):continue
        algorithm='spectral' if signal=='CS' and settings['microzone']['cs'].get('primary_model') in {'combined_spectral','baseline_spectral'} else cfg['algorithm']
        labels,distance,_=b.cluster_similarity(affinity,k,algorithm,cfg['seed'])
        if len(np.unique(labels))!=k or min(np.sum(labels==g) for g in np.unique(labels))<minimum:continue
        score=float(silhouette_score(distance,labels,metric='precomputed'))
        results.append(dict(labels=labels,k=k,silhouette=score,affinity=affinity))
    return max(results,key=lambda x:x['silhouette']) if results else None


def _natural_order(name):
    return tuple((0,int(x)) if x.isdigit() else (1,x.lower()) for x in re.split(r'(\d+)',name))


def _trial_counts(evidence,settings,signal):
    cfg=settings['microzone'][signal.lower()];counts=[];seconds=[]
    window=cfg['peth_window_ms'] if signal=='Vm' else [min(cfg['peth_baseline_ms'][0],cfg['peth_response_ms'][0]),cfg['peth_response_ms'][1]]
    for session in evidence.dataset.sessions:
        p=np.asarray(session.puff_times_ms)
        counts.append(int(np.sum((p+window[0]>=session.time_ms[0])&(p+window[1]<=session.time_ms[-1]))))
        seconds.append((session.time_ms[-1]-session.time_ms[0])/1000)
    return np.asarray(counts),np.asarray(seconds)


def _pac(fits,n):
    if not fits:return np.nan
    co=np.mean([x['labels'][:,None]==x['labels'][None,:] for x in fits],axis=0)
    v=co[np.triu_indices(n,1)];return float(np.mean((v>.1)&(v<.9)))


def recording_stability(result,name,cfg):
    rows=[];disjoint=[];trajectory=[]
    for signal in ['CS','Vm']:
        evidence=result[signal.lower()+'_evidence'];settings=result['settings'];meta=evidence.metadata
        ward=signal=='CS' and settings['microzone']['cs'].get('primary_model')=='baseline_ward'
        if ward:
            from .cs_parallel import _pack,_cfg,_fit,_core
            pack,configs=_pack(evidence.dataset,settings);ward_cfg=_cfg(settings)[-1]
            eligible=_core().eligible(pack,configs['baseline'])
        if not ward and 'baseline_null_session_draws' not in meta:
            raise ValueError(f'{name}: {signal} needs a fresh combined-spectral run with session/null components')
        order=np.asarray(sorted(range(len(evidence.dataset.sessions)),key=lambda i:_natural_order(evidence.dataset.sessions[i].name)))
        if ward:order=np.asarray([i for i in order if i in eligible])
        counts,seconds=_trial_counts(evidence,settings,signal);n=len(order);cells=len(evidence.dataset.cell_names)
        full_k=int(result['summary'].set_index('signal').loc[signal,'k']);rng=np.random.default_rng(cfg['seed'])
        cache={}
        def fit(ids,reselected):
            key=(tuple(sorted(map(int,ids))),bool(reselected))
            if key not in cache:
                try:
                    if not reselected and full_k<2:cache[key]=None
                    elif ward:cache[key]=_fit(pack,configs['baseline'],np.asarray(ids),np.arange(cells),ward_cfg,'auto' if reselected else full_k)
                    else:cache[key]=fit_affinity(subset_views(evidence,ids),'auto' if reselected else full_k,settings,signal)
                except ValueError:cache[key]=None
            return cache[key]
        previous={False:None,True:None};previous_single={False:None,True:None}
        for number in range(1,n+1):
            ids=order[:number];puffs=int(counts[ids].sum());exposure=float(seconds[ids].sum())
            draws=[rng.choice(ids,size=number,replace=True) for _ in range(cfg['bootstrap_replicates'])] if number>=cfg['minimum_bootstrap_sessions'] else []
            for adaptive in [False,True]:
                reference=fit(ids,adaptive);mode='reselected k' if adaptive else 'fixed k'
                if reference is not None:
                    old=previous[adaptive];trajectory.append(dict(dataset=name,signal=signal,mode=mode,
                        scope='cumulative prefix (overlapping)',
                        session=evidence.dataset.sessions[ids[-1]].name,n_sessions=number,n_trials=puffs,
                        exposure_s=exposure,k=reference['k'],silhouette=reference['silhouette'],
                        ARI_previous_prefix=adjusted_rand_score(old['labels'],reference['labels']) if old is not None else np.nan))
                    previous[adaptive]=reference
                current=fit([ids[-1]],adaptive)
                if current is not None:
                    old=previous_single[adaptive]
                    trajectory.append(dict(dataset=name,signal=signal,mode=mode,
                        scope='individual session (non-overlapping)',session=evidence.dataset.sessions[ids[-1]].name,
                        n_sessions=number,n_trials=puffs,exposure_s=exposure,k=current['k'],silhouette=current['silhouette'],
                        ARI_previous_session=adjusted_rand_score(old['labels'],current['labels']) if old is not None else np.nan))
                    previous_single[adaptive]=current
                if number<cfg['minimum_bootstrap_sessions']:
                    rows.append(dict(dataset=name,signal=signal,mode=mode,n_sessions=number,n_trials=puffs,exposure_s=exposure,
                        bootstrap_ARI_median=np.nan,PAC=np.nan,valid_fraction=np.nan,status='too_few_session_blocks'))
                    continue
                fits=[];aris=[]
                for draw in draws:
                    trial=fit(draw,adaptive)
                    if trial is not None:
                        fits.append(trial)
                        if reference is not None:aris.append(adjusted_rand_score(reference['labels'],trial['labels']))
                fraction=len(fits)/cfg['bootstrap_replicates']
                valid=reference is not None and fraction>=cfg['minimum_valid_fraction']
                rows.append(dict(dataset=name,signal=signal,mode=mode,n_sessions=number,n_trials=puffs,exposure_s=exposure,
                    bootstrap_ARI_median=float(np.median(aris)) if aris and valid else np.nan,
                    PAC=_pac(fits,cells) if valid else np.nan,valid_fraction=fraction,
                    status='valid' if valid else 'insufficient_valid_partitions'))
        for number in range(1,n//2+1):
            for rep in range(cfg['disjoint_splits']):
                perm=rng.permutation(order);a=perm[:number];bb=perm[number:2*number]
                assert not set(a)&set(bb)
                for adaptive in [False,True]:
                    left=fit(a,adaptive);right=fit(bb,adaptive)
                    disjoint.append(dict(dataset=name,signal=signal,mode='reselected k' if adaptive else 'fixed k',
                        repeat=rep,n_sessions_per_arm=number,n_trials_left=int(counts[a].sum()),n_trials_right=int(counts[bb].sum()),
                        n_trials=min(int(counts[a].sum()),int(counts[bb].sum())),
                        ARI=adjusted_rand_score(left['labels'],right['labels']) if left is not None and right is not None else np.nan,
                        k_left=left['k'] if left else 0,k_right=right['k'] if right else 0,
                        sessions_left=';'.join(evidence.dataset.sessions[i].name for i in sorted(a)),
                        sessions_right=';'.join(evidence.dataset.sessions[i].name for i in sorted(bb))))
    return pd.DataFrame(rows),pd.DataFrame(disjoint),pd.DataFrame(trajectory)


def _trial_bin(values,bins):
    bins=np.asarray(bins,float)
    return np.asarray([bins[np.argmin(abs(bins-x))] if x>0 else np.nan for x in values])


def matched_stability_summary(prefix,disjoint_record,cfg):
    """Same complete-case recordings at every target; no compositional trend."""
    summary=[];chosen=[]
    specs=[(prefix,'n_trials',['bootstrap_ARI_median','PAC'],cfg['matched_prefix_trials']),
           (disjoint_record,'actual_trials_min',['disjoint_ARI'],cfg['matched_disjoint_trials'])]
    for table,count,metrics,targets in specs:
        if table.empty:continue
        for (signal,mode),source in table.groupby(['signal','mode']):
            for metric in metrics:
                complete=[]
                for name,frame in source.groupby('dataset'):
                    picks=[]
                    for target in targets:
                        candidates=frame[(frame[count]>=target)&np.isfinite(frame[metric])].sort_values(count)
                        if candidates.empty:break
                        row=candidates.iloc[0]
                        picks.append(dict(dataset=name,subject_block=row.subject_block,signal=signal,mode=mode,
                            metric=metric,trial_bin=target,value=row[metric],
                            actual_trials_min=row[count],actual_trials_max=row.get('actual_trials_max',row[count])))
                    if len(picks)==len(targets):complete.extend(picks)
                if not complete:continue
                f=pd.DataFrame(complete);chosen.extend(complete)
                for target,frame in f.groupby('trial_bin'):
                    summary.append(dict(signal=signal,mode=mode,metric=metric,trial_bin=target,cohort='matched',
                        actual_trials_min=frame.actual_trials_min.min(),actual_trials_max=frame.actual_trials_max.max(),
                        datasets=';'.join(sorted(frame.dataset.unique())),
                        **block_bootstrap(frame,'value',dict(cfg,bootstrap_replicates=cfg['bootstrap_pool_replicates']))))
    return pd.DataFrame(summary),pd.DataFrame(chosen)


def pool_trial_stability(bank,output_dir,cfg=None):
    cfg=dict(STABILITY_DEFAULTS,**(cfg or {}));out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    prefix=[];split=[];trajectory=[];status=[]
    for name,result in bank['results'].items():
        print('Trial stability:',name,flush=True)
        try:
            a,bb,c=recording_stability(result,name,cfg);block=subject_block(name,result['root'],cfg)
            prefix.append(a.assign(subject_block=block));split.append(bb.assign(subject_block=block));trajectory.append(c)
            status.append(dict(dataset=name,status='complete'))
        except ValueError as exc:status.append(dict(dataset=name,status='skipped',reason=str(exc)))
        pd.DataFrame(status).to_csv(out/'status.csv',index=False)
        if prefix:pd.concat(prefix,ignore_index=True).to_csv(out/'prefix_bootstrap_per_recording.csv',index=False)
        if split:pd.concat(split,ignore_index=True).to_csv(out/'disjoint_session_fits.csv',index=False)
    p=pd.concat(prefix,ignore_index=True) if prefix else pd.DataFrame();d=pd.concat(split,ignore_index=True) if split else pd.DataFrame()
    trajectory=pd.concat(trajectory,ignore_index=True) if trajectory else pd.DataFrame()
    return summarize_trial_stability_frames(p,d,out,cfg,trajectory=trajectory,status=pd.DataFrame(status))


def summarize_trial_stability_frames(prefix,disjoint,output_dir,cfg=None,trajectory=None,status=None):
    """Re-pool saved session fits without changing or refitting any clustering."""
    cfg=dict(STABILITY_DEFAULTS,**(cfg or {}));out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    p=prefix.copy();d=disjoint.copy();summaries=[]
    if not p.empty:
        p['trial_bin']=_trial_bin(p.n_trials,cfg['trial_bins'])
        # First collapse repeated prefixes in a bin within recording; no overweighting long recordings.
        grouped=p.groupby(['dataset','subject_block','signal','mode','trial_bin'],as_index=False).agg(
            bootstrap_ARI_median=('bootstrap_ARI_median','median'),PAC=('PAC','median'),
            actual_trials_min=('n_trials','min'),actual_trials_max=('n_trials','max'))
        for key,frame in grouped.groupby(['signal','mode','trial_bin']):
            for metric in ['bootstrap_ARI_median','PAC']:
                summaries.append(dict(zip(['signal','mode','trial_bin'],key),metric=metric,
                    **block_bootstrap(frame,metric,dict(cfg,bootstrap_replicates=cfg['bootstrap_pool_replicates']))))
    disjoint_record=[];dr=pd.DataFrame()
    if not d.empty:
        d['trial_bin']=_trial_bin(d.n_trials,cfg['trial_bins'])
        for key,frame in d.groupby(['dataset','subject_block','signal','mode','trial_bin']):
            fraction=frame.ARI.notna().mean()
            disjoint_record.append(dict(zip(['dataset','subject_block','signal','mode','trial_bin'],key),
                disjoint_ARI=frame.ARI.median() if fraction>=cfg['minimum_valid_fraction'] else np.nan,
                valid_fraction=fraction,actual_trials_min=frame.n_trials.min(),actual_trials_max=frame.n_trials.max()))
        dr=pd.DataFrame(disjoint_record)
        for key,frame in dr.groupby(['signal','mode','trial_bin']):
            summaries.append(dict(zip(['signal','mode','trial_bin'],key),metric='disjoint_ARI',
                **block_bootstrap(frame,'disjoint_ARI',dict(cfg,bootstrap_replicates=cfg['bootstrap_pool_replicates']))))
        dr.to_csv(out/'disjoint_stability_per_recording.csv',index=False)
    summary=pd.DataFrame(summaries)
    if not summary.empty:summary['cohort']='all available'
    matched,chosen=matched_stability_summary(p,dr,cfg)
    if not matched.empty:summary=pd.concat([summary,matched],ignore_index=True)
    chosen.to_csv(out/'matched_cohort_actual_trials.csv',index=False)
    summary.to_csv(out/'trial_stability_pooled.csv',index=False)
    if trajectory is not None:trajectory.to_csv(out/'chronological_prefix_trajectory.csv',index=False)
    p.to_csv(out/'prefix_bootstrap_per_recording.csv',index=False)
    d.to_csv(out/'disjoint_session_fits.csv',index=False)
    status=pd.DataFrame() if status is None else pd.DataFrame(status)
    status.to_csv(out/'status.csv',index=False)
    (out/'settings_and_interpretation.json').write_text(json.dumps(dict(settings=cfg,
        note='Natural recording-number order; counts are complete puff trials accumulated at whole-session boundaries. No cross-session spike pairs.',
        bootstrap='Session blocks resampled with replacement; null threshold, normalization, ranks and groups refitted in each replicate.',
        disjoint='Two non-overlapping sets of whole sessions, not trial halves sharing a session. Raw fits and valid fractions are exported.',
        bins='Nearest displayed trial-count bin; actual counts and contributing recordings are exported. No extrapolation.'),indent=2))
    return dict(prefix=p,disjoint=d,disjoint_recording=dr,summary=summary,output_dir=out,status=status)


@slide_plot
def plot_trial_stability(result,cohort='all available'):
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    summary=result['summary']
    if summary.empty:
        for ax in axes:ax.set_axis_off()
        axes[0].text(0,.5,'No valid session-block stability fits')
        return fig
    if 'cohort' in summary:summary=summary[summary.cohort==cohort]
    for ax,metric,title in zip(axes,['bootstrap_ARI_median','PAC','disjoint_ARI'],
            ['Prefix bootstrap stability','Prefix ambiguous-pair fraction','Independent session recovery']):
        for signal,color in [('CS','#009E73'),('Vm','#4C72B0')]:
            for mode,style in [('fixed k','-'),('reselected k','--')]:
                f=summary[(summary.signal==signal)&(summary['mode']==mode)&(summary.metric==metric)].sort_values('trial_bin')
                f=f[np.isfinite(f['mean'])]
                ax.plot(f.trial_bin,f['mean'],style,marker='o',color=color,label=f'{signal}, {mode}')
                ax.fill_between(f.trial_bin,f.CI_low,f.CI_high,color=color,alpha=.1)
        xlabel=('Minimum complete puff-trial target' if cohort=='matched' else 'Complete puff trials (nearest count bin)')
        if metric=='disjoint_ARI':xlabel+=' per arm'
        ax.set(title=title,xlabel=xlabel,ylabel='PAC' if metric=='PAC' else 'ARI')
        ax.axhline(0,c='gray',ls=':',lw=1)
    axes[0].legend(frameon=False,fontsize=8,loc='lower left',bbox_to_anchor=(.02,.08))
    fig.suptitle('Pooled CS/Vm stability — '+cohort+' cohort\nWhole-session resampling; negative ARI retained; ribbons require ≥3 experiments',fontsize=13)
    return fig


@slide_plot
def plot_recording_trial_stability(prefix,dataset,title=None):
    """Actual chronological whole-session prefixes, not pooled recording curves."""
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained',squeeze=False)
    frame=prefix[prefix.dataset==dataset] if not prefix.empty else prefix
    for column,(signal,color) in enumerate([('CS','#009E73'),('Vm','#4C72B0')]):
        for row,(metric,label) in enumerate([('bootstrap_ARI_median','Median bootstrap ARI ↑'),('PAC','Ambiguous-pair fraction (PAC) ↓')]):
            ax=axes[row,column]
            data=frame[frame.signal==signal] if not frame.empty else frame
            if not data.empty:
                for mode,values in data.groupby('mode'):
                    values=values.sort_values('n_trials');good=values[np.isfinite(values[metric])]
                    ax.plot(good.n_trials,good[metric],marker='o',color=color,
                        linestyle='-' if mode=='fixed k' else '--',label=mode)
                ax.legend(frameon=False)
            else:ax.text(.5,.5,'No valid prefix results',transform=ax.transAxes,ha='center')
            ax.set(title=signal,xlabel='Accumulated complete puff trials',ylabel=label)
            if metric=='PAC':ax.set_ylim(-.03,1.03)
            else:ax.axhline(0,c='gray',ls=':',lw=1);ax.set_ylim(-.1,1.03)
    fig.suptitle((title or dataset)+' — stability as sessions accumulate\n'
        'Each prefix has its own reference fit; chronological sessions, not independent added trials',fontsize=12)
    return fig


def export_pooled_figure(fig,output_dir,stem):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'svg.fonttype':'none'}):
        for ext in ['png','svg']:fig.savefig(out/(stem+'.'+ext),dpi=180,bbox_inches='tight')
