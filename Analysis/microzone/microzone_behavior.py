"""Held-out behavioral associations of CS/Vm groups; no behavioral re-labelling.

One seeded, disjoint session split per recording. QC uses the common full-recording
ROI set (conditional validation); ALL fitted similarities/nulls/labels use train
sessions only. Cell-label permutation tests are exploratory, conditional on the
other partition, not independent-animal inference or a causal double dissociation.
"""
from __future__ import annotations

from .slide_style import slide_plot
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress
from spike_analysis.events import detect_locomotion_onsets
from .microzone import (_match_raw_sessions, _correlation_matrix, _build_vm_evidence,
                        _build_cs_evidence, _cluster_evidence)
from .cs_parallel import _pack, _cfg, _fit
from spike_analysis.synchrony import bh_fdr
from microzone.tools.benchmark import _normal_key


DEFAULTS = dict(seed=19021, train_fraction=.5, permutations=1999, bootstrap_replicates=2000,
    puff_response_ms=[0.,200.], puff_baseline_ms=[-200.,0.],
    puff_peth_ms=[-500.,800.], puff_bin_ms=50., locomotion_window_ms=[-1000.,1500.],
    locomotion_baseline_ms=[-600.,-100.], locomotion_response_ms=[0.,500.],
    trace_bin_ms=50., threshold_cm_s=.3, min_rest_s=.5, min_run_s=.5,
    onset_separation_ms=1500., motor_puff_guard_ms=[-100.,300.],
    state_epoch_ms=500., min_correlation_samples=20, min_state_epochs=3,
    max_behavior_gap_ms=100., vm_training_method='combined', cs_training_method='baseline',
    onset_correlation_window_ms=200.,speed_bin_edges_cm_s=[0.,.025,.05,.1,.2,.3,.5,1.,2.,5.,10.,100.],
    known_no_puff_control=False, include_puff_evoked_movement=True,
    movement_puff_association_ms=[0.,500.], puff_display_window_ms=[-1000.,1500.],
    puff_display_baseline_ms=[-600.,-100.], puff_movement_association_ms=[0.,500.])


def _complete(events, time, window):
    events=np.asarray(events,float)
    return events[(events+window[0]>=time[0]) & (events+window[1]<=time[-1])]


def _event_counts(trains, events, edges):
    return np.asarray([[np.histogram(np.asarray(t)-event,edges)[0] for t in trains]
                       for event in events],float)


def cs_puff_tables(record, names, cs, vm, cfg):
    """Probability is >=1 CS/trial, not rate; latency excludes nonresponses."""
    window=[min(cfg['puff_baseline_ms'][0],cfg['puff_peth_ms'][0]),
            max(cfg['puff_response_ms'][1],cfg['puff_peth_ms'][1])]
    events=_complete(record.puff_times_ms,record.time_ms,window)
    edges=np.arange(*[cfg['puff_peth_ms'][0],cfg['puff_peth_ms'][1]+cfg['puff_bin_ms']/2,
                     cfg['puff_bin_ms']])
    rows=[];curves=[]
    if not len(events): return rows,curves
    counts=_event_counts(record.spike_times_cs,events,edges)
    for j,name in enumerate(names):
        base=dict(session=record.name,cell=name,CS_cluster=int(cs[j]),Vm_cluster=int(vm[j]))
        for event in events:
            rel=np.asarray(record.spike_times_cs[j])-event
            resp=rel[(rel>=cfg['puff_response_ms'][0])&(rel<cfg['puff_response_ms'][1])]
            pre=rel[(rel>=cfg['puff_baseline_ms'][0])&(rel<cfg['puff_baseline_ms'][1])]
            rows.append(dict(base,event_ms=event,response_probability=float(len(resp)>0),
                baseline_probability=float(len(pre)>0),probability_change=float(len(resp)>0)-float(len(pre)>0),
                first_CS_latency_ms=float(resp.min()) if len(resp) else np.nan,
                responded=bool(len(resp)),early_probability=float(np.any((rel>=0)&(rel<100))),
                late_probability=float(np.any((rel>=100)&(rel<200)))))
        for k,center in enumerate((edges[1:]+edges[:-1])/2):
            curves.append(dict(base,time_ms=center,CS_probability=float(np.mean(counts[:,j,k]>0)),
                CS_rate_hz=float(counts[:,j,k].mean()*1000/cfg['puff_bin_ms']),n_trials=len(events)))
    return rows,curves


def _behavior_at(time, bt, speed, gap):
    """Do not bridge missing behavior stretches or extrapolate past coverage."""
    if bt is None or speed is None or len(bt)<2: return np.full(len(time),np.nan)
    bt=np.asarray(bt,float);speed=np.asarray(speed,float)
    pos=np.clip(np.searchsorted(bt,time),1,len(bt)-1)
    valid=(time>=bt[0])&(time<=bt[-1])&((bt[pos]-bt[pos-1])<=gap)
    result=np.interp(time,bt,speed);result[~valid]=np.nan
    return result


def _epoch_mask(time, events, window):
    mask=np.zeros(len(time),bool)
    for event in events: mask|=(time>=event+window[0])&(time<event+window[1])
    return mask


def _motor_onsets(record,time,cfg):
    speed=_behavior_at(time,record.behavior_time_ms,record.speed_cm_s,cfg['max_behavior_gap_ms'])
    allowed=~_epoch_mask(time,record.puff_times_ms,cfg['motor_puff_guard_ms'])
    bt=record.behavior_time_ms
    events=detect_locomotion_onsets(bt,record.speed_cm_s,cfg['threshold_cm_s'],cfg['min_rest_s'],
        cfg['min_run_s'],cfg['onset_separation_ms']) if bt is not None and len(bt)>4 else np.array([])
    events=_complete(events,time,cfg['locomotion_window_ms'])
    core=[cfg['locomotion_baseline_ms'][0],cfg['locomotion_response_ms'][1]]
    events=np.asarray([e for e in events if np.all((allowed & np.isfinite(speed))[
        (time>=e+core[0])&(time<e+core[1])])])
    return events,speed,allowed


def onset_coupling_table(record,processed,names,cs,vm,cfg):
    """Local 200-ms correlations, epoch-centered, pooled within a session only."""
    time=np.asarray(processed['analysis_vm_time_ms']);values=np.asarray(processed['analysis_vm'])
    onsets,_,allowed=_motor_onsets(record,time,cfg);rows=[]
    half=cfg['onset_correlation_window_ms']/2
    if len(onsets)<3:return rows
    for center in np.arange(cfg['locomotion_window_ms'][0]+half,
                            cfg['locomotion_window_ms'][1]-half+.1,cfg['trace_bin_ms']):
        epochs=[np.flatnonzero((time>=e+center-half)&(time<e+center+half)) for e in onsets]
        epochs=[idx for idx in epochs if len(idx) and np.all(allowed[idx])]
        if len(epochs)<3:continue
        mat=_corr_epochs(values,epochs,cfg['min_correlation_samples'])
        here=_pair_rows(mat,names,cs,vm,record.name,'locomotion_onset','within_epoch_centered',
                        len(epochs),sum(map(len,epochs)))
        rows.extend(dict(row,time_ms=center,window_ms=2*half) for row in here)
    return rows


def _bin_trace(time, values, event, edges):
    result=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        cut=values[(time>=event+lo)&(time<event+hi)]
        result.append(np.mean(cut,axis=0) if len(cut) else np.full(values.shape[1],np.nan))
    return np.asarray(result)


def descriptive_movement_table(record,processed,names,cs,vm,cfg):
    """All onsets, explicitly confounded with puff; never used in motor tests."""
    if record.behavior_time_ms is None or record.speed_cm_s is None:return []
    time=np.asarray(processed['analysis_vm_time_ms']);values=np.asarray(processed['analysis_vm'])
    events=detect_locomotion_onsets(record.behavior_time_ms,record.speed_cm_s,cfg['threshold_cm_s'],
        cfg['min_rest_s'],cfg['min_run_s'],cfg['onset_separation_ms'])
    events=_complete(events,time,cfg['locomotion_window_ms']);accepted,_,_=_motor_onsets(record,time,cfg)
    scale=np.std(values,axis=0);scale=np.where(scale>1e-12,scale,np.nan)
    edges=np.arange(cfg['locomotion_window_ms'][0],cfg['locomotion_window_ms'][1]+cfg['trace_bin_ms']/2,cfg['trace_bin_ms'])
    centers=(edges[:-1]+edges[1:])/2
    baseline=(centers>=cfg['locomotion_baseline_ms'][0])&(centers<cfg['locomotion_baseline_ms'][1])
    rows=[]
    for event in events:
        dep=_bin_trace(time,-values/scale,event,edges);dep-=np.mean(dep[baseline],axis=0)
        power=_bin_trace(time,(values/scale)**2,event,edges)
        for j,name in enumerate(names):
            rows.extend(dict(session=record.name,cell=name,CS_cluster=int(cs[j]),Vm_cluster=int(vm[j]),
                event_ms=event,time_ms=center,depolarization_SD=dep[k,j],power_session_variance=power[k,j],
                puff_independent_core=bool(np.any(np.isclose(accepted,event)))) for k,center in enumerate(centers))
    return rows


def _corr_epochs(values, epochs, minimum):
    segments=[values[idx] for idx in epochs if len(idx)>=minimum]
    if not segments:return None
    # Within-epoch centering: between-bout offsets do not become correlations.
    return _correlation_matrix(np.concatenate([a-a.mean(axis=0) for a in segments]))


def _pair_rows(matrix, names, cs, vm, session, state, kind, n_epochs, samples):
    if matrix is None:return []
    return [dict(session=session,state=state,correlation_kind=kind,cell_i=names[i],cell_j=names[j],
        within_Vm=bool(vm[i]==vm[j]),within_CS=bool(cs[i]==cs[j]),Vm_i=int(vm[i]),Vm_j=int(vm[j]),
        r=float(matrix[i,j]),fisher_z=float(np.arctanh(np.clip(matrix[i,j],-.999999,.999999))),
        n_epochs=n_epochs,n_samples=samples)
        for i in range(len(names)) for j in range(i+1,len(names)) if np.isfinite(matrix[i,j])]


def vm_behavior_tables(record, processed, names, cs, vm, cfg):
    time=np.asarray(processed['analysis_vm_time_ms']);values=np.asarray(processed['analysis_vm'])
    scale=np.std(values,axis=0);scale=np.where(scale>1e-12,scale,np.nan)
    dep=-values/scale  # negative-going voltage indicator; session SD, not millivolts
    power=(values/scale)**2  # instantaneous squared, band-limited fluorescence power proxy
    onsets,speed,allowed=_motor_onsets(record,time,cfg)
    rows=[];curves=[];pairs=[];coverage=[]
    edges=np.arange(cfg['locomotion_window_ms'][0],cfg['locomotion_window_ms'][1]+cfg['trace_bin_ms']/2,cfg['trace_bin_ms'])
    base_bins=((edges[:-1]+edges[1:])/2>=cfg['locomotion_baseline_ms'][0])&((edges[:-1]+edges[1:])/2<cfg['locomotion_baseline_ms'][1])
    for event in onsets:
        safe_dep=dep.copy();safe_dep[~allowed]=np.nan
        safe_power=power.copy();safe_power[~allowed]=np.nan
        trace=_bin_trace(time,safe_dep,event,edges);trace-=np.nanmean(trace[base_bins],axis=0)
        p=_bin_trace(time,safe_power,event,edges)
        for j,name in enumerate(names):
            for k,center in enumerate((edges[:-1]+edges[1:])/2):
                curves.append(dict(session=record.name,cell=name,CS_cluster=int(cs[j]),Vm_cluster=int(vm[j]),
                    event_ms=event,time_ms=center,depolarization_SD=trace[k,j],power_session_variance=p[k,j]))
    # Speed tuning uses non-overlapping epochs, not correlated individual frames.
    epochs={'stationary':[],'locomotion':[]};dt=np.median(np.diff(time))
    size=max(1,int(round(cfg['state_epoch_ms']/dt)))
    for start in range(0,len(time)-size+1,size):
        idx=np.arange(start,start+size);v=speed[idx]
        if not np.all(allowed[idx]) or not np.all(np.isfinite(v)):continue
        state='stationary' if np.all(v<cfg['threshold_cm_s']) else ('locomotion' if np.all(v>=cfg['threshold_cm_s']) else None)
        if state is None:continue
        epochs[state].append(idx)
        for j,name in enumerate(names):
            rows.append(dict(session=record.name,cell=name,CS_cluster=int(cs[j]),Vm_cluster=int(vm[j]),
                state=state,epoch_start_ms=time[start],speed_cm_s=float(v.mean()),
                depolarization_SD=float(dep[idx,j].mean()),power_session_variance=float(power[idx,j].mean())))
    rng=np.random.default_rng(cfg['seed']);n=min(map(len,epochs.values()))
    if n>=cfg['min_state_epochs']:
        for state,seq in epochs.items():
            chosen=[seq[k] for k in sorted(rng.choice(len(seq),n,replace=False))]
            pairs+=_pair_rows(_corr_epochs(values,chosen,cfg['min_correlation_samples']),names,cs,vm,
                              record.name,state,'within_epoch_centered',n,n*size)
    native=detect_locomotion_onsets(record.behavior_time_ms,record.speed_cm_s,cfg['threshold_cm_s'],
        cfg['min_rest_s'],cfg['min_run_s'],cfg['onset_separation_ms']) if record.behavior_time_ms is not None and record.speed_cm_s is not None else []
    coverage.append(dict(session=record.name,locomotion_onsets=len(onsets),native_locomotion_onsets=len(native),
        stationary_epochs=len(epochs['stationary']),
        locomotion_epochs=len(epochs['locomotion']),matched_state_epochs=n,behavior_samples=int(np.isfinite(speed).sum())))
    # Equal-duration pre/post windows, same complete puff trials, no concatenation across sessions.
    events=_complete(record.puff_times_ms,time,[cfg['puff_baseline_ms'][0],cfg['puff_response_ms'][1]])
    trials={}
    width=cfg['puff_response_ms'][1]-cfg['puff_response_ms'][0]
    if not np.isclose(width,cfg['puff_baseline_ms'][1]-cfg['puff_baseline_ms'][0]):
        raise ValueError('Puff pre/post correlation windows must have equal duration')
    m=int(round(width/dt));relative=np.arange(m)*dt
    if m>=cfg['min_correlation_samples'] and len(events)>=3:
        for state,window in [('pre_puff',cfg['puff_baseline_ms']),('post_puff',cfg['puff_response_ms'])]:
            arr=np.asarray([np.column_stack([np.interp(e+window[0]+relative,time,values[:,j]) for j in range(len(names))]) for e in events])
            trials[state]=arr
            raw=arr-arr.mean(axis=1,keepdims=True)
            noise=arr-arr.mean(axis=0,keepdims=True);noise-=noise.mean(axis=1,keepdims=True)
            for kind,data in [('total',raw),('trial_mean_removed',noise)]:
                pairs+=_pair_rows(_correlation_matrix(data.reshape(-1,len(names))),names,cs,vm,record.name,
                                  state,kind,len(events),len(events)*m)
        quiet=[]
        for i,event in enumerate(events):
            idx=(time>=event+cfg['puff_baseline_ms'][0])&(time<event+cfg['puff_response_ms'][1])
            if np.any(idx) and np.all(np.isfinite(speed[idx])) and np.all(speed[idx]<cfg['threshold_cm_s']):quiet.append(i)
        if len(quiet)>=3:
            for state,arr in trials.items():
                arr=arr[quiet];raw=arr-arr.mean(axis=1,keepdims=True)
                noise=arr-arr.mean(axis=0,keepdims=True);noise-=noise.mean(axis=1,keepdims=True)
                for kind,data in [('stationary_total',raw),('stationary_trial_mean_removed',noise)]:
                    pairs+=_pair_rows(_correlation_matrix(data.reshape(-1,len(names))),names,cs,vm,
                        record.name,state,kind,len(quiet),len(quiet)*m)
    return rows,curves,pairs,coverage


def conditional_group_test(values, labels, nuisance, n_permutations=1999, seed=19021):
    """Partial group R²; neuron labels shuffled only within the other partition."""
    y=np.asarray(values,float);labels=np.asarray(labels);nuisance=np.asarray(nuisance)
    good=np.isfinite(y);y=y[good];labels=labels[good];nuisance=nuisance[good]
    def design(v):return (v[:,None]==np.unique(v)[None,1:]).astype(float)
    x0=np.column_stack([np.ones(len(y)),design(nuisance)])
    x=np.column_stack([x0,design(labels)])
    if len(y)<x.shape[1]+2 or np.linalg.matrix_rank(x)<x.shape[1] or np.unique(labels).size<2:
        return dict(status='not_identifiable_or_too_few_cells',partial_R2=np.nan,p=np.nan,n_cells=len(y))
    residual=y-x0@np.linalg.lstsq(x0,y,rcond=None)[0];den=float(residual@residual)
    def statistic(lab):
        xx=np.column_stack([x0,design(lab)]);r=y-xx@np.linalg.lstsq(xx,y,rcond=None)[0]
        return max(0.,1-float(r@r)/den) if den>1e-15 else 0.
    observed=statistic(labels);rng=np.random.default_rng(seed);null=[]
    for _ in range(n_permutations):
        lab=labels.copy()
        for group in np.unique(nuisance):
            idx=np.flatnonzero(nuisance==group);lab[idx]=rng.permutation(lab[idx])
        null.append(statistic(lab))
    if np.ptp(null)<1e-12:
        return dict(status='no_conditional_permutation_freedom',partial_R2=observed,p=np.nan,n_cells=len(y))
    return dict(status='exploratory_conditional_cell_permutation',partial_R2=observed,
                p=(1+np.sum(np.asarray(null)>=observed-1e-12))/(1+n_permutations),n_cells=len(y))


def _training_methods(settings,cfg):
    """Let behavioral checks follow notebook selectors unless explicitly overridden."""
    cs=cfg['cs_training_method'];vm=cfg['vm_training_method']
    if cs=='configured':
        primary=settings['microzone']['cs'].get('primary_model','configured')
        cs={'baseline_ward':'baseline','baseline_spectral':'baseline_only',
            'combined_spectral':'historical_combined'}.get(primary,settings['microzone']['cs']['method'])
        if cs=='combined':cs='historical_combined'
    if vm=='configured':vm=settings['microzone']['vm']['method']
    return cs,vm


def _heldout_labels(dataset,settings,cfg):
    if len(dataset.sessions)<4:raise ValueError('Need >=4 sessions for disjoint training/test sets')
    order=np.random.default_rng(cfg['seed']).permutation(len(dataset.sessions))
    n=max(2,min(len(order)-2,int(len(order)*cfg['train_fraction'])))
    train=sorted(order[:n]);test=sorted(order[n:]);d=replace(dataset,sessions=[dataset.sessions[i] for i in train])
    local=deepcopy(settings);cluster=local['microzone']['clustering'];cluster['bootstrap_replicates']=2
    cs_method,vm_method=_training_methods(local,cfg)
    if cs_method=='baseline':
        pack,configs=_pack(d,settings);_,parallel,_,cc=_cfg(settings)
        from .cs_parallel import _core
        ids=_core().eligible(pack,configs['baseline']);keep=np.arange(len(dataset.cell_names))
        fit=_fit(pack,configs['baseline'],ids,keep,cc,parallel['clusters']) if len(ids)>=2 else None
        if fit is None:raise ValueError('No valid training-only baseline CS partition; behavioral group tests skipped')
        cs_labels=np.asarray(fit['labels'])+1
    elif cs_method in {'historical_combined','baseline_only','puff_masked','puff_ignorant'}:
        sc=local['microzone']['cs'];sc['method']='combined' if cs_method=='historical_combined' else cs_method
        if sc['method']!='puff_ignorant' and not any(len(s.puff_times_ms) for s in d.sessions):
            if sc.get('eventless_method')!='puff_ignorant':raise ValueError('No puff timing for the configured CS baseline mask')
            sc['method']='puff_ignorant'
        evidence=_build_cs_evidence(d,sc,cluster)
        solution,_,_=_cluster_evidence(evidence,sc['method'],cluster['cs_clusters'],cluster,'CS',sc)
        cs_labels=np.asarray(solution['labels'])
    else:raise ValueError('Unknown CS training method; use configured, baseline_only, baseline or historical_combined')
    vc=local['microzone']['vm'];vc['method']=vm_method
    if not any(len(s.puff_times_ms) for s in d.sessions):vc['method']='puff_ignorant'
    evidence=_build_vm_evidence(d,local,vc,cluster)
    sol,_,_=_cluster_evidence(evidence,vc['method'],cluster['vm_clusters'],cluster,'Vm',vc)
    # Neither coordinates nor held-out puffs select labels.
    return cs_labels,np.asarray(sol['labels']),test


def summarize_state_pairs(pairs,cfg):
    """Same held-out sessions/pairs; uncertainty resamples sessions, never pairs."""
    if pairs.empty:return pd.DataFrame(),pd.DataFrame()
    summaries=[]
    for (session,state,kind),frame in pairs.groupby(['session','state','correlation_kind']):
        within=frame.loc[frame.within_Vm,'fisher_z'];between=frame.loc[~frame.within_Vm,'fisher_z']
        cross=frame.loc[~frame.within_CS,'fisher_z']
        summaries.append(dict(session=session,state=state,correlation_kind=kind,
            within_Vm_z=within.mean(),between_Vm_z=between.mean(),
            module_segregation_z=within.mean()-between.mean(),cross_CS_z=cross.mean()))
    summary=pd.DataFrame(summaries);contrasts=[];rng=np.random.default_rng(cfg['seed'])
    for before,after,kind in [('stationary','locomotion','within_epoch_centered'),
            ('pre_puff','post_puff','total'),('pre_puff','post_puff','trial_mean_removed'),
            ('pre_puff','post_puff','stationary_total'),('pre_puff','post_puff','stationary_trial_mean_removed')]:
        for metric in ['within_Vm_z','module_segregation_z','cross_CS_z']:
            pivot=summary[summary.correlation_kind==kind].pivot(index='session',columns='state',values=metric)
            if before not in pivot or after not in pivot:continue
            delta=(pivot[after]-pivot[before]).dropna().to_numpy();n=len(delta)
            if not n:continue
            draws=np.mean(rng.choice(delta,size=(cfg['bootstrap_replicates'],n)),axis=1)
            contrasts.append(dict(contrast=after+' minus '+before,correlation_kind=kind,metric=metric,
                mean_change=delta.mean(),n_sessions=n,CI_low=np.quantile(draws,.025) if n>=3 else np.nan,
                CI_high=np.quantile(draws,.975) if n>=3 else np.nan,
                inference='session bootstrap (conditional on fitted cells)' if n>=3 else 'descriptive; <3 held-out sessions'))
    return summary,pd.DataFrame(contrasts)


def run_behavioral_recording(result, cfg, output_dir):
    cfg=dict(DEFAULTS,**cfg);out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    dataset=result['dataset'];settings=result['settings'];names=dataset.cell_names
    cs,vm,test=_heldout_labels(dataset,settings,cfg)
    processed=_match_raw_sessions(dataset,settings)
    puff=[];peth=[];epochs=[];traces=[];pairs=[];coverage=[];onset_pairs=[];timing=[];descriptive=[]
    for i in test:
        r=dataset.sessions[i];a,b=cs_puff_tables(r,names,cs,vm,cfg);puff+=a;peth+=b
        a,b,c,d=vm_behavior_tables(r,processed[_normal_key(r.name)],names,cs,vm,cfg)
        epochs+=a;traces+=b;pairs+=c;coverage+=d
        onset_pairs+=onset_coupling_table(r,processed[_normal_key(r.name)],names,cs,vm,cfg)
        descriptive+=descriptive_movement_table(r,processed[_normal_key(r.name)],names,cs,vm,cfg)
        if r.behavior_time_ms is not None and r.speed_cm_s is not None:
            all_onsets=detect_locomotion_onsets(r.behavior_time_ms,r.speed_cm_s,cfg['threshold_cm_s'],
                cfg['min_rest_s'],cfg['min_run_s'],cfg['onset_separation_ms'])
            accepted,_,_=_motor_onsets(r,np.asarray(processed[_normal_key(r.name)]['analysis_vm_time_ms']),cfg)
            for onset in all_onsets:
                delta=onset-r.puff_times_ms
                timing.append(dict(session=r.name,onset_ms=onset,
                    nearest_puff_delta_ms=delta[np.argmin(abs(delta))] if len(delta) else np.nan,
                    included_puff_free_core=bool(np.any(np.isclose(accepted,onset)))))
    tables={k:pd.DataFrame(v) for k,v in dict(puff_trials=puff,CS_PETH=peth,Vm_epochs=epochs,
        Vm_onset=traces,Vm_state_pairs=pairs,Vm_onset_coupling=onset_pairs,
        Vm_onset_descriptive=descriptive,movement_puff_timing=timing,coverage=coverage).items()}
    tables['membership']=pd.DataFrame(dict(cell=names,CS_cluster=cs,Vm_cluster=vm))
    tables['CS_Vm_contingency']=pd.crosstab(tables['membership'].CS_cluster,
        tables['membership'].Vm_cluster).reset_index()
    if not tables['Vm_state_pairs'].empty:
        within=tables['Vm_state_pairs'].loc[tables['Vm_state_pairs'].within_Vm]
        tables['Vm_module_state_summary']=within.groupby(
            ['session','state','correlation_kind','Vm_i'],as_index=False).fisher_z.mean()
    state,contrasts=summarize_state_pairs(tables['Vm_state_pairs'],cfg)
    tables.update(state_summary=state,state_contrasts=contrasts)
    effects=[];p=tables['puff_trials'];v=tables['Vm_epochs']
    if not p.empty:
        # Equal-session weighting within each ROI, rather than letting long sessions dominate.
        session=p.groupby(['session','cell','CS_cluster','Vm_cluster'],as_index=False).mean(numeric_only=True)
        cells=session.groupby(['cell','CS_cluster','Vm_cluster'],as_index=False).mean(numeric_only=True)
        for target,other in [('CS','Vm'),('Vm','CS')]:
            for metric in ['probability_change','early_probability','late_probability','first_CS_latency_ms']:
                effects.append(dict(outcome='puff_'+metric,partition=target,controlled_partition=other,
                    **conditional_group_test(cells[metric],cells[target+'_cluster'],cells[other+'_cluster'],cfg['permutations'],cfg['seed'])))
        tables['puff_cell_summary']=cells
    if not v.empty:
        slopes=[]
        for (session,cell,csl,vml),frame in v.groupby(['session','cell','CS_cluster','Vm_cluster']):
            for metric in ['depolarization_SD','power_session_variance']:
                pivot=frame.groupby('state')[metric].mean()
                slopes.append(dict(session=session,cell=cell,CS_cluster=csl,Vm_cluster=vml,metric=metric,
                    locomotion_minus_rest=pivot.get('locomotion',np.nan)-pivot.get('stationary',np.nan),
                    speed_slope=linregress(frame.speed_cm_s,frame[metric]).slope if frame.speed_cm_s.nunique()>2 else np.nan))
        slopes=pd.DataFrame(slopes);tables['Vm_cell_effects']=slopes
        cells=slopes.groupby(['cell','CS_cluster','Vm_cluster','metric'],as_index=False).mean(numeric_only=True)
        for metric,frame in cells.groupby('metric'):
            for outcome in ['locomotion_minus_rest','speed_slope']:
                for target,other in [('Vm','CS'),('CS','Vm')]:
                    effects.append(dict(outcome='Vm_'+metric+'_'+outcome,partition=target,controlled_partition=other,
                        **conditional_group_test(frame[outcome],frame[target+'_cluster'],frame[other+'_cluster'],cfg['permutations'],cfg['seed'])))
    tables['conditional_tests']=pd.DataFrame(effects)
    if effects:tables['conditional_tests']['BH_q']=bh_fdr(tables['conditional_tests'].p.to_numpy())
    schemas=dict(conditional_tests=['outcome','partition','controlled_partition','status','partial_R2','p','n_cells','BH_q'],
        puff_trials=['session','cell','CS_cluster','Vm_cluster','event_ms','response_probability','baseline_probability',
                     'probability_change','first_CS_latency_ms','responded','early_probability','late_probability'],
        CS_PETH=['session','cell','CS_cluster','Vm_cluster','time_ms','CS_probability','CS_rate_hz','n_trials'],
        Vm_epochs=['session','cell','CS_cluster','Vm_cluster','state','epoch_start_ms','speed_cm_s','depolarization_SD','power_session_variance'],
        Vm_onset=['session','cell','CS_cluster','Vm_cluster','event_ms','time_ms','depolarization_SD','power_session_variance'],
        Vm_onset_descriptive=['session','cell','CS_cluster','Vm_cluster','event_ms','time_ms','depolarization_SD','power_session_variance','puff_independent_core'],
        Vm_state_pairs=['session','state','correlation_kind','cell_i','cell_j','within_Vm','within_CS','Vm_i','Vm_j','r','fisher_z','n_epochs','n_samples'],
        movement_puff_timing=['session','onset_ms','nearest_puff_delta_ms','included_puff_free_core'],
        state_summary=['session','state','correlation_kind','within_Vm_z','between_Vm_z','module_segregation_z','cross_CS_z'],
        state_contrasts=['contrast','correlation_kind','metric','mean_change','n_sessions','CI_low','CI_high','inference'],
        Vm_onset_coupling=['session','time_ms','window_ms','cell_i','cell_j','within_Vm','within_CS','fisher_z'])
    for name,columns in schemas.items():
        if tables[name].empty:tables[name]=pd.DataFrame(columns=columns)
    for name,frame in tables.items():frame.to_csv(out/(name+'.csv'),index=False)
    train=[r.name for i,r in enumerate(dataset.sessions) if i not in test]
    manifest=dict(settings=cfg,train_sessions=train,test_sessions=[dataset.sessions[i].name for i in test],
        note='Full-recording QC fixed first; labels/nulls fit on training sessions only. One split, not definitive replication.',
        Vm_units='Negative band-limited dF/F divided by session SD; NOT mV or tonic membrane potential.',
        power_units='Squared band-limited dF/F / session variance; not PSD.',
        Vm_band_hz=[settings['subthreshold']['highpass_cutoff_hz'],settings['subthreshold']['lowpass_cutoff_hz']])
    manifest['source_recording']=str(dataset.root)
    if 'summary' in result:
        manifest['full_recording_fit_quality']=result['summary'].to_dict('records')
    train_puffs=any(len(r.puff_times_ms) for i,r in enumerate(dataset.sessions) if i not in test)
    effective_cs,effective_vm=_training_methods(settings,cfg)
    manifest['vm_training_effective_method']=effective_vm if train_puffs else 'puff_ignorant'
    manifest['CS_training_evidence']=effective_cs if train_puffs else 'whole_recording_baseline_no_puff_events'
    manifest['source_NPZ']=[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
        for p in sorted(dataset.root.glob('spike_detection/*_analyzed.npz')) if not p.name.startswith('._')]
    (out/'split_and_settings.json').write_text(json.dumps(manifest,indent=2,default=str))
    from .microzone_movement import augment_movement_report
    from .microzone_puff import augment_puff_report
    report=augment_movement_report(dict(tables=tables,manifest=manifest,output_dir=out,dataset=dataset.name),
                                   dataset,settings,processed)
    return augment_puff_report(report,dataset,settings,processed)


@slide_plot
def plot_state_matrices(report, *, export_matrices=False):
    pairs=report['tables']['Vm_state_pairs'];member=report['tables']['membership']
    fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    order=member.sort_values(['Vm_cluster','CS_cluster','cell']).cell.tolist()
    conditions=[('stationary','within_epoch_centered'),('locomotion','within_epoch_centered'),
        ('post_puff','total'),('pre_puff','total'),('pre_puff','trial_mean_removed'),('post_puff','trial_mean_removed')]
    last=None
    for ax,(state,kind) in zip(axes.flat,conditions):
        matrix=pd.DataFrame(np.nan,index=order,columns=order)
        if not pairs.empty:
            subset=pairs[(pairs.state==state)&(pairs.correlation_kind==kind)]
            for (i,j),frame in subset.groupby(['cell_i','cell_j']):
                matrix.loc[i,j]=matrix.loc[j,i]=np.tanh(frame.fisher_z.mean())
        last=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r',interpolation='nearest')
        ax.set(title=state+' | '+kind,xticks=range(len(order)),yticks=range(len(order)),
               xticklabels=order,yticklabels=order)
        ax.tick_params(axis='x',labelrotation=90,labelsize=7);ax.tick_params(axis='y',labelsize=7)
        if export_matrices:
            out=Path(report['output_dir']);out.mkdir(parents=True,exist_ok=True)
            matrix.to_csv(out/(state+'_'+kind+'_Vm_matrix.csv'))
    fig.colorbar(last,ax=axes.ravel().tolist(),label='Vm Pearson r (session Fisher-z mean)',shrink=.65)
    fig.suptitle('Held-out state matrices — same frozen Vm/CS ordering; missing states stay blank')
    return fig


@slide_plot
def plot_puff_crossed_groups(report):
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    frame=report['tables'].get('puff_cell_summary',pd.DataFrame())
    if not frame.empty:
        for (cs,vm),group in frame.groupby(['CS_cluster','Vm_cluster']):
            for ax,metric in zip(axes,['probability_change','first_CS_latency_ms']):
                ax.scatter(cs+np.linspace(-.1,.1,len(group)),group[metric],s=55,
                    color=['#007A53','#68B98C','#B5D8A8'][(int(cs)-1)%3],
                    marker=['o','s','^','D'][(int(vm)-1)%4],label=f'CS {cs}, Vm {vm}')
        for ax in axes:
            ax.legend(frameon=False,fontsize=8);ax.set_xticks(sorted(frame.CS_cluster.unique()))
    axes[0].set(title='Puff response minus baseline',ylabel='Change in P(≥1 CS / 200 ms)',xlabel='Training-only CS group')
    axes[1].set(title='First-CS latency, responders only',ylabel='Latency (ms); nonresponse = missing',xlabel='Training-only CS group')
    return fig


@slide_plot
def plot_movement_crossed_groups(report):
    member=report['tables']['membership'];groups=sorted(member.Vm_cluster.unique())
    fig,axes=plt.subplots(2,len(groups),figsize=(6*len(groups),7),squeeze=False,layout='constrained')
    traces=report['tables']['Vm_onset']
    for column,group in enumerate(groups):
        for row,metric in enumerate(['depolarization_SD','power_session_variance']):
            ax=axes[row,column]
            if not traces.empty:
                data=traces[traces.Vm_cluster==group]
                for cs,frame in data.groupby('CS_cluster'):
                    curve=frame.groupby(['session','cell','time_ms'])[metric].mean().groupby('time_ms').mean()
                    ax.plot(curve.index,curve,label=f'CS {cs}')
                ax.legend(frameon=False)
            ax.axvline(0,c='k',ls='--');ax.set(title=f'Vm {group}: split by CS identity',
                xlabel='Time from locomotion onset (ms)',ylabel=metric)
    fig.suptitle('Held-out cross-microband recruitment (missing combinations are not invented)')
    return fig


@slide_plot
def plot_onset_coupling(report):
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    table=report['tables'].get('Vm_onset_coupling',pd.DataFrame())
    if not table.empty:
        within=table[table.within_Vm]
        for group,frame in within.groupby('Vm_i'):
            curve=frame.groupby(['session','time_ms']).fisher_z.mean().groupby('time_ms').mean()
            axes[0].plot(curve.index,curve,label=f'Vm {group}')
        for same,frame in table.groupby('within_CS'):
            curve=frame.groupby(['session','time_ms']).fisher_z.mean().groupby('time_ms').mean()
            axes[1].plot(curve.index,curve,label='within CS group' if same else 'across CS groups')
        for ax in axes:ax.legend(frameon=False)
    for ax,title in zip(axes,['Intra-module Vm coupling','Vm coupling within/across CS groups']):
        ax.axvline(0,c='k',ls='--');ax.set(title=title,xlabel='Time from locomotion onset (ms)',ylabel='Mean Fisher z')
    scope='all movements, including puff-associated' if report['manifest']['settings'].get('include_puff_evoked_movement',False) else 'puff-free movements'
    fig.suptitle('Held-out onset coupling | '+scope+'\nLocal 200-ms windows; total coupling, not trial-mean-removed',fontsize=12)
    return fig


@slide_plot
def plot_behavior_coverage(report):
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    timing=report['tables'].get('movement_puff_timing',pd.DataFrame())
    if not timing.empty:
        for included,frame in timing.groupby('included_puff_free_core'):
            values=frame.nearest_puff_delta_ms.dropna()
            if len(values):axes[0].hist(values,bins=np.arange(-1200,1250,100),alpha=.65,
                label='Puff-independent core' if included else 'Excluded: overlap/edge/coverage')
        if timing.nearest_puff_delta_ms.notna().any():axes[0].legend(frameon=False,fontsize=9)
        else:axes[0].text(.5,.5,'No puff events for timing comparison',transform=axes[0].transAxes,ha='center')
    axes[0].set(title='Can sensory and movement timing be separated?',
        xlabel='Movement onset minus nearest puff (ms)',ylabel='Onsets')
    coverage=report['tables']['coverage']
    if not coverage.empty:
        for i,col in enumerate(['native_locomotion_onsets','locomotion_onsets','stationary_epochs','locomotion_epochs']):
            axes[1].bar(i,coverage[col].sum())
        axes[1].set_xticks(range(4),['All onsets','Puff-free\nonsets','Quiet\n0.5-s epochs','Running\n0.5-s epochs'])
    axes[1].set(title='Held-out behavior coverage',ylabel='Count (not independent animals)')
    return fig


@slide_plot
def plot_movement_descriptive(report):
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    frame=report['tables'].get('Vm_onset_descriptive',pd.DataFrame())
    for ax,metric in zip(axes,['depolarization_SD','power_session_variance']):
        if not frame.empty:
            for group,data in frame.groupby('Vm_cluster'):
                curve=data.groupby(['session','cell','time_ms'])[metric].mean().groupby(['session','time_ms']).mean().groupby('time_ms').agg(['mean','sem'])
                color=['#1F4E79','#56A0D3','#9BBFE0'][(int(group)-1)%3]
                ax.plot(curve.index,curve['mean'],label=f'Vm {group}',color=color)
                ax.fill_between(curve.index,curve['mean']-curve['sem'],curve['mean']+curve['sem'],alpha=.15,color=color)
            ax.legend(frameon=False)
        ax.axvline(0,c='k',ls='--');ax.set(xlabel='Time from locomotion onset (ms)',ylabel=metric)
    title=('ALL held-out no-puff control onsets — observational locomotion associations' if
        report['manifest']['settings'].get('known_no_puff_control',False) else
        'ALL held-out onsets — mixed puff/movement response; descriptive, NOT a motor-specific effect')
    fig.suptitle(title,fontsize=12)
    return fig


@slide_plot
def plot_behavioral_recording(report):
    t=report['tables'];fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    ax=axes[0,0];p=t['CS_PETH']
    if not p.empty:
        for group,frame in p.groupby('CS_cluster'):
            curve=frame.groupby(['session','time_ms']).CS_probability.mean().groupby('time_ms').agg(['mean','sem'])
            color=['#007A53','#68B98C','#B5D8A8'][(int(group)-1)%3]
            ax.plot(curve.index,curve['mean'],label=f'CS {group}',color=color)
            ax.fill_between(curve.index,curve['mean']-curve['sem'],curve['mean']+curve['sem'],color=color,alpha=.15)
        ax.legend(frameon=False)
    width=report['manifest']['settings']['puff_bin_ms']
    ax.set(title='Held-out puff CS probability',xlabel='Time from puff (ms)',ylabel=f'P(≥1 CS / {width:g}-ms bin)')
    ax.set_xlim(*report['manifest']['settings']['puff_peth_ms'])
    ax.axvline(0,c='k',ls='--')
    if p.empty:ax.text(.5,.5,'No matched complete puff trials',transform=ax.transAxes,ha='center')
    for ax,metric,title in [(axes[0,1],'depolarization_SD','Movement-onset Vm'),
                            (axes[0,2],'power_session_variance','Movement-onset Vm power')]:
        v=t['Vm_onset']
        if not v.empty:
            # First average trials, then cells, then sessions.
            v=v.groupby(['session','cell','Vm_cluster','time_ms'],as_index=False)[metric].mean()
            v=v.groupby(['session','Vm_cluster','time_ms'],as_index=False)[metric].mean()
            for group,frame in v.groupby('Vm_cluster'):
                m=frame.groupby('time_ms')[metric].agg(['mean','sem'])
                color=['#1F4E79','#56A0D3','#9BBFE0'][(int(group)-1)%3]
                ax.plot(m.index,m['mean'],label=f'Vm {group}',color=color)
                ax.fill_between(m.index,m['mean']-m['sem'],m['mean']+m['sem'],alpha=.15,color=color)
            ax.legend(frameon=False)
        n_onsets=len(t['Vm_onset'][['session','event_ms']].drop_duplicates()) if not t['Vm_onset'].empty else 0
        scope='all' if report['manifest']['settings'].get('include_puff_evoked_movement',False) else 'puff-free'
        ax.set(title=title+f' | {n_onsets} {scope} onsets',xlabel='Time from movement onset (ms)',ylabel=metric);ax.axvline(0,c='k',ls='--')
        if v.empty:ax.text(.5,.5,'No eligible onsets',transform=ax.transAxes,ha='center',fontsize=11)
    v=t['Vm_epochs'];ax=axes[1,0]
    if not v.empty:
        v=v.copy();edges=report['manifest']['settings'].get('speed_bin_edges_cm_s',DEFAULTS['speed_bin_edges_cm_s'])
        v['speed_bin']=np.digitize(v.speed_cm_s,edges[1:-1])
        for group,frame in v.groupby('Vm_cluster'):
            m=frame.groupby(['session','speed_bin'])[['power_session_variance','speed_cm_s']].mean().groupby('speed_bin').mean()
            color=['#1F4E79','#56A0D3','#9BBFE0'][(int(group)-1)%3]
            ax.plot(m.speed_cm_s,m.power_session_variance,'o-',label=f'Vm {group}',color=color)
        ax.legend(frameon=False)
    ax.set(title='Puff-excluded speed tuning',xlabel='Speed (cm/s)',ylabel='Band-limited normalized power')
    for ax,metric,title in [(axes[1,1],'module_segregation_z','Vm module segregation'),
                            (axes[1,2],'cross_CS_z','Cross-CS-group Vm coupling')]:
        state=t['state_summary']
        if not state.empty:
            state_order=['stationary','locomotion','pre_puff','post_puff']
            labels={'stationary':'Quiet','locomotion':'Running','pre_puff':'Pre-puff','post_puff':'Post-puff'}
            for kind,frame in state.groupby('correlation_kind'):
                m=frame.groupby('state')[metric].mean()
                order=[s for s in state_order if s in m.index]
                ax.plot([state_order.index(s) for s in order],m.reindex(order),'o-',label=kind.replace('_',' '))
            visible=[s for s in state_order if s in set(state.state)]
            ax.set_xticks([state_order.index(s) for s in visible],[labels[s] for s in visible])
            ax.tick_params(axis='x',labelrotation=35);ax.legend(frameon=False,fontsize=9)
        ax.set(title=title,ylabel='Fisher z (r)')
    fig.suptitle(f"{report['dataset']} — disjoint-session behavioral checks (exploratory)",fontsize=14)
    return fig


def export_behavioral_figures(report):
    from .microzone_movement import plot_movement_stratified
    from .microzone_puff import plot_puff_stratified
    out=Path(report['output_dir']);out.mkdir(parents=True,exist_ok=True)
    for stem,plot in [('behavioral_double_dissociation',plot_behavioral_recording),
                      ('Vm_state_correlation_matrices',plot_state_matrices),
                      ('CS_puff_by_CS_and_Vm',plot_puff_crossed_groups),
                      ('Vm_movement_by_CS_and_Vm',plot_movement_crossed_groups),
                      ('Vm_locomotion_onset_coupling',plot_onset_coupling),
                      ('Behavior_timing_and_coverage',plot_behavior_coverage),
                      ('Vm_ALL_onsets_descriptive_confounded',plot_movement_descriptive),
                      ('CS_Vm_movement_all_and_puff_stratified',plot_movement_stratified),
                      ('CS_Vm_puff_all_and_movement_stratified',plot_puff_stratified)]:
        figure=plot(report,export_matrices=True) if plot is plot_state_matrices else plot(report)
        with plt.rc_context({'svg.fonttype':'none'}):
            for ext in ['png','svg']:figure.savefig(out/(stem+'.'+ext),dpi=160)
        plt.close(figure)


def summarize_behavioral_exploration(banks,output_dir):
    """Include both fitted-model explorations in the multiple-test audit."""
    frames=[];coverage=[];seen=set()
    for method,bank in banks.items():
        for name,report in bank['reports'].items():
            manifest=report['manifest']
            signature=(str(manifest.get('source_recording',name)),
                tuple(manifest.get('train_sessions',[])),tuple(manifest.get('test_sessions',[])),
                json.dumps(manifest.get('settings',{}),sort_keys=True,default=str))
            if signature in seen:continue
            seen.add(signature)
            tests=report['tables']['conditional_tests']
            if not tests.empty:frames.append(tests.assign(dataset=name,CS_model=method))
            c=report['tables']['coverage']
            coverage.append(dict(dataset=name,CS_model=method,n_test_sessions=len(c),
                n_cells=len(report['tables']['membership']),native_onsets=int(c.native_locomotion_onsets.sum()),
                puff_free_onsets=int(c.locomotion_onsets.sum()),quiet_epochs=int(c.stationary_epochs.sum()),
                running_epochs=int(c.locomotion_epochs.sum()),matched_epochs=int(c.matched_state_epochs.sum())))
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    tests=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    if not tests.empty:tests['exploration_BH_q']=bh_fdr(tests.p.to_numpy())
    counts=pd.DataFrame(coverage);tests.to_csv(out/'all_behavioral_tests.csv',index=False)
    counts.to_csv(out/'behavior_coverage_summary.csv',index=False)
    return dict(tests=tests,coverage=counts)


def run_behavioral_bank(bank, cfg, output_dir):
    out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True);reports={};status=[]
    for name,result in bank['results'].items():
        print('Behavioral holdout:',name,flush=True)
        try:
            report=run_behavioral_recording(result,cfg,out/name);reports[name]=report
            export_behavioral_figures(report)
            coverage=report['tables']['coverage']
            total=int(coverage.behavior_samples.sum()) if not coverage.empty else 0
            status.append(dict(dataset=name,status='complete' if total else 'complete_no_matched_behavior',
                n_test_sessions=len(report['manifest']['test_sessions']),behavior_samples=total,
                puff_free_onsets=int(coverage.locomotion_onsets.sum()) if total else 0,
                reason='' if total else 'Dependent behavioral tests unavailable; no events or speed fabricated'))
        except (ValueError,RuntimeError) as exc:
            status.append(dict(dataset=name,status='skipped',reason=str(exc)))
        pd.DataFrame(status).to_csv(out/'status.csv',index=False)
    tests=[r['tables']['conditional_tests'].assign(dataset=name) for name,r in reports.items()
           if not r['tables']['conditional_tests'].empty]
    if tests:
        all_tests=pd.concat(tests,ignore_index=True)
        all_tests['bank_BH_q']=bh_fdr(all_tests.p.to_numpy())
        all_tests.to_csv(out/'conditional_tests_bank.csv',index=False)
    return dict(reports=reports,status=pd.DataFrame(status),output_dir=out)
