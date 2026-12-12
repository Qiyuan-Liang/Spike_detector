"""All-movement onset checks with frozen, training-only CS/Vm group labels.

Puff association is a timing label, not evidence that the puff caused movement.
Puff-free controls and speed/state analyses remain available separately.
"""

from .slide_style import slide_plot
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from spike_analysis.plotting import style_xy_axes


def movement_catalog(record, time, cfg):
    from .microzone_behavior import _complete, _motor_onsets
    from spike_analysis.events import detect_locomotion_onsets
    columns=['session','event_ms','movement_class','preceding_puff_latency_ms',
             'nearest_puff_delta_ms','puff_independent_core']
    if record.behavior_time_ms is None or record.speed_cm_s is None:
        return pd.DataFrame(columns=columns)
    events=detect_locomotion_onsets(record.behavior_time_ms,record.speed_cm_s,
        cfg['threshold_cm_s'],cfg['min_rest_s'],cfg['min_run_s'],cfg['onset_separation_ms'])
    events=_complete(events,time,cfg['locomotion_window_ms'])
    clean,_,_=_motor_onsets(record,time,cfg)
    lo,hi=cfg.get('movement_puff_association_ms',[0.,500.]);rows=[]
    for event in events:
        delta=event-np.asarray(record.puff_times_ms)
        preceding=delta[delta>=0]
        latency=float(preceding.min()) if len(preceding) else np.nan
        independent=bool(np.any(np.isclose(clean,event)))
        associated=bool(np.any((delta>=lo)&(delta<hi)))
        kind='puff-associated' if associated else ('puff-free' if independent else 'other overlap')
        rows.append(dict(session=record.name,event_ms=event,movement_class=kind,
            preceding_puff_latency_ms=latency,
            nearest_puff_delta_ms=float(delta[np.argmin(abs(delta))]) if len(delta) else np.nan,
            puff_independent_core=independent))
    return pd.DataFrame(rows,columns=columns)


def cs_movement_tables(record,names,cs,vm,catalog,cfg):
    """50-ms unsmoothed CS counts/second and probability, plus trial responses."""
    trials=[];curves=[]
    if catalog.empty:return trials,curves
    width=cfg['trace_bin_ms'];window=cfg['locomotion_window_ms']
    edges=np.arange(window[0],window[1]+width/2,width)
    centers=(edges[:-1]+edges[1:])/2
    baseline=cfg['locomotion_baseline_ms'];response=cfg['locomotion_response_ms']
    for j,name in enumerate(names):
        base=dict(session=record.name,cell=name,CS_cluster=int(cs[j]),Vm_cluster=int(vm[j]))
        trains=np.asarray(record.spike_times_cs[j])
        for event in catalog.itertuples():
            rel=trains-event.event_ms
            pre=np.sum((rel>=baseline[0])&(rel<baseline[1]))
            post=np.sum((rel>=response[0])&(rel<response[1]))
            trials.append(dict(base,event_ms=event.event_ms,movement_class=event.movement_class,
                baseline_rate_hz=pre*1000/(baseline[1]-baseline[0]),
                response_rate_hz=post*1000/(response[1]-response[0]),
                rate_change_hz=post*1000/(response[1]-response[0])-pre*1000/(baseline[1]-baseline[0]),
                response_probability=float(post>0)))
        selections=[('all movements',catalog)]+list(catalog.groupby('movement_class'))
        for kind,events in selections:
            counts=np.asarray([np.histogram(trains-e,edges)[0] for e in events.event_ms])
            for k,center in enumerate(centers):
                curves.append(dict(base,movement_class=kind,time_ms=center,
                    CS_rate_hz=float(counts[:,k].mean()*1000/width),
                    CS_probability=float((counts[:,k]>0).mean()),n_trials=len(events)))
    return trials,curves


def augment_movement_report(report,dataset,settings,processed=None):
    """Refresh onset tables using exactly the existing train/held-out split and labels.

    No clustering refit or re-selection using behavioral outcomes is performed.
    """
    from .microzone_behavior import (DEFAULTS,descriptive_movement_table,_corr_epochs,_pair_rows)
    from .microzone import _match_raw_sessions
    from microzone.tools.benchmark import _normal_key
    cfg=dict(DEFAULTS,**report['manifest']['settings'])
    cfg.setdefault('include_puff_evoked_movement',True)
    cfg.setdefault('movement_puff_association_ms',[0.,500.])
    member=report['tables']['membership'].set_index('cell').reindex(dataset.cell_names)
    cs=member.CS_cluster.to_numpy();vm=member.Vm_cluster.to_numpy();names=dataset.cell_names
    processed=processed if processed is not None else _match_raw_sessions(dataset,settings)
    catalogs=[];traces=[];trials=[];peth=[];pairs=[]
    for record in dataset.sessions:
        if record.name not in report['manifest']['test_sessions']:continue
        raw=processed[_normal_key(record.name)]
        time=np.asarray(raw['analysis_vm_time_ms']);values=np.asarray(raw['analysis_vm'])
        catalog=movement_catalog(record,time,cfg);catalogs.append(catalog)
        if catalog.empty:continue
        trace=pd.DataFrame(descriptive_movement_table(record,raw,names,cs,vm,cfg))
        if not trace.empty:
            trace=trace.drop(columns='puff_independent_core').merge(catalog,on=['session','event_ms'],validate='many_to_one')
            traces.append(trace)
        a,b=cs_movement_tables(record,names,cs,vm,catalog,cfg);trials+=a;peth+=b
        # Total within-event-centered coupling. Shared evoked waveforms can
        # contribute; this is explicitly not trial-mean-removed noise coupling.
        half=cfg['onset_correlation_window_ms']/2
        for kind,events in [('all movements',catalog)]+list(catalog.groupby('movement_class')):
            if len(events)<3:continue
            for center in np.arange(cfg['locomotion_window_ms'][0]+half,
                                   cfg['locomotion_window_ms'][1]-half+.1,cfg['trace_bin_ms']):
                epochs=[np.flatnonzero((time>=e+center-half)&(time<e+center+half)) for e in events.event_ms]
                mat=_corr_epochs(values,epochs,cfg['min_correlation_samples'])
                here=_pair_rows(mat,names,cs,vm,record.name,'locomotion_onset',
                    'within_epoch_centered_total',len(epochs),sum(map(len,epochs)))
                pairs.extend(dict(row,time_ms=center,window_ms=2*half,movement_class=kind) for row in here)
    tables=report['tables']
    tables.setdefault('Vm_onset_puff_free',tables.get('Vm_onset',pd.DataFrame()).copy())
    tables.setdefault('Vm_onset_coupling_puff_free',tables.get('Vm_onset_coupling',pd.DataFrame()).copy())
    nonempty=[frame for frame in catalogs if not frame.empty]
    tables['movement_catalog']=pd.concat(nonempty,ignore_index=True) if nonempty else (
        catalogs[0].copy() if catalogs else pd.DataFrame())
    tables['Vm_onset_all']=pd.concat(traces,ignore_index=True) if traces else pd.DataFrame()
    tables['CS_movement_trials']=pd.DataFrame(trials)
    tables['CS_movement_PETH']=pd.DataFrame(peth)
    tables['Vm_onset_coupling_stratified']=pd.DataFrame(pairs)
    tables['Vm_onset_descriptive']=tables['Vm_onset_all']
    if cfg['include_puff_evoked_movement']:
        tables['Vm_onset']=tables['Vm_onset_all']
        tables['Vm_onset_coupling']=tables['Vm_onset_coupling_stratified']
        if not tables['Vm_onset_coupling'].empty:
            tables['Vm_onset_coupling']=tables['Vm_onset_coupling'].query("movement_class == 'all movements'").copy()
    else:
        tables['Vm_onset']=tables['Vm_onset_puff_free']
        tables['Vm_onset_coupling']=tables['Vm_onset_coupling_puff_free']
    report['manifest']['settings']=cfg
    report['manifest']['movement_interpretation']=(
        'Main onset view includes puff-associated movements. Association = movement 0–500 ms after puff '
        '(configurable; temporal association, not causal attribution). Puff-free controls retained. '
        'Coupling is total, not trial-mean-removed; shared sensory responses can contribute.')
    out=Path(report['output_dir']);out.mkdir(parents=True,exist_ok=True)
    for name in ['movement_catalog','Vm_onset_all','Vm_onset_puff_free','Vm_onset_coupling_puff_free',
                 'Vm_onset','Vm_onset_descriptive','CS_movement_trials','CS_movement_PETH',
                 'Vm_onset_coupling','Vm_onset_coupling_stratified']:
        tables[name].to_csv(out/(name+'.csv'),index=False)
    (out/'split_and_settings.json').write_text(json.dumps(report['manifest'],indent=2,default=str))
    return report


@slide_plot
def plot_movement_stratified(report,*,quantity=None,movement_class=None):
    """Separate CS and Vm scales; identical event-time axes for each stratum."""
    t=report['tables'];catalog=t.get('movement_catalog',pd.DataFrame())
    classes=['all movements','puff-associated','puff-free'] if movement_class is None else [movement_class]
    specs=[('CS_movement_PETH','CS_rate_hz','CS','CS rate (Hz)'),
        ('Vm_onset_all','depolarization_SD','Vm','Vm depolarization (session SD)'),
        ('Vm_onset_all','power_session_variance','Vm','Vm power / session variance')]
    if quantity is not None:
        specs=[row for row in specs if row[1]==quantity]
        if not specs:raise ValueError('Unknown movement-response quantity')
    fig,axes=plt.subplots(len(specs),len(classes),figsize=(6.1*len(classes),4.3*len(specs)+.8),layout='constrained',squeeze=False)
    cfg=report['manifest']['settings']
    for column,kind in enumerate(classes):
        events=catalog if kind=='all movements' else catalog[catalog.movement_class==kind] if not catalog.empty else catalog
        for row,(key,metric,partition,label) in enumerate(specs):
            ax=axes[row,column];frame=t.get(key,pd.DataFrame())
            if not frame.empty and (partition=='CS' or kind!='all movements'):
                frame=frame[frame.movement_class==kind]
            if not frame.empty:
                first=frame.groupby(['session','cell',partition+'_cluster','time_ms'],as_index=False)[metric].mean()
                session=first.groupby(['session',partition+'_cluster','time_ms'],as_index=False)[metric].mean()
                colors=['#007A53','#68B98C','#B5D8A8'] if partition=='CS' else ['#1F4E79','#56A0D3','#9BBFE0']
                for group,data in session.groupby(partition+'_cluster'):
                    curve=data.groupby('time_ms')[metric].agg(['mean','sem']);color=colors[(int(group)-1)%3]
                    ax.plot(curve.index,curve['mean'],c=color,label=f'{partition} {group}')
                    ax.fill_between(curve.index,curve['mean']-curve['sem'],curve['mean']+curve['sem'],color=color,alpha=.15)
                ax.legend(frameon=False)
            else:ax.text(.5,.5,'No complete onsets',transform=ax.transAxes,ha='center')
            ax.axvline(0,c='k',ls='--',lw=1)
            ax.set(xlim=cfg['locomotion_window_ms'],xlabel='Time from movement onset (ms)',ylabel=label)
            # White plotting styles can hide marks while keeping tick numbers.
            style_xy_axes(ax)
            ax.tick_params(axis='both',which='major',direction='out',length=4,width=1,
                bottom=True,left=True,top=False,right=False,labelbottom=True,labelleft=True)
            if row==0:ax.set_title(f'{kind} | {len(events)} onsets')
    fig.suptitle('Held-out movement responses | puff-associated events INCLUDED\n'
        '50-ms bins, no CS smoothing; mean ± SEM across sessions; timing association is not motor causation',fontsize=13)
    if quantity is not None and movement_class is not None:
        signal='CS' if quantity=='CS_rate_hz' else 'Vm'
        fig.suptitle(f'Movement-onset {signal} | puff-associated events included')
        fig.supxlabel('50-ms bins; held-out session mean ± SEM. Timing association is not causation.',fontsize=11)
    return fig
