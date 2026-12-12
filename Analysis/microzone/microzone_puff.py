"""Puff-aligned CS/Vm readouts, with frozen training labels and movement strata.

The movement strata describe event timing; they do not estimate causal motor or
sensory effects. 'No new onset' is not the same as a stationary mouse.
"""

from .slide_style import slide_plot
from pathlib import Path
from html import escape
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def experiment_day_label(report):
    root=report['manifest'].get('source_recording',report['dataset'])
    match=re.search(r'(20\d{6})_(B\d+)',root)
    if match:
        date,mouse=match.groups()
        return f'{date[:4]}-{date[4:6]}-{date[6:]} | {mouse}'
    return report['dataset']


def puff_catalog(record,time,cfg):
    from .microzone_behavior import _complete,_behavior_at
    from spike_analysis.events import detect_locomotion_onsets
    columns=['session','event_ms','puff_class','movement_onsets_after_puff',
             'first_movement_latency_ms','behavior_association_coverage']
    lo,hi=cfg['puff_movement_association_ms']
    window=cfg['puff_display_window_ms']
    events=_complete(record.puff_times_ms,time,window)
    bt=record.behavior_time_ms;speed=record.speed_cm_s
    onsets=detect_locomotion_onsets(bt,speed,cfg['threshold_cm_s'],cfg['min_rest_s'],
        cfg['min_run_s'],cfg['onset_separation_ms']) if bt is not None and speed is not None else np.array([])
    rows=[]
    for event in events:
        relative=onsets-event;after=relative[(relative>=lo)&(relative<hi)]
        # To label an ABSENCE of a detected onset, check native behavior coverage
        # needed for the detector's rest and sustained-run checks, including gaps.
        probe=np.arange(event+min(0.,lo)-cfg['min_rest_s']*1000,
            event+hi+cfg['min_run_s']*1000+1.,10.)
        covered=bool(np.all(np.isfinite(_behavior_at(probe,bt,speed,cfg['max_behavior_gap_ms']))))
        kind='followed by movement' if len(after) else ('no new movement onset' if covered else 'behavior unknown')
        rows.append(dict(session=record.name,event_ms=float(event),puff_class=kind,
            movement_onsets_after_puff=len(after),first_movement_latency_ms=float(after.min()) if len(after) else np.nan,
            behavior_association_coverage=covered))
    return pd.DataFrame(rows,columns=columns)


def puff_response_tables(record,processed,names,cs,vm,catalog,cfg):
    from .microzone_behavior import _bin_trace
    cs_rows=[];vm_rows=[]
    if catalog.empty:return cs_rows,vm_rows
    time=np.asarray(processed['analysis_vm_time_ms']);values=np.asarray(processed['analysis_vm'])
    width=cfg['puff_bin_ms'];window=cfg['puff_display_window_ms']
    edges=np.arange(window[0],window[1]+width/2,width);centers=(edges[:-1]+edges[1:])/2
    baseline=cfg['puff_display_baseline_ms']
    base_bins=(centers>=baseline[0])&(centers<baseline[1])
    scale=np.std(values,axis=0);scale=np.where(scale>1e-12,scale,np.nan)
    for event in catalog.itertuples():
        dep=_bin_trace(time,-values/scale,event.event_ms,edges)
        dep-=np.nanmean(dep[base_bins],axis=0)
        power=_bin_trace(time,(values/scale)**2,event.event_ms,edges)
        for j,name in enumerate(names):
            base=dict(session=record.name,cell=name,CS_cluster=int(cs[j]),Vm_cluster=int(vm[j]),
                      event_ms=event.event_ms,puff_class=event.puff_class)
            vm_rows.extend(dict(base,time_ms=center,depolarization_SD=dep[k,j],
                power_session_variance=power[k,j]) for k,center in enumerate(centers))
    for kind,events in [('all puffs',catalog)]+list(catalog.groupby('puff_class')):
        for j,name in enumerate(names):
            counts=np.asarray([np.histogram(np.asarray(record.spike_times_cs[j])-e,edges)[0] for e in events.event_ms])
            base=dict(session=record.name,cell=name,CS_cluster=int(cs[j]),Vm_cluster=int(vm[j]),puff_class=kind)
            cs_rows.extend(dict(base,time_ms=center,CS_rate_hz=float(counts[:,k].mean()*1000/width),
                CS_probability=float((counts[:,k]>0).mean()),n_trials=len(events)) for k,center in enumerate(centers))
    return cs_rows,vm_rows


def augment_puff_report(report,dataset,settings,processed=None):
    """Add comparable full-window puff curves; do not refit labels or change tests."""
    from .microzone_behavior import DEFAULTS
    from .microzone import _match_raw_sessions
    from microzone.tools.benchmark import _normal_key
    cfg=dict(DEFAULTS,**report['manifest']['settings'])
    cfg.setdefault('puff_display_window_ms',[-1000.,1500.])
    cfg.setdefault('puff_display_baseline_ms',[-600.,-100.])
    cfg.setdefault('puff_movement_association_ms',[0.,500.])
    for key in ['puff_display_window_ms','puff_display_baseline_ms','puff_movement_association_ms']:
        if len(cfg[key])!=2 or not np.isfinite(cfg[key]).all() or cfg[key][1]<=cfg[key][0]:
            raise ValueError(f'{key} requires two finite increasing limits')
    if not (cfg['puff_display_window_ms'][0]<=cfg['puff_display_baseline_ms'][0]<
            cfg['puff_display_baseline_ms'][1]<=cfg['puff_display_window_ms'][1]):
        raise ValueError('Puff display baseline must lie inside display window')
    member=report['tables']['membership'].set_index('cell').reindex(dataset.cell_names)
    cs=member.CS_cluster.to_numpy();vm=member.Vm_cluster.to_numpy()
    processed=processed if processed is not None else _match_raw_sessions(dataset,settings)
    catalogs=[];cs_curves=[];vm_curves=[]
    for record in dataset.sessions:
        if record.name not in report['manifest']['test_sessions']:continue
        raw=processed[_normal_key(record.name)]
        # Use the same complete events for CS and Vm in the three-row figure.
        time=np.asarray(raw['analysis_vm_time_ms'])
        bounds=np.array([max(time[0],record.time_ms[0]),min(time[-1],record.time_ms[-1])])
        catalog=puff_catalog(record,bounds,cfg)
        if not catalog.empty:catalogs.append(catalog)
        a,b=puff_response_tables(record,raw,dataset.cell_names,cs,vm,catalog,cfg)
        cs_curves+=a;vm_curves+=b
    tables=report['tables']
    tables['puff_onset_catalog']=pd.concat(catalogs,ignore_index=True) if catalogs else pd.DataFrame(
        columns=['session','event_ms','puff_class','movement_onsets_after_puff',
                 'first_movement_latency_ms','behavior_association_coverage'])
    tables['CS_puff_stratified_PETH']=pd.DataFrame(cs_curves)
    tables['Vm_puff_onset']=pd.DataFrame(vm_curves)
    report['manifest']['settings']=cfg
    lo,hi=cfg['puff_movement_association_ms']
    report['manifest']['puff_display_interpretation']=(
        f'All complete held-out puffs; same events for CS/Vm. Movement stratum = detected onset '
        f'{lo:g} to {hi:g} ms after puff. No new onset does not imply stationary. Missing behavior '
        'remains unknown and is included only in all-puff curves. 50-ms unsmoothed display bins '
        'by default; existing probability/latency tests and labels are unchanged. Power is a '
        'squared band-limited fluorescence proxy, not PSD or a direct membrane-voltage measure.')
    out=Path(report['output_dir']);out.mkdir(parents=True,exist_ok=True)
    for name in ['puff_onset_catalog','CS_puff_stratified_PETH','Vm_puff_onset']:
        tables[name].to_csv(out/(name+'.csv'),index=False)
    (out/'split_and_settings.json').write_text(json.dumps(report['manifest'],indent=2,default=str))
    return report


@slide_plot
def plot_puff_stratified(report,*,quantity=None,puff_class=None):
    """Puff curves with the movement-followed column hidden at user request."""
    t=report['tables'];cfg=report['manifest']['settings'];catalog=t.get('puff_onset_catalog',pd.DataFrame())
    kinds=['all puffs','no new movement onset'] if puff_class is None else [puff_class]
    specs=[('CS_puff_stratified_PETH','CS_rate_hz','CS','CS rate (Hz)'),
        ('Vm_puff_onset','depolarization_SD','Vm','Vm depolarization (session SD)'),
        ('Vm_puff_onset','power_session_variance','Vm','Vm power / session variance')]
    if quantity is not None:
        specs=[row for row in specs if row[1]==quantity]
        if not specs:raise ValueError('Unknown puff-response quantity')
    fig,axes=plt.subplots(len(specs),len(kinds),figsize=(6.2*len(kinds),4.4*len(specs)+.8),layout='constrained',squeeze=False)
    for column,kind in enumerate(kinds):
        events=catalog if kind=='all puffs' or catalog.empty else catalog[catalog.puff_class==kind]
        for row,(key,metric,partition,label) in enumerate(specs):
            ax=axes[row,column];frame=t.get(key,pd.DataFrame())
            if not frame.empty and (partition=='CS' or kind!='all puffs'):frame=frame[frame.puff_class==kind]
            if not frame.empty:
                first=frame.groupby(['session','cell',partition+'_cluster','time_ms'],as_index=False)[metric].mean()
                session=first.groupby(['session',partition+'_cluster','time_ms'],as_index=False)[metric].mean()
                colors=['#007A53','#68B98C','#B5D8A8'] if partition=='CS' else ['#1F4E79','#56A0D3','#9BBFE0']
                for group,data in session.groupby(partition+'_cluster'):
                    curve=data.groupby('time_ms')[metric].agg(['mean','sem']);color=colors[(int(group)-1)%3]
                    ax.plot(curve.index,curve['mean'],c=color,label=f'{partition} {group}')
                    ax.fill_between(curve.index,curve['mean']-curve['sem'],curve['mean']+curve['sem'],color=color,alpha=.15)
                ax.legend(frameon=False)
            else:ax.text(.5,.5,'No complete puffs in this stratum',transform=ax.transAxes,ha='center')
            ax.axvline(0,c='k',ls='--',lw=1)
            ax.set(xlim=cfg.get('puff_display_window_ms',[-1000,1500]),xlabel='Time from puff onset (ms)',ylabel=label)
            if row==0:ax.set_title(f'{kind}\n{len(events)} puffs / {events.session.nunique() if not events.empty else 0} sessions')
    unknown=int((catalog.puff_class=='behavior unknown').sum()) if not catalog.empty else 0
    lo,hi=cfg.get('puff_movement_association_ms',[0.,500.])
    width=cfg.get('puff_bin_ms',50.)
    fig.suptitle(f'{experiment_day_label(report)} — held-out puff responses\n'
        f'{width:g}-ms bins, no CS smoothing; mean ± SEM across sessions; movement onset {lo:g}–{hi:g} ms after puff'
        +(f'; {unknown} behavior-unknown puffs in all only' if unknown else ''),fontsize=12)
    if quantity is not None and puff_class is not None:
        signal='CS' if quantity=='CS_rate_hz' else 'Vm'
        fig.suptitle(f'{experiment_day_label(report)} | puff-evoked {signal}')
        fig.supxlabel(f'{width:g}-ms bins; mean ± SEM across held-out sessions. Frozen training labels.',fontsize=11)
    return fig


def export_experiment_day_figures(behavior,output_dir,prefix=None):
    """Every day retains its own labels and neuron set; export an HTML gallery."""
    from .microzone_movement import plot_movement_stratified
    from .microzone_pooled import plot_recording_trial_stability
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);inventory=[];sections=[]
    for name,report in behavior['reports'].items():
        label=experiment_day_label(report);folder=out/name;folder.mkdir(parents=True,exist_ok=True)
        draws=[('puff_responses',lambda:plot_puff_stratified(report)),
               ('movement_responses',lambda:plot_movement_stratified(report))]
        if prefix is not None:draws.append(('trial_stability',lambda:plot_recording_trial_stability(prefix,name,title=label)))
        links=[]
        for stem,draw in draws:
            figure=draw()
            if stem=='movement_responses':
                figure._suptitle.set_text(label+'\n'+figure._suptitle.get_text())
            with plt.rc_context({'svg.fonttype':'none'}):
                for ext in ['png','svg']:figure.savefig(folder/(stem+'.'+ext),dpi=160)
            plt.close(figure)
            rel=f'{name}/{stem}'
            links.append(f'<h3>{escape(stem.replace("_"," "))}</h3><p><a href="{escape(rel)}.svg">Editable SVG</a></p>'
                         f'<a href="{escape(rel)}.png"><img src="{escape(rel)}.png" alt="{escape(label+" "+stem)}"></a>')
        p=report['tables'].get('puff_onset_catalog',pd.DataFrame())
        m=report['tables'].get('movement_catalog',pd.DataFrame())
        inventory.append(dict(dataset=name,experiment_day=label,n_qualified_cells=len(report['tables']['membership']),
            n_train_sessions=len(report['manifest']['train_sessions']),n_test_sessions=len(report['manifest']['test_sessions']),
            complete_heldout_puffs=len(p),puffs_followed_by_movement=int((p.puff_class=='followed by movement').sum()) if not p.empty else 0,
            puffs_without_new_onset=int((p.puff_class=='no new movement onset').sum()) if not p.empty else 0,
            puffs_behavior_unknown=int((p.puff_class=='behavior unknown').sum()) if not p.empty else 0,
            complete_heldout_movements=len(m),figure_folder=str(folder.resolve())))
        sections.append(f'<section id="{escape(name)}"><h2>{escape(label)}</h2><p>{escape(name)}</p>'+''.join(links)+'</section>')
    inventory=pd.DataFrame(inventory)
    inventory.to_csv(out/'experiment_day_figure_inventory.csv',index=False)
    nav=' | '.join(f'<a href="#{escape(row.dataset)}">{escape(row.experiment_day)}</a>' for row in inventory.itertuples())
    html='''<!doctype html><html><head><meta charset="utf-8"><title>Microzone event responses by experiment day</title>
<style>body{font:16px Arial,sans-serif;max-width:1500px;margin:30px auto;padding:0 20px;color:#222}img{width:100%;height:auto}section{margin-top:50px;border-top:1px solid #ccc}a{color:#125a92}h3{text-transform:capitalize}</style></head><body>
<h1>CS and Vm responses by experiment day</h1><p>Frozen training-session labels; responses use held-out sessions only.
Group numbers are local to each recording. Shading is session SEM, not a significance test.
Puffs without a new movement onset need not be stationary. Timing association does not establish causation.</p>'''
    html+='<nav>'+nav+'</nav>'+''.join(sections)+'</body></html>'
    (out/'index.html').write_text(html)
    return inventory
