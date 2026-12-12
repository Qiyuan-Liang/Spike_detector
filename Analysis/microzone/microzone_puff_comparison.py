"""Matched held-out puff-response group separation for CS and Vm.

Groups are frozen from training sessions. Unit-free cross-validated R² is the
primary descriptive comparison, not a raw comparison of Hz against Vm SD.
The unit of pooled inference is one experiment folder, never a B-code or cell/pair.
This post-hoc analysis does not establish CS equivalence or causal dissociation.
"""

from .slide_style import slide_plot
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FixedLocator
from .microzone_pooled import (POOLED_DEFAULTS,subject_block,block_bootstrap,
    _balanced_splits,crossvalidated_partial_r2)
from spike_analysis.synchrony import bh_fdr


DEFAULTS=dict(POOLED_DEFAULTS,response_windows_ms=[[0.,500.],[0.,200.],[0.,300.]],
    baseline_ms=[-600.,-100.],session_bootstrap_replicates=2000,maximum_behavior_splits=20)


def response_tensor(report,signal,window,baseline):
    """Matched complete puff set, one cell/session response profile in native units."""
    key,column=('CS_puff_stratified_PETH','CS_rate_hz') if signal=='CS' else ('Vm_puff_onset','depolarization_SD')
    frame=report['tables'].get(key,pd.DataFrame())
    if frame.empty:return [],np.empty((0,0,0))
    if signal=='CS':frame=frame[frame.puff_class=='all puffs']
    frame=frame.groupby(['session','cell','time_ms'],as_index=False)[column].mean()
    pre=frame[(frame.time_ms>=baseline[0])&(frame.time_ms<baseline[1])].groupby(['session','cell'])[column].mean()
    frame=frame[(frame.time_ms>=window[0])&(frame.time_ms<window[1])].copy()
    frame['value']=[getattr(row,column)-pre.get((row.session,row.cell),np.nan) for row in frame.itertuples()]
    cells=report['tables']['membership'].cell;times=sorted(frame.time_ms.unique());sessions=sorted(frame.session.unique())
    matrices=[frame[frame.session==s].pivot(index='cell',columns='time_ms',values='value').reindex(
        index=cells,columns=times).to_numpy(float) for s in sessions]
    return sessions,np.asarray(matrices)


def profile_statistics(values,labels):
    """Shape correlation is scale-invariant; eta² includes amplitude differences."""
    labels=np.asarray(labels);groups=np.unique(labels)
    values=np.asarray(values,float);good=np.isfinite(values).all(axis=1)
    values=values[good];labels=labels[good]
    if len(groups)!=2 or any(np.sum(labels==g)<2 for g in groups):
        return dict(shape_r=np.nan,eta_squared=np.nan,raw_RMS=np.nan)
    overall=values.mean(axis=0);means=[values[labels==g].mean(axis=0) for g in groups]
    den=np.sum((values-overall)**2)
    eta=sum(np.sum(labels==g)*np.sum((mean-overall)**2) for g,mean in zip(groups,means))/den if den>1e-12 else np.nan
    rho=np.corrcoef(means)[0,1] if min(np.std(mean) for mean in means)>1e-12 else np.nan
    return dict(shape_r=float(rho),eta_squared=float(eta),raw_RMS=float(np.sqrt(np.mean((means[0]-means[1])**2))))


def exact_block_signflip(frame,column):
    """Paired two-sided sign-flip test of experiment effects (symmetry assumption)."""
    values=frame.groupby('subject_block')[column].mean().dropna().to_numpy(float)
    n=len(values)
    if not n:return dict(p_two_sided=np.nan,n_blocks=0,n_experiments=0)
    signs=np.asarray(list(product([-1.,1.],repeat=n)))
    distribution=np.mean(signs*values,axis=1);observed=values.mean()
    return dict(p_two_sided=float(np.mean(abs(distribution)>=abs(observed)-1e-12)),n_blocks=n,n_experiments=n)


def quantify_puff_response_separation(behavior,output_dir,cfg=None):
    cfg=dict(DEFAULTS,**(cfg or {}));out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    rows=[];split_rows=[]
    for name,report in behavior['reports'].items():
        member=report['tables']['membership'];block=subject_block(name,report['manifest']['source_recording'],cfg)
        quality={row['signal']:row.get('activity_gate_pass') for row in report['manifest'].get('full_recording_fit_quality',[])}
        for window in cfg['response_windows_ms']:
            tensors={signal:response_tensor(report,signal,window,cfg['baseline_ms']) for signal in ['CS','Vm']}
            common=sorted(set(tensors['CS'][0])&set(tensors['Vm'][0]))
            splits=_balanced_splits(common,cfg['maximum_behavior_splits'],cfg['seed'])
            draw=np.random.default_rng(cfg['seed']).integers(0,len(common),
                size=(cfg['session_bootstrap_replicates'],len(common))) if common else []
            for signal in ['CS','Vm']:
                sessions,values=tensors[signal]
                if not common:continue
                y=values[[sessions.index(s) for s in common]];labels=member[signal+'_cluster'].to_numpy()
                stat=profile_statistics(y.mean(axis=0),labels);scores=[];partial=[]
                for split,(a,b) in enumerate(splits):
                    left=y[[common.index(s) for s in a]].mean(axis=0)
                    right=y[[common.index(s) for s in b]].mean(axis=0)
                    score,status=crossvalidated_partial_r2(left,right,labels,np.zeros(len(labels)),cfg['minimum_cells'])
                    controlled,_=crossvalidated_partial_r2(left,right,labels,member[('Vm' if signal=='CS' else 'CS')+'_cluster'],cfg['minimum_cells'])
                    scores.append(score);partial.append(controlled)
                    split_rows.append(dict(dataset=name,subject_block=block,signal=signal,
                        response_start_ms=window[0],response_stop_ms=window[1],split=split,
                        sessions_left=';'.join(a),sessions_right=';'.join(b),CV_R2=score,
                        CV_partial_R2=controlled,status=status))
                uncertainty={}
                draws=[profile_statistics(y[ids].mean(axis=0),labels) for ids in draw]
                for metric in ['shape_r','eta_squared','raw_RMS']:
                    values_here=np.asarray([r[metric] for r in draws]);values_here=values_here[np.isfinite(values_here)]
                    uncertainty[metric+'_CI_low']=float(np.quantile(values_here,.025)) if len(common)>=3 and len(values_here) else np.nan
                    uncertainty[metric+'_CI_high']=float(np.quantile(values_here,.975)) if len(common)>=3 and len(values_here) else np.nan
                rows.append(dict(dataset=name,subject_block=block,signal=signal,
                    response_start_ms=window[0],response_stop_ms=window[1],n_cells=len(labels),n_heldout_sessions=len(common),
                    full_CS_gate_pass=quality.get('CS'),full_Vm_gate_pass=quality.get('Vm'),
                    n_complete_puffs=len(report['tables']['puff_onset_catalog']),
                    n_valid_splits=int(np.isfinite(scores).sum()),CV_R2=float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan,
                    CV_partial_R2=float(np.nanmean(partial)) if np.isfinite(partial).any() else np.nan,
                    units='Hz RMS' if signal=='CS' else 'session SD RMS',**stat,**uncertainty))
    return summarize_puff_response_frames(pd.DataFrame(rows),out,cfg,pd.DataFrame(split_rows))


def summarize_puff_response_frames(per_recording,output_dir,cfg=None,split_rows=None):
    """Re-pool fixed per-experiment outcomes; never refit labels or responses."""
    cfg=dict(DEFAULTS,**(cfg or {}));out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    per=per_recording.copy();summary=[];paired=[]
    split_rows=pd.DataFrame() if split_rows is None else split_rows
    for key,f in per.groupby(['response_start_ms','response_stop_ms','signal']):
        for metric in ['shape_r','eta_squared','CV_R2','CV_partial_R2']:
            summary.append(dict(response_start_ms=key[0],response_stop_ms=key[1],signal=key[2],metric=metric,
                **block_bootstrap(f,metric,cfg)))
    for key,f in per.groupby(['response_start_ms','response_stop_ms']):
        for metric in ['shape_r','eta_squared','CV_R2','CV_partial_R2']:
            wide=f.pivot(index=['dataset','subject_block'],columns='signal',values=metric).reset_index()
            # All differences oriented in the hypothesized direction: greater Vm separation.
            wide['difference']=wide.CS-wide.Vm if metric=='shape_r' else wide.Vm-wide.CS
            estimates=block_bootstrap(wide,'difference',cfg);test=exact_block_signflip(wide,'difference')
            leave_one=[]
            for block in wide.subject_block.unique():
                other=wide[wide.subject_block!=block].groupby('subject_block').difference.mean()
                if len(other):leave_one.append(other.mean())
            paired.append(dict(response_start_ms=key[0],response_stop_ms=key[1],metric=metric,
                direction='CS minus Vm' if metric=='shape_r' else 'Vm minus CS',
                n_recordings_in_direction=int((wide.difference>0).sum()),
                LOBO_min=min(leave_one) if leave_one else np.nan,LOBO_max=max(leave_one) if leave_one else np.nan,
                **estimates,p_two_sided=test['p_two_sided']))
    paired=pd.DataFrame(paired);paired['BH_q_across_reported_contrasts']=bh_fdr(paired.p_two_sided.to_numpy())
    for name,frame in [('per_recording',per),('pooled',pd.DataFrame(summary)),('paired',paired),('disjoint_behavior_splits',pd.DataFrame(split_rows))]:
        frame.to_csv(out/(name+'.csv'),index=False)
    interpretation=dict(settings=cfg,primary='0–500 ms; own-group CS rate versus own-group Vm depolarization CV R²',
        matched='Same complete held-out puffs, cells, temporal bins and disjoint session splits for CS/Vm.',
        scale='CV R² and eta² are unit-free. Shape r ignores amplitude. Raw RMS units must not be compared across signals.',
        uncertainty='Per-experiment raw-stat intervals resample held-out sessions with fixed labels, not cells. '
            'Pooled intervals resample experiment folders, never merge matching B-codes. Two-sided sign-flip '
            'tests assume symmetric independent experiment differences; exact enumeration is not assumption-free validity.',
        caveats='Exploratory post-hoc comparison; no equivalence margin specified, so CS equivalence is NOT established. '
            'Different signal noise and sparse CS counts can reduce CS CV scores. Combined estimators use '
            'training puff profiles; baseline-only estimators do not. Held-out confirmation is not independent validation of anatomical microzones. '
            'This bank was previously used for method development; held-out session readouts are not a new external '
            'animal cohort. Full-recording QC is held fixed. Negative CV scores are retained. '
            'No new tuning using these held-out response comparisons.')
    (out/'methods_and_interpretation.json').write_text(json.dumps(interpretation,indent=2))
    return dict(per_recording=per,summary=pd.DataFrame(summary),paired=paired,output_dir=out)


@slide_plot
def plot_puff_response_comparison(result,stop_ms=500.,model_label=None,metric=None):
    f=result['per_recording'];f=f[(f.response_start_ms==0)&(f.response_stop_ms==stop_ms)]
    choices=[('shape_r','Between-group response-shape correlation'),
        ('eta_squared','Fraction of cell-response variance explained'),('CV_R2','Disjoint-session group prediction')]
    if metric is not None:
        choices=[row for row in choices if row[0]==metric]
        if not choices:raise ValueError('Unknown comparison metric')
    fig,axes=plt.subplots(1,len(choices),figsize=(5.8*len(choices),6.0),layout='constrained',squeeze=False)
    for ax,(metric,title) in zip(axes.flat,choices):
        for x,(signal,color) in enumerate([('CS','#009E73'),('Vm','#4C72B0')]):
            values=f.loc[f.signal==signal,metric].dropna().to_numpy(float)
            if len(values)>=3 and np.ptp(values)>1e-10:
                violin=ax.violinplot(values,positions=[x],widths=.65,showmedians=True,showextrema=False)
                for body in violin['bodies']:
                    body.set_facecolor(color);body.set_edgecolor('none');body.set_alpha(.22)
                violin['cmedians'].set_color(color);violin['cmedians'].set_linewidth(2)
        for name,g in f.groupby('dataset'):
            row=g.set_index('signal');ax.plot([0,1],[row.loc[s,metric] for s in ['CS','Vm']],c='0.7',lw=.8,alpha=.6)
            for x,(signal,color) in enumerate([('CS','#009E73'),('Vm','#4C72B0')]):
                ax.scatter(x,row.loc[signal,metric],c=color,s=45,zorder=3)
        ylabel={'shape_r':'Group-mean waveform correlation (r)',
                'eta_squared':'Between-group variance fraction (η²)',
                'CV_R2':'Cross-validated R²'}[metric]
        ax.set(title=title,xticks=[0,1],xticklabels=['CS rate / CS groups','Vm / Vm modules'],ylabel=ylabel,xlim=(-.4,1.4))
        ax.axhline(0,color='gray',ls=':',lw=1)
        for spine in ax.spines.values():spine.set_visible(False)
        finite=f[metric].to_numpy();finite=finite[np.isfinite(finite)]
        low=min(0.,float(finite.min())) if len(finite) else 0.
        high=float(finite.max()) if len(finite) else 1.;span=max(.2,high-low)
        bracket=high+.14*span;h=.045*span
        ax.plot([0,0,1,1],[bracket,bracket+h,bracket+h,bracket],c='0.25',lw=1)
        stats=result['paired'];stats=stats[(stats.response_start_ms==0)&(stats.response_stop_ms==stop_ms)&(stats.metric==metric)]
        if not stats.empty:
            row=stats.iloc[0];p=row.p_two_sided
            q=row.get('BH_q_across_model_window_metric_contrasts',row.BH_q_across_reported_contrasts)
            stars='***' if q<.001 else '**' if q<.01 else '*' if q<.05 else 'ns'
            label=f'p={p:.3g}; BH q={q:.3g} ({stars})' if np.isfinite(p) and np.isfinite(q) else 'Not estimable'
        else:label='Not estimable'
        ax.text(.5,bracket+h+.03*span,label,ha='center',va='bottom',fontsize=10)
        ax.set_ylim(low-.1*span,high+.42*span)
        # Retain a readable Y ruler without restoring a box around the panel.
        ticks=MaxNLocator(nbins=5,min_n_ticks=4,steps=[1,2,2.5,5,10]).tick_values(low-.1*span,high+.05*span)
        if metric=='shape_r':ticks=np.array([-1.,-.5,0.,.5,1.])
        elif metric=='eta_squared':ticks=ticks[(ticks>=0)&(ticks<=1)]
        limits=ax.get_ylim();ticks=ticks[(ticks>=limits[0])&(ticks<=limits[1])]
        ax.set_yticks(ticks)
        ax.yaxis.set_minor_locator(FixedLocator((ticks[:-1]+ticks[1:])/2))
        ax.tick_params(axis='y',which='major',left=True,right=False,length=5,width=1,direction='out',labelsize=10)
        ax.tick_params(axis='y',which='minor',left=True,right=False,length=2.5,width=.8,direction='out')
        ax.spines['left'].set_visible(True)
        ax.spines['left'].set_linewidth(1.)
        ax.spines['left'].set_bounds(max(-1.,limits[0]) if metric=='shape_r' else limits[0],
            min(1.,limits[1]) if metric=='shape_r' else limits[1])
    prefix=(model_label+' | ') if model_label else ''
    fig.suptitle(prefix+f'Puff responses 0–{stop_ms:g} ms | violin/dots = recordings\n'
        'Paired experiment-folder sign-flip test; frozen training labels; shape similarity is not equivalence',fontsize=12)
    if len(choices)==1:
        fig.suptitle(prefix+f'Puff responses 0–{stop_ms:g} ms')
        fig.supxlabel('Paired experiments; frozen training labels. Shape similarity is not equivalence.',fontsize=11)
    return fig
