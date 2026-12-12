"""Slide-readable plotting for bistability; renderers do not fit or select data."""
from __future__ import annotations
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text

DEFAULT_PLOT_CONFIG = dict(title_size=18., label_size=16., tick_size=14.,
    legend_size=14., annotation_size=12., suptitle_size=20.,
    event_title_size=16., event_label_size=15., event_tick_size=13.,
    event_annotation_size=11.5, event_figure_size=(13.2, 7.4),
    event_row_size=(13.2, 4.0), dpi=300)
DIRECTIONS = ('Up→down', 'Down→up')
DIRECTION_COLORS = ('#4C78A8', '#E45756')

def plot_config(config=None):
    return {**DEFAULT_PLOT_CONFIG, **(config or {})}

def apply_plot_style(config=None):
    c=plot_config(config)
    plt.rcParams.update({'font.family':'sans-serif', 'font.size':c['tick_size'],
        'axes.titlesize':c['title_size'], 'axes.titleweight':'bold',
        'axes.labelsize':c['label_size'], 'xtick.labelsize':c['tick_size'],
        'ytick.labelsize':c['tick_size'], 'legend.fontsize':c['legend_size'],
        'figure.titlesize':c['suptitle_size'], 'axes.spines.top':False,
        'axes.spines.right':False,'axes.grid':False,'svg.fonttype':'none'})

def format_figure(fig, config=None):
    """Promote notebook-local small text, including existing explicit overrides."""
    if getattr(fig,'_bistability_slide_layout',False): return fig
    c=plot_config(config)
    for item in fig.findobj(Text):
        if item.get_text(): item.set_fontsize(max(item.get_fontsize(),c['annotation_size']))
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(c['label_size']);ax.yaxis.label.set_fontsize(c['label_size'])
        ylabel=ax.get_ylabel()
        if ylabel:
            ax.set_ylabel('\n'.join(textwrap.fill(line,width=30,break_long_words=False)
                          for line in ylabel.splitlines()),fontsize=c['label_size'])
        xlabel=ax.get_xlabel()
        if xlabel:
            max_chars=max(28,int(fig.get_figwidth()*ax.get_position().width*8.5))
            ax.set_xlabel('\n'.join(textwrap.fill(line,width=max_chars,break_long_words=False)
                          for line in xlabel.splitlines()),fontsize=c['label_size'])
        ax.tick_params(labelsize=c['tick_size'],direction='out',length=5,width=1.1)
        width=max(2.,fig.get_figwidth()*ax.get_position().width)
        title=ax.get_title()
        if title:
            title='\n'.join(textwrap.fill(line,width=max(24,int(width*8.5)),break_long_words=False)
                            for line in title.splitlines())
            ax.set_title(title,fontsize=c['title_size'],fontweight='bold',pad=12)
        leg=ax.get_legend()
        if leg:
            for item in leg.get_texts():item.set_fontsize(c['legend_size'])
    for leg in fig.legends:
        for item in leg.get_texts():item.set_fontsize(c['legend_size'])
    if fig._suptitle:
        title=fig._suptitle.get_text()
        title='\n'.join(textwrap.fill(line,width=max(45,int(fig.get_figwidth()*8)),break_long_words=False)
                        for line in title.splitlines())
        fig._suptitle.set_text(title);fig._suptitle.set_fontsize(c['suptitle_size'])
    return fig

def export_figure(fig, directory, stem, config=None):
    c=plot_config(config);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    format_figure(fig,c)
    for ext in ('png','svg'):
        fig.savefig(directory/f'{stem}.{ext}',dpi=c['dpi'],transparent=True,
                    bbox_inches='tight',pad_inches=.035)

def _style_event(ax,title,c):
    ax.set_title(title,fontsize=c['event_title_size'],fontweight='bold',pad=12)
    ax.xaxis.label.set_fontsize(c['event_label_size']);ax.yaxis.label.set_fontsize(c['event_label_size'])
    ax.tick_params(labelsize=c['event_tick_size'],direction='out',length=4.5)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(False)

def _points(ax,x,values,color,rng):
    values=np.asarray(values,float);values=values[np.isfinite(values)]
    if not len(values):return
    mean=values.mean();sem=values.std(ddof=1)/np.sqrt(len(values)) if len(values)>1 else 0.
    ax.bar(x,mean,width=.65,color=color,edgecolor=color,alpha=.22,zorder=1)
    ax.scatter(x+rng.uniform(-.14,.14,len(values)),values,s=27,color=color,
               edgecolor='white',linewidth=.5,alpha=1.,zorder=3)
    ax.errorbar(x,mean,yerr=sem,fmt='D',markersize=5.5,color='black',capsize=3,lw=1.3,zorder=5)

def _draw_peth(ax,rates,window_ms,c,title,xlabel,response_ms=100.):
    for direction,color in zip(DIRECTIONS,DIRECTION_COLORS):
        g=rates.loc[rates.direction.eq(direction)]
        if len(g):
            x=g.time_ms.to_numpy(float);y=g.mean_rate_hz.to_numpy(float);se=g.sem_rate_hz.to_numpy(float)
            ax.plot(x,y,color=color,lw=1.8)
            ax.fill_between(x,y-se,y+se,color=color,alpha=.18)
    ax.axvline(0,color='black',ls='--',lw=1)
    ax.axvspan(0,min(response_ms,window_ms[1]),color='.85',alpha=.3,zorder=0)
    ax.set(xlim=window_ms,ylim=(0,None),xlabel=xlabel,ylabel='Switches / s')
    ax.set_xticks([window_ms[0],0,window_ms[1]])
    _style_event(ax,title,c)


def draw_cs_panels(axes,cells,population,rates,link_ms=100.,config=None,
                   plot_window_ms=(-300.,300.)):
    c=plot_config(config);rng=np.random.default_rng(1393)
    metrics=[('transitions_preceded_by_cs_percent','CS before a switch','Switches preceded\nby CS (%)',
              'n_transitions_preceded_by_cs','n_transitions_eligible'),
             ('cs_followed_by_transition_percent','Switch after a CS','CS followed by\nswitch (%)',
              'n_cs_followed_by_transition','n_cs_eligible')]
    for ax,(metric,title,ylabel,numer,denom) in zip(axes[:2],metrics):
        for x,(direction,color) in enumerate(zip(DIRECTIONS,DIRECTION_COLORS)):
            subset=cells.loc[cells.direction.eq(direction)]
            _points(ax,x,subset[metric].dropna(),color,rng)
            row=population.loc[population.direction.eq(direction)].iloc[0]
            ax.text(x,104,f'{int(row[numer])}/{int(row[denom])}',ha='center',va='bottom',
                    fontsize=c['event_annotation_size'])
        ax.set(xlim=(-.55,1.55),ylim=(0,116),xticks=[0,1],
               xticklabels=['Up→down','Down→up'],ylabel=ylabel)
        ax.set_yticks([0,25,50,75,100]);_style_event(ax,title,c)
    if len(axes)>2:
        _draw_peth(axes[2],rates,plot_window_ms,c,'CS-aligned switching','Time from CS (ms)',link_ms)

def draw_puff_panels(axes,cells,strata,rates,trials,response_ms=(0.,100.),
                     cs_response_ms=(0.,100.),plot_window_ms=(-300.,300.),config=None,
                     matched_strata=None,matching_window_ms=300.):
    c=plot_config(config);rng=np.random.default_rng(1393);ax=axes[0]
    for row in cells.itertuples(index=False):
        ax.plot([0,1],[row.baseline_percent,row.response_percent],color='.72',lw=.8,zorder=1)
    for x,(col,color) in enumerate([('baseline_percent','#777777'),('response_percent','#8064A2')]):
        values=cells[col].dropna().to_numpy(float)
        ax.scatter(x+rng.uniform(-.08,.08,len(values)),values,s=29,color=color,
                   edgecolor='white',linewidth=.5,zorder=3)
        if len(values):
            sem=values.std(ddof=1)/np.sqrt(len(values)) if len(values)>1 else 0.
            ax.errorbar(x,values.mean(),yerr=sem,fmt='D',ms=6,color='black',capsize=3,zorder=4)
    ax.set(xlim=(-.35,1.35),ylim=(0,116),xticks=[0,1],xticklabels=['Before','After puff'],
           ylabel='Trials with\na switch (%)')
    ax.set_yticks([0,25,50,75,100]);_style_event(ax,'Puff vs baseline',c)
    # Pool CS-present/absent puff trials before computing each cell's state mean.
    # Trial weighting prevents small CS strata from receiving disproportionate weight.
    corrected=matched_strata is not None
    table=matched_strata if corrected else strata
    metric='excess_switch_pp' if corrected else 'switch_percent'
    keys=[name for name in ['experiment_folder','dataset','cell','window_ms','pre_state_name'] if name in table]
    if len(table) and 'cs_group' in table:
        table=table.copy()
        table['_weighted_metric']=table[metric]*table.n_trials
        table=table.groupby(keys,as_index=False).agg(
            n_trials=('n_trials','sum'),_weighted_metric=('_weighted_metric','sum'))
        table[metric]=table['_weighted_metric']/table.n_trials
    _draw_state_change(axes[1],table,c,'Puff: change from baseline' if corrected else 'Switching by starting state',
                       corrected=corrected)
    _draw_peth(axes[2],rates,plot_window_ms,c,'Puff-aligned switching','Time from puff (ms)',response_ms[1])


def _finish(fig,c,title,caption,combined=False):
    fig._bistability_slide_layout=True
    fig.suptitle(title,fontsize=c['suptitle_size'],fontweight='bold',y=.985)
    handles=[Line2D([],[],color=color,lw=2,label=name) for name,color in zip(DIRECTIONS,DIRECTION_COLORS)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.043 if combined else .065),
               ncol=2,frameon=False,fontsize=c['legend_size'])
    fig.text(.5,.009,caption,ha='center',va='bottom',fontsize=c['annotation_size'])
    fig.subplots_adjust(left=.085,right=.992,bottom=.16 if combined else .29,
                        top=.86 if combined else .76,wspace=.58,hspace=.94)
    return fig

def plot_event_summary(cs_cells,cs_population,cs_rates,puff_cells,puff_strata,puff_rates,
                       n_trials,n_sessions=None,link_ms=100.,response_ms=(0.,100.),
                       cs_response_ms=(0.,100.),plot_window_ms=(-300.,300.),config=None,
                       matched_strata=None,peth_bin_ms=25.):
    c=plot_config(config);fig,axes=plt.subplots(2,3,figsize=c['event_figure_size'])
    draw_cs_panels(axes[0],cs_cells,cs_population,cs_rates,link_ms,c,plot_window_ms)
    draw_puff_panels(axes[1],puff_cells,puff_strata,puff_rates,n_trials,response_ms,cs_response_ms,plot_window_ms,c,matched_strata)
    ymax=max(axes[0,2].get_ylim()[1],axes[1,2].get_ylim()[1])
    for ax in axes[:,2]:ax.set_ylim(0,ymax)
    header=f'Event-associated state switching | {len(puff_cells)} cells'
    if n_sessions is not None:header+=f', {n_sessions} sessions'
    n_matched=int(matched_strata.n_trials.sum()) if matched_strata is not None and len(matched_strata) else 0
    matched_window=float(matched_strata.window_ms.iloc[0]) if matched_strata is not None and len(matched_strata) else response_ms[1]
    caption=(f'Dots: cells; black: mean ± SEM. Middle puff: 0–{matched_window:g} ms change from matched baseline; {n_matched:,}/{n_trials:,} matched.\n'
             f'CS links: {link_ms:g} ms; puff risk: 0–{response_ms[1]:g} ms; CS+: 0–{cs_response_ms[1]:g} ms; '
             f'PETHs: {peth_bin_ms:g}-ms bins, ±{plot_window_ms[1]:g} ms.')
    return _finish(fig,c,header,caption,True)

def plot_cs_summary(cells,population,rates,link_ms=100.,config=None,plot_window_ms=(-300.,300.),peth_bin_ms=25.):
    c=plot_config(config);fig,axes=plt.subplots(1,3,figsize=c['event_row_size'])
    draw_cs_panels(axes,cells,population,rates,link_ms,c,plot_window_ms)
    return _finish(fig,c,'CS-associated state switching',
        f'Dots: cells; black: mean ± SEM. Links: {link_ms:g} ms; PETH: {peth_bin_ms:g}-ms bins, ±{plot_window_ms[1]:g} ms.')

def plot_puff_summary(cells,strata,rates,n_trials,response_ms=(0.,100.),
                      cs_response_ms=(0.,100.),plot_window_ms=(-300.,300.),config=None,
                       matched_strata=None,peth_bin_ms=25.,matched_cells=None,selection_label=None):
    c=plot_config(config);fig,axes=plt.subplots(1,3,figsize=c['event_row_size'])
    draw_puff_panels(axes,cells,strata,rates,n_trials,response_ms,cs_response_ms,plot_window_ms,c,matched_strata)
    if matched_cells is not None:
        _draw_matched_pair(axes[0],matched_cells,c,'After puff vs matched baseline',event='puff')
    coverage=(f'{int(matched_cells.n_trials.sum()):,}/{n_trials:,} matched puff trials'
              if matched_cells is not None else f'{n_trials:,} observed puff trials')
    header=f'Puff-associated state switching | {len(cells)} cells'
    if selection_label:header+=f' | {selection_label}'
    return _finish(fig,c,header,
        f'Dots: cells; black: mean ± SEM; {coverage}; CS+ / CS− pooled. Response: 0–{response_ms[1]:g} ms.\n'
        f'Baseline: same cell/session, starting state and elapsed state duration. PETH: eligible puffs in included recordings; {peth_bin_ms:g}-ms bins, ±{plot_window_ms[1]:g} ms.')


def plot_matched_window_sensitivity(state_cells,config=None):
    """Observed and state-age-matched background risk at prespecified horizons."""
    c=plot_config(config);fig,axes=plt.subplots(1,2,figsize=(10.8,4.8),constrained_layout=True)
    for ax,state,color in zip(axes,['Up','Down'],DIRECTION_COLORS):
        table=state_cells.loc[state_cells.pre_state_name.eq(state)]
        for column,label,style in [('observed_percent','Puff','-'),('control_percent','Matched baseline','--')]:
            grouped=table.groupby('window_ms')[column]
            means=grouped.mean();sems=grouped.sem().fillna(0)
            ax.errorbar(means.index,means,yerr=sems,marker='o',ms=5,lw=1.8,
                        ls=style,color=color if column=='observed_percent' else '#777777',capsize=3,label=label)
        ax.set(ylim=(0,105),xlabel='Response window (ms)',ylabel='Switch probability (%)',title=f'Starting {state.lower()}')
        ax.set_xticks(sorted(table.window_ms.unique()));_style_event(ax,f'Starting {state.lower()}',c)
    handles=[Line2D([],[],color='black',marker='o',label='Puff'),
             Line2D([],[],color='#777777',marker='o',ls='--',label='Matched baseline')]
    fig.legend(handles=handles,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Puff response versus normal state recovery',fontsize=c['suptitle_size'])
    return fig


def _draw_matched_pair(ax,cells,c,title,event=None):
    ax.clear()  # replace any raw before/after panel rather than overlaying it
    rng=np.random.default_rng(1393)
    for row in cells.itertuples(index=False):
        ax.plot([0,1],[row.control_percent,row.observed_percent],color='.72',lw=.8,zorder=1)
    for x,(column,color) in enumerate([('control_percent','#777777'),('observed_percent','#8064A2')]):
        values=cells[column].dropna().to_numpy(float)
        ax.scatter(x+rng.uniform(-.08,.08,len(values)),values,s=29,color=color,edgecolor='white',linewidth=.5,zorder=3)
        if len(values):
            sem=values.std(ddof=1)/np.sqrt(len(values)) if len(values)>1 else 0.
            ax.errorbar(x,values.mean(),yerr=sem,fmt='D',ms=6,color='black',capsize=3,zorder=4)
    ax.set(xlim=(-.35,1.35),ylim=(0,116),xticks=[0,1],xticklabels=['Matched\nbaseline',f'After {event}' if event else 'After event'],ylabel='Trials with\na switch (%)')
    ax.set_yticks([0,25,50,75,100]);_style_event(ax,title,c)


def _draw_state_change(ax,states,c,title,corrected=True):
    """Each dot is one cell; pre-state groups include all available event trials."""
    rng=np.random.default_rng(1393)
    metric='excess_switch_pp' if corrected else 'switch_percent'
    limit=max(5.,5*np.ceil(np.max(np.abs(states[metric]))/5)) if corrected and len(states) else (5. if corrected else 100.)
    if states.empty:
        ax.text(.5,.65,'No eligible matched trials',ha='center',transform=ax.transAxes,
                fontsize=c['event_annotation_size'])
    else:
        for x,(state,color) in enumerate(zip(['Up','Down'],DIRECTION_COLORS)):
            subset=states.loc[states.pre_state_name.eq(state)]
            _points(ax,x,subset[metric],color,rng)
            ax.text(x,limit*1.04,f'n={int(subset.n_trials.sum())}',ha='center',
                    fontsize=c['event_annotation_size'])
    if corrected:ax.axhline(0,color='black',lw=.9)
    ax.set(xlim=(-.55,1.55),ylim=(-limit if corrected else 0,limit*1.2),xticks=[0,1],
           xticklabels=['Up→down','Down→up'],
           ylabel='Change from\nbaseline (pp)' if corrected else 'Trials with\na switch (%)')
    _style_event(ax,title,c)


def draw_cs_matched_panels(axes,cells,states,rates,config=None,plot_window_ms=(-300.,300.),response_ms=100.):
    c=plot_config(config)
    _draw_matched_pair(axes[0],cells,c,'After CS vs matched baseline',event='CS')
    _draw_state_change(axes[1],states,c,'CS: change from baseline')
    _draw_peth(axes[2],rates,plot_window_ms,c,'CS-aligned switching','Time from CS (ms)',response_ms)


def plot_cs_matched_summary(cells,states,rates,n_events,n_matched,*,response_ms=100.,config=None,
                            plot_window_ms=(-300.,300.),peth_bin_ms=25.,selection_label=None):
    c=plot_config(config);fig,axes=plt.subplots(1,3,figsize=c['event_row_size'])
    draw_cs_matched_panels(axes,cells,states,rates,c,plot_window_ms,response_ms)
    header='CS-associated switching versus matched baseline'
    if selection_label:header+=f' | {selection_label}'
    return _finish(fig,c,header,
        f'Dots: matched cells (n={len(cells)}); black: mean ± SEM; {n_matched:,}/{n_events:,} CS matched. Response: 0–{response_ms:g} ms.\n'
        f'Baseline: same starting state and elapsed duration; available puff timing matched. PETH: eligible CS in included recordings ({int(rates.n_cells.max()) if len(rates) else 0} cells), {peth_bin_ms:g}-ms bins, ±{plot_window_ms[1]:g} ms.')


def plot_matched_event_summary(puff_cells,puff_strata,puff_rates,puff_matched_cells,puff_matched_strata,
                               cs_matched_cells,cs_matched_states,cs_rates,*,n_puff_trials,n_cs_events,
                               n_cs_matched,n_sessions,response_ms=100.,cs_response_ms=100.,config=None,
                               plot_window_ms=(-300.,300.),peth_bin_ms=25.,selection_label=None):
    c=plot_config(config);fig,axes=plt.subplots(2,3,figsize=c['event_figure_size'])
    draw_puff_panels(axes[0],puff_cells,puff_strata,puff_rates,n_puff_trials,(0.,response_ms),
        (0.,cs_response_ms),plot_window_ms,c,puff_matched_strata)
    _draw_matched_pair(axes[0,0],puff_matched_cells,c,'After puff vs matched baseline',event='puff')
    draw_cs_matched_panels(axes[1],cs_matched_cells,cs_matched_states,cs_rates,c,plot_window_ms,response_ms)
    ymax=max(ax.get_ylim()[1] for ax in axes[:,2])
    for ax in axes[:,2]:ax.set_ylim(0,ymax)
    n_puff_matched=int(puff_matched_cells.n_trials.sum())
    header=f'Event-associated state switching | {len(puff_cells)} cells, {n_sessions} sessions'
    if selection_label:header+=f' | {selection_label}'
    return _finish(fig,c,header,
        f'Outcomes: 0–{response_ms:g} ms. Matched: {n_puff_matched:,}/{n_puff_trials:,} puff trials ({len(puff_matched_cells)} cells); {n_cs_matched:,}/{n_cs_events:,} CS ({len(cs_matched_cells)} cells).\n'
        f'Dots: cells; black: mean ± SEM; puff CS+ / CS− pooled. PETHs: eligible events in included recordings, {peth_bin_ms:g}-ms bins, ±{plot_window_ms[1]:g} ms; gray: 0–{response_ms:g} ms.',True)


def plot_cs_reciprocal_fractions(cells,population,link_ms=100.,config=None):
    """Original inverse/forward fractions as descriptive companion panels."""
    c=plot_config(config);fig,axes=plt.subplots(1,2,figsize=(9.2,4.0))
    draw_cs_panels(axes,cells,population,pd.DataFrame(),link_ms,c)
    return _finish(fig,c,'Reciprocal CS–switch fractions (descriptive)',
        f'Window: {link_ms:g} ms. Dots: cells; black: mean ± SEM; counts: pooled events.\nDescriptive reciprocal fractions; not matched-control effects.')


def plot_ashman_bimodality(cells,summary,config=None):
    """One violin; each dot is a cell's fraction of sessions with D > threshold."""
    c=plot_config(config);fig,ax=plt.subplots(figsize=(5.8,5.8),constrained_layout=True)
    threshold=float(summary.ashman_d_threshold.iloc[0])
    valid=cells.loc[cells.n_sessions_valid.gt(0)]
    values=valid.bimodal_session_fraction.to_numpy(float)
    color='#A05A91';rng=np.random.default_rng(1393)
    if len(values)>=2 and np.ptp(values)>1e-12:
        parts=ax.violinplot(values,positions=[0],widths=.78,showmeans=False,showmedians=False,showextrema=False)
        for body in parts['bodies']:
            body.set_facecolor(color);body.set_edgecolor(color);body.set_alpha(.22)
    elif len(values):ax.hlines(values[0],-.30,.30,color=color,lw=8,alpha=.22)
    if len(values):
        ax.scatter(rng.uniform(-.16,.16,len(values)),values,s=38,color=color,alpha=1.,edgecolor='white',linewidth=.55,zorder=4)
        q25,median,q75=np.quantile(values,[.25,.5,.75])
        ax.vlines(0,q25,q75,color='black',lw=4,zorder=5)
        ax.scatter(0,median,marker='D',s=82,color='black',edgecolor='white',linewidth=.8,zorder=6)
    row=summary.loc[summary.bimodality_class.eq('Bimodal')].iloc[0]
    n=int(row.n_cell_sessions);den=int(row.n_valid_cell_sessions)
    percent=f'{100*n/den:.1f}%' if den else 'not available'
    fig.suptitle(f'Sessions meeting Ashman’s D > {threshold:g}\n'
                 f'Overall: {n}/{den} cell-sessions ({percent})',
                 fontsize=c['title_size'],fontweight='bold')
    note='Each dot = one cell; black diamond/bar = median/IQR'
    missing=int(row.n_unavailable_cell_sessions)
    if missing:note+=f'\n{missing} unavailable cell-sessions excluded'
    ax.set_title(note,fontsize=c['annotation_size'],fontweight='normal',pad=12)
    ax.set(xlim=(-.6,.6),xticks=[],ylim=(-.035,1.03),
           ylabel=f'Fraction of valid sessions with D > {threshold:g}',xlabel=f'Cells (n={len(valid)})')
    ax.set_yticks(np.arange(0,1.01,.2))
    ax.xaxis.label.set_fontsize(c['label_size']);ax.yaxis.label.set_fontsize(c['label_size'])
    ax.tick_params(labelsize=c['tick_size']);ax.spines[['top','right','bottom']].set_visible(False)
    fig._bistability_slide_layout=True
    return fig
