"""Event-aligned switch rates and state/elapsed-age-matched descriptive controls.

No labels are fitted here. State matching uses pre-event history, never
remaining state duration or next-switch time. Event-free background windows
and known puff schedules define exposure/context separately. Pseudo-times are not independent
biological replicates; report observed trials and cells, not pseudo-sample N.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

DIRECTION_NAMES = {'1->0': 'Up→down', '0->1': 'Down→up'}


def switch_peth(analyses: list, event_type: str, *, puff_times_by_path=None,
                window_ms=(-300., 300.), bin_ms=25.):
    """All switches per event/bin; pool sessions per cell then equal-cell mean/SEM.

    Events require the full symmetric display window inside retained data.
    Zero-switch directions contribute zero rates, not missing values. Different
    directions share the same event denominator. Bin boundaries are half-open,
    as in numpy.histogram (the final edge is inclusive).
    """
    lo, hi = map(float, window_ms)
    if not np.isfinite([lo, hi, bin_ms]).all() or not lo < 0 < hi or bin_ms <= 0:
        raise ValueError('PETH requires a finite window spanning zero and positive bin size')
    n_bins = int(round((hi-lo)/bin_ms))
    if n_bins < 1 or not np.isclose(n_bins*bin_ms, hi-lo):
        raise ValueError('PETH window must contain an integer number of bins')
    if event_type not in {'cs', 'puff'}:
        raise ValueError('event_type must be cs or puff')
    edges = np.linspace(lo, hi, n_bins+1); centers = (edges[:-1]+edges[1:])/2
    by_cell = {}; inventory = []
    for a in analyses:
        s, c, state = a['session_data'], a['cell_idx'], a['state']
        t = np.asarray(s['time_ms'], float)
        events = np.asarray(s['spike_times_cs'][c] if event_type == 'cs'
                            else (puff_times_by_path or {}).get(s['path'], []), float)
        events = events[np.isfinite(events)]
        eligible = events[(events+lo >= t[state['analysis_start_idx']]) &
                          (events+hi <= t[state['analysis_stop_idx']-1])]
        folder = str(s.get('experiment_folder', s['dataset'])); cell = s['cell_names'][c]
        inventory.append(dict(experiment_folder=folder, dataset=s['dataset'], session=s['session'],
            cell=cell, event_type=event_type, n_events=len(events), n_eligible_events=len(eligible)))
        if not len(eligible): continue
        switches = t[state['transition_idx']]; directions = np.asarray(state['transition_dir'], object)
        for direction, name in DIRECTION_NAMES.items():
            selected = switches[directions == direction]
            # Histogram per event to avoid a potentially huge all-pairs array.
            counts = np.zeros(n_bins, float)
            for event in eligible:
                left, right = np.searchsorted(selected, [event+lo, event+hi], side='left')
                right = np.searchsorted(selected, event+hi, side='right')
                counts += np.histogram(selected[left:right]-event, edges)[0]
            key = (folder, s['dataset'], cell, name)
            old_counts, old_n = by_cell.get(key, (np.zeros(n_bins), 0))
            by_cell[key] = (old_counts+counts, old_n+len(eligible))
    cell_rows = []
    for (folder, dataset, cell, direction), (counts, n) in by_cell.items():
        rates = counts/(n*bin_ms/1000)
        cell_rows.extend(dict(experiment_folder=folder, dataset=dataset, cell=cell,
            event_type=event_type, direction=direction, time_ms=float(x), rate_hz=float(y),
            n_events=n, bin_ms=bin_ms) for x,y in zip(centers,rates))
    cells = pd.DataFrame(cell_rows, columns=['experiment_folder','dataset','cell','event_type',
        'direction','time_ms','rate_hz','n_events','bin_ms'])
    summary_rows = []
    if len(cells):
        for (direction,time), g in cells.groupby(['direction','time_ms'], sort=False):
            values = g.rate_hz.to_numpy(float)
            summary_rows.append(dict(event_type=event_type,direction=direction,time_ms=time,
                mean_rate_hz=values.mean(), sem_rate_hz=(values.std(ddof=1)/np.sqrt(len(values))
                if len(values)>1 else 0.), n_cells=len(values), n_events=int(g.n_events.sum()), bin_ms=bin_ms))
    return (pd.DataFrame(summary_rows, columns=['event_type','direction','time_ms','mean_rate_hz',
                'sem_rate_hz','n_cells','n_events','bin_ms']), cells, pd.DataFrame(inventory))


def match_state_age_controls(events_ms: Any, switches_ms: Any, *, initial_state: int,
                             start_ms: float, stop_ms: float,
                             horizons_ms=(100.,), age_tolerance_ms=25.,
                             candidate_step_ms=5., excluded_events_ms=(),
                             exclusion_ms=(-300.,600.),
                             phase_events_ms=(), phase_tolerance_ms=None):
    """Match pre-event state and elapsed age within a fixed caliper in one session.

    Controls are all eligible grid times outside configured real-event exclusion
    zones. They need a known state onset and full +/-max(horizon) coverage, just
    like real events. Optional sensory-phase matching uses signed distance to
    the nearest known puff. The initial left-censored run cannot be age-matched. Exact
    event/switch coincidences are unresolved and excluded. The same control pool
    and matched observed events are used at every horizon. All candidates in the
    state/age caliper are retained, including candidates that soon switch.
    """
    events = np.asarray(events_ms,float).reshape(-1)
    switches = np.asarray(switches_ms,float).reshape(-1)
    excluded = np.asarray(excluded_events_ms,float).reshape(-1)
    horizons = np.asarray(horizons_ms,float).reshape(-1)
    ex0, ex1 = map(float,exclusion_ms)
    if (initial_state not in (0,1) or not start_ms < stop_ms or not len(horizons)
            or not np.isfinite(np.r_[events,switches,excluded,horizons,start_ms,stop_ms,
                                    age_tolerance_ms,candidate_step_ms,ex0,ex1]).all()
            or np.any(np.diff(switches)<=0) or np.any(horizons<=0)
            or age_tolerance_ms<=0 or candidate_step_ms<=0 or not ex0<=0<=ex1):
        raise ValueError('Invalid event times, state history, windows or matching parameters')
    if np.any((switches < start_ms)|(switches>stop_ms)):
        raise ValueError('Switches must be inside retained observation')
    phase_events=np.asarray(phase_events_ms,float).reshape(-1)
    phase_enabled=phase_tolerance_ms is not None and len(phase_events)>0
    if phase_enabled and (not np.isfinite(phase_events).all() or np.any(np.diff(phase_events)<0)
            or not np.isfinite(phase_tolerance_ms) or phase_tolerance_ms<=0):
        raise ValueError('Puff-phase matching requires sorted puffs and a positive tolerance')
    def nearest_phase(times):
        times=np.asarray(times,float)
        right=np.clip(np.searchsorted(phase_events,times),0,len(phase_events)-1)
        left=np.clip(right-1,0,len(phase_events)-1)
        use_left=np.abs(times-phase_events[left])<=np.abs(times-phase_events[right])
        return times-phase_events[np.where(use_left,left,right)]
    maximum = float(horizons.max())
    candidate = np.arange(start_ms+maximum, stop_ms-maximum+1e-8, candidate_step_ms)
    valid = np.ones(len(candidate),bool)
    for event in excluded:
        valid &= ~((candidate>=event+ex0)&(candidate<=event+ex1))
    candidate = candidate[valid]
    prior = np.searchsorted(switches,candidate,side='left')
    valid = (prior>0)&~np.isin(candidate,switches)
    candidate,prior = candidate[valid],prior[valid]
    states = (initial_state+prior)%2
    ages = candidate-switches[prior-1] if len(candidate) else np.array([])
    remaining = np.full(len(candidate), np.inf)
    has_next = prior<len(switches)
    remaining[has_next] = switches[prior[has_next]]-candidate[has_next]
    candidate_phase=nearest_phase(candidate) if phase_enabled else np.full(len(candidate),np.nan)
    rows=[]
    for event in events:
        p = int(np.searchsorted(switches,event,side='left'))
        pre_state = int((initial_state+p)%2)
        age = float(event-switches[p-1]) if p else np.nan
        latency = float(switches[p]-event) if p<len(switches) else np.inf
        reason = ''
        if event-maximum<start_ms or event+maximum>stop_ms: reason='incomplete_observation'
        elif np.any(switches==event): reason='simultaneous_event_and_switch'
        elif p==0: reason='left_censored_state_age'
        selected = (states==pre_state)&(np.abs(ages-age)<=age_tolerance_ms) if not reason else np.zeros(len(candidate),bool)
        event_phase=float(nearest_phase([event])[0]) if phase_enabled else np.nan
        if phase_enabled:selected &= np.abs(candidate_phase-event_phase)<=phase_tolerance_ms
        if not reason and not selected.any(): reason='no_state_age_phase_match' if phase_enabled else 'no_state_age_match'
        count=int(selected.sum()); matched=not bool(reason)
        for horizon in horizons:
            observed = float(0<latency<horizon)
            expected = float(np.mean(remaining[selected]<horizon)) if matched else np.nan
            rows.append(dict(event_time_ms=float(event),window_ms=float(horizon),pre_state=pre_state,
                state_age_ms=age,next_switch_latency_ms=latency,matched=matched,exclude_reason=reason,
                n_control_times=count,n_control_runs=int(np.unique(prior[selected]).size),
                puff_phase_matched=bool(phase_enabled),event_puff_phase_ms=event_phase,
                mean_abs_phase_error_ms=float(np.mean(np.abs(candidate_phase[selected]-event_phase))) if matched and phase_enabled else np.nan,
                mean_control_age_ms=float(np.mean(ages[selected])) if matched else np.nan,
                mean_abs_age_error_ms=float(np.mean(np.abs(ages[selected]-age))) if matched else np.nan,
                observed_switch=observed,control_switch_probability=expected,
                excess_switch_pp=100*(observed-expected) if matched else np.nan))
    return rows


def puff_matched_control_tables(analyses,puff_times_by_path,config,*,cs_response_ms=(0.,100.)):
    rows=[]
    for a in analyses:
        s,c,state=a['session_data'],a['cell_idx'],a['state']; t=np.asarray(s['time_ms'],float)
        puffs=np.asarray(puff_times_by_path.get(s['path'],[]),float)
        switches=t[state['transition_idx']];cs=np.asarray(s['spike_times_cs'][c],float)
        result=match_state_age_controls(puffs,switches,initial_state=int(state['labels'][state['analysis_start_idx']]),
            start_ms=float(t[state['analysis_start_idx']]),stop_ms=float(t[state['analysis_stop_idx']-1]),
            horizons_ms=config['response_horizons_ms'],age_tolerance_ms=config['age_tolerance_ms'],
            candidate_step_ms=config['candidate_step_ms'],excluded_events_ms=puffs,
            exclusion_ms=config['puff_exclusion_ms'])
        for row in result:
            event=row['event_time_ms'];latency=row['next_switch_latency_ms']
            associated=cs[(cs>=event+cs_response_ms[0])&(cs<event+cs_response_ms[1])]-event
            row.update(experiment_folder=str(s.get('experiment_folder',s['dataset'])),dataset=s['dataset'],
                session=s['session'],cell=s['cell_names'][c],pre_state_name='Down' if row['pre_state']==0 else 'Up',
                cs_group=(f'CS in {cs_response_ms[0]:g}–{cs_response_ms[1]:g} ms' if len(associated)
                          else f'No CS in {cs_response_ms[0]:g}–{cs_response_ms[1]:g} ms'),
                puff_associated_cs=bool(len(associated)),first_cs_latency_ms=float(associated.min()) if len(associated) else np.nan,
                cs_precedes_first_switch=bool(len(associated) and 0<float(associated.min())<latency))
            response_cs=cs[(cs>event)&(cs<event+row['window_ms'])]-event
            row['n_cs_in_response_window']=int(len(response_cs))
            row['detected_cs_precedes_switch_in_response']=bool(row['observed_switch'] and
                len(response_cs) and np.any(response_cs<latency))
            row['cs_coincident_with_switch_in_response']=bool(row['observed_switch'] and
                len(response_cs) and np.any(response_cs==latency))
            rows.append(row)
    trials=pd.DataFrame(rows)
    if trials.empty:return trials,pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    keys=['experiment_folder','dataset','cell','window_ms']
    matched=trials.loc[trials.matched]
    aggregate=dict(n_trials=('matched','size'),observed_percent=('observed_switch',lambda x:100*x.mean()),
                   control_percent=('control_switch_probability',lambda x:100*x.mean()),
                   excess_switch_pp=('excess_switch_pp','mean'),mean_abs_age_error_ms=('mean_abs_age_error_ms','mean'))
    cells=matched.groupby(keys,as_index=False).agg(**aggregate)
    strata=matched.groupby(keys+['pre_state_name','cs_group'],as_index=False).agg(**aggregate)
    states=matched.groupby(keys+['pre_state_name'],as_index=False).agg(**aggregate)
    return trials,cells,strata,states


def cs_matched_control_tables(analyses,config,*,puff_times_by_path=None):
    """CS-versus-background switching, matched on state/age and available puff phase.

    Controls exclude +/-100 ms (configured) around recorded CS, including the
    source CS. They are non-CS exposure windows, not a CS-blockade experiment.
    Puff phase is the signed distance to the nearest recorded puff; matching
    this within a fixed tolerance reduces shared sensory-phase confounding.
    No-puff sessions explicitly use state/age matching alone. Neither remaining
    state duration nor the next transition is used for candidate selection.
    """
    rows=[]
    for a in analyses:
        s,c,state=a['session_data'],a['cell_idx'],a['state'];t=np.asarray(s['time_ms'],float)
        start=float(t[state['analysis_start_idx']]);stop=float(t[state['analysis_stop_idx']-1])
        cs=np.sort(np.asarray(s['spike_times_cs'][c],float));cs=cs[(cs>=start)&(cs<=stop)]
        puffs=np.asarray((puff_times_by_path or {}).get(s['path'],[]),float)
        use_phase=bool(config.get('match_puff_phase',True) and len(puffs))
        result=match_state_age_controls(cs,t[state['transition_idx']],
            initial_state=int(state['labels'][state['analysis_start_idx']]),start_ms=start,stop_ms=stop,
            horizons_ms=config['response_horizons_ms'],age_tolerance_ms=config['age_tolerance_ms'],
            candidate_step_ms=config['candidate_step_ms'],excluded_events_ms=cs,
            exclusion_ms=config['cs_exclusion_ms'],phase_events_ms=puffs,
            phase_tolerance_ms=config['puff_phase_tolerance_ms'] if use_phase else None)
        for row in result:
            row.update(event_type='cs',experiment_folder=str(s.get('experiment_folder',s['dataset'])),
                dataset=s['dataset'],session=s['session'],cell=s['cell_names'][c],
                pre_state_name='Down' if row['pre_state']==0 else 'Up')
            rows.append(row)
    columns=['experiment_folder','dataset','cell','window_ms','pre_state_name','matched',
        'observed_switch','control_switch_probability','excess_switch_pp','mean_abs_age_error_ms']
    trials=pd.DataFrame(rows)
    if trials.empty:
        return trials,pd.DataFrame(columns=columns),pd.DataFrame(columns=columns)
    matched=trials.loc[trials.matched]
    keys=['experiment_folder','dataset','cell','window_ms']
    aggregate=dict(n_trials=('matched','size'),observed_percent=('observed_switch',lambda x:100*x.mean()),
        control_percent=('control_switch_probability',lambda x:100*x.mean()),
        excess_switch_pp=('excess_switch_pp','mean'),mean_abs_age_error_ms=('mean_abs_age_error_ms','mean'))
    cells=matched.groupby(keys,as_index=False).agg(**aggregate)
    states=matched.groupby(keys+['pre_state_name'],as_index=False).agg(**aggregate)
    return trials,cells,states
