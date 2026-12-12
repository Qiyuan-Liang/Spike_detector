"""Known event timing and history-only matching invariants."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spike_analysis.bistability_events import switch_peth, match_state_age_controls


def _analysis(cell, events, switches, session='s'):
    t=np.arange(2001.,dtype=float); switches=np.asarray(switches,int)
    labels=np.searchsorted(switches,t,side='right')%2
    state=dict(analysis_start_idx=0,analysis_stop_idx=len(t),labels=labels,
        transition_idx=switches,transition_dir=np.array(['0->1' if i%2==0 else '1->0'
        for i in range(len(switches))],object))
    s=dict(time_ms=t,dataset='d',session=session,path=session,experiment_folder='experiment',
        cell_names=[cell],spike_times_cs=[np.asarray(events,float)])
    return dict(session_data=s,cell_idx=0,state=state)


def test_common_peth_exposure_and_full_window_edges():
    a=_analysis('a',[100.,1000.,1900.],[700,725,999,1000,1299,1300])
    summary,cells,inventory=switch_peth([a],'cs')
    assert len(summary)==48 and set(summary.time_ms)==set(np.arange(-287.5,300.,25.))
    assert inventory.n_eligible_events.item()==1
    assert np.isclose(summary.mean_rate_hz.sum()*.025,6.)
    assert cells.n_events.unique().tolist()==[1]
    with pytest.raises(ValueError):switch_peth([a],'cs',bin_ms=23.)


def test_equal_cell_weighting_and_session_pooling_with_zero_direction():
    # Cell a: one aligned switch in three CS events over two sessions.
    # Cell b: one aligned switch in one CS event. Equal-cell rate = (1/3+1)/2 / .025.
    analyses=[_analysis('a',[1000.],[1000],'s1'),_analysis('a',[500.,600.],[],'s2'),
              _analysis('b',[1000.],[1000],'s3')]
    summary,cells,_=switch_peth(analyses,'cs')
    peak=summary.loc[summary.direction.eq('Down→up')&summary.time_ms.eq(12.5)].iloc[0]
    assert np.isclose(peak.mean_rate_hz,(1/3+1)/2/.025)
    assert peak.n_cells==2 and peak.n_events==4
    assert (summary.loc[summary.direction.eq('Up→down'),'mean_rate_hz']==0).all()


def test_natural_short_states_return_without_an_event_effect():
    switches=np.arange(100.,2000.,100.)
    rows=match_state_age_controls([850.],switches,initial_state=0,start_ms=0.,stop_ms=2100.,
        horizons_ms=[50.,100.,300.],candidate_step_ms=10.,age_tolerance_ms=25.,
        excluded_events_ms=[850.],exclusion_ms=(-300.,600.))
    assert all(row['matched'] for row in rows)
    assert all(row['mean_abs_age_error_ms']<=25. for row in rows)
    for row in rows:
        if row['window_ms']>=100:
            assert row['observed_switch']==row['control_switch_probability']==1.
            assert row['excess_switch_pp']==0.
    # Controls near their natural return are not removed based on future outcome.
    assert 0<rows[0]['control_switch_probability']<1
    assert rows[0]['observed_switch']==0. # exact 50-ms endpoint is outside [0,50)


def test_censored_age_coincidence_and_no_future_observation_are_reported():
    rows=match_state_age_controls([50.,100.,2090.],np.arange(100.,2000.,100.),
        initial_state=0,start_ms=0.,stop_ms=2100.,horizons_ms=[50.])
    assert [r['exclude_reason'] for r in rows]==['left_censored_state_age',
        'simultaneous_event_and_switch','incomplete_observation']
    assert not any(r['matched'] for r in rows)
    assert all(np.isnan(r['control_switch_probability']) for r in rows)


def test_state_trace_interpolates_both_saved_ss_and_cs_peaks():
    from spike_analysis.bistability import adaptive_state_trace
    t=np.arange(2000)/1000
    baseline=.01*np.sin(2*np.pi*2*t)
    contaminated=baseline.copy();contaminated[400]=1e6;contaminated[600]=-1e6
    config=dict(window_ms=1000.,lp=10.,baseline='median')
    reference,mask=adaptive_state_trace(baseline,1000.,[600.],[400.],negative_going=True,config=config)
    recovered,mask2=adaptive_state_trace(contaminated,1000.,[600.],[400.],negative_going=True,config=config)
    assert mask[400] and mask[600] and np.array_equal(mask,mask2)
    np.testing.assert_allclose(recovered,reference,atol=1e-12)


def test_sensory_phase_match_selects_other_puffs_not_the_source_cs():
    switches=np.arange(100.,2000.,100.)
    row=match_state_age_controls([850.],switches,initial_state=0,start_ms=0.,stop_ms=2100.,
        horizons_ms=[100.],age_tolerance_ms=10.,candidate_step_ms=5.,
        excluded_events_ms=[850.],exclusion_ms=(-100.,100.),
        phase_events_ms=[500.,1500.],phase_tolerance_ms=5.)[0]
    assert row['matched'] and row['puff_phase_matched']
    assert row['event_puff_phase_ms']==350.
    assert row['mean_abs_phase_error_ms']<=5.
    assert row['n_control_runs']==1 # comparable phase in a different state run
    assert row['observed_switch']==row['control_switch_probability']==1.
    assert row['excess_switch_pp']==0.


def test_cs_control_tables_distinguish_phase_matching_and_no_puff_fallback():
    from spike_analysis.bistability_events import cs_matched_control_tables
    cfg=dict(response_horizons_ms=[100.],age_tolerance_ms=10.,candidate_step_ms=5.,
             cs_exclusion_ms=(-100.,100.),match_puff_phase=True,puff_phase_tolerance_ms=5.)
    a=_analysis('a',[850.],np.arange(100,2000,100))
    with_phase,cells,states=cs_matched_control_tables([a],cfg,puff_times_by_path={'s':[500.,1500.]})
    assert with_phase.puff_phase_matched.all() and len(cells)==len(states)==1
    assert cells.excess_switch_pp.item()==0.
    no_phase,_,_=cs_matched_control_tables([a],cfg,puff_times_by_path={})
    assert not no_phase.puff_phase_matched.any() and no_phase.matched.all()
    empty,empty_cells,empty_states=cs_matched_control_tables([_analysis('a',[],[])],cfg)
    assert empty.empty and empty_cells.empty and empty_states.empty
