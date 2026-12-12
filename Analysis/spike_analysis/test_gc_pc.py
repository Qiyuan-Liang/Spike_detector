"""Direction, boundaries, masks, native bins and session pooling for GC-PC rates."""

import numpy as np
import pytest

from spike_analysis import load_session, load_settings
from spike_analysis.gc_pc import (
    gc_pc_triggered_rates, gc_burst_pc_regularity, gc_pc_ss_regularity, _pc_ss_cv2,
)


def _session(name='one', dt=1.):
    time = np.arange(0, 1000, dt)
    return dict(experiment_name='pair', experiment_folder='/pair', session_name=name,
                cell_names=['ROI1_UG', 'ROI2_UG'], cell_ids=['pair/ROI1', 'pair/ROI2'],
                n_cells=2, duration_ms=time[-1]-time[0], time_ms=time, fs=1000/dt,
                spike_times_ss=[np.array([120.]), np.array([100.])],
                spike_times_cs=[np.array([530.]), np.array([500.])])


def test_direction_units_and_all_four_combinations():
    table, audit, skipped = gc_pc_triggered_rates([_session()], load_settings())
    assert not skipped and len(audit) == 4
    assert len(table[['trigger_type', 'target_type']].drop_duplicates()) == 4
    ss = table[(table.trigger_type == 'SS') & (table.target_type == 'SS')]
    peak = ss.loc[ss.rate_hz.idxmax()]
    assert peak.lag_ms == 20
    assert peak['count'] == 1 and peak.exposure_s == .001 and peak.rate_hz == 1000
    assert peak.pc_cell == 'ROI1_UG' and peak.gc_cell == 'ROI2_UG'


def test_no_cross_session_pairs():
    first, second = _session('first'), _session('second')
    first['spike_times_ss'][0] = np.array([])
    second['spike_times_ss'][1] = np.array([])
    table, _, _ = gc_pc_triggered_rates([first, second], load_settings())
    part = table[(table.trigger_type == 'SS') & (table.target_type == 'SS')]
    assert part['count'].sum() == 0
    assert part.n_triggers.iloc[0] == 1


def test_target_masks_and_recording_boundaries_change_exposure():
    session = _session()
    session['ss_exclusion_mask'] = np.zeros((len(session['time_ms']), 2), dtype=bool)
    session['ss_exclusion_mask'][120, 0] = True
    session['spike_times_ss'][1] = np.array([0., 100.])
    table, _, _ = gc_pc_triggered_rates([session], load_settings())
    part = table[(table.trigger_type == 'SS') & (table.target_type == 'SS')]
    assert part['count'].sum() == 0
    assert part.loc[part.lag_ms == 20, 'contributing_triggers'].iloc[0] == 1
    assert part.loc[part.lag_ms == -100, 'contributing_triggers'].iloc[0] == 1
    session['spike_times_ss'][1] = np.array([100.])
    table, _, _ = gc_pc_triggered_rates([session], load_settings())
    part = table[(table.trigger_type == 'SS') & (table.target_type == 'SS')]
    assert part.loc[part.lag_ms == 20, 'exposure_s'].iloc[0] == 0
    assert np.isnan(part.loc[part.lag_ms == 20, 'rate_hz'].iloc[0])


def test_native_frame_exposure_removes_bin_grid_aliasing():
    session = _session(dt=.48)
    session['spike_times_ss'] = [session['time_ms'].copy(), session['time_ms'][::200]]
    table, _, _ = gc_pc_triggered_rates([session], load_settings())
    ss = table[(table.trigger_type == 'SS') & (table.target_type == 'SS')]
    np.testing.assert_allclose(ss.actual_bin_ms, 1.44, atol=1e-10)
    np.testing.assert_allclose(ss.rate_hz, 1000/.48, atol=1e-8)


def test_missing_or_ambiguous_roles_skip_without_relabeling():
    single = _session()
    single['cell_names'] = ['ROI1_UG']
    single['cell_ids'] = ['pair/ROI1']; single['n_cells'] = 1
    table, _, skipped = gc_pc_triggered_rates([single], load_settings())
    assert table.empty and skipped
    session = _session()
    table, _, skipped = gc_pc_triggered_rates([session], load_settings(), pc_roi='ROI1', gc_roi='ROI1')
    assert table.empty and 'different ROIs' in skipped[0]['reason']


def test_loader_retains_detector_masks_in_observed_sample_coordinates(tmp_path):
    time = np.arange(1200.)
    cs_mask = np.zeros((1200, 2), dtype=bool)
    ss_mask = np.zeros_like(cs_mask)
    cs_mask[250, 0] = True
    ss_mask[200, 1] = True
    spikes = np.empty(2, dtype=object)
    spikes[:] = [np.array([]), np.array([])]
    path = tmp_path / 'pair_analyzed.npz'
    np.savez(path, time_ms=time, raw_data=np.ones((1200, 2))*100., fs=1000.,
             cell_names=['ROI1_UG', 'ROI2_UG'], spike_times_ss=spikes,
             spike_times_cs=spikes, cs_exclusion_mask=cs_mask, ss_exclusion_mask=ss_mask)
    session = load_session(path)
    np.testing.assert_array_equal(session['ss_exclusion_mask'], ss_mask[150:-50])
    np.testing.assert_array_equal(session['cs_exclusion_mask'], cs_mask[150:-50])


def test_cv2_values_and_mask_gap_splitting():
    session = _session()
    session['spike_times_ss'][0] = np.array([10., 20., 40., 50.])
    _, centers, _, cv2 = _pc_ss_cv2(session, 0)
    np.testing.assert_allclose(centers, [20., 40.])
    np.testing.assert_allclose(cv2, [2/3, 2/3])
    session['ss_exclusion_mask'] = np.zeros((1000, 2), dtype=bool)
    session['ss_exclusion_mask'][30, 0] = True
    assert len(_pc_ss_cv2(session, 0)[-1]) == 0


def test_burst_proxy_phases_require_whole_triplets():
    session = _session()
    session['spike_times_ss'][0] = np.array([300., 350., 400., 490., 510., 600., 650., 700.])
    curves, trials, summaries, skipped = gc_burst_pc_regularity(
        [session], load_settings(), baseline_ms=(-250., -50.), response_ms=(50., 250.))
    assert not skipped and len(trials) == 1
    assert trials.pre_n_cv2.iloc[0] == trials.post_n_cv2.iloc[0] == 1
    assert trials.pre_cv2.iloc[0] == trials.post_cv2.iloc[0] == 0
    assert summaries.n_paired_events.iloc[0] == 1
    assert summaries.delta_cv2.iloc[0] == 0
    # The central-time PETH may show crossing-event ISI changes; paired phases do not.
    assert curves.cv2.max() > 0


def test_regularity_does_not_form_triplets_between_sessions():
    first, second = _session('first'), _session('second')
    first['spike_times_ss'][0] = np.array([400., 450.])
    second['spike_times_ss'][0] = np.array([550., 600.])
    curves, trials, summaries, _ = gc_burst_pc_regularity([first, second], load_settings())
    assert curves.n_cv2.sum() == 0
    assert trials.pre_cv2.isna().all() and trials.post_cv2.isna().all()
    assert summaries.n_paired_events.sum() == 0


def test_ss_regularity_uses_ss_triggers_not_cs_burst_proxies():
    session = _session()
    session['spike_times_ss'][0] = np.array([40., 60., 80., 120., 140., 160.])
    options = dict(window_ms=(-100., 100.), bin_ms=50.,
                   baseline_ms=(-90., -10.), response_ms=(10., 90.))
    curves, events, summaries, skipped = gc_pc_ss_regularity(
        [session], load_settings(), trigger_type='SS', **options)
    assert not skipped and events.gc_event_time_ms.tolist() == [100.]
    assert curves.trigger_type.eq('SS').all() and curves.n_triggers.eq(1).all()
    assert summaries.n_paired_events.iloc[0] == 1
    assert events.pre_cv2.iloc[0] == events.post_cv2.iloc[0] == 0
    _, cs_events, cs_summaries, _ = gc_pc_ss_regularity(
        [session], load_settings(), trigger_type='cs', **options)
    assert cs_events.gc_event_time_ms.tolist() == [500.]
    assert cs_summaries.n_paired_events.iloc[0] == 0


def test_ss_regularity_respects_trigger_mask_and_rejects_unknown_types():
    session = _session()
    session['ss_exclusion_mask'] = np.zeros((1000, 2), dtype=bool)
    session['ss_exclusion_mask'][100, 1] = True
    curves, events, summaries, _ = gc_pc_ss_regularity(
        [session], load_settings(), trigger_type='ss')
    assert curves.n_triggers.eq(0).all() and events.empty
    assert summaries.n_paired_events.iloc[0] == 0
    with pytest.raises(ValueError, match='trigger_type'):
        gc_pc_ss_regularity([session], load_settings(), trigger_type='burst')
