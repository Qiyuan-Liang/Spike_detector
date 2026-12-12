"""Scientific and notebook regression checks for sensor comparisons."""
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest

from spike_analysis import load_settings
from spike_analysis.comparison import (
    bootstrap_comparisons, collect_sensors, comparison_config, event_extractor,
    mean_difference_bootstrap, metric_datapoints, metric_figure, one_sided_bootstrap, waveform_figure,
)


def config():
    return copy.deepcopy(load_settings()['comparison'])


def test_bootstrap_direction_and_wrong_prespecified_tail():
    a = np.linspace(-1, 1, 16)
    b = a + 2
    positive = one_sided_bootstrap(a, b, n_resamples=5000, seed=10)
    negative = one_sided_bootstrap(b, a, n_resamples=5000, seed=10)
    assert positive['alternative'] == 'greater'
    assert negative['alternative'] == 'less'
    assert positive['p_one_sided'] == pytest.approx(1/5001)
    assert positive['p_selection_adjusted'] == pytest.approx(2/5001)
    assert positive['ci_low'] > 0 and negative['ci_high'] < 0
    assert one_sided_bootstrap(a, b, direction='less', n_resamples=5000)['p_one_sided'] > .99
    assert positive == one_sided_bootstrap(a, b, n_resamples=5000, seed=10)


def test_bootstrap_equal_means_and_missing_units():
    a = np.linspace(-2, 2, 21)
    result = one_sided_bootstrap(a, a, n_resamples=10000)
    assert .45 < result['p_one_sided'] < .55
    assert result['p_selection_adjusted'] > .9
    assert np.isnan(one_sided_bootstrap([1, np.nan], [2, 3])['p_one_sided'])
    assert one_sided_bootstrap([1, 1], [2, 2])['status'] == 'no within-group variation'


def test_two_sided_bootstrap_counts_absolute_null_tail():
    # Unequal, skewed groups: reproduce the null and count both tails directly.
    a, b = np.array([0., 0., 1., 6.]), np.array([0., 2., 3., 4., 9.])
    count, seed = 1000, 13  # one chunk, so the reference RNG order is exact
    rng = np.random.default_rng(seed)
    null = ((b-b.mean())[rng.integers(0, len(b), (count, len(b)))].mean(axis=1)
            - (a-a.mean())[rng.integers(0, len(a), (count, len(a)))].mean(axis=1))
    effect = b.mean()-a.mean()
    expected = (1 + np.count_nonzero(abs(null) >= abs(effect)))/(count+1)
    result = mean_difference_bootstrap(a, b, n_resamples=count, seed=seed)
    assert result['alternative'] == result['direction_mode'] == 'two-sided'
    assert result['p_two_sided'] == result['p_raw'] == expected
    assert np.isnan(result['p_one_sided']) and np.isnan(result['p_selection_adjusted'])
    assert result == mean_difference_bootstrap(a, b, n_resamples=count, seed=seed)
    # Reflecting both groups changes the effect's sign, but not a two-sided P.
    reflected = mean_difference_bootstrap(-a, -b, n_resamples=count, seed=seed)
    assert reflected['difference_b_minus_a'] == -effect
    assert reflected['p_two_sided'] == expected
    assert mean_difference_bootstrap(a, a, n_resamples=count)['p_two_sided'] == 1
    assert np.isnan(mean_difference_bootstrap([1], b)['p_two_sided'])


@pytest.mark.parametrize('polarity,sign', [('negative', -1), ('positive', 1)])
def test_fallback_polarity_controls_peak_amplitude_snr_and_width(tmp_path, polarity, sign):
    rng = np.random.default_rng(22)
    x = np.arange(1200)
    baseline = np.full((len(x), 2), 100.)
    event = 10*np.exp(-.5*((x-400)/3)**2)
    raw = baseline + rng.normal(0, .2, baseline.shape) + sign*event[:, None]
    np.savez(tmp_path/'trace_analyzed.npz', raw_data=raw, baseline_traces=baseline, fs=1000.,
             analysis_settings_json=json.dumps({'negative_going': sign < 0}),
             spike_times_ss=np.array([[400.], [400.]]), spike_times_cs=np.array([[], []]),
             ss_traces=np.column_stack([event, 2*event]))
    cfg = config()
    rows, waves = event_extractor(cfg, {'polarity': polarity})(tmp_path, 'sensor')
    assert len(rows) == 2
    assert all(9 < r['minus_dff_percent'] < 11 for r in rows)
    assert all(r['snr'] > 20 and 5 < r['fwhm_ms'] < 9 for r in rows)
    assert all(np.max(w['waveform']) > 9 for w in waves)
    other = 'positive' if polarity == 'negative' else 'negative'
    with pytest.raises(ValueError, match='polarity disagrees'):
        event_extractor(cfg, {'polarity': other})(tmp_path, 'sensor')


def write_saved(path, polarity='positive'):
    wave = np.array([0., 1., 2., 1., 0.])
    np.savez(path, fs=1000.,
             analysis_settings_json=json.dumps({'negative_going': polarity == 'negative'}),
             event_minus_dff_percent_ss=np.array([[2., np.nan, 4.]]),
             event_snr_ss=np.array([[20., 30., 40.]]),
             event_fwhm_ss=np.array([[1., 2., 3.]]),
             event_waveforms_minus_dff_percent_ss=np.array([[wave, wave, wave]]))


def test_saved_positive_metrics_are_not_flipped_and_nan_alignment_preserved(tmp_path):
    path = tmp_path/'saved_analyzed.npz'
    write_saved(path)
    cfg = config()
    cfg['spike_types'] = ['SS']
    rows, waves = event_extractor(cfg, {'polarity': 'positive'})(tmp_path, 'ASAP6')
    assert np.isnan(rows[1]['minus_dff_percent'])
    assert rows[1]['snr'] == 30 and rows[2]['minus_dff_percent'] == 4
    assert max(waves[0]['waveform']) == 2
    with pytest.raises(ValueError, match='polarity disagrees'):
        event_extractor(cfg, {'polarity': 'negative'})(tmp_path, 'ASAP6')


def synthetic_table():
    rows = []
    for group, offset in [('ASAP5', 0), ('ASAP6', 2), ('ASAP7y', 4)]:
        for experiment in ['e1', 'e2']:
            for cell in range(3):
                for st in ['SS', 'CS']:
                    for event in range(4):
                        rows.append(dict(group=group, experiment=experiment,
                            file_path=f'/{group}/{experiment}/session', cell=cell,
                            spike_type=st, minus_dff_percent=cell+event+offset+1,
                            snr=cell+event+offset+2, fwhm_ms=cell/2+event/4+offset+1))
    return pd.DataFrame(rows)


def test_three_sensor_pairs_holm_and_independent_units():
    cfg = config()
    cfg['bootstrap']['n_resamples'] = 1000
    sensors = cfg['sensors']
    events = synthetic_table()
    result, points = bootstrap_comparisons(events, sensors, cfg)
    assert len(points) == 36  # 3 sensors * 2 experiments * 3 cells * 2 types
    assert len(result) == 18  # 3 pairs * 2 types * 3 metrics
    assert set(result.alternative) == {'greater'}
    assert set(result.n_a) == {6}
    assert np.all(result.p_holm >= result.p_selection_adjusted)
    assert np.allclose(result.p_display, result.p_selection_adjusted)
    grouped = metric_datapoints(events, 'experiment')
    assert len(grouped) == 12
    cfg['bootstrap']['unit'] = 'experiment'
    result, points = bootstrap_comparisons(events, sensors, cfg)
    assert set(result.n_a) == {2}


def test_fixed_direction_keeps_opposite_effect_and_holm_family():
    cfg = config()
    cfg['p_value_test'] = 'bootstrap'
    cfg['bootstrap'].update(direction='greater', report='p_holm',
                            pairs=[('ASAP5', 'ASAP7y')], n_resamples=2000)
    comparison_config({'comparison': cfg})
    events = synthetic_table()
    events.loc[events.group == 'ASAP7y', 'fwhm_ms'] -= 20
    sensors = [s for s in cfg['sensors'] if s['name'] in {'ASAP5', 'ASAP7y'}]
    result, points = bootstrap_comparisons(events, sensors, cfg)
    assert len(result) == 6
    assert set(result.alternative) == {'greater'}
    assert set(result.hypothesis) == {'ASAP7y > ASAP5'}
    assert np.allclose(result.p_selection_adjusted, result.p_one_sided)
    widths = result[result.metric == 'fwhm_ms']
    assert (widths.difference_b_minus_a < 0).all()
    assert (widths.p_one_sided > .99).all()
    order = result.sort_values('p_one_sided').index
    expected = np.minimum(1, np.maximum.accumulate(
        (6 - np.arange(6)) * result.loc[order, 'p_one_sided'].to_numpy()))
    assert np.allclose(result.loc[order, 'p_holm'], expected)
    assert np.allclose(result.p_display, result.p_holm)
    fig = metric_figure(points, sensors, cfg, results=result)
    footer = fig._supxlabel.get_text()
    assert 'fixed direction (ASAP7y > ASAP5)' in footer
    assert 'Holm-adjusted P' in footer and 'selection' not in footer
    with pytest.raises(ValueError, match='precomputed bootstrap results'):
        metric_figure(points, sensors, cfg)


def test_two_sided_holm_opposite_effects_and_figure_labels():
    cfg = config()
    cfg['bootstrap'].update(direction='two-sided', report='p_holm',
                            pairs=[('ASAP5', 'ASAP7y')], n_resamples=2000)
    comparison_config({'comparison': cfg})
    events = synthetic_table()
    events.loc[events.group == 'ASAP7y', 'fwhm_ms'] -= 20
    sensors = [s for s in cfg['sensors'] if s['name'] in {'ASAP5', 'ASAP7y'}]
    result, points = bootstrap_comparisons(events, sensors, cfg)
    assert len(result) == 6
    assert set(result.alternative) == {'two-sided'}
    assert set(result.hypothesis) == {'ASAP7y ≠ ASAP5'}
    assert np.allclose(result.p_raw, result.p_two_sided)
    assert result.p_one_sided.isna().all() and result.p_selection_adjusted.isna().all()
    assert (result[result.metric == 'fwhm_ms'].difference_b_minus_a < 0).all()
    assert (result.p_two_sided < .01).all()  # detect either sign, including narrower FWHM
    order = result.sort_values('p_two_sided').index
    expected = np.minimum(1, np.maximum.accumulate(
        (6 - np.arange(6)) * result.loc[order, 'p_two_sided'].to_numpy()))
    assert np.allclose(result.loc[order, 'p_holm'], expected)
    assert np.allclose(result.p_display, result.p_holm)
    fig = metric_figure(points, sensors, cfg, results=result)
    footer = fig._supxlabel.get_text()
    assert 'two-sided (ASAP7y ≠ ASAP5)' in footer
    assert 'Holm-adjusted P' in footer and 'selection' not in footer
    cfg['bootstrap']['report'] = 'p_two_sided'
    comparison_config({'comparison': cfg})
    raw, _ = bootstrap_comparisons(events, sensors, cfg)
    assert np.allclose(raw.p_display, raw.p_two_sided)
    cfg['bootstrap']['report'] = 'p_one_sided'
    with pytest.raises(ValueError, match='Two-sided bootstrap report'):
        comparison_config({'comparison': cfg})


def test_collection_keeps_same_basename_separate_and_supports_optional_sensor(tmp_path, capsys):
    cfg = config()
    cfg['spike_types'] = ['SS']
    for sensor in cfg['sensors']:
        folder = tmp_path/sensor['name']/'spike_detection'
        folder.mkdir(parents=True)
        write_saved(folder/'same_analyzed.npz', sensor['polarity'])
        sensor['folders'] = [str(folder.parent)]
    events, waves, sensors = collect_sensors(cfg)
    assert len(sensors) == 3 and events.file_path.nunique() == 3
    assert all(w['sampling_rate_hz'] == 1000. and w['peak_index'] == 2 for w in waves)
    assert len(metric_datapoints(events)) == 3
    cfg['sensors'][1]['folders'] = []
    assert len(collect_sensors(cfg)[2]) == 2
    assert 'Skipped ASAP6' in capsys.readouterr().out


def test_waveform_display_crop_preserves_native_time_and_sampling_rate():
    cfg = config()
    cfg['spike_types'] = ['CS']
    cfg['waveform_windows_ms']['CS'] = 30.
    cfg['waveform_show_sem'] = False
    sensor = cfg['sensors'][0]
    waves = []
    # The same physical Gaussian spike in 50/100-ms exports at 1/2 kHz.
    # Cropping either to +/-15 ms must retain its 3-ms time constant.
    for fs, half_samples in [(1000., 25), (2000., 100)]:
        t = (np.arange(2*half_samples+1)-half_samples)*1000/fs
        waves.append(dict(group=sensor['name'], spike_type='CS',
                          waveform=10*np.exp(-.5*(t/3)**2),
                          sampling_rate_hz=fs, peak_index=half_samples))
    fig = waveform_figure(waves, [sensor], cfg)
    line = fig.axes[0].lines[0]
    t, y = line.get_xdata(), line.get_ydata()
    assert t[np.argmax(y)] == pytest.approx(0.)
    assert y[np.argmin(np.abs(t-5))] == pytest.approx(10*np.exp(-.5*(5/3)**2))
    assert line.get_label().endswith('(n=2)')


def test_event_bootstrap_rejected_and_bad_polarity_rejected():
    settings = load_settings()
    settings['comparison']['bootstrap']['unit'] = 'event'
    with pytest.raises(ValueError, match='not independent'):
        comparison_config(settings)
    settings['comparison']['bootstrap']['unit'] = 'experiment'
    settings['comparison']['sensors'][1]['polarity'] = 'unknown'
    with pytest.raises(ValueError, match='polarity'):
        comparison_config(settings)


def test_reference_layout_and_three_group_overview(tmp_path):
    import matplotlib.pyplot as plt
    cfg = config()
    cfg['bootstrap']['n_resamples'] = 1000
    events = synthetic_table()
    results, points = bootstrap_comparisons(events, cfg['sensors'], cfg)
    pair = cfg['sensors'][::2]
    pair_result = results[(results.group_a == 'ASAP5') & (results.group_b == 'ASAP7y')]
    fig = metric_figure(points, pair, cfg, results=pair_result)
    assert len(fig.axes) == 6
    assert all(len(ax.patches) == 2 for ax in fig.axes)
    assert all(ax.xaxis.get_major_ticks()[0].tick1line.get_visible() for ax in fig.axes)
    assert all(ax.yaxis.get_major_ticks()[0].tick1line.get_visible() for ax in fig.axes)
    assert all(len(ax.texts) >= 1 and ax.texts[0].get_text().startswith('P') for ax in fig.axes)
    fig.savefig(tmp_path/'pair.png')
    plt.close(fig)
    fig = metric_figure(points, cfg['sensors'], cfg)
    assert all(len(ax.patches) == 3 for ax in fig.axes)
    assert all(len(ax.get_xticks()) == 3 for ax in fig.axes)
    plt.close(fig)


def test_saved_metric_banks_do_not_require_waveforms_or_raw_data(tmp_path):
    path = tmp_path/'partial_analyzed.npz'
    np.savez(path, fs=1000., cell_names=['single'],
             event_minus_dff_percent_cs=np.array([10., 12.]),
             event_snr_cs=np.array([4., 5.]), event_fwhm_cs=np.array([6., np.nan]))
    cfg = config()
    cfg['spike_types'] = ['CS']
    inventory = []
    rows, waves = event_extractor(cfg, {'polarity': 'negative'})(tmp_path, 'sensor', inventory=inventory)
    assert len(rows) == 2 and {row['cell'] for row in rows} == {0}
    assert rows[0]['minus_dff_percent'] == 10 and np.isnan(rows[1]['fwhm_ms'])
    assert not waves
    assert len(inventory) == 1 and inventory[0]['n_valid_fwhm'] == 1


def test_partial_cells_recomputed_without_overwriting_saved_nan_widths(tmp_path):
    x = np.arange(300)
    wave = 10*np.exp(-.5*((x-100)/3)**2)
    raw = np.column_stack([100-wave+0.1*np.sin(x), 100-wave+0.1*np.cos(x)])
    bank = np.empty(2, dtype=object)
    bank[0], bank[1] = np.array([11.]), np.array([])
    widths = np.empty(2, dtype=object)
    widths[0], widths[1] = np.array([np.nan]), np.array([])
    np.savez(tmp_path/'partial_analyzed.npz', fs=1000., raw_data=raw,
             processed_raw_data=np.empty((0, 0)), baseline_traces=np.full(raw.shape, 100.),
             time_ms=2000.+x, spike_times_cs=np.array([[2100.], [2100.]]),
             cell_names=['saved', 'legacy'], event_minus_dff_percent_cs=bank,
             event_fwhm_cs=widths)
    cfg = config()
    cfg['spike_types'] = ['CS']
    inventory = []
    rows, waves = event_extractor(cfg, {'polarity': 'negative'})(tmp_path, 'sensor', inventory=inventory)
    assert len(rows) == 2 and len(waves) == 2
    assert rows[0]['minus_dff_percent'] == 11 and np.isnan(rows[0]['fwhm_ms'])
    assert rows[0]['snr'] > 20
    assert 9 < rows[1]['minus_dff_percent'] < 11 and rows[1]['fwhm_ms'] > 5
    assert rows[0]['metric_source'] == 'saved_plus_fallback'
    assert rows[1]['metric_source'] == 'fallback_recomputed'
    assert all(r['status'] == 'compatibility_recomputed' for r in inventory)


def test_inventory_includes_zero_event_cells_without_zero_imputation(tmp_path):
    from spike_analysis.comparison import loading_summary
    cfg = config()
    cfg['spike_types'] = ['CS']
    sensor = {'polarity': 'negative'}
    np.savez(tmp_path/'empty_analyzed.npz', fs=1000., raw_data=np.ones((50, 2)),
             cell_names=['no_events_1', 'no_events_2'], spike_times_cs=np.empty((2, 0)))
    inventory = []
    rows, waves = event_extractor(cfg, sensor)(tmp_path, 'ASAP5', inventory=inventory)
    assert rows == [] and waves == []
    assert len(inventory) == 2
    assert all(r['status'] == 'no_detected_events' for r in inventory)
    summary = loading_summary(pd.DataFrame(inventory)).iloc[0]
    assert summary.loaded_trace_cells == 2 and summary.cells_with_amplitude == 0


def test_flat_single_cell_events_with_nonzero_time_origin(tmp_path):
    x = np.arange(350)
    raw = 100.-10*np.exp(-.5*((x-100)/3)**2)-10*np.exp(-.5*((x-250)/3)**2)+0.1*np.sin(x)
    np.savez(tmp_path/'legacy_analyzed.npz', fs=1000., raw_data=raw,
             baseline_traces=np.full(len(raw), 100.), time_ms=x+10000.,
             spike_times_ss=np.array([10100., 10250.]))
    cfg = config()
    cfg['spike_types'] = ['SS']
    rows, waves = event_extractor(cfg, {'polarity': 'negative'})(tmp_path, 'sensor')
    assert len(rows) == 2 and len(waves) == 2
    assert {r['cell'] for r in rows} == {0}
    assert all(9 < r['minus_dff_percent'] < 11 for r in rows)


def test_nested_final_file_search_excludes_autosaves(tmp_path):
    from spike_analysis.comparison import find_analyzed_files
    final = tmp_path/'experiment'/'spike_detection'
    snapshots = tmp_path/'spike_detection'/'_temporary_detection'
    hidden = tmp_path/'.archive'
    for folder in (final, snapshots, hidden):
        folder.mkdir(parents=True)
        (folder/'session_analyzed.npz').touch()
    assert find_analyzed_files(tmp_path) == []
    assert find_analyzed_files(tmp_path, recursive=True) == [(final/'session_analyzed.npz').resolve()]


@pytest.mark.parametrize('spike_type', ['SS', 'CS'])
def test_shared_snr_matches_gui_and_masks_burst_baseline(spike_type):
    from spike_detector.utils.processing import compute_event_snrs, EVENT_SNR_POLICY
    from spike_analysis.comparison import masked_event_snrs, comparison_snr_policy
    policy = comparison_snr_policy({})
    assert all(policy[key] == EVENT_SNR_POLICY[key] for key in policy)
    trace = np.random.default_rng(7).normal(0, 1, 600)
    trace[140:159] += 100
    trace[231:238] += 100
    trace[250] = 8
    ss_peaks, cs_peaks = [233, 250], [140, 250]
    expected = compute_event_snrs(dict(ss_peaks=ss_peaks, cs_peaks=cs_peaks),
                                  spike_type, 1000., trace_override=trace)
    result = masked_event_snrs(trace, ss_peaks, cs_peaks, spike_type, 1000., policy)
    np.testing.assert_allclose([r['snr'] for r in result], expected, equal_nan=True)
    assert result[1]['snr'] > 5 and result[1]['snr_noise_source'] == 'local_masked'


def test_recomputed_snr_overrides_old_exports_without_changing_other_metrics(tmp_path):
    x = np.arange(600)
    raw = 100.-10*np.exp(-.5*((x-300)/3)**2)+np.random.default_rng(2).normal(0, .2, len(x))
    np.savez(tmp_path/'old_analyzed.npz', fs=1000., raw_data=raw,
             baseline_traces=np.full(len(raw), 100.), time_ms=x+2000.,
             spike_times_ss=np.array([2300.]), spike_times_cs=np.array([2300.]),
             event_minus_dff_percent_ss=np.array([12.]), event_fwhm_ss=np.array([3.]),
             event_snr_ss=np.array([999.]))
    cfg = config()
    cfg.update(snr_source='recompute', spike_types=['SS'])
    rows, _ = event_extractor(cfg, {'polarity': 'negative'})(tmp_path, 'sensor')
    assert len(rows) == 1
    assert rows[0]['snr'] != 999 and np.isfinite(rows[0]['snr'])
    assert rows[0]['saved_snr'] == 999 and rows[0]['snr_source'] == 'recomputed_shared_policy'
    assert rows[0]['minus_dff_percent'] == 12 and rows[0]['fwhm_ms'] == 3
    assert rows[0]['snr_status'] == 'ok'


def test_recomputed_snr_does_not_reuse_saved_value_when_raw_is_missing(tmp_path):
    np.savez(tmp_path/'old_analyzed.npz', fs=1000., cell_names=['single'],
             spike_times_cs=np.array([200.]), event_snr_cs=np.array([999.]),
             event_minus_dff_percent_cs=np.array([12.]), event_fwhm_cs=np.array([3.]))
    cfg = config()
    cfg.update(snr_source='recompute', spike_types=['CS'])
    rows, _ = event_extractor(cfg, {'polarity': 'negative'})(tmp_path, 'sensor')
    assert np.isnan(rows[0]['snr']) and rows[0]['saved_snr'] == 999
    assert rows[0]['snr_status'] == 'missing_trace_or_event_times'


def test_snr_noise_fallback_and_insufficient_baseline_match_gui():
    from spike_detector.utils.processing import compute_event_snrs
    from spike_analysis.comparison import masked_event_snrs, comparison_snr_policy
    trace = np.random.default_rng(9).normal(0, 1, 600)
    exclusion = np.zeros(len(trace), bool)
    exclusion[100:245] = True
    exclusion[225:235] = False
    policy = comparison_snr_policy({})
    result = masked_event_snrs(trace, [250], [], 'SS', 1000., policy, exclusion)
    expected = compute_event_snrs(dict(ss_peaks=[250], cs_peaks=[], ss_exclusion_mask=exclusion),
                                  'SS', 1000., trace_override=trace)
    assert result[0]['snr'] == pytest.approx(expected[0])
    assert result[0]['snr_noise_source'] == 'recording_masked'
    exclusion[225:245] = True
    result = masked_event_snrs(trace, [250], [], 'SS', 1000., policy, exclusion)
    assert np.isnan(result[0]['snr']) and result[0]['snr_status'] == 'insufficient_clean_baseline'


@pytest.mark.parametrize('ties', [False, True])
def test_rank_sum_unpaired_counts_methods_holm_and_footer(ties):
    from scipy import stats
    from spike_analysis.comparison import rank_sum_comparisons
    cfg = config()
    cfg['rank_sum'] = dict(unit='recording_cell', pairs=[('ASAP5', 'ASAP7y')],
                           method='auto', use_continuity=True, report='p_holm')
    events = synthetic_table()
    if not ties:
        events['snr'] += np.arange(len(events)) * .001
    sensors = [s for s in cfg['sensors'] if s['name'] in {'ASAP5', 'ASAP7y'}]
    result, points = rank_sum_comparisons(events, sensors, cfg)
    assert len(result) == 6 and set(result.n_a) == {6} and set(result.n_b) == {6}
    row = result[(result.spike_type == 'SS') & (result.metric == 'snr')].iloc[0]
    method = 'asymptotic' if ties else 'exact'
    assert row.method_used == method and bool(row.ties) == ties
    sub = points[points.spike_type == 'SS']
    expected = stats.mannwhitneyu(sub.loc[sub.group == 'ASAP5', 'snr'],
                                  sub.loc[sub.group == 'ASAP7y', 'snr'],
                                  alternative='two-sided', method=method, use_continuity=True)
    assert row.p_raw == expected.pvalue and row.u_a == expected.statistic
    order = result.p_raw.sort_values().index
    adjusted = np.minimum(1, np.maximum.accumulate((6-np.arange(6))*result.loc[order, 'p_raw']))
    assert np.allclose(result.loc[order, 'p_holm'], adjusted)
    assert np.allclose(result.p_display, result.p_holm)
    fig = metric_figure(points, sensors, cfg, results=result)
    assert 'Wilcoxon rank-sum' in fig._supxlabel.get_text()
    assert 'Bootstrap' not in fig._supxlabel.get_text()
    if ties:
        cfg['rank_sum']['method'] = 'exact'
        with pytest.raises(ValueError, match='ties'):
            rank_sum_comparisons(events, sensors, cfg)
