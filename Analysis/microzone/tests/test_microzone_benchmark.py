import numpy as np
import pandas as pd

from microzone.tools.benchmark import (
    _split_half_reliability,
    _sttc_matrix,
    _sttc_matrix_intervals,
    _unmasked_intervals,
    paired_session_bootstrap,
    fuse_views,
    cluster_similarity,
)


def _matrix(values):
    result = np.eye(4)
    upper = np.triu_indices(4, 1)
    result[upper] = values
    result[(upper[1], upper[0])] = values
    return result


def test_updated_bank_sttc_reuses_coverage_without_changing_interval_statistic():
    from microzone.tools.updated_bank import fast_sttc
    rng = np.random.default_rng(291)
    intervals = [(150., 900.), (1300., 2000.), (2500., 2950.)]
    for _ in range(5):
        trains = [rng.uniform(0, 3000, size=rng.integers(0, 25)) for _ in range(7)]
        for dt in (5., 10., 28., 50.):
            np.testing.assert_allclose(
                fast_sttc(trains, dt, intervals),
                _sttc_matrix_intervals(trains, dt, intervals), atol=2e-15,
            )


def test_cs_loader_and_inventory_exclude_recording_boundary_events(tmp_path):
    from microzone.tools.benchmark import inventory_dataset, load_dataset

    folder = tmp_path / 'spike_detection'
    folder.mkdir()
    saved_mask = np.ones(1000, dtype=bool)
    saved_mask[:100] = False
    saved_mask[-10:] = False
    spikes = np.asarray([[10., 150., 500., 949., 950.]] * 2, dtype=object)
    np.savez(folder / 'test_analyzed.npz', time_ms=np.arange(1000.), fs=1000.,
             cell_names=['A', 'B'], spike_times_cs=spikes, analysis_valid_mask=saved_mask)
    dataset = load_dataset(tmp_path)
    np.testing.assert_array_equal(dataset.sessions[0].time_ms, np.arange(150., 950.))
    np.testing.assert_array_equal(dataset.sessions[0].spike_times_cs[0], [150., 500., 949.])
    assert inventory_dataset(tmp_path)['total_cs_events'] == 6


def test_coordinates_use_first_recording_export_and_match_roi_order(tmp_path):
    from microzone.tools.benchmark import _coordinate_files, _load_coordinates_with_source

    # Create files out of acquisition order; lexicographic sorting would put
    # recording 10 before recording 2.  Later exports must not be averaged in.
    for index in (10, 2, 1):
        pd.DataFrame({
            'ROI': ['ROI2', 'ROI1'],
            'Center_um_X': [index + 20.0, index + 10.0],
            'Center_um_Y': [-20.0, -10.0],
        }).to_csv(tmp_path / f'MZ_puff_{index}_coordinates.csv', index=False)
    (tmp_path / '._MZ_puff_0_coordinates.csv').write_text('hidden resource fork')
    files = _coordinate_files(tmp_path)
    assert [path.name for path in files] == [
        'MZ_puff_1_coordinates.csv', 'MZ_puff_2_coordinates.csv', 'MZ_puff_10_coordinates.csv'
    ]
    coordinates, source = _load_coordinates_with_source(tmp_path, ['ROI1_UR', 'ROI2_UG'])
    assert source == files[0]
    np.testing.assert_array_equal(coordinates, [[11.0, -10.0], [21.0, -20.0]])


def test_legacy_coordinate_names_remain_supported(tmp_path):
    from microzone.tools.benchmark import _load_coordinates_with_source

    source = tmp_path / 'session_roi_coords.csv'
    pd.DataFrame({'ROI': ['ROI1'], 'Center_um_X': [3.0], 'Center_um_Y': [4.0]}).to_csv(source, index=False)
    coordinates, selected = _load_coordinates_with_source(tmp_path, ['ROI1_UR'])
    assert selected == source
    np.testing.assert_array_equal(coordinates, [[3.0, 4.0]])


def test_balanced_split_half_is_reproducible_and_non_overlapping():
    matrices = [_matrix(np.arange(6, dtype=float) + offset) for offset in range(6)]
    first = _split_half_reliability(matrices, n_splits=100, rng_seed=7)
    second = _split_half_reliability(matrices, n_splits=100, rng_seed=7)
    assert first == second
    assert 0.99 <= first <= 1.0


def test_puff_mask_removes_synchrony_confined_to_event_window():
    a = np.array([1000.0, 1010.0, 1020.0, 2000.0, 4000.0])
    b = np.array([1001.0, 1011.0, 1021.0, 2500.0, 4500.0])
    whole = _sttc_matrix([a, b], 5.0, 0.0, 5000.0)[0, 1]
    intervals = _unmasked_intervals(0.0, 5000.0, np.array([1000.0]), (-100.0, 300.0))
    masked = _sttc_matrix_intervals([a, b], 5.0, intervals)[0, 1]
    assert whole > masked
    assert intervals == [(0.0, 900.0), (1300.0, 5000.0)]


def test_bootstrap_preserves_cross_view_session_pairing():
    matrices = [_matrix(np.arange(6)/10 + offset) for offset in range(5)]
    boot = paired_session_bootstrap({'a': matrices, 'b': matrices},
        {'a': list(range(5)), 'b': list(range(5))}, 5, 100, 17)
    np.testing.assert_array_equal(boot['a'], boot['b'])
    repeated = paired_session_bootstrap({'a': matrices}, {'a': list(range(5))}, 5, 100, 17)
    np.testing.assert_array_equal(boot['a'], repeated['a'])


def test_missing_bootstrap_modality_is_not_full_data_fallback():
    boot = paired_session_bootstrap({'a': [_matrix(np.ones(6))]}, {'a': [0]}, 5, 100, 17)
    assert np.isnan(boot['a']).any()


def test_new_cluster_methods_recover_clear_two_blocks():
    matrix = np.full((8,8),.02)
    matrix[:4,:4]=.95; matrix[4:,4:]=.95; np.fill_diagonal(matrix,1)
    for algorithm in ['hierarchical','spectral','complete','profile_ward','profile_kmeans']:
        similarity = fuse_views({'baseline_sttc':matrix},'raw_positive','equal',{})
        labels,_,_=cluster_similarity(similarity,2,algorithm)
        assert len(set(labels[:4])) == len(set(labels[4:])) == 1
        assert labels[0] != labels[4]


def test_auto_k_and_publication_control_recover_blocks_without_coordinates():
    from microzone.tools.benchmark_bank import auto_k_partition
    from microzone.tools.publication_control import meta_partition
    matrix=np.full((12,12),.01)
    for start in [0,4,8]: matrix[start:start+4,start:start+4]=.98
    np.fill_diagonal(matrix,1)
    labels,_,score=auto_k_partition(matrix,'hierarchical',19)
    assert len(np.unique(labels))==3 and score>.9
    labels,_,_=meta_partition(matrix,n_starts=100)
    assert np.all(labels>0) and len(np.unique(labels))==3


def test_timing_candidates_respect_mask_and_minimum_peth_support():
    from microzone.tools.timing_search import timing_candidates
    cfg = dict(
        sttc_dt_ms=[5, 10], mask_stop_ms=[300, 500],
        peth_bin_ms=[20, 50, 100], response_start_ms=[0, 25, 50],
        response_stop_ms=[150, 300, 500])
    candidates = timing_candidates(cfg)
    assert candidates
    for spec in candidates:
        assert spec['response_stop_ms'] <= spec['mask_stop_ms']
        centers = np.arange(-300.0, spec['response_stop_ms'] + spec['peth_bin_ms'],
                            spec['peth_bin_ms'])[:-1] + 0.5 * spec['peth_bin_ms']
        selected = ((centers >= spec['response_start_ms']) &
                    (centers < spec['response_stop_ms']))
        assert selected.sum() >= 3


def test_timing_shortlist_removes_functionally_duplicate_peth_windows():
    from microzone.tools.timing_search import (
        _distinct_timing_methods, _functional_timing_signature)
    base = dict(dt_ms=10.0, mask_stop_ms=500.0, peth_bin_ms=50.0,
                response_stop_ms=300.0)
    specs = {
        'zero': dict(base, response_start_ms=0.0),
        'twentyfive': dict(base, response_start_ms=25.0),
        'fifty': dict(base, response_start_ms=50.0),
    }
    assert (_functional_timing_signature(specs['zero']) ==
            _functional_timing_signature(specs['twentyfive']))
    ranking = pd.DataFrame({'method_k': ['zero|k=2', 'twentyfive|k=2', 'fifty|k=2']})
    assert _distinct_timing_methods(ranking, specs, count=3) == ['zero|k=2', 'fifty|k=2']


def test_vm_benchmark_grid_and_configuration_ids_are_complete_and_unique():
    from microzone.tools.vm_benchmark import configuration_id, screen_configurations
    cfg = {
        'frequency_bands_hz': [[1, 20], [2, 100]],
        'baseline_metrics': ['pearson', 'spearman'],
        'baseline_transforms': ['null_excess', 'positive_r'],
        'puff_mask_windows_ms': [[-100, 300]],
        'peth_variants': [{'metric': 'pearson', 'response_ms': [0, 300]}],
        'fusion_variants': [
            {'fusion': 'weighted', 'weight_scheme': 'equal'},
            {'fusion': 'pca2', 'weight_scheme': 'equal'},
        ],
    }
    candidates = screen_configurations(cfg)
    # Per band/metric/transform: one ignorant + one masked + two combined models.
    assert len(candidates) == 2 * 2 * 2 * 4
    assert len({configuration_id(value) for value in candidates}) == len(candidates)


def test_vm_peth_similarity_distinguishes_matching_and_opposite_shapes():
    from microzone.tools.vm_benchmark import _profile_similarity
    profile = np.asarray([
        [0.0, 1.0, 2.0, 1.0],
        [0.0, 2.0, 4.0, 2.0],
        [0.0, -1.0, -2.0, -1.0],
    ])
    correlation = _profile_similarity(profile, 'pearson')
    spearman = _profile_similarity(profile, 'spearman')
    cosine = _profile_similarity(profile, 'cosine')
    assert correlation[0, 1] > 0.99 and correlation[0, 2] < 0.01
    assert spearman[0, 1] > 0.99 and spearman[0, 2] < 0.01
    assert cosine[0, 1] > 0.99 and cosine[0, 2] < 0.01


def test_vm_spearman_is_pearson_correlation_of_ranks():
    from scipy.stats import rankdata
    from microzone.tools.vm_benchmark import _safe_corr
    x = np.linspace(-2.0, 2.0, 101)
    data = np.column_stack([x, np.exp(x), -x])
    observed = _safe_corr(data, 'spearman')
    expected = np.corrcoef(rankdata(data, axis=0), rowvar=False)
    np.testing.assert_allclose(observed, expected)
    assert observed[0, 1] > 0.999
    assert _safe_corr(data, 'pearson')[0, 1] < observed[0, 1]


def test_vm_population_residual_does_not_return_negative_affinity():
    from microzone.tools.vm_benchmark import _baseline_matrix
    time = np.linspace(0, 4 * np.pi, 1000)
    common = np.sin(time)
    data = np.column_stack([common + 0.1*np.sin(3*time),
                            common + 0.1*np.sin(3*time),
                            common - 0.1*np.sin(3*time)])
    matrix = _baseline_matrix(data, 'population_residual', 'pearson')
    assert np.all((matrix >= 0.0) & (matrix <= 1.0))
    np.testing.assert_allclose(np.diag(matrix), 1.0)


def test_nested_selection_allows_one_canonical_recording():
    from microzone.tools.benchmark import nested_dataset_selection
    rows = pd.DataFrame({
        "dataset": ["recording", "recording"],
        "configuration": ["method_a", "method_b"],
        "k": [2, 2],
        "quality": [0.5, 0.2],
        "supported": [True, False],
        "silhouette": [0.4, 0.1],
        "PAC_0.1_0.9": [0.2, 0.8],
        "bootstrap_ARI": [0.8, 0.2],
    })
    held_out, ranking = nested_dataset_selection(rows)
    assert held_out.empty
    assert ranking.iloc[0]["method_k"] == "method_a|k=2"
