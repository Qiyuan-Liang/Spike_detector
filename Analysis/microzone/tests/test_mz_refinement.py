"""Small, deterministic checks for the standalone refinement benchmark."""

import numpy as np
import pandas as pd
from microzone.mz_refinement import (
    count_events,
    normalize_block,
    qc_keep,
    fit,
    feature_data,
    contrast,
    splits,
    small_silhouette,
    shape_similarity,
    baseline_key,
    vm_mask,
    configs,
)


def config():
    return dict(
        cs_baseline_ms=[-300.0, -50.0],
        seed=42,
        max_clusters=4,
        min_cluster_size=2,
        min_cs_rate_hz=0.1,
        count_qc_min_events=50,
        snr_qc_min_median=3.5,
        snr_qc_min_session_fraction=0.8,
    )


def example():
    raw = np.array(
        [
            [1, 0.8, 0.1, 0.1],
            [0.8, 1, 0.1, 0.1],
            [0.1, 0.1, 1, 0.8],
            [0.1, 0.1, 0.8, 1.0],
        ]
    )
    c = dict(
        signal="CS",
        kind="baseline",
        dt=10.0,
        masked=False,
        transform="raw",
        task="none",
        algorithm="average",
    )
    return dict(raw={"10|0": [raw, raw]}, null={}), c


def test_half_open_peth_counts_and_rate():
    counts = count_events(
        [np.array([0.0, 20.0, 100.0, 200.0])],
        np.array([0.0]),
        np.array([0.0, 100.0, 200.0]),
    )
    np.testing.assert_array_equal(counts, [[[2, 1]]])
    assert counts[0, 0, 0] / 0.1 == 20


def test_qc_missing_snr_is_unknown_not_zero_and_profiles_explicit():
    q = pd.DataFrame(
        dict(
            cs_rate_hz=[0.09, 0.2, 0.2, 0.2],
            cs_count=[100, 40, 60, 60],
            cs_snr_median=[4, 4, np.nan, 4],
            snr_session_fraction=[1, 1, 0, 1],
        )
    )
    assert qc_keep(q, config(), "rate_only").tolist() == [False, True, True, True]
    assert qc_keep(q, config(), "rate_count").tolist() == [False, False, True, True]
    assert qc_keep(q, config(), "rate_count_snr").tolist() == [
        False,
        False,
        False,
        True,
    ]


def test_block_normalization_retains_between_cell_amplitudes():
    x = np.array([[1.0, 0], [2.0, 0], [4.0, 0]])
    y = normalize_block(x)
    assert np.isclose((y[2, 0] - y[0, 0]) / (y[1, 0] - y[0, 0]), 3.0)
    np.testing.assert_array_equal(normalize_block(np.ones((4, 3))), np.zeros((4, 3)))


def test_raw_distance_clustering_and_heldout_contrast():
    pack, c = example()
    result = fit(pack, c, [0], np.arange(4), config())
    assert result["k"] == 2
    assert result["labels"][0] == result["labels"][1]
    assert result["labels"][0] != result["labels"][2]
    assert contrast(result["original_distance"], result["labels"]) > 0


def test_null_threshold_refit_uses_only_selected_sessions():
    pack, c = example()
    c["transform"] = "null_excess"
    pack["null"] = {"10|0": [np.full((10, 4, 4), 0.05), np.full((10, 4, 4), 0.9)]}
    first = feature_data(pack, c, [0], np.arange(4), config())[1]
    second = feature_data(pack, c, [1], np.arange(4), config())[1]
    assert first[0, 1] < second[0, 1]


def test_splits_never_overlap_or_duplicate_sessions():
    for a, b in splits(np.arange(9), 30, 42):
        assert not set(a) & set(b)
        assert len(set(a) | set(b)) == 9


def test_fast_silhouette_matches_sklearn():
    from sklearn.metrics import silhouette_score
    from scipy.spatial.distance import squareform, pdist

    rng = np.random.default_rng(1)
    distance = squareform(pdist(rng.normal(size=(12, 5))))
    labels = np.repeat([0, 1, 2], 4)
    assert np.isclose(
        small_silhouette(distance, labels),
        silhouette_score(distance, labels, metric="precomputed"),
    )


def test_vectorized_shape_similarity_matches_reference():
    from microzone.tools.benchmark import _profile_similarity

    rate = np.random.default_rng(42).normal(size=(6, 10))
    rate[0] = 0
    np.testing.assert_allclose(
        shape_similarity(rate), _profile_similarity(rate), atol=1e-12
    )


def test_extended_puff_response_is_never_in_baseline_input():
    cfg = config()
    cfg.update(
        cs_dt_ms=[10.0, 28.0],
        cs_mask_ms=[-100.0, 300.0],
        cs_peth_bin_ms=[25.0, 50.0],
        cs_response_stop_ms=[300.0, 500.0],
        baseline_weights=[0.5],
        pca_dimensions=[2, 3],
        vm_bands_hz=[[2.0, 20.0]],
        baseline_algorithms=["average"],
    )
    for signal in ["CS", "Vm"]:
        for candidate in configs(cfg, signal):
            if candidate["kind"] != "combined":
                continue
            assert candidate["mask_stop"] >= candidate["stop"]
            if candidate["stop"] == 500.0:
                assert (
                    baseline_key(candidate).endswith("|2")
                    if signal == "CS"
                    else vm_mask(candidate) == "-100to500ms"
                )


def test_sufficient_statistics_pooling_equals_exact_interval_sttc():
    from microzone.mz_refinement import sttc_parts, pool_parts
    from microzone.tools.updated_bank import fast_sttc

    a = [np.array([10.0, 40.0, 70.0]), np.array([12.0, 42.0, 90.0])]
    c = [np.array([110.0, 140.0]), np.array([112.0, 175.0])]
    pooled = pool_parts(
        [sttc_parts(a, 5.0, [(0.0, 100.0)]), sttc_parts(c, 5.0, [(100.0, 200.0)])]
    )
    combined = [np.r_[x, y] for x, y in zip(a, c)]
    np.testing.assert_allclose(
        pooled, fast_sttc(combined, 5.0, [(0.0, 100.0), (100.0, 200.0)]), atol=1e-12
    )
    doubled = pool_parts(
        [tuple(np.stack([p, p]) for p in sttc_parts(a, 5.0, [(0.0, 100.0)]))]
    )
    np.testing.assert_allclose(doubled[0], doubled[1])
