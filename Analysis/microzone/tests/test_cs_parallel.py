import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from microzone.tools.benchmark import DatasetRecord, SessionRecord
from spike_analysis import load_settings, AnalysisConfigError
from microzone.notebook_config import settings_from_notebook as load_settings
from microzone.cs_parallel import (
    run_cs_parallel,
    shift_baseline_trains,
    _pack,
    _cfg,
    plot_cs_parallel,
)


def settings():
    return load_settings(
        overrides={
            "microzone": {
                "clustering": {"bootstrap_replicates": 12, "shift_null_draws": 8},
                "spatial": {"spatial_permutations": 20},
                "cs": {
                    "primary_model": "baseline_ward",
                    "parallel": {
                        "compare_methods": True,
                        "disjoint_splits": 6,
                        "functional_check_permutations": 20,
                        "export_figures": False,
                    }
                },
            }
        }
    )


def dataset(events=True, n=6):
    sessions = []
    for index in range(6):
        rng = np.random.default_rng(123 + index)
        trains = []
        for cell in range(n):
            shared = np.array(
                [500.0, 1000.0, 1800.0, 3500.0, 4100.0, 4900.0, 5500.0]
            ) + (0 if cell < 3 else 160.0)
            train = shared + rng.normal(0, 1, len(shared))
            train = np.r_[train, rng.uniform(200, 5800, 3)]
            if events and cell < 3:
                train = np.r_[train, 2520.0 + rng.normal(0, 1)]
            trains.append(np.sort(train))
        sessions.append(
            SessionRecord(
                name=f"puff_{index+1}",
                time_ms=np.arange(0, 6000, 5.0),
                cell_names=[f"ROI{i+1}_UG" for i in range(n)],
                spike_times_cs=trains,
                behavior_time_ms=None,
                speed_cm_s=None,
                puff_times_ms=np.array([2500.0]) if events else np.array([]),
            )
        )
    names = sessions[0].cell_names
    return DatasetRecord(
        "synthetic_B1",
        Path("/tmp/CS-parallel-test"),
        sessions,
        names,
        np.c_[np.arange(n) * 15.0, np.arange(n) % 3 * 20.0],
        {},
        np.ones(n),
        [],
        dict.fromkeys(names, 1.0),
    )


def test_all_three_partitions_have_same_cells_and_baseline_is_primary():
    result = run_cs_parallel(dataset(), settings())
    assert tuple(result["variants"]) == ("baseline", "puff", "combined")
    assert result["primary"] == "baseline"
    for branch in result["variants"].values():
        assert len(branch["solution"]["labels"]) == 6
    assert result["functional_check"].iloc[0].status == "tested"
    assert result["summary"].sttc_dt_ms.eq(10.0).all()
    assert not result["summary"].anatomical_microzone_confirmed.any()


def test_evoked_spikes_never_enter_baseline_observed_or_shift_null():
    original = dataset()
    changed = copy.deepcopy(original)
    for session in changed.sessions:
        for i, train in enumerate(session.spike_times_cs):
            session.spike_times_cs[i] = np.sort(
                np.r_[
                    train[(train < 2400) | (train >= 2800)], np.arange(2501, 2790, 17.0)
                ]
            )
    a = run_cs_parallel(original, settings())["variants"]["baseline"]
    b = run_cs_parallel(changed, settings())["variants"]["baseline"]
    np.testing.assert_allclose(a["raw_matrix"], b["raw_matrix"])
    np.testing.assert_allclose(a["null95"], b["null95"])
    np.testing.assert_array_equal(a["solution"]["labels"], b["solution"]["labels"])
    np.testing.assert_allclose(
        a["solution"]["coassignment"], b["solution"]["coassignment"]
    )


def test_exposure_shift_stays_in_baseline_and_preserves_baseline_event_count():
    intervals = [(0.0, 100.0), (200.0, 300.0)]
    trains = [np.array([10.0, 60.0, 150.0, 220.0, 270.0]), np.array([])]
    shifted = shift_baseline_trains(trains, intervals, np.random.default_rng(1))
    assert len(shifted[0]) == 4 and len(shifted[1]) == 0
    assert np.all((shifted[0] < 100) | (shifted[0] >= 200))


def test_no_puff_explicitly_uses_whole_recording_and_skips_two_branches():
    result = run_cs_parallel(dataset(events=False), settings())
    assert result["eventless_baseline"]
    assert (
        result["variants"]["baseline"]["summary"]["baseline_scope"] == "whole_recording"
    )
    assert result["variants"]["puff"]["solution"] is None
    assert result["variants"]["combined"]["solution"] is None
    assert result["puff_cells"].empty and "cell" in result["puff_cells"]


def test_puff_features_do_not_consume_baseline_affinity():
    from spike_analysis import mz_refinement as core

    pack, c = _pack(dataset(), settings())
    cfg = _cfg(settings())[-1]
    ids = core.eligible(pack, c["puff"])
    keep = np.arange(6)
    a = core.feature_data(pack, c["puff"], ids, keep, cfg)[1]
    key = core.baseline_key(c["baseline"])
    for stats in pack["raw_parts"][key]:
        stats[1][:] = 0
    b = core.feature_data(pack, c["puff"], ids, keep, cfg)[1]
    np.testing.assert_allclose(a, b)


def test_too_few_cells_remain_unassigned_not_forced_clusters():
    result = run_cs_parallel(dataset(n=3), settings())
    for entry in result["variants"].values():
        assert entry["summary"]["k"] == 0
        assert np.all(entry["solution"]["labels"] == 0)
        assert not entry["summary"]["activity_gate_pass"]


def test_parallel_settings_require_separate_baseline_and_puff_response():
    with pytest.raises(AnalysisConfigError, match="complete puff response"):
        load_settings(
            overrides={"microzone": {"cs": {"peth_response_ms": [0.0, 500.0]}}}
        )
    with pytest.raises(AnalysisConfigError, match="primary"):
        load_settings(
            overrides={"microzone": {"cs": {"parallel": {"primary": "combined"}}}}
        )


def test_exports_three_branches_and_uses_equal_raw_xy_scales(tmp_path):
    from microzone.cs_parallel import export_cs_parallel

    result = run_cs_parallel(dataset(), settings())
    export_cs_parallel(result, tmp_path)
    assert (tmp_path / "CS_parallel_summary.csv").exists()
    assert all(
        (tmp_path / f"CS_{name}_clustering_matrix.csv").exists()
        for name in ["baseline", "puff", "combined"]
    )
    fig = plot_cs_parallel(result)
    fig.canvas.draw()
    for ax in fig.axes[:3]:
        if ax.child_axes:
            assert np.isclose(
                ax.get_window_extent().height,
                ax.child_axes[0].get_window_extent().height,
            )
    for ax in fig.axes:
        if ax.get_xlabel() == "X (µm)":
            assert np.isclose(np.diff(ax.get_xlim()), np.diff(ax.get_ylim())).all()
            assert ax.get_aspect() == 1.0
    plt.close(fig)


def test_flat_evidence_is_unassigned_not_a_perfect_stable_cluster():
    data = dataset()
    for session in data.sessions:
        session.spike_times_cs = [np.array([]) for _ in data.cell_names]
    result = run_cs_parallel(data, settings())
    for entry in result["variants"].values():
        assert entry["summary"]["k"] == 0
        assert not entry["summary"]["activity_gate_pass"]


def test_primary_only_does_not_fit_puff_or_combined_groups(monkeypatch):
    from spike_analysis import cs_parallel as module
    original=module._partition
    calls=[]
    def record(pack, config, config_settings):
        calls.append(config['kind'])
        return original(pack,config,config_settings)
    monkeypatch.setattr(module,'_partition',record)
    result=module.run_cs_parallel(dataset(),settings(),variants=('baseline',))
    assert calls==['baseline']
    assert set(result['variants'])=={'baseline'}
    assert not result['functional_check'].empty


def test_main_workflow_uses_baseline_primary_without_changing_vm(monkeypatch, tmp_path):
    import pandas as pd
    from spike_analysis import microzone as module
    from microzone.tools.benchmark import DatasetEvidence

    data = dataset()
    data.root = tmp_path
    monkeypatch.setattr(module, "resolve_data_folders", lambda _: [tmp_path])
    monkeypatch.setattr(module.benchmark, "load_dataset", lambda *a, **kw: data)
    monkeypatch.setattr(
        module,
        "_build_cs_evidence",
        lambda *a: pytest.fail("Legacy CS branch must not run"),
    )
    affinity = np.full((6, 6), 0.1)
    affinity[:3, :3] = 0.8
    affinity[3:, 3:] = 0.8
    np.fill_diagonal(affinity, 1.0)
    evidence = DatasetEvidence(data, {}, {}, {}, dict(raw_baseline_matrix=affinity))
    monkeypatch.setattr(module, "_build_vm_evidence", lambda *a: evidence)
    calls = []

    def vm_cluster(*args):
        calls.append(args[4])
        assert args[4] == "Vm"
        solution = dict(
            labels=np.array([1, 1, 1, 2, 2, 2]),
            order=np.arange(6),
            similarity=affinity,
            coassignment=affinity,
        )
        return (
            solution,
            dict(signal="Vm", k=2, silhouette=0.4, bootstrap_ARI_median=0.8, PAC=0.2),
            pd.DataFrame(),
        )

    monkeypatch.setattr(module, "_cluster_evidence", vm_cluster)
    config = settings()
    config["plotting"]["export_dpi"] = 60
    result = module.run_microzone_analysis(config)
    assert calls == ["Vm"]
    np.testing.assert_array_equal(
        result["cs_solution"]["labels"],
        result["cs_parallel"]["variants"]["baseline"]["solution"]["labels"],
    )
    output = tmp_path / "microzone_output"
    assert (output / "05_CS_method_comparison" / "CS_parallel_summary.csv").exists()
    assert len(result["figure_paths"]) == 7
    for paths in result["figure_paths"].values():
        assert {Path(path).suffix for path in paths} == {".png", ".svg"}
        assert all(Path(path).is_file() for path in paths)
    assert (output / "figure_manifest.json").exists()
