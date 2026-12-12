"""Three parallel CS partitions with a baseline-first functional validation.

Puff responses never fit/select the baseline partition. The functional check
fits baseline labels on one session half and evaluates puff responses ONLY in
the other half. Shared neurons/QC make this a conditional within-experiment
check, not replication in independent animals or proof of anatomical microzones.
No Vm calculations, notebook edits or source-data writes occur here.

Bank validation: PYTHONPATH=Analysis python -m microzone.cs_parallel
    --output-dir Analysis/cs_parallel_validation_20261106_output
"""

from __future__ import annotations

from .slide_style import slide_plot,plot_format

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from microzone.tools import benchmark as b
from spike_analysis.config import load_settings, resolve_named_data_folders
from spike_analysis.synchrony import bh_fdr

VARIANTS = ("baseline", "puff", "combined")


def shift_baseline_trains(trains, intervals, rng):
    """Shift only spikes inside observed baseline exposure; never move puff spikes into it."""
    intervals = np.asarray(intervals, float).reshape((-1, 2))
    lengths = intervals[:, 1] - intervals[:, 0]
    offset = np.r_[0.0, np.cumsum(lengths)]
    total = offset[-1]
    if total <= 0:
        raise ValueError("No baseline exposure remains outside the puff mask")
    minimum = min(1000.0, max(1.0, 0.25 * total))
    maximum = max(minimum + 1e-9, total - minimum)
    shifted = []
    for train in trains:
        train = np.asarray(train, float)
        exposure = np.concatenate(
            [
                train[(train >= lo) & (train < hi)] - lo + offset[i]
                for i, (lo, hi) in enumerate(intervals)
            ]
        )
        values = (exposure + rng.uniform(minimum, maximum)) % total
        index = np.searchsorted(offset[1:], values, side="right")
        shifted.append(np.sort(intervals[index, 0] + values - offset[index]))
    return shifted


def _core():
    # Lazy import avoids a cycle with the backwards-compatible microzone loader.
    from . import mz_refinement

    return mz_refinement


def _cfg(settings):
    cs = settings["microzone"]["cs"]
    parallel = cs["parallel"]
    cluster = settings["microzone"]["clustering"]
    cfg = dict(
        seed=int(cluster["seed"]),
        max_clusters=int(cluster["maximum_clusters"]),
        min_cluster_size=int(cluster["support_thresholds"]["minimum_cluster_size"]),
        cs_baseline_ms=list(cs["peth_baseline_ms"]),
        bootstrap_replicates=int(cluster["bootstrap_replicates"]),
        splits=int(parallel["disjoint_splits"]),
        permutations=int(parallel["functional_check_permutations"]),
    )
    return cs, parallel, cluster, cfg


def _pack(dataset, settings):
    core = _core()
    cs, parallel, cluster, cfg = _cfg(settings)
    mask = tuple(map(float, cs["puff_mask_window_ms"]))
    dt = float(cs["sttc_dt_ms"])
    masked = parallel["baseline_scope"] == "puff_masked"
    any_puff = any(len(s.puff_times_ms) for s in dataset.sessions)
    if masked and not any_puff:
        if parallel["eventless_baseline"] != "whole_recording":
            raise ValueError("Puff-masked baseline unavailable: no matched puff stream")
        masked = False
    c = dict(
        signal="CS",
        kind="baseline",
        dt=dt,
        masked=masked,
        transform="null_excess",
        task="none",
        width=float(cs["peth_bin_ms"]),
        stop=float(cs["peth_response_ms"][1]),
        weight=1.0,
        dim="full",
        algorithm=parallel["algorithm"],
    )
    if masked:
        c["mask_stop"] = mask[1]
    key = core.baseline_key(c)
    raw, parts, nulls, trial_counts, bases, event_times = [], [], [], [], [], []
    width = float(cs["peth_bin_ms"])
    response = tuple(map(float, cs["peth_response_ms"]))
    edges = np.arange(response[0], response[1] + width / 2, width)
    excluded = []
    for index, session in enumerate(dataset.sessions):
        events = np.asarray(session.puff_times_ms, float)
        if masked and not len(events):
            raw.append(None)
            parts.append(None)
            nulls.append(None)
            excluded.append(session.name)
        else:
            intervals = (
                b._unmasked_intervals(
                    session.time_ms[0], session.time_ms[-1], events, mask
                )
                if masked
                else [(session.time_ms[0], session.time_ms[-1])]
            )
            stat = core.sttc_parts(session.spike_times_cs, dt, intervals)
            parts.append(stat)
            raw.append(core.pool_parts([stat]))
            rng = np.random.default_rng(cfg["seed"] + 1009 * index)
            draws = [
                core.sttc_parts(
                    shift_baseline_trains(session.spike_times_cs, intervals, rng),
                    dt,
                    intervals,
                )
                for _ in range(int(cluster["shift_null_draws"]))
            ]
            nulls.append(tuple(np.asarray([p[i] for p in draws]) for i in range(4)))
        complete = events[
            (events + float(cs["peth_baseline_ms"][0]) >= session.time_ms[0])
            & (events + response[1] <= session.time_ms[-1])
        ]
        event_times.append(complete)
        trial_counts.append(core.count_events(session.spike_times_cs, complete, edges))
        bases.append(
            core.count_events(
                session.spike_times_cs, complete, np.asarray(cs["peth_baseline_ms"])
            )[:, :, 0]
        )
    trials_key = f"{width:g}|{response[1]:g}"
    # Puff-only does not consume the baseline block, but shares session availability.
    pack = dict(
        dataset=dataset,
        raw={key: raw},
        raw_parts={key: parts},
        null_parts={key: nulls},
        trials={trials_key: trial_counts},
        base_counts={trials_key: bases},
        event_times=event_times,
        excluded_baseline_sessions=excluded,
        mask_applied=masked,
        eventless_baseline=not any_puff,
        qc=[dict(cell=name, rate_only=True) for name in dataset.cell_names],
    )
    configs = {"baseline": c}
    for name, kind, weight in [
        ("puff", "task_only", 0.0),
        ("combined", "combined", float(parallel["combined_baseline_weight"])),
    ]:
        configs[name] = dict(
            c, kind=kind, task="magnitude", weight=weight, dim=parallel["dimensions"]
        )
    return pack, configs


def _fit(pack, config, ids, keep, cfg, requested):
    fixed = None if str(requested) == "auto" else int(requested)
    if fixed is not None and fixed > min(
        cfg["max_clusters"], len(keep) // cfg["min_cluster_size"]
    ):
        return None
    z, _, _ = _core().feature_data(pack, config, ids, keep, cfg)
    if np.linalg.norm(z - z.mean(axis=0, keepdims=True)) <= 1e-10:
        return None  # constant/no evidence is not a reproducible subdivision
    return _core().fit(pack, config, ids, keep, cfg, fixed_k=fixed)


def _similarity(pack, c, ids, keep, cfg):
    core = _core()
    if c["kind"] == "baseline":
        key = core.baseline_key(c)
        raw = core.pool_parts([pack["raw_parts"][key][i] for i in ids])
        shifted = core.pool_parts([pack["null_parts"][key][i] for i in ids])
        null95 = np.percentile(shifted, 95, axis=0)
        affinity = np.clip(raw - null95, 0, 1)
        np.fill_diagonal(affinity, 1)
        return affinity, raw, null95
    z, _, _ = core.feature_data(pack, c, ids, keep, cfg)
    distance = squareform(pdist(z))
    scale = float(distance.max())
    affinity = 1 - distance / scale if scale > 1e-12 else np.eye(len(keep))
    return affinity, affinity, None


def _partition(pack, c, settings):
    core = _core()
    cs, parallel, cluster, cfg = _cfg(settings)
    keep = np.arange(len(pack["dataset"].cell_names))
    ids = core.eligible(pack, c)
    n = len(keep)
    if not len(ids):
        return dict(status="skipped_no_complete_puff_trials", solution=None, ids=ids)
    fit = _fit(pack, c, ids, keep, cfg, parallel["clusters"]) if n >= 2 else None
    affinity, raw, null95 = _similarity(pack, c, ids, keep, cfg)
    co = np.full((n, n), np.nan)
    ari = []
    adaptive = []
    fixed_scores = []
    adaptive_scores = []
    folds = []
    if fit is None:
        labels = np.zeros(n, int)
        summary = dict(
            k=0,
            silhouette=np.nan,
            bootstrap_ARI_median=np.nan,
            PAC=np.nan,
            split_fixed_ARI=np.nan,
            split_reselected_ARI=np.nan,
            valid_bootstraps=0,
            valid_splits=0,
            activity_gate_pass=False,
            status="unassigned_no_valid_partition",
        )
    else:
        labels = np.asarray(fit["labels"], int) + 1
        rng = np.random.default_rng(cfg["seed"] + 31)
        co = np.zeros((n, n))
        for _ in range(cfg["bootstrap_replicates"]):
            draw = rng.choice(ids, size=len(ids), replace=True)
            sample = _fit(pack, c, draw, keep, cfg, "auto")
            if sample is None:
                continue
            lab = sample["partitions"].get(fit["k"])
            if lab is not None:
                ari.append(adjusted_rand_score(fit["labels"], lab))
                co += lab[:, None] == lab[None, :]
            adaptive.append(adjusted_rand_score(fit["labels"], sample["labels"]))
        co = co / len(ari) if ari else np.full((n, n), np.nan)
        if len(ids) >= 4:
            for a, bids in core.splits(ids, cfg["splits"], cfg["seed"] + 1717):
                fa, fb = _fit(pack, c, a, keep, cfg, "auto"), _fit(
                    pack, c, bids, keep, cfg, "auto"
                )
                if fa is None or fb is None:
                    continue
                adaptive_scores.append(adjusted_rand_score(fa["labels"], fb["labels"]))
                la, lb = fa["partitions"].get(fit["k"]), fb["partitions"].get(fit["k"])
                if la is not None and lb is not None:
                    fixed_scores.append(adjusted_rand_score(la, lb))
                folds.extend([(a, bids, fa["labels"]), (bids, a, fb["labels"])])
        pair = co[np.triu_indices(n, 1)]
        pac = float(np.mean((pair > 0.1) & (pair < 0.9))) if ari else np.nan
        t = cluster["support_thresholds"]
        values = affinity[np.triu_indices(n, 1)]
        nonzero = bool(
            values.size and np.max(values) > 1e-10 and np.ptp(values) > 1e-10
        )
        stable = bool(
            nonzero
            and ari
            and np.median(ari) >= float(t["median_ari_min"])
            and pac <= float(t["pac_max"])
            and len(ari)
            >= float(parallel["minimum_valid_fraction"]) * cfg["bootstrap_replicates"]
            and fixed_scores
            and np.median(fixed_scores) >= float(parallel["disjoint_ari_min"])
            and adaptive_scores
            and np.median(adaptive_scores) >= float(parallel["disjoint_ari_min"])
            and len(fixed_scores)
            >= float(parallel["minimum_valid_fraction"]) * cfg["splits"]
            and len(adaptive_scores)
            >= float(parallel["minimum_valid_fraction"]) * cfg["splits"]
        )
        summary = dict(
            k=int(fit["k"]),
            silhouette=float(fit["silhouette"]),
            bootstrap_ARI_median=float(np.median(ari)) if ari else np.nan,
            bootstrap_adaptive_ARI_median=(
                float(np.median(adaptive)) if adaptive else np.nan
            ),
            PAC=pac,
            valid_bootstraps=len(ari),
            valid_splits=len(adaptive_scores),
            split_fixed_ARI=float(np.median(fixed_scores)) if fixed_scores else np.nan,
            split_reselected_ARI=(
                float(np.median(adaptive_scores)) if adaptive_scores else np.nan
            ),
            activity_gate_pass=stable,
            status="stable_functional_candidate" if stable else "uncertain_candidate",
        )
    summary.update(
        signal="CS",
        n_cells=n,
        n_sessions=len(ids),
        algorithm=parallel["algorithm"],
        sttc_dt_ms=float(cs["sttc_dt_ms"]),
        peth_bin_ms=float(cs["peth_bin_ms"]),
        min_cluster_size=(
            int(min(np.unique(labels, return_counts=True)[1])) if fit else 0
        ),
        n_puff_trials=sum(len(pack["event_times"][i]) for i in ids),
        baseline_scope="puff_masked" if pack["mask_applied"] else "whole_recording",
        excluded_eventless_sessions="; ".join(pack["excluded_baseline_sessions"]),
    )
    solution = dict(
        labels=labels,
        order=np.argsort(labels, kind="stable"),
        similarity=affinity,
        coassignment=co,
    )
    return dict(
        status=summary["status"],
        summary=summary,
        solution=solution,
        ids=ids,
        folds=folds,
        raw_matrix=raw,
        null95=null95,
        configuration=c,
    )


def _functional_check(pack, configs, baseline, settings):
    core = _core()
    _, _, _, cfg = _cfg(settings)
    records = []
    n = len(pack["dataset"].cell_names)
    keep = np.arange(n)
    puff_ids = set(core.eligible(pack, configs["puff"]))
    # Train labels are frozen from baseline ONLY. No puff labels/k are consulted.
    for train, test, labels in baseline.get("folds", []):
        test = [i for i in test if i in puff_ids]
        if not test:
            continue
        _, distance, _ = core.feature_data(pack, configs["puff"], test, keep, cfg)
        records.append((distance, labels))
    if not records:
        return dict(
            status="unavailable_no_disjoint_baseline_puff_check",
            n_fold_directions=0,
            heldout_puff_contrast=np.nan,
            heldout_puff_p=np.nan,
        )
    ij = np.triu_indices(n, 1)
    ds = np.asarray([d[ij] for d, _ in records])
    sd = ds.std(axis=1, keepdims=True)
    ds = np.divide(ds, sd, out=np.zeros_like(ds), where=sd > 1e-12)
    labels = np.asarray([lab for _, lab in records])

    def score(permutation):
        same = labels[:, permutation[ij[0]]] == labels[:, permutation[ij[1]]]
        return float(
            (
                (ds * (~same)).sum(axis=1) / (~same).sum(axis=1)
                - (ds * same).sum(axis=1) / same.sum(axis=1)
            ).mean()
        )

    observed = score(np.arange(n))
    rng = np.random.default_rng(cfg["seed"] + 329)
    null = np.asarray([score(rng.permutation(n)) for _ in range(cfg["permutations"])])
    return dict(
        status="tested",
        n_fold_directions=len(records),
        heldout_puff_contrast=observed,
        heldout_puff_p=float((1 + np.sum(null >= observed)) / (1 + len(null))),
        interpretation="positive = baseline groups share held-out puff responses; not used to relabel/gate baseline",
    )


def _puff_cell_table(pack, settings):
    cs, _, _, _ = _cfg(settings)
    key = f'{float(cs["peth_bin_ms"]):g}|{float(cs["peth_response_ms"][1]):g}'
    nonempty = [i for i, x in enumerate(pack["trials"][key]) if len(x)]
    if not nonempty:
        return pd.DataFrame(
            columns=[
                "cell",
                "n_trials",
                "baseline_rate_hz",
                "response_rate_hz",
                "delta_rate_hz",
                "response_probability",
                "peak_time_ms",
            ]
        )
    counts = np.concatenate([pack["trials"][key][i] for i in nonempty])
    base = np.concatenate([pack["base_counts"][key][i] for i in nonempty])
    width = float(cs["peth_bin_ms"]) / 1000
    duration = np.diff(cs["peth_response_ms"])[0] / 1000
    baseline_duration = np.diff(cs["peth_baseline_ms"])[0] / 1000
    rate = counts.sum(axis=0) / (len(counts) * width)
    br = base.sum(axis=0) / (len(base) * baseline_duration)
    return pd.DataFrame(
        dict(
            cell=pack["dataset"].cell_names,
            n_trials=len(counts),
            baseline_rate_hz=br,
            response_rate_hz=counts.sum(axis=(0, 2)) / (len(counts) * duration),
            delta_rate_hz=counts.sum(axis=(0, 2)) / (len(counts) * duration) - br,
            response_probability=(counts.sum(axis=2) > 0).mean(axis=0),
            peak_time_ms=float(cs["peth_response_ms"][0])
            + (rate.argmax(axis=1) + 0.5) * float(cs["peth_bin_ms"]),
        )
    )


def _puff_peth_table(pack, settings):
    cs, _, _, _ = _cfg(settings)
    key = f'{float(cs["peth_bin_ms"]):g}|{float(cs["peth_response_ms"][1]):g}'
    available = [i for i, x in enumerate(pack["trials"][key]) if len(x)]
    columns = [
        "cell",
        "time_from_puff_ms",
        "rate_hz",
        "baseline_rate_hz",
        "delta_rate_hz",
        "sqrt_rate_contrast",
    ]
    if not available:
        return pd.DataFrame(columns=columns)
    counts = np.concatenate([pack["trials"][key][i] for i in available])
    bases = np.concatenate([pack["base_counts"][key][i] for i in available])
    rate = counts.sum(axis=0) / (len(counts) * float(cs["peth_bin_ms"]) / 1000)
    br = bases.sum(axis=0) / (len(bases) * np.diff(cs["peth_baseline_ms"])[0] / 1000)
    centers = (
        cs["peth_response_ms"][0] + (np.arange(rate.shape[1]) + 0.5) * cs["peth_bin_ms"]
    )
    return pd.DataFrame(
        [
            dict(
                cell=cell,
                time_from_puff_ms=time,
                rate_hz=rate[i, j],
                baseline_rate_hz=br[i],
                delta_rate_hz=rate[i, j] - br[i],
                sqrt_rate_contrast=2 * (np.sqrt(rate[i, j]) - np.sqrt(br[i])),
            )
            for i, cell in enumerate(pack["dataset"].cell_names)
            for j, time in enumerate(centers)
        ],
        columns=columns,
    )


def run_cs_parallel(dataset, settings, output_dir=None, variants=None):
    """Fit baseline/puff/combined without changing Vm or using XY during fitting."""
    pack, configs = _pack(dataset, settings)
    variants = tuple(VARIANTS if variants is None else variants)
    if 'baseline' not in variants or set(variants)-set(VARIANTS):
        raise ValueError('CS variants must include baseline and contain only known methods')
    results = {name: _partition(pack, configs[name], settings) for name in variants}
    functional = _functional_check(pack, configs, results["baseline"], settings)
    rows = []
    for name, result in results.items():
        if result["solution"] is None:
            result["summary"] = dict(
                signal="CS",
                variant=name,
                k=0,
                n_cells=len(dataset.cell_names),
                n_sessions=0,
                status=result["status"],
                activity_gate_pass=False,
            )
        result["summary"].update(variant=name, primary=name == "baseline")
        rows.append(result["summary"])
    summary = pd.DataFrame(rows)
    summary["spatial_p"] = np.nan
    summary["spatial_BH_q"] = np.nan
    for name, result in results.items():
        solution = result["solution"]
        if (
            dataset.coordinates_xy_um is not None
            and solution is not None
            and result["summary"]["k"] > 1
        ):
            spatial = b.spatial_compactness_test(
                dataset.coordinates_xy_um,
                solution["labels"],
                int(settings["microzone"]["spatial"]["spatial_permutations"]),
                int(settings["microzone"]["clustering"]["seed"]),
            )
            summary.loc[summary.variant == name, "spatial_p"] = spatial[
                "spatial_permutation_p_compact"
            ]
    summary["spatial_BH_q"] = bh_fdr(summary.spatial_p.to_numpy())
    summary["anatomical_microzone_confirmed"] = False
    membership = pd.DataFrame(
        dict(cell=dataset.cell_names, CS_rate_hz=dataset.cs_rate_hz)
    )
    for name, result in results.items():
        membership[f"CS_{name}_candidate"] = (
            result["solution"]["labels"] if result["solution"] is not None else 0
        )
    agreement = []
    for a, bb in combinations(variants, 2):
        x, y = results[a], results[bb]
        score = (
            adjusted_rand_score(x["solution"]["labels"], y["solution"]["labels"])
            if (
                x["solution"] is not None
                and y["solution"] is not None
                and x["summary"]["k"] > 1
                and y["summary"]["k"] > 1
            )
            else np.nan
        )
        agreement.append(dict(first=a, second=bb, ARI=score))
    puff_cells = _puff_cell_table(pack, settings)
    if not puff_cells.empty:
        puff_cells = puff_cells.merge(membership, on="cell")
    result = dict(
        dataset=dataset,
        settings=settings,
        variants=results,
        summary=summary,
        membership=membership,
        agreement=pd.DataFrame(agreement),
        functional_check=pd.DataFrame([functional]),
        puff_cells=puff_cells,
        puff_peth=_puff_peth_table(pack, settings),
        primary="baseline",
        eventless_baseline=pack["eventless_baseline"],
    )
    if output_dir is not None:
        export_cs_parallel(result, Path(output_dir))
    return result


@slide_plot
def plot_cs_parallel(result):
    """Fitted evidence and raw-XY assignments in three explicitly separate columns."""
    from .microzone import CS_COLORS, _square_limits, _roi_text

    dataset = result["dataset"]
    n = len(dataset.cell_names)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.08, wspace=0.12, hspace=0.08)
    for col, name in enumerate(VARIANTS):
        fit = result["variants"][name]
        solution = fit["solution"]
        if solution is None:
            for ax in axes[:, col]:
                ax.text(
                    0.5,
                    0.5,
                    "Skipped: no puff trials",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.axis("off")
            continue
        order = solution["order"]
        matrix = fit["raw_matrix"].copy()[np.ix_(order, order)]
        np.fill_diagonal(matrix, np.nan)
        raw = name == "baseline"
        finite = np.abs(matrix[np.isfinite(matrix)])
        limit = max(0.1, float(np.percentile(finite, 98))) if finite.size else 0.1
        sns.heatmap(
            matrix,
            ax=axes[0, col],
            cmap="vlag" if raw else "Greens",
            square=True,
            vmin=-limit if raw else 0,
            vmax=limit if raw else 1,
            xticklabels=np.asarray(dataset.cell_names)[order],
            yticklabels=np.asarray(dataset.cell_names)[order],
            cbar=False,
        )
        color_ax = axes[0, col].inset_axes([1.025, 0, 0.045, 1])
        colorbar = fig.colorbar(axes[0, col].collections[0], cax=color_ax)
        colorbar.set_label("CS STTC" if raw else "Feature affinity", fontsize=9)
        colorbar.ax.tick_params(labelsize=8)
        for boundary in np.flatnonzero(np.diff(solution["labels"][order])) + 1:
            axes[0, col].axhline(boundary, c="#111827", lw=1)
            axes[0, col].axvline(boundary, c="#111827", lw=1)
        axes[0, col].tick_params(axis="x", labelsize=7, rotation=90)
        axes[0, col].tick_params(axis="y", labelsize=7)
        title = {
            "baseline": "Baseline (primary): 10-ms STTC\n"
            + fit["summary"]["baseline_scope"].replace("_", " "),
            "puff": f'Puff-only response\n{result["settings"]["microzone"]["cs"]["peth_bin_ms"]:g}-ms PETH bins',
            "combined": "Combined: baseline + puff\ncomparison only",
        }[name]
        title = title.replace(
            "10-ms",
            f'{float(result["settings"]["microzone"]["cs"]["sttc_dt_ms"]):g}-ms',
        )
        axes[0, col].set_title(title, fontsize=11)
        labels = solution["labels"]
        ax = axes[1, col]
        if dataset.coordinates_xy_um is None:
            ax.text(
                0.5,
                0.5,
                "No ROI coordinates",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.axis("off")
        else:
            xy = dataset.coordinates_xy_um
            limx, limy = _square_limits(
                xy,
                float(result["settings"]["microzone"]["spatial"]["padding_fraction"]),
            )
            for label in np.unique(labels):
                select = labels == label
                ax.scatter(
                    xy[select, 0],
                    xy[select, 1],
                    s=plot_format()['node_area_pt2'],
                    c=(
                        CS_COLORS[(label - 1) % len(CS_COLORS)]
                        if label > 0
                        else "#D1D5DB"
                    ),
                    edgecolors="#111827",
                    label=f"Candidate {label}" if label > 0 else "Unassigned",
                    zorder=3,
                )
            for cell, (x, y) in zip(dataset.cell_names, xy):
                ax.text(x, y, _roi_text(cell), ha="center", va="center", fontsize=plot_format()['roi_pt'],gid='roi-label')
            ax.set(xlim=limx, ylim=limy, xlabel="X (µm)", ylabel="Y (µm)")
            ax.set_aspect("equal")
            ax.set_box_aspect(1)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_facecolor("none")
            ax.legend(
                frameon=False,
                fontsize=8,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.24),
                ncol=2,
            )
        ax.set_title(
            f'k={fit["summary"]["k"]}; {fit["status"].replace("_"," ")}', fontsize=10
        )
    fig.suptitle(
        "Three parallel CS candidate partitions — puff never selects baseline labels",
        fontsize=13,
    )
    fig.patch.set_alpha(0)
    return fig


def export_cs_parallel(result, out):
    from .microzone import save_microzone_figure

    out.mkdir(parents=True, exist_ok=True)
    result["output_dir"] = out
    for stem, key in [
        ("CS_parallel_summary", "summary"),
        ("CS_parallel_membership", "membership"),
        ("CS_parallel_agreement", "agreement"),
        ("CS_baseline_puff_functional_check", "functional_check"),
        ("CS_puff_cell_responses", "puff_cells"),
        ("CS_puff_PETH", "puff_peth"),
    ]:
        result[key].to_csv(out / f"{stem}.csv", index=False)
    for name, entry in result["variants"].items():
        solution = entry["solution"]
        if solution is None:
            continue
        for suffix, matrix in [
            ("clustering_matrix", solution["similarity"]),
            ("raw_evidence", entry["raw_matrix"]),
            ("bootstrap_coassignment", solution["coassignment"]),
        ]:
            pd.DataFrame(
                matrix,
                index=result["dataset"].cell_names,
                columns=result["dataset"].cell_names,
            ).to_csv(out / f"CS_{name}_{suffix}.csv")
    parameters = dict(
        cs=result["settings"]["microzone"]["cs"],
        clustering=result["settings"]["microzone"]["clustering"],
        min_cs_rate_hz=result["settings"]["microzone"]["min_cs_rate_hz"],
        source_edges={
            key: result["settings"]["data"].get(key)
            for key in ("analysis_initial_blank_ms", "analysis_final_blank_ms")
        },
        primary="baseline",
    )
    (out / "CS_parallel_settings.json").write_text(json.dumps(parameters, indent=2))
    (out / "CS_PARALLEL_README.md").write_text(
        "# Parallel CS candidate clustering\n\nBaseline is primary. Puff-only and combined partitions are parallel comparators, "
        "not votes used to relabel baseline. Baseline uses interval/session-pooled STTC above a half-specific shift null. "
        "Puff uses magnitude-preserving baseline-subtracted rate profiles in PETH bins, not STTC bins. "
        "Combined uses separately normalized feature blocks; sqrt(weight) scales baseline features. "
        "No forced 2-D PCA is used by default. Every branch selects its own k.\n\n"
        "The functional check freezes baseline labels from training sessions and tests puff responses from disjoint sessions. "
        "A positive contrast means baseline groups have more similar held-out puff responses. "
        "Its P value uses common neuron permutations across reused splits. A failed check does not reject/relabel baseline. "
        "These are conditional within-experiment checks, not independent-animal validation. "
        "Candidate labels are not confirmed anatomical microzones. Missing puff trials skip dependent branches. "
        "Eventless baseline is explicitly reported as unmasked whole-recording coupling.\n"
    )
    if result["settings"]["microzone"]["cs"]["parallel"]["export_figures"]:
        with plt.rc_context({"svg.fonttype": "none"}):
            fig = plot_cs_parallel(result)
            save_microzone_figure(
                fig, result, "CS_parallel_clustering", transparent=True
            )
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    threadpool_limits(limits=1)
    settings = load_settings()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    checks = []
    from spike_analysis.plotting import apply_plot_style

    apply_plot_style(settings)
    multiple = len(resolve_named_data_folders(settings)) > 1
    for name, root in resolve_named_data_folders(settings).items():
        dataset = b.load_dataset(
            root,
            name,
            min_cs_rate_hz=settings["microzone"]["min_cs_rate_hz"],
            min_cs_snr_mean=settings['microzone'].get('min_cs_snr_mean'),
            initial_blank_ms=settings["data"]["analysis_initial_blank_ms"],
            final_blank_ms=settings["data"]["analysis_final_blank_ms"],
        )
        local = json.loads(json.dumps(settings))
        local["microzone"]["cs"]["parallel"]["export_figures"] = not multiple
        result = run_cs_parallel(dataset, local, args.output_dir / name)
        rows.extend(result["summary"].assign(dataset=name).to_dict("records"))
        checks.extend(
            result["functional_check"].assign(dataset=name).to_dict("records")
        )
        print(
            "COMPLETE",
            name,
            result["summary"][["variant", "k", "status"]].to_dict("records"),
            flush=True,
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / "CS_parallel_bank_summary.csv", index=False)
    functional = pd.DataFrame(checks)
    functional["heldout_puff_BH_q"] = bh_fdr(functional.heldout_puff_p.to_numpy())
    functional.to_csv(
        args.output_dir / "CS_baseline_puff_bank_validation.csv", index=False
    )
    matched_ids = set(
        summary.loc[(summary.variant == "puff") & (summary.n_sessions > 0), "dataset"]
    )
    matched = summary[summary.dataset.isin(matched_ids)]
    matched.groupby("variant").agg(
        recordings=("dataset", "size"),
        fitted_recordings=("k", lambda s: int(np.sum(s > 0))),
        median_bootstrap_ARI=("bootstrap_ARI_median", "median"),
        median_PAC=("PAC", "median"),
        median_fixed_disjoint_ARI=("split_fixed_ARI", "median"),
        median_reselected_disjoint_ARI=("split_reselected_ARI", "median"),
    ).to_csv(args.output_dir / "CS_parallel_matched_summary.csv")
    (args.output_dir / "README.md").write_text(
        "# Three parallel CS analyses — 2026-11-06\n\n"
        "Baseline is primary: puff-masked, session/interval-pooled 10-ms STTC above a baseline-only exposure-shift null. "
        "Puff-only clusters magnitude-preserving CS PETH features (50-ms bins, 0–300-ms response). "
        "Combined is a comparator with 75% baseline / 25% puff feature-distance weight. "
        "Ward linkage and independent automatic k selection are used; no forced two-component projection.\n\n"
        "Puff data never select baseline labels/k. The independent functional check trains baseline labels on one "
        "set of sessions and evaluates puff response distances in disjoint sessions. Check results cannot relabel or "
        "reject baseline. BH q values in CS_baseline_puff_bank_validation.csv cover tested experiments. "
        "Neither stability nor functional agreement confirms an anatomical microzone.\n\n"
        "CS_parallel_matched_summary.csv compares the same puff-eligible experiments. Medians omit undefined "
        "metrics, so fitted/eligible counts must also be reported. The two eventless experiments retain explicit "
        "whole-recording coupling and skip puff/combined; no fixed puff times are invented. "
        "CS_parallel_bank_summary.csv includes every experiment and skip/unassigned status.\n\n"
        "This runner exports ONLY the additional CS-method comparison; it is not the full CS/Vm workflow. "
        "Run microzone.ipynb (one configured experiment) for the primary correlation, clustering, stability "
        "and ROI spatial figures. The full workflow saves these under the project's microzone_output folder "
        "and places this comparison in 05_CS_method_comparison. Multi-experiment validation exports aggregate figures only. "
        "Settings live in Analysis/settings.yaml under microzone.cs.parallel. The read-only notebook and "
        "Vm preprocessing/clustering are unchanged.\n"
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, field, title in zip(
        axes,
        ["bootstrap_ARI_median", "PAC", "split_reselected_ARI"],
        ["Bootstrap ARI (higher)", "PAC (lower)", "Disjoint-session ARI (higher)"],
    ):
        for x, (variant, color) in enumerate(
            zip(VARIANTS, ["#009E73", "#66C2A5", "#006D2C"])
        ):
            values = matched.loc[matched.variant == variant, field].dropna().to_numpy()
            ax.scatter(x + np.linspace(-0.08, 0.08, len(values)), values, c=color, s=35)
            if len(values):
                ax.plot([x - 0.16, x + 0.16], [np.median(values)] * 2, c=color, lw=2)
        ax.set(xticks=range(3), xticklabels=VARIANTS, title=title, ylim=(-0.2, 1.05))
        ax.spines[["top", "right"]].set_visible(False)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(
            args.output_dir / "CS_parallel_bank_overview.png",
            dpi=200,
            bbox_inches="tight",
            transparent=True,
        )
        fig.savefig(
            args.output_dir / "CS_parallel_bank_overview.svg",
            bbox_inches="tight",
            transparent=True,
        )
    plt.close(fig)
    print("Matched puff-eligible recordings:")
    print(
        matched.groupby("variant")[
            ["bootstrap_ARI_median", "PAC", "split_fixed_ARI", "split_reselected_ARI"]
        ]
        .median()
        .to_string()
    )


if __name__ == "__main__":
    main()
