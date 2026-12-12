"""Independent-session MZ sensitivity benchmark, never a notebook rewrite.

Run: PYTHONPATH=Analysis python -m microzone.mz_refinement --stage prepare
then --stage screen, then --stage final. Source archives are read-only.
Session-local observations/null draws are cached, not full-bank fitted thresholds.
QC is fixed before splits; inference is conditional on that common neuron set.
"""

from __future__ import annotations

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache

import argparse
import hashlib
import json
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
import sklearn
from threadpoolctl import threadpool_limits

from spike_analysis.config import load_settings, resolve_named_data_folders
from spike_analysis.io import recording_observation_mask
from microzone.microzone import _shifted_spike_trains
from spike_analysis.synchrony import bh_fdr
from microzone.tools import benchmark as b
from microzone.tools.updated_bank import fast_sttc


VERSION = "1.0.0"
ANALYSIS = Path(__file__).resolve().parents[1]


def dumps(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def ident(config):
    return hashlib.sha256(dumps(config).encode()).hexdigest()[:12]


def sources_older_than(pack, path):
    root = Path(pack["dataset"].root)
    inputs = [
        p
        for p in root.glob("spike_detection/*_analyzed.npz")
        if not p.name.startswith("._")
    ]
    inputs += b._find_behavior_files(root)
    return bool(inputs) and all(
        p.stat().st_mtime <= path.stat().st_mtime for p in inputs
    )


def animal(name):
    return re.search(r"(?:^|_)B\d+", name)[0].strip("_")


def savefig(fig, path):
    from .slide_style import format_figure,save_slide_figure
    format_figure(fig)
    save_slide_figure(fig,path.parent,path.name)
    plt.close(fig)


def count_events(trains, events, edges):
    """Integer CS-event counts; rightmost bin is half-open too."""
    out = np.zeros((len(events), len(trains), len(edges) - 1), int)
    for r, event in enumerate(events):
        for i, train in enumerate(trains):
            rel = np.asarray(train) - event
            out[r, i] = np.histogram(rel[rel < edges[-1]], edges)[0]
    return out


def qc_keep(frame, cfg, profile):
    keep = frame.cs_rate_hz.to_numpy() >= cfg["min_cs_rate_hz"]
    if profile in {"rate_count", "rate_count_snr"}:
        keep &= frame.cs_count.to_numpy() >= cfg["count_qc_min_events"]
    if profile == "rate_count_snr":
        keep &= frame.cs_snr_median.to_numpy() >= cfg["snr_qc_min_median"]
        keep &= (
            frame.snr_session_fraction.to_numpy() >= cfg["snr_qc_min_session_fraction"]
        )
    return keep


def extend_response_mask(pack, cfg):
    """Keep baseline/task time intervals disjoint for 500-ms PETH candidates."""
    changed = False
    for dt in cfg["cs_dt_ms"]:
        key = f"{dt:g}|2"
        if key in pack["raw"]:
            continue
        pack["raw"][key] = []
        pack["null"][key] = []
        changed = True
        for si, session in enumerate(pack["dataset"].sessions):
            if not len(session.puff_times_ms):
                pack["raw"][key].append(None)
                pack["null"][key].append(None)
                continue
            intervals = b._unmasked_intervals(
                session.time_ms[0],
                session.time_ms[-1],
                session.puff_times_ms,
                (cfg["cs_mask_ms"][0], max(cfg["cs_response_stop_ms"])),
            )
            pack["raw"][key].append(fast_sttc(session.spike_times_cs, dt, intervals))
            rng = np.random.default_rng(cfg["seed"] + 1009 * si + int(dt) * 31 + 2)
            pack["null"][key].append(
                np.asarray(
                    [
                        fast_sttc(_shifted_spike_trains(session, rng), dt, intervals)
                        for _ in range(cfg["shift_null_draws"])
                    ]
                )
            )
        print("Extended response mask", pack["dataset"].name, key, flush=True)
    return changed


def sttc_parts(trains, dt, intervals):
    """Sufficient statistics for exact pooling without cross-session spike pairs."""
    n = len(trains)
    counts = np.zeros(n)
    matched = np.zeros((n, n))
    covered = np.zeros(n)
    duration = 0.0
    for lo, hi in intervals:
        cut = [
            np.sort(np.asarray(t)[(np.asarray(t) >= lo) & (np.asarray(t) < hi)])
            for t in trains
        ]
        sizes = np.array([len(t) for t in cut])
        counts += sizes
        duration += hi - lo
        covered += np.array(
            [b._covered_fraction(t, dt, lo, hi) * (hi - lo) for t in cut]
        )
        source = np.concatenate(cut)
        indices = np.repeat(np.arange(n), sizes)
        for j, target in enumerate(cut):
            if not len(target):
                continue
            pos = np.searchsorted(target, source)
            left = np.where(
                pos > 0, np.abs(source - target[np.maximum(pos - 1, 0)]), np.inf
            )
            right = np.where(
                pos < len(target),
                np.abs(source - target[np.minimum(pos, len(target) - 1)]),
                np.inf,
            )
            matched[:, j] += np.bincount(
                indices[np.minimum(left, right) <= dt], minlength=n
            )
    return counts, matched, covered, np.asarray(duration)


def pool_parts(parts):
    counts, matched, covered, duration = [
        np.sum([p[i] for p in parts], axis=0) for i in range(4)
    ]
    pa = np.divide(
        matched,
        counts[..., :, None],
        out=np.zeros_like(matched),
        where=counts[..., :, None] > 0,
    )
    ta = covered / np.maximum(duration[..., None], 1e-12)
    term = (pa - ta[..., None, :]) / (1 - pa * ta[..., None, :] + 1e-12)
    result = np.clip(0.5 * (term + np.swapaxes(term, -1, -2)), -1, 1)
    result = np.where(
        (counts[..., :, None] > 0) & (counts[..., None, :] > 0), result, 0
    )
    result[..., np.arange(result.shape[-1]), np.arange(result.shape[-1])] = 1
    return result


def extend_pooled_parts(pack, cfg):
    if "raw_parts" in pack:
        return False
    pack["raw_parts"] = {}
    pack["null_parts"] = {}
    for key in pack["raw"]:
        dt, mask_code = key.split("|")
        dt = float(dt)
        mask_code = int(mask_code)
        pack["raw_parts"][key] = []
        pack["null_parts"][key] = []
        for si, session in enumerate(pack["dataset"].sessions):
            if mask_code and not len(session.puff_times_ms):
                pack["raw_parts"][key].append(None)
                pack["null_parts"][key].append(None)
                continue
            stop = (
                max(cfg["cs_response_stop_ms"])
                if mask_code == 2
                else cfg["cs_mask_ms"][1]
            )
            intervals = (
                b._unmasked_intervals(
                    session.time_ms[0],
                    session.time_ms[-1],
                    session.puff_times_ms,
                    (cfg["cs_mask_ms"][0], stop),
                )
                if mask_code
                else [(session.time_ms[0], session.time_ms[-1])]
            )
            pack["raw_parts"][key].append(
                sttc_parts(session.spike_times_cs, dt, intervals)
            )
            rng = np.random.default_rng(
                cfg["seed"] + 1009 * si + int(dt) * 31 + mask_code
            )
            draws = [
                sttc_parts(_shifted_spike_trains(session, rng), dt, intervals)
                for _ in range(cfg["shift_null_draws"])
            ]
            pack["null_parts"][key].append(
                tuple(np.asarray([p[i] for p in draws]) for i in range(4))
            )
        print("Pooled STTC statistics", pack["dataset"].name, key, flush=True)
    return True


def prepare(settings, cfg, out):
    """Audit current archives; regenerate CS evidence from unmodified detections."""
    cells, sessions, inventory = [], [], []
    for name, root in resolve_named_data_folders(settings).items():
        root = Path(root)
        files = sorted(
            p
            for p in root.glob("spike_detection/*_analyzed.npz")
            if not p.name.startswith("._")
        )
        if not files:
            inventory.append(
                dict(dataset=name, root=str(root), status="missing analyzed sessions")
            )
            continue
        cached_path = relocate_output_path(ANALYSIS / cfg["source_cache_folder"]) / f"{name}_components.pkl"
        pack_path = out / f"{name}.pkl"
        if pack_path.exists() and all(
            p.stat().st_mtime <= pack_path.stat().st_mtime for p in files
        ):
            with pack_path.open("rb") as f:
                pack = load_cache(f)
            changed = extend_response_mask(pack, cfg)
            if extend_pooled_parts(pack, cfg) or changed:
                with pack_path.open("wb") as f:
                    pickle.dump(pack, f)
            cells.extend(pack["qc"])
            sessions.extend(pack["session_qc"])
            inventory.append(pack["inventory"])
            continue
        dataset = b.load_dataset(
            root,
            name,
            min_cs_rate_hz=cfg.get('min_cs_rate_hz',0),
            min_cs_snr_mean=cfg.get('min_cs_snr_mean'),
            initial_blank_ms=settings["data"]["analysis_initial_blank_ms"],
            final_blank_ms=settings["data"]["analysis_final_blank_ms"],
        )
        n = len(dataset.cell_names)
        local = []
        for si, (file, session) in enumerate(zip(files, dataset.sessions)):
            with np.load(file, allow_pickle=True) as data:
                fs = float(data["fs"])
                t = np.asarray(data["time_ms"], float)
                mask = recording_observation_mask(
                    data,
                    len(t),
                    fs,
                    settings["data"]["analysis_initial_blank_ms"],
                    settings["data"]["analysis_final_blank_ms"],
                )
                duration = (session.time_ms[-1] - session.time_ms[0]) / 1000
                for i, cell in enumerate(dataset.cell_names):
                    source_i = list(map(str,data['cell_names'])).index(cell)
                    train = np.asarray(data["spike_times_cs"][source_i], float)
                    valid = (
                        np.isfinite(train)
                        & (train >= session.time_ms[0])
                        & (train <= session.time_ms[-1])
                    )
                    good = np.sort(train[valid])
                    isi = np.diff(good)
                    row = dict(
                        dataset=name,
                        session=session.name,
                        cell=cell,
                        duration_s=duration,
                        cs_count=len(good),
                        short_isi_count=int(np.sum(isi < 10)),
                        isi_count=len(isi),
                        observed_fraction=float(np.mean(mask)),
                    )
                    for key, label in [
                        ("event_snr_cs", "snr"),
                        ("event_minus_dff_percent_cs", "dff"),
                    ]:
                        values = (
                            np.asarray(data[key][source_i], float).ravel()
                            if key in data.files
                            else np.array([])
                        )
                        values = (
                            values[valid] if len(values) == len(train) else np.array([])
                        )
                        values = values[np.isfinite(values)]
                        row[label] = float(np.median(values)) if len(values) else np.nan
                        row[label + "_n"] = len(values)
                    local.append(row)
        q = pd.DataFrame(local)
        cell = (
            q.groupby("cell", sort=False)
            .agg(
                cs_count=("cs_count", "sum"),
                duration_s=("duration_s", "sum"),
                cs_snr_median=("snr", "median"),
                cs_dff_percent_median=("dff", "median"),
                snr_sessions=("snr", "count"),
                n_sessions=("session", "size"),
                short_isi_count=("short_isi_count", "sum"),
                isi_count=("isi_count", "sum"),
            )
            .loc[dataset.cell_names]
            .reset_index()
        )
        cell["dataset"] = name
        cell["cs_rate_hz"] = cell.cs_count / cell.duration_s
        cell["snr_session_fraction"] = cell.snr_sessions / cell.n_sessions
        cell["short_isi_fraction"] = cell.short_isi_count / cell.isi_count.replace(
            0, np.nan
        )
        for profile in cfg["qc_profiles"]:
            cell[profile] = qc_keep(cell, cfg, profile)
        # A short ISI is a detection-review flag, not proof of a bad cell.
        cell["review_short_isi"] = cell.short_isi_fraction > 0.01
        raw, null = {}, {}
        for dt, masked in product(cfg["cs_dt_ms"], [False, True]):
            key = f"{dt:g}|{int(masked)}"
            raw[key] = []
            null[key] = []
            for si, session in enumerate(dataset.sessions):
                if masked and not len(session.puff_times_ms):
                    raw[key].append(None)
                    null[key].append(None)
                    continue
                intervals = (
                    b._unmasked_intervals(
                        session.time_ms[0],
                        session.time_ms[-1],
                        session.puff_times_ms,
                        tuple(cfg["cs_mask_ms"]),
                    )
                    if masked
                    else [(session.time_ms[0], session.time_ms[-1])]
                )
                raw[key].append(fast_sttc(session.spike_times_cs, dt, intervals))
                rng = np.random.default_rng(
                    cfg["seed"] + 1009 * si + int(dt) * 31 + int(masked)
                )
                null[key].append(
                    np.asarray(
                        [
                            fast_sttc(
                                _shifted_spike_trains(session, rng), dt, intervals
                            )
                            for _ in range(cfg["shift_null_draws"])
                        ]
                    )
                )
            print("CS evidence", name, key, flush=True)
        trials, trial_ids = {}, {}
        base_counts = {}
        for stop, width in product(cfg["cs_response_stop_ms"], cfg["cs_peth_bin_ms"]):
            key = f"{width:g}|{stop:g}"
            trials[key] = []
            trial_ids[key] = []
            base_counts[key] = []
            edges = np.arange(0, stop + width / 2, width)
            for si, session in enumerate(dataset.sessions):
                ev = session.puff_times_ms
                ev = ev[
                    (ev + cfg["cs_baseline_ms"][0] >= session.time_ms[0])
                    & (ev + stop <= session.time_ms[-1])
                ]
                trials[key].append(count_events(session.spike_times_cs, ev, edges))
                base_counts[key].append(
                    count_events(
                        session.spike_times_cs, ev, np.asarray(cfg["cs_baseline_ms"])
                    )[:, :, 0]
                )
                trial_ids[key].append(ev)
        vm, vm_ids = {}, {}
        vm_status = "unavailable"
        if cached_path.exists():
            # Cache is accepted only for the exact same source archives/cell identities.
            with cached_path.open("rb") as f:
                old = load_cache(f)["Vm"]
            dependencies = files + b._find_behavior_files(root)
            fresh = all(
                p.stat().st_mtime <= cached_path.stat().st_mtime for p in dependencies
            )
            old_cells = list(old["dataset"].cell_names)
            same_sessions = [x.name for x in old["dataset"].sessions] == [
                x.name for x in dataset.sessions
            ]
            if fresh and same_sessions and set(old_cells).issubset(dataset.cell_names):
                old_index = [dataset.cell_names.index(x) for x in old_cells]
                for key, values in old["session_views"].items():
                    if "|positive_r" not in key and not key.startswith("peth|"):
                        continue
                    # Preserve signed session-local correlations if available in this view;
                    # positive_r is clipped by the existing cache implementation.
                    expanded = []
                    for matrix in values:
                        m = np.full((n, n), np.nan)
                        m[np.ix_(old_index, old_index)] = matrix
                        expanded.append(m)
                    vm[key] = expanded
                    vm_ids[key] = old["view_session_ids"][key]
                vm_status = "fresh session-local cache; no full-bank null thresholds"
            else:
                vm_status = "stale/mismatched cache; skipped"
        record = dict(
            dataset=name,
            root=str(root),
            status="available",
            n_cells=n,
            n_sessions=len(files),
            n_puffs=sum(len(s.puff_times_ms) for s in dataset.sessions),
            puff_sessions=sum(bool(len(s.puff_times_ms)) for s in dataset.sessions),
            vm_status=vm_status,
            duration_s=sum(s.time_ms[-1] - s.time_ms[0] for s in dataset.sessions)
            / 1000,
        )
        sq = [
            dict(
                dataset=name,
                session=s.name,
                duration_s=(s.time_ms[-1] - s.time_ms[0]) / 1000,
                puffs=len(s.puff_times_ms),
                behavior_available=s.behavior_time_ms is not None,
            )
            for s in dataset.sessions
        ]
        pack = dict(
            dataset=dataset,
            raw=raw,
            null=null,
            trials=trials,
            base_counts=base_counts,
            trial_ids=trial_ids,
            vm=vm,
            vm_ids=vm_ids,
            qc=cell.to_dict("records"),
            session_qc=sq,
            inventory=record,
        )
        extend_response_mask(pack, cfg)
        extend_pooled_parts(pack, cfg)
        with pack_path.open("wb") as f:
            pickle.dump(pack, f)
        cells.extend(pack["qc"])
        sessions.extend(sq)
        inventory.append(record)
        print("PREPARED", name, record, flush=True)
    pd.DataFrame(cells).to_csv(out / "cell_QC.csv", index=False)
    pd.DataFrame(sessions).to_csv(out / "session_QC.csv", index=False)
    pd.DataFrame(inventory).to_csv(out / "inventory.csv", index=False)


def configs(cfg, signal):
    # A compact structured search, not thousands of arbitrary combinations.
    if signal == "CS":
        for dt, masked, transform, algorithm in product(
            cfg["cs_dt_ms"],
            [False, True],
            ["raw", "null_excess"],
            cfg["baseline_algorithms"],
        ):
            yield dict(
                signal=signal,
                kind="baseline",
                dt=dt,
                masked=masked,
                transform=transform,
                task="none",
                width=50.0,
                stop=300.0,
                weight=1.0,
                dim="full",
                algorithm=algorithm,
            )
        for dt, width, stop, task, weight, dim in product(
            [10.0, 28.0],
            cfg["cs_peth_bin_ms"],
            cfg["cs_response_stop_ms"],
            ["shape", "magnitude"],
            cfg["baseline_weights"],
            cfg["pca_dimensions"],
        ):
            yield dict(
                signal=signal,
                kind="combined",
                dt=dt,
                masked=True,
                transform="raw",
                task=task,
                width=width,
                stop=stop,
                mask_stop=max(cfg["cs_mask_ms"][1], stop),
                weight=weight,
                dim=dim,
                algorithm="ward",
            )
        for width, stop in product([25.0, 50.0], cfg["cs_response_stop_ms"]):
            yield dict(
                signal=signal,
                kind="task_only",
                dt=28.0,
                masked=True,
                transform="raw",
                task="magnitude",
                width=width,
                stop=stop,
                mask_stop=max(cfg["cs_mask_ms"][1], stop),
                weight=0.0,
                dim="full",
                algorithm="ward",
            )
        for stop, dim in product(cfg["cs_response_stop_ms"], cfg["pca_dimensions"]):
            yield dict(
                signal=signal,
                kind="combined",
                dt=28.0,
                masked=True,
                transform="raw",
                task="magnitude",
                width=50.0,
                stop=stop,
                mask_stop=max(cfg["cs_mask_ms"][1], stop),
                weight=0.5,
                dim=dim,
                algorithm="kmeans",
            )
    else:
        for band, metric, masked, algorithm in product(
            cfg["vm_bands_hz"],
            ["pearson", "spearman"],
            [False, True],
            cfg["baseline_algorithms"],
        ):
            yield dict(
                signal=signal,
                kind="baseline",
                band=band,
                metric=metric,
                masked=masked,
                task="none",
                stop=300.0,
                weight=1.0,
                dim="full",
                algorithm=algorithm,
            )
        for band, metric, task, stop, weight, dim in product(
            cfg["vm_bands_hz"],
            ["pearson", "spearman"],
            ["pearson", "spearman"],
            [300.0, 500.0],
            cfg["baseline_weights"],
            cfg["pca_dimensions"],
        ):
            yield dict(
                signal=signal,
                kind="combined",
                band=band,
                metric=metric,
                masked=True,
                task=task,
                stop=stop,
                mask_stop=max(cfg["cs_mask_ms"][1], stop),
                weight=weight,
                dim=dim,
                algorithm="ward",
            )
        for band, dim in product(cfg["vm_bands_hz"], cfg["pca_dimensions"]):
            yield dict(
                signal=signal,
                kind="combined",
                band=band,
                metric="pearson",
                masked=True,
                task="spearman",
                stop=500.0,
                mask_stop=500.0,
                weight=0.5,
                dim=dim,
                algorithm="kmeans",
            )


def baseline_key(c):
    mask_code = 2 if c.get("mask_stop", 300) > 300 else int(c["masked"])
    return f'{c["dt"]:g}|{mask_code}'


def vm_mask(c):
    return f'-100to{c.get("mask_stop",300):g}ms' if c["masked"] else "none"


def eligible(pack, c):
    if c["signal"] == "CS":
        available = [
            i for i, m in enumerate(pack["raw"][baseline_key(c)]) if m is not None
        ]
        if c["task"] != "none":
            key = f'{c["width"]:g}|{c["stop"]:g}'
            available = [i for i in available if len(pack["trials"][key][i])]
        return np.asarray(available, int)
    band = f'{c["band"][0]:g}-{c["band"][1]:g}Hz'
    mask = vm_mask(c)
    base = f'baseline|{band}|{mask}|{c["metric"]}|positive_r'
    if base not in pack["vm"]:
        return np.array([], int)
    available = set(pack["vm_ids"][base])
    if c["masked"]:
        available &= {
            i for i, s in enumerate(pack["dataset"].sessions) if len(s.puff_times_ms)
        }
    if c["task"] != "none":
        key = f'peth|{band}|{c["task"]}_0to{c["stop"]:g}ms'
        if key not in pack["vm"]:
            return np.array([], int)
        available &= set(pack["vm_ids"][key])
    return np.asarray(sorted(available), int)


def profile(matrix):
    x = np.asarray(matrix, float).copy()
    np.fill_diagonal(x, (x.sum(axis=1) - np.diag(x)) / (len(x) - 1))
    return x


def normalize_block(x):
    x = np.nan_to_num(np.asarray(x, float))
    x = x - x.mean(axis=0, keepdims=True)
    # One scale per modality retains relative response magnitudes across bins.
    scale = np.sqrt(np.sum(x * x) / max(len(x), 1))
    return x / scale if scale > 1e-12 else np.zeros_like(x)


def shape_similarity(rate):
    centered = rate - rate.mean(axis=1, keepdims=True)
    length = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = np.divide(
        centered, length, out=np.zeros_like(centered), where=length > 1e-12
    )
    matrix = np.clip(unit @ unit.T, -1, 1)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def small_silhouette(distance, labels):
    """Exact sklearn-equivalent silhouette for small, non-singleton clusters."""
    _, inverse = np.unique(labels, return_inverse=True)
    h = np.eye(inverse.max() + 1)[inverse]
    sizes = h.sum(axis=0)
    sums = distance @ h
    within = sums[np.arange(len(labels)), inverse] / (sizes[inverse] - 1)
    means = sums / sizes[None, :]
    means[np.arange(len(labels)), inverse] = np.inf
    between = means.min(axis=1)
    denom = np.maximum(within, between)
    return float(
        np.divide(
            between - within, denom, out=np.zeros_like(within), where=denom > 1e-12
        ).mean()
    )


def feature_data(pack, c, ids, keep, cfg, trial_limit=None):
    ix = np.ix_(keep, keep)
    if c["signal"] == "CS":
        key = baseline_key(c)
        raw = (
            pool_parts([pack["raw_parts"][key][i] for i in ids])[ix]
            if "raw_parts" in pack
            else np.mean([pack["raw"][key][i][ix] for i in ids], axis=0)
        )
        if c["transform"] == "null_excess":
            shifts = (
                pool_parts([pack["null_parts"][key][i] for i in ids])[:, keep][
                    :, :, keep
                ]
                if "null_parts" in pack
                else np.mean(
                    [pack["null"][key][i][:, keep][:, :, keep] for i in ids], axis=0
                )
            )
            baseline = np.maximum(raw - np.percentile(shifts, 95, axis=0), 0)
        else:
            baseline = np.maximum(raw, 0)
        np.fill_diagonal(baseline, 1)
        task = None
        if c["task"] != "none":
            key = f'{c["width"]:g}|{c["stop"]:g}'
            counts = np.concatenate([pack["trials"][key][i][:, keep] for i in ids])
            bases = np.concatenate([pack["base_counts"][key][i][:, keep] for i in ids])
            if trial_limit is not None:
                limit, seed = trial_limit
                selection = np.random.default_rng(seed).choice(
                    len(counts), min(limit, len(counts)), replace=False
                )
                counts, bases = counts[selection], bases[selection]
            if not len(counts):
                raise ValueError("No trials")
            rate = counts.sum(axis=0) / (len(counts) * c["width"] / 1000)
            base_rate = bases.sum(axis=0) / (
                len(bases) * np.diff(cfg["cs_baseline_ms"])[0] / 1000
            )
            if c["task"] == "shape":
                task = profile(shape_similarity(rate))
            else:
                # Square-root rate contrast stabilizes Poisson-like count variance;
                # unlike row z-scores/correlations it retains response magnitude.
                task = 2 * (np.sqrt(rate) - np.sqrt(base_rate[:, None]))
    else:
        band = f'{c["band"][0]:g}-{c["band"][1]:g}Hz'
        mask = vm_mask(c)
        key = f'baseline|{band}|{mask}|{c["metric"]}|positive_r'
        lookup = dict(zip(pack["vm_ids"][key], pack["vm"][key]))
        baseline = np.mean([lookup[i][ix] for i in ids], axis=0)
        raw = baseline
        task = None
        if c["task"] != "none":
            key = f'peth|{band}|{c["task"]}_0to{c["stop"]:g}ms'
            lookup = dict(zip(pack["vm_ids"][key], pack["vm"][key]))
            task = profile(np.mean([lookup[i][ix] for i in ids], axis=0))
    if not np.isfinite(baseline).all() or (
        task is not None and not np.isfinite(task).all()
    ):
        raise ValueError("Missing cell evidence in cached modality")
    if c["kind"] == "baseline":
        distance = np.clip(1 - baseline, 0, 2)
        np.fill_diagonal(distance, 0)
        return profile(baseline), distance, dict(dim=0, variance2=np.nan)
    blocks = []
    if c["weight"] > 0:
        blocks.append(normalize_block(profile(baseline)) * np.sqrt(c["weight"]))
    if task is not None:
        blocks.append(normalize_block(task) * np.sqrt(1 - c["weight"]))
    features = np.concatenate(blocks, axis=1)
    u, singular, _ = np.linalg.svd(features, full_matrices=False)
    var = singular**2
    cumulative = np.cumsum(var) / max(var.sum(), 1e-12)
    choice = c["dim"]
    dim = (
        int(np.searchsorted(cumulative, 0.9) + 1)
        if choice == "variance90"
        else len(singular) if choice == "full" else min(int(choice), len(singular))
    )
    dim = min(dim, len(singular))
    z = u[:, :dim] * singular[:dim]
    # Held-out validation uses untruncated modality features, not the PCA display.
    return (
        z,
        squareform(pdist(features)),
        dict(dim=dim, variance2=float(cumulative[min(1, len(cumulative) - 1)])),
    )


def fit(pack, c, ids, keep, cfg, fixed_k=None, trial_limit=None):
    z, original_distance, meta = feature_data(pack, c, ids, keep, cfg, trial_limit)
    distance = original_distance if c["kind"] == "baseline" else squareform(pdist(z))
    tree = (
        linkage(squareform(distance, checks=False), method="average")
        if c["algorithm"] == "average"
        else (linkage(z, method="ward") if c["algorithm"] == "ward" else None)
    )
    candidates = []
    ks = (
        [fixed_k]
        if fixed_k is not None
        else range(
            2, min(cfg["max_clusters"], len(keep) // cfg["min_cluster_size"]) + 1
        )
    )
    for k in ks:
        if c["algorithm"] == "spectral":
            labels = SpectralClustering(
                n_clusters=k,
                affinity="precomputed",
                assign_labels="cluster_qr",
                random_state=cfg["seed"],
            ).fit_predict(np.clip(1 - distance, 0, 1))
        else:
            labels = (
                KMeans(n_clusters=k, n_init=10, random_state=cfg["seed"]).fit_predict(z)
                if tree is None
                else cut_tree(tree, n_clusters=[k]).ravel()
            )
        if (
            len(np.unique(labels)) != k
            or min(np.bincount(labels)) < cfg["min_cluster_size"]
        ):
            continue
        sil = small_silhouette(distance, labels) if np.max(distance) > 1e-12 else 0.0
        candidates.append((float(sil), labels))
    if not candidates:
        return None
    sil, labels = max(candidates, key=lambda item: item[0])
    return dict(
        labels=labels,
        k=len(np.unique(labels)),
        silhouette=sil,
        original_distance=original_distance,
        partitions={len(np.unique(labs)): labs for _, labs in candidates},
        **meta,
    )


def splits(ids, number, seed):
    rng = np.random.default_rng(seed)
    # Session identities, not individual spikes or time samples, are split.
    for _ in range(number):
        a, bids = np.array_split(rng.permutation(ids), 2)
        yield a, bids


def contrast(distance, labels):
    ij = np.triu_indices(len(labels), 1)
    same = labels[ij[0]] == labels[ij[1]]
    values = distance[ij]
    scale = np.std(values)
    if not np.any(same) or np.all(same) or scale < 1e-12:
        return 0.0
    return float((values[~same].mean() - values[same].mean()) / scale)


def evaluate(pack, c, cfg, profile_name="rate_only", final=False):
    q = pd.DataFrame(pack["qc"])
    keep = np.flatnonzero(q[profile_name].to_numpy(bool))
    ids = eligible(pack, c)
    if len(keep) < 4 or len(ids) < 4:
        return None, None
    try:
        full = fit(pack, c, ids, keep, cfg)
    except ValueError:
        return None, None
    if full is None:
        return None, None
    auto, fixed, contrasts, records, k_pairs = [], [], [], [], []
    count = cfg["final_disjoint_splits"] if final else cfg["screen_disjoint_splits"]
    for a, bids in splits(ids, count, cfg["seed"] + (1717 if final else 17)):
        try:
            fa, fb = fit(pack, c, a, keep, cfg), fit(pack, c, bids, keep, cfg)
        except ValueError:
            continue
        if fa is not None and fb is not None:
            auto.append(adjusted_rand_score(fa["labels"], fb["labels"]))
            k_pairs.append((fa["k"], fb["k"]))
            contrasts.extend(
                [
                    contrast(fb["original_distance"], fa["labels"]),
                    contrast(fa["original_distance"], fb["labels"]),
                ]
            )
            if final:
                records.extend(
                    [
                        (fb["original_distance"], fa["labels"]),
                        (fa["original_distance"], fb["labels"]),
                    ]
                )
        if fa is not None and fb is not None:
            la, lb = fa["partitions"].get(full["k"]), fb["partitions"].get(full["k"])
            if la is not None and lb is not None:
                fixed.append(adjusted_rand_score(la, lb))
    row = dict(
        dataset=pack["dataset"].name,
        animal=animal(pack["dataset"].name),
        signal=c["signal"],
        kind=c["kind"],
        configuration=dumps(c),
        method_id=ident(c),
        qc=profile_name,
        n_cells=len(keep),
        n_sessions=len(ids),
        k=full["k"],
        dim=full["dim"],
        variance2=full["variance2"],
        silhouette=full["silhouette"],
        split_fixed_ARI=float(np.median(fixed)) if fixed else np.nan,
        split_reselected_ARI=float(np.median(auto)) if auto else np.nan,
        heldout_contrast=float(np.mean(contrasts)) if contrasts else np.nan,
        valid_splits=len(auto),
        requested_splits=count,
    )
    row["valid_fixed_splits"] = len(fixed)
    row["split_same_k_fraction"] = (
        float(np.mean([a == bb for a, bb in k_pairs])) if k_pairs else np.nan
    )
    row["split_k_counts"] = dumps(
        {
            str(k): sum(a == k for pair in k_pairs for a in pair)
            for k in range(2, cfg["max_clusters"] + 1)
        }
    )
    if not final:
        return row, full
    rng = np.random.default_rng(cfg["seed"] + 31)
    co = np.zeros((len(keep), len(keep)))
    ari = []
    adaptive = []
    for _ in range(cfg["bootstrap_replicates"]):
        draw = rng.choice(ids, size=len(ids), replace=True)
        adaptive_fit = fit(pack, c, draw, keep, cfg)
        fixed_labels = (
            adaptive_fit["partitions"].get(full["k"])
            if adaptive_fit is not None
            else None
        )
        if fixed_labels is not None:
            labs = fixed_labels
            ari.append(adjusted_rand_score(full["labels"], labs))
            co += labs[:, None] == labs[None, :]
        if adaptive_fit is not None:
            adaptive.append(adjusted_rand_score(full["labels"], adaptive_fit["labels"]))
    co /= max(len(ari), 1)
    pair = co[np.triu_indices(len(keep), 1)]
    row.update(
        bootstrap_ARI=float(np.median(ari)) if ari else np.nan,
        bootstrap_adaptive_ARI=float(np.median(adaptive)) if adaptive else np.nan,
        PAC=float(np.mean((pair > 0.1) & (pair < 0.9))),
        valid_bootstraps=len(ari),
        ambiguous_pairs=int(np.sum((pair > 0.1) & (pair < 0.9))),
        total_pairs=len(pair),
    )
    ij = np.triu_indices(len(keep), 1)
    within = full["labels"][ij[0]] == full["labels"][ij[1]]
    row["within_coassignment_mean"] = float(np.mean(pair[within]))
    row["between_coassignment_mean"] = float(np.mean(pair[~within]))
    row["balanced_PAC"] = float(
        0.5
        * (
            np.mean((pair[within] > 0.1) & (pair[within] < 0.9))
            + np.mean((pair[~within] > 0.1) & (pair[~within] < 0.9))
        )
    )
    # One neuron permutation is shared across every reused split/direction.
    # Repeated split statistics are NOT treated as independent observations.
    if records:
        distances = np.asarray([x[0][ij] for x in records])
        sd = distances.std(axis=1, keepdims=True)
        distances = np.divide(
            distances, sd, out=np.zeros_like(distances), where=sd > 1e-12
        )
        labels = np.asarray([x[1] for x in records])
        observed = np.mean(contrasts)
        null = []
        for _ in range(cfg["heldout_null_permutations"]):
            p = rng.permutation(len(keep))
            same = labels[:, p[ij[0]]] == labels[:, p[ij[1]]]
            statistic = (
                (distances * (~same)).sum(axis=1) / (~same).sum(axis=1)
                - (distances * same).sum(axis=1) / same.sum(axis=1)
            ).mean()
            null.append(statistic)
        row["heldout_p"] = (1 + np.sum(np.asarray(null) >= observed)) / (len(null) + 1)
    full.update(keep=keep, coassignment=co, ids=ids)
    ordered = sorted(
        ids,
        key=lambda i: tuple(
            (1, int(t)) if t.isdigit() else (0, t)
            for t in re.split(r"(\d+)", pack["dataset"].sessions[i].name)
        ),
    )
    halves = np.array_split(np.asarray(ordered), 2)
    ca, cb = fit(pack, c, halves[0], keep, cfg), fit(pack, c, halves[1], keep, cfg)
    row["chronological_reselected_ARI"] = (
        adjusted_rand_score(ca["labels"], cb["labels"])
        if ca is not None and cb is not None
        else np.nan
    )
    return row, full


def packs(out):
    for path in sorted(out.glob("*.pkl")):
        with path.open("rb") as f:
            yield load_cache(f)


def _screen_record(args):
    path, cfg = args
    threadpool_limits(limits=1)
    target = path.with_name(path.stem + "_screen.csv")
    if target.exists():
        return
    with path.open("rb") as f:
        pack = load_cache(f)
    name = pack["dataset"].name
    rows = []
    vm_previous = path.parent / "session_mean_sensitivity" / target.name
    if vm_previous.exists() and sources_older_than(pack, vm_previous):
        previous = pd.read_csv(vm_previous)
        current_ids = {ident(c) for c in configs(cfg, "Vm")}
        rows = previous[
            (previous.signal == "Vm") & previous.method_id.isin(current_ids)
        ].to_dict("records")
    reuse_vm = bool(rows)
    for signal in ["CS", "Vm"]:
        if signal == "Vm" and reuse_vm:
            continue  # CS pooling sensitivity leaves every Vm input/configuration unchanged.
        for index, c in enumerate(configs(cfg, signal)):
            row, _ = evaluate(pack, c, cfg)
            if row:
                rows.append(row)
            if index and index % 100 == 0:
                print("SCREEN", name, signal, index, flush=True)
    pd.DataFrame(rows).to_csv(target, index=False)
    print("SCREEN COMPLETE", name, len(rows), flush=True)


def screen(settings, cfg, out):
    with ProcessPoolExecutor(max_workers=cfg["max_workers"]) as pool:
        list(
            pool.map(
                _screen_record, [(path, cfg) for path in sorted(out.glob("*.pkl"))]
            )
        )
    table = pd.concat(
        [pd.read_csv(p) for p in out.glob("*_screen.csv")], ignore_index=True
    )
    table.to_csv(out / "screen.csv", index=False)


def ranking(table):
    # Average recordings within animal first; repeated B6/B25 are not new mice.
    animal_table = table.groupby(
        ["signal", "kind", "configuration", "method_id", "animal"], as_index=False
    ).agg(
        fixed=("split_fixed_ARI", "mean"),
        adaptive=("split_reselected_ARI", "mean"),
        contrast=("heldout_contrast", "mean"),
    )
    grouped = animal_table.groupby(
        ["signal", "kind", "configuration", "method_id"], as_index=False
    ).agg(
        fixed=("fixed", "median"),
        adaptive=("adaptive", "median"),
        contrast=("contrast", "median"),
        animals=("animal", "size"),
    )
    grouped["score"] = (grouped.fixed + grouped.adaptive) / 2
    return grouped.sort_values(["score", "contrast"], ascending=False)


def final(settings, cfg, out):
    table = pd.read_csv(out / "screen.csv")
    ranked = ranking(table)
    ranked.to_csv(out / "ranking.csv", index=False)
    choices = []
    loao = []
    for signal in ["CS", "Vm"]:
        for kind in ["baseline", "combined", "task_only"]:
            sub = ranked[(ranked.signal == signal) & (ranked.kind == kind)]
            if sub.empty:
                continue
            # Count all eligible animals, not methods that skip difficult cases.
            sub = sub[sub.animals == sub.animals.max()]
            distinct = set()
            for item in sub.itertuples():
                c = json.loads(item.configuration)
                family = (
                    c.get("task"),
                    str(c.get("dim")),
                    c.get("weight"),
                    c["algorithm"],
                )
                if family in distinct:
                    continue
                choices.append(
                    dict(
                        signal=signal,
                        kind=kind,
                        configuration=item.configuration,
                        method_id=item.method_id,
                        rank=len(distinct) + 1,
                    )
                )
                distinct.add(family)
                if len(distinct) == (3 if kind == "combined" else 1):
                    break
            for left in sorted(table.animal.unique()):
                train = table[
                    (table.animal != left)
                    & (table.signal == signal)
                    & (table.kind == kind)
                ]
                if train.empty:
                    continue
                r = ranking(train)
                r = r[r.animals == r.animals.max()]
                if r.empty:
                    continue
                chosen = r.iloc[0]
                test = table[
                    (table.animal == left) & (table.method_id == chosen.method_id)
                ]
                for item in test.to_dict("records"):
                    item["selection_animals"] = int(chosen.animals)
                    loao.append(item)
    chosen = pd.DataFrame(choices)
    chosen.to_csv(out / "selected_methods.csv", index=False)
    pd.DataFrame(loao).to_csv(out / "leave_animal_out.csv", index=False)
    with ProcessPoolExecutor(max_workers=cfg["max_workers"]) as pool:
        batches = list(
            pool.map(
                _final_record,
                [(p, chosen, cfg, out) for p in sorted(out.glob("*.pkl"))],
            )
        )
    rows = [row for batch in batches for row in batch]
    snapshots = {}
    result = pd.DataFrame(rows)
    result["heldout_BH_q"] = np.nan
    # Separate signal/QC families; all selected models/recordings in each family.
    for _, idx in result.groupby(["signal", "qc"]).groups.items():
        result.loc[idx, "heldout_BH_q"] = bh_fdr(
            result.loc[idx, "heldout_p"].to_numpy()
        )
    gate = cfg["support_thresholds"]
    result["activity_supported"] = (
        (result.bootstrap_ARI >= gate["bootstrap_ari_min"])
        & (result.PAC <= gate["pac_max"])
        & (result.split_fixed_ARI >= gate["disjoint_ari_min"])
        & (result.split_reselected_ARI >= gate["disjoint_ari_min"])
        & (result.heldout_BH_q < gate["heldout_q_max"])
        & (
            result.valid_bootstraps
            >= gate["valid_fraction_min"] * cfg["bootstrap_replicates"]
        )
        & (result.valid_splits >= gate["valid_fraction_min"] * result.requested_splits)
        & (
            result.valid_fixed_splits
            >= gate["valid_fraction_min"] * result.requested_splits
        )
    )
    result.to_csv(out / "final_validation.csv", index=False)
    # A missing anatomical gate never becomes an automatic microzone label.
    for item in result[(result.qc == "rate_only") & (result["rank"] == 1)].itertuples():
        path = out / f"{item.dataset}_{item.signal}_{item.kind}_membership.csv"
        if path.exists():
            membership = pd.read_csv(path)
            membership["activity_supported"] = item.activity_supported
            membership["accepted_cluster"] = (
                membership.cluster if item.activity_supported else 0
            )
            membership.to_csv(path, index=False)
    curves = learning_curves(cfg, out, chosen)
    report(settings, cfg, out, result, chosen, snapshots)
    spatial_report(settings, cfg, out, result, chosen)
    plot_curves(out, curves)
    plot_candidate_maps(out, result)


def _final_record(args):
    path, chosen, cfg, out = args
    threadpool_limits(limits=1)
    with path.open("rb") as f:
        pack = load_cache(f)
    name = pack["dataset"].name
    rows = []
    for item in chosen.itertuples():
        c = json.loads(item.configuration)
        for qc in cfg["qc_profiles"]:
            path = out / f"{name}_{item.method_id}_{qc}.json"
            old = out / "session_mean_sensitivity" / path.name
            if (
                not path.exists()
                and item.signal == "Vm"
                and old.exists()
                and sources_older_than(pack, old)
            ):
                path.write_text(old.read_text())
                if qc == "rate_only" and item.rank == 1:
                    for suffix in ["membership", "coassignment"]:
                        saved = (
                            out
                            / "session_mean_sensitivity"
                            / f"{name}_{item.signal}_{item.kind}_{suffix}.csv"
                        )
                        if saved.exists():
                            (out / saved.name).write_bytes(saved.read_bytes())
            if path.exists():
                rows.append(json.loads(path.read_text()))
                continue
            row, solution = evaluate(pack, c, cfg, qc, final=True)
            if row is None:
                ids = eligible(pack, c)
                keep = np.flatnonzero(pd.DataFrame(pack["qc"])[qc].to_numpy(bool))
                if len(ids) < 4:
                    continue
                row = dict(
                    dataset=name,
                    animal=animal(name),
                    signal=item.signal,
                    kind=item.kind,
                    configuration=item.configuration,
                    method_id=item.method_id,
                    qc=qc,
                    n_cells=len(keep),
                    n_sessions=len(ids),
                    k=0,
                    dim=0,
                    variance2=np.nan,
                    silhouette=np.nan,
                    split_fixed_ARI=np.nan,
                    split_reselected_ARI=np.nan,
                    heldout_contrast=np.nan,
                    valid_splits=0,
                    requested_splits=cfg["final_disjoint_splits"],
                    valid_fixed_splits=0,
                    bootstrap_ARI=np.nan,
                    bootstrap_adaptive_ARI=np.nan,
                    PAC=np.nan,
                    valid_bootstraps=0,
                    heldout_p=np.nan,
                    failure_reason="insufficient QC cells or no partition satisfies minimum group size",
                )
            row.update(rank=item.rank)
            path.write_text(json.dumps(row, indent=2))
            rows.append(row)
            if qc == "rate_only" and item.rank == 1 and solution is not None:
                names = np.asarray(pack["dataset"].cell_names)[solution["keep"]]
                membership = pd.DataFrame(
                    dict(cell=names, cluster=solution["labels"] + 1)
                )
                labels = solution["labels"]
                co = solution["coassignment"]
                membership["within_group_coassignment"] = [
                    np.mean(
                        co[i, (labels == labels[i]) & (np.arange(len(labels)) != i)]
                    )
                    for i in range(len(labels))
                ]
                membership["strongest_other_group_coassignment"] = [
                    max(
                        np.mean(co[i, labels == group])
                        for group in np.unique(labels)
                        if group != labels[i]
                    )
                    for i in range(len(labels))
                ]
                membership["stable_core"] = (
                    membership.within_group_coassignment >= 0.8
                ) & (membership.strongest_other_group_coassignment <= 0.2)
                membership.to_csv(
                    out / f"{name}_{item.signal}_{item.kind}_membership.csv",
                    index=False,
                )
                pd.DataFrame(
                    solution["coassignment"], index=names, columns=names
                ).to_csv(out / f"{name}_{item.signal}_{item.kind}_coassignment.csv")
            print(
                "FINAL",
                name,
                item.signal,
                item.kind,
                item.rank,
                qc,
                round(row["split_reselected_ARI"], 3),
                flush=True,
            )
    return rows


def learning_curves(cfg, out, chosen):
    target = out / "learning_curves.csv"
    if target.exists():
        return pd.read_csv(target)
    rows = []
    for pack in packs(out):
        keep = np.flatnonzero(pd.DataFrame(pack["qc"]).rate_only.to_numpy(bool))
        for item in chosen[chosen["rank"] == 1].itertuples():
            if item.kind == "task_only" or len(keep) < 4:
                continue
            c = json.loads(item.configuration)
            ids = eligible(pack, c)
            if len(ids) < 4:
                continue
            rng = np.random.default_rng(cfg["seed"] + 91)
            for m in range(2, len(ids) // 2 + 1):
                aris = []
                seconds = []
                trials = []
                for repeat in range(cfg["learning_curve_splits"]):
                    a, bids = np.split(rng.choice(ids, 2 * m, replace=False), 2)
                    fa, fb = fit(pack, c, a, keep, cfg), fit(pack, c, bids, keep, cfg)
                    if fa is None or fb is None:
                        continue
                    aris.append(adjusted_rand_score(fa["labels"], fb["labels"]))
                    for half in (a, bids):
                        seconds.append(
                            sum(
                                pack["dataset"].sessions[i].time_ms[-1]
                                - pack["dataset"].sessions[i].time_ms[0]
                                for i in half
                            )
                            / 1000
                        )
                        trials.append(
                            sum(
                                len(pack["dataset"].sessions[i].puff_times_ms)
                                for i in half
                            )
                        )
                if aris:
                    rows.append(
                        dict(
                            dataset=pack["dataset"].name,
                            signal=item.signal,
                            kind=item.kind,
                            curve="session_time",
                            sessions_per_half=m,
                            seconds_per_half=np.median(seconds),
                            trials_per_half=np.median(trials),
                            ARI=np.median(aris),
                            ARI_low=np.quantile(aris, 0.1),
                            ARI_high=np.quantile(aris, 0.9),
                            valid_splits=len(aris),
                        )
                    )
            if item.signal == "CS" and item.kind == "combined":
                key = f'{c["width"]:g}|{c["stop"]:g}'
                for limit in [5, 10, 20, 30, 40]:
                    aris = []
                    for repeat, (a, bids) in enumerate(
                        splits(ids, cfg["learning_curve_splits"], cfg["seed"] + 92)
                    ):
                        if (
                            min(
                                sum(len(pack["trials"][key][i]) for i in half)
                                for half in (a, bids)
                            )
                            < limit
                        ):
                            continue
                        fa = fit(
                            pack,
                            c,
                            a,
                            keep,
                            cfg,
                            trial_limit=(limit, cfg["seed"] + repeat * 2),
                        )
                        fb = fit(
                            pack,
                            c,
                            bids,
                            keep,
                            cfg,
                            trial_limit=(limit, cfg["seed"] + repeat * 2 + 1),
                        )
                        if fa is not None and fb is not None:
                            aris.append(adjusted_rand_score(fa["labels"], fb["labels"]))
                    if aris:
                        rows.append(
                            dict(
                                dataset=pack["dataset"].name,
                                signal=item.signal,
                                kind=item.kind,
                                curve="puff_trials",
                                sessions_per_half=np.nan,
                                seconds_per_half=np.nan,
                                trials_per_half=limit,
                                ARI=np.median(aris),
                                ARI_low=np.quantile(aris, 0.1),
                                ARI_high=np.quantile(aris, 0.9),
                                valid_splits=len(aris),
                            )
                        )
    frame = pd.DataFrame(rows)
    frame.to_csv(target, index=False)
    return frame


def plot_curves(out, curves):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, part in curves[
        (curves.signal == "CS") & (curves.kind == "combined")
    ].groupby("dataset"):
        for ax, curve, x in [
            (axes[0], "session_time", "seconds_per_half"),
            (axes[1], "puff_trials", "trials_per_half"),
        ]:
            p = part[part.curve == curve].sort_values(x)
            ax.plot(
                p[x],
                p.ARI,
                marker="o",
                ms=4,
                label=name.replace("data_", "").split("_MZ")[0],
                alpha=0.85,
            )
    for ax in axes:
        ax.set(ylabel="Reselected-k disjoint ARI", ylim=(-0.2, 1.05))
        ax.axhline(0, color="gray", lw=0.7)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set(
        xlabel="Recorded seconds in each independent half",
        title="CS stability vs available recording time",
    )
    axes[1].set(
        xlabel="Puff trials in each independent half",
        title="CS stability vs puff trial count",
    )
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, fontsize=7)
    savefig(fig, out / "CS_learning_curves")


def spatial_report(settings, cfg, out, result, chosen):
    rows = []
    # Isotropic compactness and assumed-axis width are independent descriptive
    # checks. The 45-degree FOV convention is not verified anatomical registration.
    for pack in packs(out):
        name = pack["dataset"].name
        keep = np.flatnonzero(pd.DataFrame(pack["qc"]).rate_only.to_numpy(bool))
        if pack["dataset"].coordinates_xy_um is None:
            continue
        xy = pack["dataset"].coordinates_xy_um[keep]
        for item in chosen[chosen["rank"] == 1].itertuples():
            path = out / f"{name}_{item.signal}_{item.kind}_membership.csv"
            if not path.exists():
                continue
            labels = pd.read_csv(path).cluster.to_numpy()
            ij = np.triu_indices(len(keep), 1)
            same = labels[ij[0]] == labels[ij[1]]
            theta = np.deg2rad(settings["spatial_axes"]["mediolateral_angle_deg"])
            ml = xy @ np.array([np.cos(theta), np.sin(theta)])
            distance = np.abs(ml[ij[0]] - ml[ij[1]])
            observed = distance[same].mean()
            rng = np.random.default_rng(cfg["seed"])
            null = []
            for _ in range(cfg["spatial_permutations"]):
                p = rng.permutation(labels)
                null.append(distance[p[ij[0]] == p[ij[1]]].mean())
            r = dict(
                dataset=name,
                signal=item.signal,
                kind=item.kind,
                mediolateral_mean_within_um=observed,
                mediolateral_p=(1 + np.sum(np.asarray(null) <= observed))
                / (len(null) + 1),
            )
            r.update(
                b.spatial_compactness_test(
                    xy, labels, cfg["spatial_permutations"], cfg["seed"]
                )
            )
            rows.append(r)
    spatial = pd.DataFrame(rows)
    columns = ["mediolateral_p", "spatial_permutation_p_compact"]
    adjusted = bh_fdr(spatial[columns].to_numpy().ravel()).reshape((-1, 2))
    for i, column in enumerate(columns):
        spatial[column + "_BH_q"] = adjusted[:, i]
    spatial.to_csv(out / "spatial_validation.csv", index=False)
    primary = result[(result.qc == "rate_only") & (result["rank"] == 1)].merge(
        spatial, on=["dataset", "signal", "kind"], how="left"
    )
    primary["spatial_corroborated"] = (primary.mediolateral_p_BH_q < 0.05) | (
        primary.spatial_permutation_p_compact_BH_q < 0.05
    )
    primary["classification_status"] = np.where(
        primary.activity_supported,
        np.where(
            primary.spatial_corroborated,
            "activity_and_spatial_candidate",
            "activity_only_candidate",
        ),
        "uncertain",
    )
    primary.to_csv(out / "classification_status.csv", index=False)
    for item in primary.itertuples():
        path = out / f"{item.dataset}_{item.signal}_{item.kind}_membership.csv"
        if not path.exists():
            continue
        membership = pd.read_csv(path)
        membership["classification_status"] = item.classification_status
        membership["spatial_corroborated"] = item.spatial_corroborated
        membership["accepted_cluster"] = (
            membership.cluster
            if item.activity_supported and item.spatial_corroborated
            else 0
        )
        membership.to_csv(path, index=False)


def plot_candidate_maps(out, result):
    from matplotlib.lines import Line2D
    from microzone.microzone import CS_COLORS, VM_COLORS

    for pack in packs(out):
        name = pack["dataset"].name
        paths = {
            sig: out / f"{name}_{sig}_combined_membership.csv" for sig in ["CS", "Vm"]
        }
        if (
            not all(p.exists() for p in paths.values())
            or pack["dataset"].coordinates_xy_um is None
        ):
            continue
        frames = {sig: pd.read_csv(p) for sig, p in paths.items()}
        cs = frames["CS"]
        vm = frames["Vm"].set_index("cell").loc[cs.cell]
        indices = [pack["dataset"].cell_names.index(cell) for cell in cs.cell]
        xy = pack["dataset"].coordinates_xy_um[indices]
        fig = plt.figure(figsize=(9, 6.8))
        grid = fig.add_gridspec(1, 2, width_ratios=[1, 0.35], wspace=0.08)
        ax = fig.add_subplot(grid[0])
        legend = fig.add_subplot(grid[1])
        legend.axis("off")
        fills = [CS_COLORS[(int(k) - 1) % len(CS_COLORS)] for k in cs.cluster]
        rings = [VM_COLORS[(int(k) - 1) % len(VM_COLORS)] for k in vm.cluster]
        ax.scatter(
            xy[:, 0], xy[:, 1], s=280, c=fills, edgecolors=rings, linewidths=5, zorder=3
        )
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=195,
            facecolors="none",
            edgecolors="#222222",
            linewidths=0.8,
            zorder=4,
        )
        for cell, (x, y) in zip(cs.cell, xy):
            ax.text(
                x,
                y,
                re.sub(r"^ROI|_(?:UG|UR)$", "", cell),
                ha="center",
                va="center",
                fontsize=8,
                zorder=5,
            )
        center = (xy.min(axis=0) + xy.max(axis=0)) / 2
        span = max(np.ptp(xy, axis=0)) * 1.2
        ax.set(
            xlim=(center[0] - span / 2, center[0] + span / 2),
            ylim=(center[1] - span / 2, center[1] + span / 2),
            xlabel="X (µm)",
            ylabel="Y (µm)",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)
        for sig, palette, y0 in [("CS", CS_COLORS, 0.98), ("Vm", VM_COLORS, 0.57)]:
            frame = frames[sig]
            handles = [
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="none",
                    markersize=10,
                    markerfacecolor=(
                        palette[(int(k) - 1) % len(palette)] if sig == "CS" else "none"
                    ),
                    markeredgecolor=(
                        "#222222"
                        if sig == "CS"
                        else palette[(int(k) - 1) % len(palette)]
                    ),
                    markeredgewidth=1 if sig == "CS" else 3,
                    label=f"{sig} {int(k)}",
                )
                for k in sorted(frame.cluster.unique())
            ]
            leg = legend.legend(
                handles=handles,
                title=("Fill: CS candidates" if sig == "CS" else "Ring: Vm candidates"),
                loc="upper left",
                bbox_to_anchor=(0, y0),
                frameon=False,
                fontsize=9,
                title_fontsize=10,
            )
            legend.add_artist(leg)
        legend.text(
            0,
            0.08,
            "Uniform node area\nColors are within-recording labels.\nCandidate ≠ anatomical microzone.",
            fontsize=8,
            va="bottom",
        )
        subset = result[
            (result.dataset == name)
            & (result.qc == "rate_only")
            & (result.kind == "combined")
            & (result["rank"] == 1)
        ]
        status = "; ".join(
            f"{r.signal}: {'activity-supported' if r.activity_supported else 'uncertain'}"
            for r in subset.itertuples()
        )
        fig.suptitle(f"{name.replace('data_','')}\n{status}", fontsize=11, y=0.97)
        fig.subplots_adjust(top=0.88, bottom=0.12, left=0.10, right=0.98)
        savefig(fig, out / f"{name}_candidate_overlay")


def report(settings, cfg, out, result, chosen, snapshots):
    summary = result.groupby(["signal", "kind", "rank", "qc"], as_index=False).agg(
        recordings=("dataset", "size"),
        fitted_recordings=("k", lambda x: int(np.sum(x > 0))),
        silhouette=("silhouette", "median"),
        bootstrap_ARI=("bootstrap_ARI", "median"),
        PAC=("PAC", "median"),
        fixed_disjoint_ARI=("split_fixed_ARI", "median"),
        reselected_disjoint_ARI=("split_reselected_ARI", "median"),
        heldout_contrast=("heldout_contrast", "median"),
        supported=("activity_supported", "sum"),
    )
    summary.to_csv(out / "summary.csv", index=False)
    text = [
        "# Reproducibility-first microzone refinement — 2026-11-05",
        "",
        "Exploratory within-bank benchmark. Notebook/GUI/production preprocessing are unchanged. "
        "No spatial patterns are imposed. Archives are read-only. Each experiment is fitted separately.",
        "",
        "## PAC",
        "Qij is the fraction of valid session bootstraps grouping neurons i and j together. "
        "PAC = number of off-diagonal pairs with 0.1 < Qij < 0.9 divided by all neuron pairs. "
        "Lower PAC means fewer ambiguous pairs, NOT more biological accuracy. It depends on k and can "
        "look low for trivial or very unequal partitions; evaluate it with disjoint-session ARI and held-out effects.",
        "",
        "## Design",
        "CS STTC coincidence, spike-count and covered-time components are pooled exactly "
        "across intervals and sessions without creating cross-session spike pairs, for 10/28/50-ms half-windows, "
        "with/without puff masks. Combined baseline masks extend from −100 ms through the entire "
        "300/500-ms response window, so baseline and task periods do not overlap. Circular-shift nulls are stored separately for each session; "
        "null thresholds are recomputed from only the sessions in each fit. PETH bins are 25/50/100 ms, "
        "responses 0…300/500 ms. Shape-only similarity is compared with magnitude-preserving "
        "2*(sqrt(response rate)−sqrt(baseline rate)) features. Modalities are column-centered and "
        "scaled once per block, not once per neuron/bin; baseline weights 0.25/0.5/0.75. "
        "PCA dimensions 2/3/4/90%-variance/all are tested. Ward clustering acts directly on scores; "
        "average linkage on unmodified baseline distances is the baseline control. k=2…6, minimum group size 2.",
        "",
        "The search is ranked primarily by fixed/reselected disjoint-session ARI, not silhouette. "
        "Twelve splits screen candidates, 100 independently seeded splits and 500 session bootstraps validate "
        "shortlists. QC fixes the same neuron identities before splitting. Every half refits centering, "
        "modality scaling and PCA. Vm uses fresh, session-local cached 2–20/2–100-Hz Pearson/Spearman "
        "positive-correlation/PETH views; full-bank null-excess Vm transforms are NOT used. "
        "Raw Vm preprocessing is not rerun or changed. Cache stamps/cell/session identities are checked.",
        "",
        "Independent test matrices evaluate labels learned on the opposite session half. Within/between "
        "distance contrast is measured in the untruncated original representation. Neuron permutations "
        "preserve pair dependence and use the same permutation across reused splits. BH correction "
        "covers all shortlisted tests within each signal/QC family. This does not fully correct "
        "within-bank model selection. Leave-one-animal-out parameter selection is exported separately; "
        "B6 and B25 repeated recordings are never counted as additional mice.",
        "",
        "## QC",
        "Primary: CS rate >=0.1 Hz, as requested. Count sensitivity: additionally >=50 detected "
        "CS events per cell. Strict sensitivity: additionally saved median CS SNR >=3.5 with finite "
        "SNR in >=80% sessions. Missing SNR is unknown, not zero, and fails only the explicit strict profile. "
        "dF/F is descriptive, not an exclusion criterion across heterogeneous cells/indicators. "
        "ISIs <10 ms in >1% of intervals trigger review only. These thresholds are operational "
        "sensitivity checks, not validated biological cutoffs. Source-edge/observation masks are respected.",
        "",
        "## Summary",
        summary.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Exact shortlisted methods",
        chosen.to_markdown(index=False),
        "",
        "## Individual primary-QC results",
        result[result.qc == "rate_only"][
            [
                "dataset",
                "signal",
                "kind",
                "rank",
                "n_cells",
                "k",
                "dim",
                "silhouette",
                "bootstrap_ARI",
                "PAC",
                "split_fixed_ARI",
                "split_reselected_ARI",
                "heldout_BH_q",
                "activity_supported",
            ]
        ].to_markdown(index=False, floatfmt=".3f"),
        "",
        "Support requires bootstrap ARI >=0.6, PAC <=0.5, both disjoint ARIs >=0.5, held-out BH q<0.05 "
        "and >=95% valid bootstraps. An unsupported categorical solution is not promoted to a confirmed "
        "microzone map: report continuous pair evidence/no reliable subdivision. These gates are deliberately "
        "unchanged across datasets; they are not tuned to manufacture pass rates. Anatomical microzones "
        "still require independent spatial/anatomical validation.",
    ]
    (out / "REPORT.md").write_text("\n".join(text))
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    primary = result[result.qc == "rate_only"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for signal, color in [("CS", "#009E73"), ("Vm", "#4C72B0")]:
        values = primary[
            (primary.signal == signal)
            & (primary.kind == "combined")
            & (primary["rank"] == 1)
        ]
        for ax, col in zip(axes, ["bootstrap_ARI", "PAC", "split_reselected_ARI"]):
            x = 0 if signal == "CS" else 1
            ax.scatter(
                x + np.linspace(-0.08, 0.08, len(values)),
                values[col],
                color=color,
                s=40,
            )
            ax.plot([x - 0.15, x + 0.15], [values[col].median()] * 2, color=color, lw=2)
            ax.set(
                xticks=[0, 1],
                xticklabels=["CS", "Vm"],
                title=col.replace("_", " "),
                ylim=(-0.15, 1.05),
            )
            ax.spines[["right", "top"]].set_visible(False)
    savefig(fig, out / "validation_overview")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["prepare", "screen", "final"], required=True
    )
    args = parser.parse_args()
    threadpool_limits(limits=1)
    settings = load_settings()
    cfg = settings["microzone_refinement"]
    from microzone.paths import managed_output_dir
    out = managed_output_dir(ANALYSIS / cfg["output_folder"])
    out.mkdir(exist_ok=True)
    (out / "effective_settings.json").write_text(json.dumps(cfg, indent=2))
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                version=VERSION,
                python=sys.version,
                numpy=np.__version__,
                sklearn=sklearn.__version__,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                settings_path=settings["_settings_path"],
            ),
            indent=2,
        )
    )
    {"prepare": prepare, "screen": screen, "final": final}[args.stage](
        settings, cfg, out
    )


if __name__ == "__main__":
    main()
