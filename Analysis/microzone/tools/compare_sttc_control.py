"""Locked comparison of puff-informed CS clustering with STTC-only controls.

The whole-recording control deliberately passes an empty mask window so puff
times cannot alter its STTC matrix.  Sessions remain the resampling unit and
are averaged without ever forming cross-session spike pairs.
"""
from __future__ import annotations

from microzone.paths import load_cache

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from microzone.tools import benchmark as b
from microzone.tools.benchmark_bank import (
    _save, auto_k_partition, configurations, fdr, prefix, rank_results,
)


def _control_candidates(cfg):
    """Direct STTC-affinity candidates; no ranks, PCA, or response features."""
    return [dict(
        dt_ms=float(dt), response_stop_ms=300.0, view_set='baseline',
        min_reliability=0.0, fusion='raw_positive', weight_scheme='equal',
        snf_neighbors=5, algorithm=algorithm,
    ) for dt in cfg['sttc_dt_ms'] for algorithm in ['hierarchical', 'complete', 'spectral']]


def _select_masked_sttc(names, cfg, out):
    """Select one direct, puff-masked STTC control using 100 bootstraps."""
    rows = []
    for name in names:
        with (out / f'{name}_evidence.pkl').open('rb') as handle:
            cache = load_cache(handle)
        for config in _control_candidates(cfg):
            evidence = prefix(cache[(config['dt_ms'], config['response_stop_ms'])],
                              cfg['refine_bootstraps'])
            table, _ = b.evaluate_configuration(evidence, config, True,
                                                k_values=range(2, 7),
                                                rng_seed=cfg['seed'])
            rows.append(table)
    refined = pd.concat(rows, ignore_index=True)
    refined.to_csv(out / 'sttc_only_masked_refined.csv', index=False)
    _, ranking = rank_results(refined)
    ranking.to_csv(out / 'sttc_only_masked_ranking.csv', index=False)
    return ranking.iloc[0].method_k


def _build_whole_one(name, root, cfg, config, out):
    dataset = b.load_dataset(root, name, min_cs_rate_hz=cfg['min_cs_rate_hz'],min_cs_snr_mean=cfg.get('min_cs_snr_mean'))
    evidence = b.build_dataset_evidence(
        dataset, config['dt_ms'], config['response_stop_ms'],
        n_bootstrap=cfg['final_bootstraps'], n_shift_null=cfg['shift_null_draws'],
        rng_seed=cfg['seed'], puff_mask_window_ms=(0.0, 0.0),
    )
    path = Path(out) / f'{name}_whole_recording_sttc.pkl'
    with path.open('wb') as handle:
        pickle.dump(evidence, handle)
    return name


def _fixed_result(evidence, config, k, method, seed):
    table, solutions = b.evaluate_configuration(
        evidence, config, True, k_values=[k], rng_seed=seed)
    if table.empty:
        return None, None
    row = table.iloc[0].to_dict()
    row.update(method=method, validation='fixed global k')
    return row, solutions[k]


def _auto_result(evidence, config, method, seed):
    views = b._view_subset(evidence, True, config)
    fused = b.fuse_views({v: evidence.views[v] for v in views}, config['fusion'],
                         config['weight_scheme'], evidence.reliability,
                         config['snf_neighbors'])
    labels, order, silhouette = auto_k_partition(fused, config['algorithm'], seed)
    coassignment = np.zeros_like(fused); aris = []; k_values = []
    for index in range(min(evidence.bootstrap_views[v].shape[0] for v in views)):
        sample = {v: evidence.bootstrap_views[v][index] for v in views}
        if not all(np.all(np.isfinite(matrix)) for matrix in sample.values()):
            continue
        matrix = b.fuse_views(sample, config['fusion'], config['weight_scheme'],
                              evidence.reliability, config['snf_neighbors'])
        boot_labels, _, _ = auto_k_partition(matrix, config['algorithm'], seed)
        coassignment += boot_labels[:, None] == boot_labels[None, :]
        aris.append(adjusted_rand_score(labels, boot_labels))
        k_values.append(len(np.unique(boot_labels)))
    if not aris:
        return None, None
    coassignment /= len(aris)
    upper = np.triu_indices(len(labels), 1)
    pac = float(np.mean((coassignment[upper] > .1) & (coassignment[upper] < .9)))
    sizes = np.unique(labels, return_counts=True)[1]
    proportions = sizes / sizes.sum()
    entropy = float(-(proportions * np.log(proportions)).sum() /
                    np.log(len(proportions))) if len(proportions) > 1 else 0.0
    valid_fraction = len(aris) / min(evidence.bootstrap_views[v].shape[0] for v in views)
    mean_ari = float(np.mean(aris)); k = len(sizes)
    supported = bool(k > 1 and silhouette >= .25 and mean_ari >= .6 and pac <= .5
                     and sizes.min() >= 2 and entropy >= .55 and valid_fraction >= .95)
    row = dict(dataset=evidence.dataset.name, method=method,
               validation='k reselected per bootstrap', configuration=b._configuration_id(config),
               k=k, silhouette=silhouette, bootstrap_ARI=mean_ari,
               min_cluster_size=int(sizes.min()), balance_entropy=entropy,
               bootstrap_valid_fraction=valid_fraction,
               same_k_fraction=float(np.mean(np.asarray(k_values) == k)), supported=supported)
    row['PAC_0.1_0.9'] = pac
    return row, dict(labels=labels, order=order, similarity=fused,
                     coassignment=coassignment)


def compare_puff_informed_to_sttc(ranking, names, cfg, out, workers=3,
                                  rebuild_whole=False):
    """Compare two leading multimodal families to masked and puff-blind STTC."""
    out = Path(out)
    config_lookup = {b._configuration_id(c): c for c in configurations(cfg)}
    combined = []
    for rank, method_k in enumerate(ranking.drop_duplicates('family').head(2).method_k, 1):
        key, k = method_k.rsplit('|k=', 1)
        combined.append((f'Combined method {rank}', config_lookup[key], int(k)))

    control_method = _select_masked_sttc(names, cfg, out)
    control_key, control_k = control_method.rsplit('|k=', 1)
    control_config = config_lookup[control_key]
    control_k = int(control_k)

    pending = [name for name in names if rebuild_whole or
               not (out / f'{name}_whole_recording_sttc.pkl').exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_build_whole_one, name, cfg['datasets'][name], cfg,
                                   control_config, str(out)) for name in pending]
            for future in as_completed(futures):
                print('WHOLE-STTC COMPLETE', future.result(), flush=True)

    rows = []; membership_rows = []
    for name in names:
        with (out / f'{name}_evidence.pkl').open('rb') as handle:
            cache = load_cache(handle)
        masked = cache[(control_config['dt_ms'], control_config['response_stop_ms'])]
        with (out / f'{name}_whole_recording_sttc.pkl').open('rb') as handle:
            whole = load_cache(handle)
        models = combined + [
            ('Puff-masked STTC only', control_config, control_k),
            ('Whole-recording STTC only', control_config, control_k),
        ]
        for method, config, k in models:
            if method.startswith('Combined'):
                evidence = cache[(config['dt_ms'], config['response_stop_ms'])]
            elif method.startswith('Puff-masked'):
                evidence = masked
            else:
                evidence = whole
            for auto in [False, True]:
                if auto:
                    row, solution = _auto_result(evidence, config, method, cfg['seed'])
                else:
                    row, solution = _fixed_result(evidence, config, k, method, cfg['seed'])
                if row is None:
                    continue
                row['dataset'] = name
                coords = evidence.dataset.coordinates_xy_um
                if coords is not None and np.all(np.isfinite(coords)) and len(np.unique(solution['labels'])) > 1:
                    row.update(b.spatial_compactness_test(coords, solution['labels'],
                                                          n_permutations=10000,
                                                          rng_seed=cfg['seed']))
                rows.append(row)
                membership_rows.extend(dict(dataset=name, method=method,
                                            validation=row['validation'], cell=cell,
                                            cluster=int(cluster))
                                       for cell, cluster in zip(evidence.dataset.cell_names,
                                                                solution['labels']))
    table = pd.DataFrame(rows)
    table['spatial_q_BH'] = np.nan
    for validation, indices in table.groupby('validation').groups.items():
        table.loc[indices, 'spatial_q_BH'] = fdr(
            table.loc[indices, 'spatial_permutation_p_compact'])
    table.to_csv(out / 'combined_vs_sttc_only_validation.csv', index=False)
    pd.DataFrame(membership_rows).to_csv(out / 'combined_vs_sttc_only_memberships.csv', index=False)
    pd.DataFrame([dict(control_method_k=control_method,
                       definition='direct positive STTC excess above session-shift null95; no rank/PCA')]
                 ).to_csv(out / 'sttc_only_control_definition.csv', index=False)

    summary_by_validation = table.groupby(['validation', 'method'], sort=False).agg(
        supported_fraction=('supported', 'mean'), median_silhouette=('silhouette', 'median'),
        median_bootstrap_ARI=('bootstrap_ARI', 'median'), median_PAC=('PAC_0.1_0.9', 'median'),
        spatial_BH_pass_fraction=('spatial_q_BH', lambda x: float(np.mean(np.asarray(x) < .05))),
    ).reset_index()
    summary_by_validation.to_csv(out / 'combined_vs_sttc_only_summary_by_validation.csv', index=False)
    summary = summary_by_validation.query("validation == 'fixed global k'").drop(columns='validation')
    summary.to_csv(out / 'combined_vs_sttc_only_summary.csv', index=False)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), layout='constrained')
    metrics = [('median_silhouette', 'Median silhouette', .25),
               ('median_bootstrap_ARI', 'Median bootstrap ARI', .60),
               ('median_PAC', 'Median PAC (lower is better)', .50),
               ('supported_fraction', 'Activity-gate pass fraction', None)]
    colors = ['#009E73', '#56B4E9', '#E69F00', '#6B7280']
    labels = [value.replace(' method ', '\n') for value in summary.method]
    for ax, (column, title, threshold) in zip(axes, metrics):
        ax.bar(np.arange(len(summary)), summary[column], color=colors[:len(summary)])
        if threshold is not None:
            ax.axhline(threshold, color='#111827', ls='--', lw=1)
        ax.set_xticks(np.arange(len(summary)), labels, rotation=25, ha='right')
        ax.set_title(title); ax.set_ylim(bottom=0)
    fig.suptitle('Puff-informed CS clustering versus direct STTC-only controls\n'
                 f'{len(names)} puff recording(s); 500 paired-session bootstraps')
    _save(fig, out, 'combined_vs_sttc_only_comparison')
    return table, summary, control_method
