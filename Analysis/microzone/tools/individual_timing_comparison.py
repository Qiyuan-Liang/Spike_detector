"""Matched-k individual-recording comparison for the selected CS timing.

All three methods use spectral k=2, 10-ms STTC, and the same 500
paired-session bootstraps.  They differ only in whether puff periods are
ignored, masked, or supplemented by puff-response PETH similarity.
"""
from __future__ import annotations

from microzone.paths import managed_output_dir

from microzone.paths import load_cache

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from microzone.tools import benchmark as b
from microzone.tools.timing_search import (
    _evidence, _timing_id, timing_candidates,
)
from spike_analysis.config import load_settings, resolve_named_data_folders


METHODS = (
    ('puff_ignorant', 'Puff-ignorant STTC',
     '10-ms STTC over the whole recording; puff times are never read'),
    ('puff_masked', 'Puff-masked STTC',
     '10-ms STTC outside -100 to +300 ms around every puff'),
    ('current_best', 'Current best combined',
     'equal geometric fusion of masked 10-ms STTC and 0-300-ms PETH similarity'),
)


def _bootstrap_ari_distribution(evidence, config, k, seed):
    """Return the exact fixed-k bootstrap ARIs used by the main evaluator."""
    view_names = b._view_subset(evidence, True, config)
    full_fused = b.fuse_views(
        {name: evidence.views[name] for name in view_names},
        config['fusion'], config['weight_scheme'], evidence.reliability,
        config['snf_neighbors'])
    full_labels, _, _ = b.cluster_similarity(
        full_fused, int(k), config['algorithm'], int(seed))
    n_bootstrap = min(evidence.bootstrap_views[name].shape[0] for name in view_names)
    values = []
    for index in range(n_bootstrap):
        sample = {name: evidence.bootstrap_views[name][index] for name in view_names}
        if not all(np.all(np.isfinite(matrix)) for matrix in sample.values()):
            continue
        fused = b.fuse_views(
            sample, config['fusion'], config['weight_scheme'],
            evidence.reliability, config['snf_neighbors'])
        labels, _, _ = b.cluster_similarity(
            fused, int(k), config['algorithm'], int(seed) + index + 1)
        values.append(adjusted_rand_score(full_labels, labels))
    return np.asarray(values, float)


def run_individual_comparison():
    settings = load_settings()
    cfg = dict(settings['microzone_timing_search'])
    cfg['datasets'] = resolve_named_data_folders(settings)
    analysis_dir = Path(settings['_settings_path']).parent
    timing_out = managed_output_dir(analysis_dir / cfg['output_folder'])
    benchmark_out = managed_output_dir(analysis_dir / settings['microzone_benchmark']['output_folder'])
    recommendation = pd.read_csv(timing_out / 'timing_recommendation.csv').iloc[0]
    config_id, k_text = str(recommendation.method_k).rsplit('|k=', 1)
    k = int(k_text)
    spec_lookup = {_timing_id(value): value for value in timing_candidates(cfg)}
    best_spec = spec_lookup[config_id]
    if k != 2:
        raise RuntimeError(f'Expected the locked bank recommendation to use k=2, got k={k}.')

    rows = []
    for dataset in cfg['datasets']:
        with (timing_out / f'{dataset}_timing_components.pkl').open('rb') as handle:
            components = load_cache(handle)
        combined_evidence = _evidence(
            components, best_spec, cfg['final_bootstraps'], cfg['seed'])
        with (benchmark_out / f'{dataset}_whole_recording_sttc.pkl').open('rb') as handle:
            whole_evidence = load_cache(handle)
        if list(combined_evidence.dataset.cell_names) != list(whole_evidence.dataset.cell_names):
            raise RuntimeError(f'{dataset}: whole-recording and timing evidence use different cells.')

        masked_config = dict(best_spec, view_set='baseline', fusion='raw_positive',
                             weight_scheme='equal')
        models = {
            'puff_ignorant': (whole_evidence, masked_config),
            'puff_masked': (combined_evidence, masked_config),
            'current_best': (combined_evidence, best_spec),
        }
        for method_key, method_label, definition in METHODS:
            evidence, config = models[method_key]
            table, _ = b.evaluate_configuration(
                evidence, config, True, k_values=[k], rng_seed=cfg['seed'])
            if table.empty:
                continue
            row = table.iloc[0].to_dict()
            aris = _bootstrap_ari_distribution(evidence, config, k, cfg['seed'])
            rows.append(dict(
                dataset=dataset,
                n_cells=len(evidence.dataset.cell_names),
                n_sessions=len(evidence.dataset.sessions),
                method=method_label,
                method_key=method_key,
                definition=definition,
                k=k,
                silhouette=float(row['silhouette']),
                bootstrap_ARI_mean=float(row['bootstrap_ARI']),
                bootstrap_ARI_median=float(np.median(aris)),
                PAC=float(row['PAC_0.1_0.9']),
                min_cluster_size=int(row['min_cluster_size']),
                activity_gate_pass=bool(row['supported']),
                bootstrap_valid_fraction=float(row['bootstrap_valid_fraction']),
            ))
    result = pd.DataFrame(rows)
    result.to_csv(timing_out / 'individual_recording_method_comparison.csv', index=False)
    pd.DataFrame([dict(method=label, method_key=key, definition=definition,
                       fixed_k=2, bootstrap_replicates=int(cfg['final_bootstraps']))
                  for key, label, definition in METHODS]).to_csv(
                      timing_out / 'individual_recording_method_definitions.csv', index=False)
    return result


if __name__ == '__main__':
    table = run_individual_comparison()
    print(table[['dataset', 'method', 'silhouette', 'bootstrap_ARI_median',
                 'PAC', 'activity_gate_pass']].to_string(index=False))
