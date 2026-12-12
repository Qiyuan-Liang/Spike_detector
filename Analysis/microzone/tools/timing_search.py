"""Focused timing-window search for CS microband separation.

The clustering family is held fixed to the previous leading method: equal
geometric fusion of puff-masked STTC and puff-response PETH similarity followed
by spectral clustering.  Only timing parameters and k vary.  XY coordinates
are excluded from selection and tested only after the activity-only winners are
locked.
"""
from __future__ import annotations

from microzone.paths import managed_output_dir

from microzone.paths import load_cache

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from microzone.tools import benchmark as b
from microzone.tools.benchmark_bank import _save, fdr
from microzone.tools.compare_sttc_control import _auto_result
from spike_analysis.config import load_settings, resolve_named_data_folders


ORIGINAL_TIMING_METHOD = (
    'dt10_mask500_pbin50_resp0to300_geometric_equal_spectral|k=2'
)


def _baseline_key(dt_ms, mask_stop_ms):
    return f'baseline_dt{float(dt_ms):g}_mask-100to{float(mask_stop_ms):g}'


def _peth_key(bin_ms, start_ms, stop_ms):
    return f'peth_bin{float(bin_ms):g}_resp{float(start_ms):g}to{float(stop_ms):g}'


def _timing_id(spec):
    return (f"dt{spec['dt_ms']:g}_mask{spec['mask_stop_ms']:g}_"
            f"pbin{spec['peth_bin_ms']:g}_resp{spec['response_start_ms']:g}to"
            f"{spec['response_stop_ms']:g}_geometric_equal_spectral")


def _functional_timing_signature(spec):
    """Identify settings that select the same sampled PETH bins."""
    bin_ms = float(spec['peth_bin_ms'])
    centers = np.arange(-300.0, float(spec['response_stop_ms']) + bin_ms,
                        bin_ms)[:-1] + 0.5 * bin_ms
    selected = centers[(centers >= float(spec['response_start_ms'])) &
                       (centers < float(spec['response_stop_ms']))]
    return (float(spec['dt_ms']), float(spec['mask_stop_ms']), bin_ms,
            tuple(np.round(selected, 9)))


def _distinct_timing_methods(ranking, spec_lookup, count=3):
    selected = []
    signatures = set()
    for method_k in ranking.method_k:
        config_id = method_k.rsplit('|k=', 1)[0]
        signature = (_functional_timing_signature(spec_lookup[config_id]),
                     int(method_k.rsplit('|k=', 1)[1]))
        if signature in signatures:
            continue
        signatures.add(signature)
        selected.append(method_k)
        if len(selected) == count:
            break
    return selected


def timing_candidates(cfg):
    candidates = []
    for dt_ms in cfg['sttc_dt_ms']:
        for mask_stop_ms in cfg['mask_stop_ms']:
            for bin_ms in cfg['peth_bin_ms']:
                for start_ms in cfg['response_start_ms']:
                    for stop_ms in cfg['response_stop_ms']:
                        centers = np.arange(-300.0, stop_ms + bin_ms, bin_ms)[:-1] + 0.5 * bin_ms
                        n_response_bins = int(np.sum((centers >= start_ms) & (centers < stop_ms)))
                        if stop_ms > mask_stop_ms or start_ms >= stop_ms or n_response_bins < 3:
                            continue
                        candidates.append(dict(
                            dt_ms=float(dt_ms), mask_stop_ms=float(mask_stop_ms),
                            peth_bin_ms=float(bin_ms), response_start_ms=float(start_ms),
                            response_stop_ms=float(stop_ms), view_set='puff_shape',
                            min_reliability=0.0, fusion='geometric', weight_scheme='equal',
                            snf_neighbors=5, algorithm='spectral'))
    return list({_timing_id(spec): spec for spec in candidates}.values())


def _build_baseline_views(dataset, cfg, rng):
    n_cells = len(dataset.cell_names)
    upper = np.triu_indices(n_cells, 1)
    result = {}
    # Use exactly the same circular-shift offsets for every timing candidate;
    # otherwise Monte Carlo null variation can masquerade as a timing effect.
    shifts = []
    for _ in range(int(cfg['shift_null_draws'])):
        draw = []
        for session in dataset.sessions:
            start = float(session.time_ms[0]); stop = float(session.time_ms[-1])
            duration = stop - start
            min_shift = min(1000.0, max(1.0, 0.25 * duration))
            draw.append(rng.uniform(min_shift, max(min_shift + 1e-9, duration - min_shift),
                                    size=n_cells))
        shifts.append(draw)
    for dt_ms in cfg['sttc_dt_ms']:
        for mask_stop_ms in cfg['mask_stop_ms']:
            key = _baseline_key(dt_ms, mask_stop_ms)
            intervals = [b._unmasked_intervals(
                float(session.time_ms[0]), float(session.time_ms[-1]),
                session.puff_times_ms, (-100.0, float(mask_stop_ms)))
                for session in dataset.sessions]
            observed = [b._sttc_matrix_intervals(session.spike_times_cs, dt_ms, keep)
                        for session, keep in zip(dataset.sessions, intervals)]
            null = []
            for draw in shifts:
                matrices = []
                for session_index, (session, keep) in enumerate(zip(dataset.sessions, intervals)):
                    start = float(session.time_ms[0]); stop = float(session.time_ms[-1])
                    duration = stop - start
                    shifted = [((train - start + draw[session_index][cell_index]) % duration) + start
                               for cell_index, train in enumerate(session.spike_times_cs)]
                    matrices.append(b._sttc_matrix_intervals(shifted, dt_ms, keep))
                null.append(b._safe_nanmean(matrices, axis=0))
            null95 = np.nanpercentile(np.asarray(null), 95, axis=0)
            normalized = []
            for matrix in observed:
                excess = np.maximum(0.0, matrix - null95)
                scale = float(np.nanmax(excess[upper]))
                value = excess / scale if scale > 0 else np.eye(n_cells)
                np.fill_diagonal(value, 1.0); normalized.append(value)
            result[key] = normalized
    return result


def _build_peth_views(dataset, cfg):
    result = {}; ids = {}
    specs = {(float(spec['peth_bin_ms']), float(spec['response_start_ms']),
              float(spec['response_stop_ms'])) for spec in timing_candidates(cfg)}
    for bin_ms, start_ms, stop_ms in sorted(specs):
        key = _peth_key(bin_ms, start_ms, stop_ms)
        matrices = []; session_ids = []
        # All response windows use the same complete-trial eligibility.  This
        # matches the original benchmark's -300 to +800 ms PETH support.
        edges = np.arange(-300.0, max(800.0, stop_ms) + bin_ms, bin_ms)
        centers = edges[:-1] + 0.5 * bin_ms
        baseline = (centers >= -300.0) & (centers < -50.0)
        response = (centers >= start_ms) & (centers < stop_ms)
        for session_index, session in enumerate(dataset.sessions):
            events = np.asarray(session.puff_times_ms, float)
            events = events[(events + edges[0] >= session.time_ms[0]) &
                            (events + edges[-1] <= session.time_ms[-1])]
            if not len(events):
                continue
            trials = b._event_trials(session, events, edges)
            profile = b._safe_nanmean(trials, axis=0)
            profile -= b._safe_nanmean(profile[:, baseline], axis=1)[:, None]
            matrices.append(b._profile_similarity(profile[:, response]))
            session_ids.append(session_index)
        if matrices:
            result[key] = matrices; ids[key] = session_ids
    return result, ids


def build_timing_components(dataset, cfg):
    rng = np.random.default_rng(int(cfg['seed']))
    views = _build_baseline_views(dataset, cfg, rng)
    peth, peth_ids = _build_peth_views(dataset, cfg); views.update(peth)
    ids = {key: list(range(len(dataset.sessions))) for key in views if key.startswith('baseline_')}
    ids.update(peth_ids)
    reliability = {key: b._split_half_reliability(
        value, n_splits=200, rng_seed=int(cfg['seed']) + 1009 * (index + 1))
        for index, (key, value) in enumerate(views.items())}
    return dict(dataset=dataset, session_views=views, view_session_ids=ids,
                reliability=reliability)


def _evidence(components, spec, n_bootstrap, seed):
    baseline_key = _baseline_key(spec['dt_ms'], spec['mask_stop_ms'])
    peth_key = _peth_key(spec['peth_bin_ms'], spec['response_start_ms'],
                         spec['response_stop_ms'])
    selected = {'baseline_sttc': components['session_views'][baseline_key],
                'puff_peth': components['session_views'][peth_key]}
    ids = {'baseline_sttc': components['view_session_ids'][baseline_key],
           'puff_peth': components['view_session_ids'][peth_key]}
    bootstrap = b.paired_session_bootstrap(
        selected, ids, len(components['dataset'].sessions), int(n_bootstrap), int(seed))
    reliability = {'baseline_sttc': components['reliability'][baseline_key],
                   'puff_peth': components['reliability'][peth_key]}
    return b.DatasetEvidence(
        components['dataset'], {key: b._safe_nanmean(value, axis=0)
                                for key, value in selected.items()},
        bootstrap, reliability,
        dict(view_session_ids=ids, session_views=selected,
             n_sessions_by_view={key: len(value) for key, value in selected.items()},
             n_puff_trials=sum(len(session.puff_times_ms)
                               for session in components['dataset'].sessions),
             n_movement_onsets=0))


def _evaluate(components, spec, n_bootstrap, k_values, seed):
    evidence = _evidence(components, spec, n_bootstrap, seed)
    table, solutions = b.evaluate_configuration(evidence, spec, True,
                                                k_values=k_values, rng_seed=seed)
    table['configuration'] = _timing_id(spec)
    return table, solutions, evidence


def _worker_screen(name, root, cfg, out):
    warnings.filterwarnings('ignore', message='Graph is not fully connected')
    dataset = b.load_dataset(root, name, min_cs_rate_hz=cfg['min_cs_rate_hz'],min_cs_snr_mean=cfg.get('min_cs_snr_mean'))
    components = build_timing_components(dataset, cfg)
    path = Path(out)
    with (path / f'{name}_timing_components.pkl').open('wb') as handle:
        pickle.dump(components, handle)
    tables = []
    for index, spec in enumerate(timing_candidates(cfg)):
        table, _, _ = _evaluate(components, spec, cfg['screen_bootstraps'],
                                range(2, 7), cfg['seed'])
        tables.append(table)
        if index % 200 == 0:
            print(f'{name}: timing screen {index}/{len(timing_candidates(cfg))}', flush=True)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(path / f'{name}_timing_screen.csv', index=False)
    return name, len(dataset.cell_names), len(result)


def _rank(results):
    results = results.copy()
    results['method_k'] = results.configuration + '|k=' + results.k.astype(str)
    coverage = results.groupby('method_k').dataset.nunique()
    complete = results[results.method_k.isin(coverage[coverage == results.dataset.nunique()].index)]
    held_out, ranking = b.nested_dataset_selection(complete)
    ranking['configuration'] = ranking.method_k.str.rsplit('|k=', n=1).str[0]
    return complete, held_out, ranking


def _locked_row(components, spec, k, n_bootstrap, seed, label):
    table, solutions, evidence = _evaluate(components, spec, n_bootstrap, [k], seed)
    if table.empty:
        return None, None, evidence
    row = table.iloc[0].to_dict(); row.update(method=label, validation='fixed k')
    return row, solutions[k], evidence


def _validate_methods(methods, names, cfg, out, label_prefix):
    rows = []
    for name in names:
        with (out / f'{name}_timing_components.pkl').open('rb') as handle:
            components = load_cache(handle)
        for rank, method_k in enumerate(methods, 1):
            config_id, k_text = method_k.rsplit('|k=', 1)
            spec = {_timing_id(value): value for value in timing_candidates(cfg)}[config_id]
            row, solution, evidence = _locked_row(
                components, spec, int(k_text), cfg['final_bootstraps'], cfg['seed'],
                f'{label_prefix} {rank}')
            if row is None:
                continue
            row.update(rank=rank, method_k=method_k)
            coords = evidence.dataset.coordinates_xy_um
            if coords is not None and np.all(np.isfinite(coords)):
                row.update(b.spatial_compactness_test(coords, solution['labels'],
                                                      n_permutations=10000,
                                                      rng_seed=cfg['seed']))
            rows.append(row)
    table = pd.DataFrame(rows)
    table['spatial_q_BH'] = fdr(table.get(
        'spatial_permutation_p_compact', pd.Series(np.nan, index=table.index)))
    return table


def _validate_auto_methods(methods, names, cfg, out):
    rows = []
    spec_lookup = {_timing_id(value): value for value in timing_candidates(cfg)}
    for name in names:
        with (out / f'{name}_timing_components.pkl').open('rb') as handle:
            components = load_cache(handle)
        for rank, method_k in enumerate(methods, 1):
            config_id = method_k.rsplit('|k=', 1)[0]
            spec = spec_lookup[config_id]
            evidence = _evidence(components, spec, cfg['final_bootstraps'], cfg['seed'])
            row, solution = _auto_result(evidence, spec, f'Global timing {rank}', cfg['seed'])
            if row is None:
                continue
            row.update(rank=rank, method_k=method_k, timing_configuration=config_id)
            coords = evidence.dataset.coordinates_xy_um
            if coords is not None and np.all(np.isfinite(coords)) and len(np.unique(solution['labels'])) > 1:
                row.update(b.spatial_compactness_test(coords, solution['labels'],
                                                      n_permutations=10000,
                                                      rng_seed=cfg['seed']))
            rows.append(row)
    table = pd.DataFrame(rows)
    table['spatial_q_BH'] = fdr(table.get(
        'spatial_permutation_p_compact', pd.Series(np.nan, index=table.index)))
    return table


def run_timing_search(workers=3, reuse_components=False):
    settings = load_settings(); cfg = dict(settings['microzone_timing_search'])
    cfg['datasets'] = resolve_named_data_folders(settings)
    out = managed_output_dir(Path(settings['_settings_path']).parent / cfg['output_folder']); out.mkdir(exist_ok=True)
    plt.rcParams['svg.fonttype'] = 'none'
    names = list(cfg['datasets'])
    pending = [name for name in names if not reuse_components or
               not (out / f'{name}_timing_screen.csv').exists() or
               not (out / f'{name}_timing_components.pkl').exists()]
    if pending:
        errors = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker_screen, name, cfg['datasets'][name], cfg,
                                   str(out)) for name in pending]
            for future in as_completed(futures):
                try:
                    print('TIMING SCREEN COMPLETE', future.result(), flush=True)
                except Exception as exc:
                    errors.append(str(exc)); print('TIMING SCREEN FAILED', exc, flush=True)
        if errors:
            raise RuntimeError('; '.join(errors))

    screen = pd.concat([pd.read_csv(out / f'{name}_timing_screen.csv') for name in names],
                       ignore_index=True)
    screen.to_csv(out / 'timing_screen_all_datasets.csv', index=False)
    complete, held_out_screen, ranking = _rank(screen)
    ranking.to_csv(out / 'timing_screen_ranking.csv', index=False)
    held_out_screen.to_csv(out / 'timing_lodo_screen.csv', index=False)

    shortlist = list(ranking.head(30).method_k)
    spec_lookup = {_timing_id(value): value for value in timing_candidates(cfg)}
    refined_rows = []
    for name in names:
        with (out / f'{name}_timing_components.pkl').open('rb') as handle:
            components = load_cache(handle)
        for method_k in shortlist:
            config_id, k_text = method_k.rsplit('|k=', 1)
            table, _, _ = _evaluate(components, spec_lookup[config_id],
                                    cfg['refine_bootstraps'], [int(k_text)], cfg['seed'])
            refined_rows.append(table)
    refined = pd.concat(refined_rows, ignore_index=True)
    refined.to_csv(out / 'timing_refined_results.csv', index=False)
    _, _, refined_ranking = _rank(refined)
    refined_ranking.to_csv(out / 'timing_refined_ranking.csv', index=False)
    # A response start of 0 versus 25 ms can select the same 50-ms PETH bins.
    # Report only functionally distinct sampled windows in the top-three table.
    top_methods = _distinct_timing_methods(refined_ranking, spec_lookup, count=3)
    pd.DataFrame({'rank': range(1, len(top_methods) + 1), 'method_k': top_methods}).to_csv(
        out / 'timing_top3.csv', index=False)
    locked = _validate_methods(top_methods, names, cfg, out, 'Global timing')
    locked.to_csv(out / 'timing_top3_locked_validation.csv', index=False)
    original_locked = _validate_methods(
        [ORIGINAL_TIMING_METHOD], names, cfg, out, 'Original timing')
    original_locked.to_csv(out / 'timing_original_locked_validation.csv', index=False)
    auto_locked = _validate_auto_methods(top_methods, names, cfg, out)
    auto_locked.to_csv(out / 'timing_top3_auto_k_validation.csv', index=False)

    # True leave-one-dataset-out timing choice from the complete prespecified grid.
    lodo_methods = []
    for held_out in names:
        train = complete[complete.dataset != held_out].copy()
        train['quality_rank'] = train.groupby('dataset').quality.rank(
            ascending=False, method='average', pct=True)
        aggregate = train.groupby('method_k', as_index=False).agg(
            supported_fraction=('supported', 'mean'),
            median_percentile=('quality_rank', 'median'),
            median_quality=('quality', 'median')).sort_values(
                ['supported_fraction', 'median_percentile', 'median_quality'],
                ascending=[False, True, False])
        lodo_methods.append((held_out, aggregate.iloc[0].method_k))
    lodo_rows = []
    for name, method_k in lodo_methods:
        with (out / f'{name}_timing_components.pkl').open('rb') as handle:
            components = load_cache(handle)
        config_id, k_text = method_k.rsplit('|k=', 1)
        row, solution, evidence = _locked_row(
            components, spec_lookup[config_id], int(k_text), cfg['final_bootstraps'],
            cfg['seed'], 'LODO-selected timing')
        if row is None:
            continue
        row.update(held_out_dataset=name, selected_method_k=method_k)
        coords = evidence.dataset.coordinates_xy_um
        if coords is not None and np.all(np.isfinite(coords)):
            row.update(b.spatial_compactness_test(coords, solution['labels'],
                                                  n_permutations=10000,
                                                  rng_seed=cfg['seed']))
        lodo_rows.append(row)
    lodo = pd.DataFrame(lodo_rows)
    lodo['spatial_q_BH'] = fdr(lodo.get(
        'spatial_permutation_p_compact', pd.Series(np.nan, index=lodo.index)))
    lodo.to_csv(out / 'timing_lodo_locked_validation.csv', index=False)

    # Parameter marginals are descriptive only; the locked tables drive inference.
    marginal_rows = []
    for parameter in ['dt_ms', 'mask_stop_ms', 'peth_bin_ms',
                      'response_start_ms', 'response_stop_ms']:
        for value, block in complete.groupby(parameter):
            marginal_rows.append(dict(parameter=parameter, value=value,
                median_quality=float(block.quality.median()),
                supported_fraction=float(block.supported.mean())))
    pd.DataFrame(marginal_rows).to_csv(out / 'timing_parameter_marginals.csv', index=False)

    summary = locked.groupby('rank').agg(
        supported_fraction=('supported', 'mean'), median_silhouette=('silhouette', 'median'),
        median_bootstrap_ARI=('bootstrap_ARI', 'median'),
        median_PAC=('PAC_0.1_0.9', 'median')).reset_index()
    summary.to_csv(out / 'timing_top3_summary.csv', index=False)
    original_summary = pd.DataFrame([{
        'supported_fraction': float(original_locked.supported.mean()),
        'median_silhouette': float(original_locked.silhouette.median()),
        'median_bootstrap_ARI': float(original_locked.bootstrap_ARI.median()),
        'median_PAC': float(original_locked['PAC_0.1_0.9'].median()),
    }])
    original_summary.to_csv(out / 'timing_original_summary.csv', index=False)
    recommendation = summary.sort_values(
        ['supported_fraction', 'median_bootstrap_ARI', 'median_PAC', 'median_silhouette'],
        ascending=[False, False, True, False]).head(1).merge(
            pd.DataFrame({'rank': range(1, len(top_methods) + 1),
                          'method_k': top_methods}), on='rank')
    recommendation.to_csv(out / 'timing_recommendation.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), layout='constrained')
    for rank, color in zip(summary['rank'], ['#009E73', '#56B4E9', '#D55E00']):
        row = summary[summary['rank'] == rank].iloc[0]
        for ax, column in zip(axes, ['median_silhouette', 'median_bootstrap_ARI', 'median_PAC']):
            ax.bar(str(int(rank)), row[column], color=color)
    for ax, column in zip(axes, ['median_silhouette', 'median_bootstrap_ARI', 'median_PAC']):
        ax.bar('Original', original_summary.iloc[0][column], color='#6B7280')
    for ax, title, threshold in zip(
            axes, ['Median silhouette', 'Median bootstrap ARI', 'Median PAC (lower is better)'],
            [.25, .60, .50]):
        ax.axhline(threshold, color='#111827', ls='--', lw=1)
        ax.set(title=title, xlabel='Timing candidate'); ax.set_ylim(bottom=0)
    fig.suptitle(
        f'Activity-selected timing windows | {len(names)} puff recording(s), 500 bootstraps'
    )
    _save(fig, out, 'timing_top3_comparison')
    with (out / 'run_manifest.json').open('w') as handle:
        json.dump(dict(settings=cfg, n_candidates=len(timing_candidates(cfg)),
                       selection='activity only; full timing grid; coordinates post-hoc',
                       bootstrap='paired sessions; 500 locked replicates'), handle, indent=2)
    print('\nTOP TIMING METHODS\n', refined_ranking.head(10).to_string(index=False), flush=True)
    print('\nLOCKED SUMMARY\n', summary.to_string(index=False), flush=True)
    print('\nORIGINAL TIMING SUMMARY\n', original_summary.to_string(index=False), flush=True)
    print('\nLODO LOCKED\n', lodo[['dataset', 'selected_method_k', 'supported',
                                      'silhouette', 'bootstrap_ARI', 'PAC_0.1_0.9',
                                      'spatial_q_BH']].to_string(index=False), flush=True)
    return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-components', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    run_timing_search(workers=args.workers, reuse_components=args.reuse_components)
