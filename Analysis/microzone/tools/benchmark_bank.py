"""Eight-recording, paired-session CS benchmark; no spatial model selection.

Run: PYTHONPATH=Analysis python -m microzone.tools.benchmark_bank
All outputs/caches are generated inside Analysis; input NPZ/CSV files are read-only.
"""
from __future__ import annotations

from microzone.paths import managed_output_dir

from microzone.paths import load_cache

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from spike_analysis.config import load_settings, resolve_named_data_folders
from microzone.tools import benchmark as b


def configurations(settings):
    configs = []
    for dt in settings['sttc_dt_ms']:
        for response in settings['response_stop_ms']:
            for view in ['baseline', 'puff_shape', 'puff_full', 'locomotion', 'task_shape', 'all']:
                methods = [('weighted', 'equal', 5)] if view == 'baseline' else [
                    ('weighted', w, 5) for w in ['equal', 'baseline50', 'baseline70', 'reliability', 'task70']
                ] + [('rank_median', 'equal', 5), ('geometric', 'equal', 5),
                     ('geometric', 'reliability', 5), ('minimum', 'equal', 5),
                     ('pca', 'equal', 5), ('pca', 'reliability', 5),
                     ('snf', 'equal', 3), ('snf', 'equal', 5),
                     ('agreement', 'equal', 5), ('agreement', 'reliability', 5)]
                for fusion, weights, neighbors in methods:
                    for gate in ([0., .1] if view in ['locomotion', 'all'] else [0.]):
                        for algorithm in ['hierarchical', 'spectral']:
                            configs.append(dict(dt_ms=dt, response_stop_ms=response, view_set=view,
                                min_reliability=gate, fusion=fusion, weight_scheme=weights,
                                snf_neighbors=neighbors, algorithm=algorithm))
            # Extra controls preserve amplitudes, use low-dimensional profiles,
            # or prevent average-linkage chaining. No coordinate features.
            for view in ['baseline', 'puff_shape', 'count_baseline', 'residual_baseline', 'count_puff']:
                if view in ['count_baseline', 'residual_baseline'] and (dt != 10 or response != 300):
                    continue  # these controls have fixed 100-ms count bins
                for fusion in ['raw_positive', 'weighted', 'pca2']:
                    for algorithm in ['hierarchical', 'spectral', 'complete', 'profile_ward', 'profile_kmeans']:
                        configs.append(dict(dt_ms=dt, response_stop_ms=response, view_set=view,
                            min_reliability=0., fusion=fusion, weight_scheme='equal',
                            snf_neighbors=5, algorithm=algorithm))
    return list({b._configuration_id(c): c for c in configs}.values())


def prefix(evidence, n):
    return b.DatasetEvidence(evidence.dataset, evidence.views,
        {v: m[:n] for v, m in evidence.bootstrap_views.items()},
        evidence.reliability, evidence.metadata)


def _worker_screen(name, root, cfg, out):
    warnings.filterwarnings('ignore', message='Graph is not fully connected')
    dataset = b.load_dataset(root, name, min_cs_rate_hz=cfg['min_cs_rate_hz'],min_cs_snr_mean=cfg.get('min_cs_snr_mean'))
    output = Path(out)
    cache = {}
    for dt in cfg['sttc_dt_ms']:
        for response in cfg['response_stop_ms']:
            cache[(dt, response)] = b.build_dataset_evidence(dataset, dt, response,
                n_bootstrap=cfg['final_bootstraps'], n_shift_null=cfg['shift_null_draws'],
                rng_seed=cfg['seed'], puff_mask_window_ms=tuple(cfg['puff_mask_window_ms']))
    with (output / f'{name}_evidence.pkl').open('wb') as f:
        pickle.dump(cache, f)
    has_puff = 'puff_peth' in cache[(10., 300.)].views
    configs = configurations(cfg)
    if not has_puff:
        configs = [c for c in configs if c['view_set'] in ['baseline', 'count_baseline', 'residual_baseline']]
    tables = []
    for index, config in enumerate(configs):
        evidence = prefix(cache[(config['dt_ms'], config['response_stop_ms'])], cfg['screen_bootstraps'])
        table, _ = b.evaluate_configuration(evidence, config, True, rng_seed=cfg['seed'])
        tables.append(table)
        if index % 300 == 0:
            print(f'{name}: screen {index}/{len(configs)}', flush=True)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(output / f'{name}_screen.csv', index=False)
    return name, dataset.inventory, has_puff


def family(row):
    # Collapse aliases/parameter variants; the requested top three must be
    # genuinely different model families, not equal-mean synonyms.
    fusion = row['fusion']
    if fusion == 'rank_median' and row['view_set'] == 'puff_shape':
        fusion = 'weighted'
    return f"{row['view_set']}|{fusion}|{row['algorithm']}"


def rank_results(results):
    results = results.copy()
    results['method_k'] = results.configuration + '|k=' + results.k.astype(str)
    coverage = results.groupby('method_k').dataset.nunique()
    common = coverage[coverage == results.dataset.nunique()].index
    # Degenerate/no-partition methods are not allowed to win by disappearing
    # from their difficult datasets.
    complete = results[results.method_k.isin(common)]
    _, ranking = b.nested_dataset_selection(complete)
    meta = complete.drop_duplicates('method_k').set_index('method_k')
    ranking['family'] = [family(meta.loc[m]) for m in ranking.method_k]
    return complete, ranking


def _worker_refine(name, cfg, out, method_ids):
    output = Path(out)
    with (output / f'{name}_evidence.pkl').open('rb') as f:
        cache = load_cache(f)
    configs = {b._configuration_id(c): c for c in configurations(cfg)}
    tables = []
    for method in method_ids:
        key, k = method.rsplit('|k=', 1)
        config = configs[key]
        evidence = prefix(cache[(config['dt_ms'], config['response_stop_ms'])], cfg['refine_bootstraps'])
        table, _ = b.evaluate_configuration(evidence, config, True, k_values=[int(k)], rng_seed=cfg['seed'])
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(output / f'{name}_refined.csv', index=False)
    return name


def split_session_check(evidence, config, k, repeats=100, seed=703):
    """Disjoint-session label replication, conditional on the fixed feature bank.

    No bootstrap overlap; the held-out gap is measured with training labels.
    Precomputed null/normalization remains shared, so this is a sensitivity
    diagnostic, not independent external validation or a nested pipeline test.
    """
    rng = np.random.default_rng(seed)
    names = b._view_subset(evidence, True, config)
    ids = evidence.metadata['view_session_ids']
    all_matrices = evidence.metadata['session_views']
    aris = []; gaps = []
    for _ in range(repeats):
        order = rng.permutation(len(evidence.dataset.sessions))
        groups = [order[:len(order)//2], order[len(order)//2:]]
        fused = []
        for group in groups:
            views = {}
            for name in names:
                keep = np.isin(ids[name], group)
                if not np.any(keep):
                    break
                views[name] = np.mean(np.asarray(all_matrices[name])[keep], axis=0)
            if len(views) != len(names):
                break
            fused.append(b.fuse_views(views, config['fusion'], config['weight_scheme'],
                                     evidence.reliability, config['snf_neighbors']))
        if len(fused) != 2:
            continue
        labels = [b.cluster_similarity(m, k, config['algorithm'], seed)[0] for m in fused]
        aris.append(adjusted_rand_score(*labels))
        upper = np.triu_indices(len(labels[0]), 1)
        same = labels[0][upper[0]] == labels[0][upper[1]]
        if np.any(same) and np.any(~same):
            values = fused[1][upper]
            gaps.append(float(np.mean(values[same])-np.mean(values[~same])))
    return dict(split_half_median_ARI=float(np.median(aris)) if aris else np.nan,
                heldout_median_gap=float(np.median(gaps)) if gaps else np.nan,
                heldout_positive_gap_fraction=float(np.mean(np.asarray(gaps)>0)) if gaps else np.nan)


def fdr(values):
    values = np.asarray(values, float); result = np.full_like(values, np.nan)
    valid = np.flatnonzero(np.isfinite(values)); order = valid[np.argsort(values[valid])]
    if len(order):
        result[order] = np.minimum(1, np.minimum.accumulate(
            (values[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return result


def auto_k_partition(similarity, algorithm, seed):
    """Silhouette-selected k, excluding singleton/very imbalanced partitions."""
    from sklearn.metrics import silhouette_score
    candidates=[]
    for k in range(2,min(6,len(similarity)//2)+1):
        labels,distance,order=b.cluster_similarity(similarity,k,algorithm,seed)
        counts=np.unique(labels,return_counts=True)[1]
        if len(counts)<2 or counts.min()<2:
            continue
        p=counts/counts.sum(); entropy=-(p*np.log(p)).sum()/np.log(len(p))
        if entropy<.55: continue
        score=silhouette_score(distance,labels,metric='precomputed')
        candidates.append((score,labels,order))
    if not candidates:
        return np.ones(len(similarity),int), np.arange(len(similarity)), np.nan
    score,labels,order=max(candidates,key=lambda x:x[0])
    return labels,order,float(score)


def validate_auto_k(ranking,names,cfg,out):
    """Top families with local k reselected inside each paired bootstrap.

    This exposes uncertainty hidden when the cluster count is held fixed.
    """
    configs={b._configuration_id(c):c for c in configurations(cfg)}
    rows=[]
    for name in names:
        with (out/f'{name}_evidence.pkl').open('rb') as f: cache=load_cache(f)
        for rank,method in enumerate(ranking.drop_duplicates('family').head(3).method_k,1):
            config=configs[method.rsplit('|k=',1)[0]]
            ev=cache[(config['dt_ms'],config['response_stop_ms'])]
            views=b._view_subset(ev,True,config)
            fused=b.fuse_views({v:ev.views[v] for v in views},config['fusion'],config['weight_scheme'],ev.reliability,config['snf_neighbors'])
            labels,order,sil=auto_k_partition(fused,config['algorithm'],cfg['seed'])
            co=np.zeros_like(fused); aris=[]; counts=[]
            for i in range(cfg['final_bootstraps']):
                sample={v:ev.bootstrap_views[v][i] for v in views}
                if not all(np.all(np.isfinite(m)) for m in sample.values()): continue
                m=b.fuse_views(sample,config['fusion'],config['weight_scheme'],ev.reliability,config['snf_neighbors'])
                lab,_,_=auto_k_partition(m,config['algorithm'],cfg['seed'])
                co+=lab[:,None]==lab[None,:]; aris.append(adjusted_rand_score(labels,lab))
                counts.append(len(np.unique(lab)))
            co/=max(1,len(aris)); upper=np.triu_indices(len(labels),1)
            pac=np.mean((co[upper]>.1)&(co[upper]<.9)); k=len(np.unique(labels))
            row=dict(dataset=name,rank=rank,configuration=b._configuration_id(config),k=k,
                     silhouette=sil,bootstrap_ARI=np.mean(aris),PAC=pac,
                     same_k_fraction=np.mean(np.asarray(counts)==k),
                     bootstrap_k_distribution=json.dumps({str(v):counts.count(v) for v in sorted(set(counts))}),
                     supported=bool(k>1 and sil>=.25 and np.mean(aris)>=.6 and pac<=.5))
            coords=ev.dataset.coordinates_xy_um
            if k>1 and coords is not None and np.all(np.isfinite(coords)):
                row.update(b.spatial_compactness_test(coords,labels,n_permutations=10000,rng_seed=cfg['seed']))
            rows.append(row)
            pd.DataFrame({'cell':ev.dataset.cell_names,'cluster':labels,'CS_rate_Hz':ev.dataset.cs_rate_hz}).to_csv(out/f'{name}_autok_method{rank}_memberships.csv',index=False)
            fig=b.plot_dataset_solution(ev,dict(order=order,labels=labels,similarity=fused,coassignment=co),
                f'{name} | auto-k method {rank}: k={k}, bootstrap ARI={np.mean(aris):.2f}')
            _save(fig,out,f'{name}_autok_method{rank}')
            print(f'AUTO-K {name} method {rank}: k={k}, ARI={np.mean(aris):.3f}',flush=True)
    table=pd.DataFrame(rows)
    table['spatial_q_BH']=fdr(table.get('spatial_permutation_p_compact',pd.Series(np.nan,index=table.index)))
    table.to_csv(out/'top3_auto_k_validation.csv',index=False)
    return table


def _save(fig, out, stem):
    fig.savefig(out / f'{stem}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out / f'{stem}.svg', bbox_inches='tight', transparent=True)
    plt.close(fig)


def validate_top(ranking, names, cfg, out):
    configs = {b._configuration_id(c): c for c in configurations(cfg)}
    top = ranking.drop_duplicates('family').head(3).copy()
    top.to_csv(out / 'top3_distinct_methods.csv', index=False)
    rows = []; convergence = []
    for name in names:
        with (out / f'{name}_evidence.pkl').open('rb') as f:
            cache = load_cache(f)
        for rank, method in enumerate(top.method_k, 1):
            key, k = method.rsplit('|k=', 1); k=int(k); config=configs[key]
            evidence = cache[(config['dt_ms'], config['response_stop_ms'])]
            solution = None
            for n in [25,50,100,200,cfg['final_bootstraps']]:
                table, solutions = b.evaluate_configuration(prefix(evidence,n), config, True,
                                                            k_values=[k], rng_seed=cfg['seed'])
                if table.empty:
                    continue
                row = table.iloc[0].to_dict()
                convergence.append(dict(dataset=name, rank=rank, n_bootstrap=n,
                    ARI=row['bootstrap_ARI'], PAC=row['PAC_0.1_0.9'], supported=row['supported']))
                solution = solutions[k]
            if solution is None:
                continue
            row.update(rank=rank, method_k=method)
            row.update(split_session_check(evidence, config, k))
            coords = evidence.dataset.coordinates_xy_um
            if coords is not None and np.all(np.isfinite(coords)):
                row.update(b.spatial_compactness_test(coords, solution['labels'], n_permutations=10000,
                                                      rng_seed=cfg['seed']))
            rows.append(row)
            fig = b.plot_dataset_solution(evidence,solution,
                f'{name} | method {rank}, k={k} | activity gate: {row["supported"]}')
            _save(fig,out,f'{name}_method{rank}')
            pd.DataFrame({'cell':evidence.dataset.cell_names,'cluster':solution['labels'],
                          'CS_rate_Hz':evidence.dataset.cs_rate_hz}).to_csv(out/f'{name}_method{rank}_memberships.csv',index=False)
            print(f'{name} locked method {rank}: ARI={row["bootstrap_ARI"]:.3f}, PAC={row["PAC_0.1_0.9"]:.3f}',flush=True)
    final = pd.DataFrame(rows)
    final['spatial_q_BH'] = fdr(final.get('spatial_permutation_p_compact', pd.Series(np.nan,index=final.index)))
    final.to_csv(out/'top3_locked_validation.csv',index=False)
    pd.DataFrame(convergence).to_csv(out/'bootstrap_convergence.csv',index=False)
    return final


def run_bank(workers=3, reuse_screen=False):
    settings = load_settings(); cfg = dict(settings['microzone_benchmark'])
    cfg['datasets'] = resolve_named_data_folders(settings)
    from spike_analysis.plotting import apply_plot_style
    apply_plot_style(settings)
    out = managed_output_dir(Path(settings['_settings_path']).parent / cfg['output_folder']); out.mkdir(exist_ok=True)
    plt.rcParams['svg.fonttype'] = 'none'
    # Named outputs are overwritten; older bank outputs remain untouched.
    pending = [(n,p) for n,p in cfg['datasets'].items() if not reuse_screen or
               not (out/f'{n}_screen.csv').exists() or not (out/f'{n}_evidence.pkl').exists()]
    if pending:
        errors=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker_screen,n,p,cfg,str(out)) for n,p in pending]
            for future in as_completed(futures):
                try:
                    print('SCREEN COMPLETE',future.result(),flush=True)
                except Exception as exc:
                    errors.append(str(exc)); print('DATASET FAILED',str(exc),flush=True)
        if errors:
            raise RuntimeError('Incomplete bank; completed screens retained for --reuse-screen. '+ '; '.join(errors))
    inventory=[]; filters=[]; reliability=[]; event_names=[]; tables=[]; baseline_tables=[]
    for name in cfg['datasets']:
        with (out/f'{name}_evidence.pkl').open('rb') as f:
            cache=load_cache(f)
        first=cache[(10.,300.)]; d=first.dataset; inventory.append(d.inventory)
        filters.extend(dict(dataset=name,cell=c,CS_rate_Hz=r,retained=r>=cfg['min_cs_rate_hz'])
                       for c,r in d.all_cs_rate_hz.items())
        for (dt,response),ev in cache.items():
            reliability.extend(dict(dataset=name,dt_ms=dt,response_ms=response,view=v,reliability=r,
                n_sessions=ev.metadata['n_sessions_by_view'][v],n_puff=ev.metadata['n_puff_trials'],
                n_independent_movement=ev.metadata['n_movement_onsets']) for v,r in ev.reliability.items())
        table=pd.read_csv(out/f'{name}_screen.csv')
        baseline_tables.append(table[table.view_set.isin(['baseline','count_baseline','residual_baseline'])])
        if 'puff_peth' in first.views:
            event_names.append(name); tables.append(table)
    pd.DataFrame(inventory).to_csv(out/'dataset_inventory.csv',index=False)
    pd.DataFrame(filters).to_csv(out/'CS_rate_cell_filter.csv',index=False)
    pd.DataFrame(reliability).to_csv(out/'evidence_reliability.csv',index=False)
    baseline=pd.concat(baseline_tables,ignore_index=True)
    baseline.to_csv(out/'baseline_screen_all_datasets.csv',index=False)
    _,base_rank=rank_results(baseline); base_rank.to_csv(out/'baseline_screen_ranking.csv',index=False)
    screen=pd.concat(tables,ignore_index=True); screen.to_csv(out/'all_method_screen.csv',index=False)
    _,ranking=rank_results(screen); ranking.to_csv(out/'screen_ranking.csv',index=False)
    # Include best diverse families, not just 30 near-duplicate parameters.
    candidates=list(dict.fromkeys(list(ranking.head(30).method_k)+
                                 list(ranking.drop_duplicates('family').head(20).method_k)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(_worker_refine,n,cfg,str(out),candidates) for n in event_names]
        for future in as_completed(futures):
            print('REFINEMENT COMPLETE',future.result(),flush=True)
    refined=pd.concat([pd.read_csv(out/f'{n}_refined.csv') for n in event_names],ignore_index=True)
    refined.to_csv(out/'refined_results.csv',index=False)
    complete,ranking=rank_results(refined); ranking.to_csv(out/'refined_ranking.csv',index=False)
    # Diagnostic only: shortlist was learned using the whole bank, so this is
    # NOT claimed to be a fully nested external-generalization estimate.
    lodo,_=b.nested_dataset_selection(complete)
    lodo.to_csv(out/'shortlist_leave_one_dataset_out_descriptive.csv',index=False)
    final=validate_top(ranking,event_names,cfg,out)
    validate_auto_k(ranking,event_names,cfg,out)
    from microzone.tools.compare_sttc_control import compare_puff_informed_to_sttc
    _, control_summary, control_method = compare_puff_informed_to_sttc(
        ranking, event_names, cfg, out, workers=workers, rebuild_whole=True)
    with (out/'run_manifest.json').open('w') as f:
        json.dump(dict(settings=cfg,n_configurations=len(configurations(cfg)),
                       n_refined=len(candidates),puff_datasets=event_names,
                       bootstrap='paired sessions; preprocessing and weights conditional on full feature bank',
                       spatial_selection=False,
                       sttc_only_control=control_method,
                       sttc_control_definition='session-balanced direct STTC; whole-recording control ignores puff times'),f,indent=2)
    _summary_plots(final,out)
    print('\nPUFF-INFORMED VERSUS STTC-ONLY\n' + control_summary.to_string(index=False), flush=True)
    print(final[['dataset','rank','supported','bootstrap_ARI','PAC_0.1_0.9','spatial_q_BH']].to_string(index=False),flush=True)
    return out


def _summary_plots(final,out):
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    names=list(final.dataset.unique()); x=np.arange(len(names))
    for rank,color in zip([1,2,3],['#009E73','#0072B2','#D55E00']):
        rows=final.query('rank==@rank').set_index('dataset').reindex(names)
        for ax,metric in zip(axes,['silhouette','bootstrap_ARI','PAC_0.1_0.9']):
            ax.plot(x,rows[metric],'-o',color=color,label=f'Method {rank}')
            ax.set_title(metric); ax.set_xticks(x,[n.replace('_puff','') for n in names],rotation=35,ha='right')
    for ax,level in zip(axes,[.25,.6,.5]):
        ax.axhline(level,color='gray',ls='--',lw=1); ax.legend(frameon=False)
    fig.suptitle('Top three distinct families | 500 paired-session bootstraps')
    _save(fig,out,'top3_comparison')


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--reuse-screen',action='store_true')
    parser.add_argument('--screen-only')
    args=parser.parse_args()
    if args.screen_only:
        settings=load_settings(); cfg=dict(settings['microzone_benchmark'])
        cfg['datasets']=resolve_named_data_folders(settings)
        out=managed_output_dir(Path(settings['_settings_path']).parent/cfg['output_folder'])
        print(_worker_screen(args.screen_only,cfg['datasets'][args.screen_only],cfg,str(out)),flush=True)
    else:
        run_bank(reuse_screen=args.reuse_screen)
