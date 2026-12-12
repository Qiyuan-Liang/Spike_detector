"""Finalize provenance/figures from completed baseline fits without refitting."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import json
import pickle
import numpy as np
from sklearn.metrics import adjusted_rand_score
from microzone.microzone_puff_comparison import plot_puff_response_comparison
from microzone.microzone_pooled import export_pooled_figure

ROOT=ACTIVE_OUTPUT_DIR


def update_manifest(report,model,mask):
    manifest=report['manifest'];effective='baseline_only' if model.startswith('baseline_only') else 'combined'
    manifest.update(response_grouping_model=model,CS_training_evidence=effective,
        vm_training_effective_method=effective,baseline_null_scope='retained baseline activity only',
        clustering_puff_mask_ms=list(mask))
    manifest['settings'].update(cs_training_method='baseline_only' if effective=='baseline_only' else 'historical_combined',
        vm_training_method=effective)
    (Path(report['output_dir'])/'split_and_settings.json').write_text(json.dumps(manifest,indent=2,default=str))


def main():
    folder=ROOT/'baseline_only_comparison';p=folder/'baseline_comparison_cache.pkl'
    result=load_cache(p.open('rb'))
    for model,bank in result['behavior_models'].items():
        for report in bank['reports'].values():update_manifest(report,model,[-100.,300.])
    for model,comparison in result['comparisons'].items():
        export_pooled_figure(plot_puff_response_comparison(comparison,model_label=model),comparison['output_dir'],'CS_vs_Vm_puff_response_violin')
        path=Path(comparison['output_dir'])/'methods_and_interpretation.json';meta=json.loads(path.read_text())
        meta['grouping_model']=model
        meta['caveats']=meta['caveats'].replace('Both fitted groupings used training puff profiles;',
            'Combined estimators use training puff profiles; baseline-only estimators do not;')
        path.write_text(json.dumps(meta,indent=2))
    pickle.dump(result,p.open('wb'))
    strict_path=folder/'long_mask_sensitivity/strict_mask_cache.pkl';strict=load_cache(strict_path.open('rb'))
    for report in strict['reports']['reports'].values():update_manifest(report,'baseline_only_long_mask',[-100.,1500.])
    path=Path(strict['comparison']['output_dir'])/'methods_and_interpretation.json';meta=json.loads(path.read_text())
    meta['grouping_model']='baseline_only_long_mask'
    meta['caveats']=meta['caveats'].replace('Both fitted groupings used training puff profiles;',
        'Baseline-only estimators do not use training puff profiles;')
    path.write_text(json.dumps(meta,indent=2));pickle.dump(strict,strict_path.open('wb'))
    original=load_cache((ROOT/'puff_response_comparison_cache.pkl').open('rb'))
    export_pooled_figure(plot_puff_response_comparison(original,model_label='Historical combined'),original['output_dir'],
        'CS_vs_Vm_puff_response_separation')
    single=load_cache((ROOT/'single_baseline_validation_cache.pkl').open('rb'))
    name=next(n for n,r in result['baseline_bank']['results'].items() if r['root']==single['root'])
    for signal in ['cs','vm']:
        expected=result['baseline_bank']['results'][name][signal+'_solution'];actual=single[signal+'_solution']
        np.testing.assert_allclose(actual['similarity'],expected['similarity'])
        assert adjusted_rand_score(actual['labels'],expected['labels'])==1.
    print('Fresh single-recording dispatch matches benchmark affinity and membership exactly.',flush=True)


if __name__=='__main__':main()
