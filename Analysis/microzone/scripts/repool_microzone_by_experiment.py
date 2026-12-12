"""Correct saved pooled inference to one canonical folder per experiment.

Reuses completed real-data fits and fixed per-recording outcomes. No clustering,
bootstrap labels, source recordings, or detector results are modified.
"""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import json
import pickle
import shutil
import numpy as np
import pandas as pd
from microzone.microzone_pooled import (
    pool_behavior_divergence, plot_pooled_divergence, summarize_trial_stability_frames,
    plot_trial_stability, export_pooled_figure,
)
from microzone.microzone_puff_comparison import summarize_puff_response_frames, plot_puff_response_comparison
from spike_analysis.synchrony import bh_fdr
from microzone.scripts.refresh_microzone_movement import export_findings

ROOT=ACTIVE_OUTPUT_DIR


def read(name):
    with (ROOT/name).open('rb') as stream:return load_cache(stream)


def save(value,name):
    with (ROOT/name).open('wb') as stream:pickle.dump(value,stream)


def settings(folder,puff=False):
    path=ROOT/folder/('methods_and_interpretation.json' if puff else 'settings_and_interpretation.json')
    cfg=json.loads(path.read_text())['settings']
    return dict(cfg,experimental_unit='folder',subject_blocks={},block_by_B_code=False)


def archive_previous():
    archive=ROOT/'previous_Bcode_inference'
    if archive.exists():return
    archive.mkdir()
    for name in ['pooled_behavior','pooled_trial_stability','puff_response_comparison',
        'baseline_only_comparison/baseline_only/puff_response_comparison',
        'baseline_only_comparison/combined/puff_response_comparison',
        'baseline_only_comparison/long_mask_sensitivity/puff_response_comparison',
        'baseline_only_comparison/all_model_puff_contrasts.csv','README.txt',
        'baseline_only_comparison/README.txt']:
        src=ROOT/name;dst=archive/name
        if not src.exists():continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        if src.is_dir():shutil.copytree(src,dst)
        else:shutil.copy2(src,dst)
    (archive/'SUPERSEDED.txt').write_text(
        'Historical B-code-grouped inference, superseded 2026-11-25. '
        'The user clarified that each folder is one experiment. Do not report these old pooled statistics.\n')


def folder_ids(frame,roots):
    frame=frame.copy()
    if not frame.empty:
        assert set(frame.dataset)<=set(roots),set(frame.dataset)-set(roots)
        frame['subject_block']=frame.dataset.map(roots)
        frame['experiment_folder']=frame['subject_block']
    return frame


def repool_puffs(old,roots,cfg):
    per=folder_ids(old['per_recording'],roots)
    split_path=Path(old['output_dir'])/'disjoint_behavior_splits.csv'
    splits=folder_ids(pd.read_csv(split_path),roots)
    new=summarize_puff_response_frames(per,old['output_dir'],cfg,splits)
    columns=[c for c in old['per_recording'] if c not in ['subject_block','experiment_folder']]
    pd.testing.assert_frame_equal(old['per_recording'][columns],new['per_recording'][columns])
    assert set(new['paired'].n_experiments)=={8}
    return new


def main():
    archive_previous()
    behavior=read('behavior_combined_cache.pkl');control=read('control_cache.pkl')
    roots={name:str(Path(report['manifest']['source_recording']).resolve())
        for name,report in behavior['reports'].items()}
    assert len(roots)==len(set(roots.values()))==8
    old_pooled=read('pooled_behavior_cache.pkl')
    pooled=pool_behavior_divergence({'combined_spectral':behavior,'no_puff_control':control},
        ROOT/'pooled_behavior',settings('pooled_behavior'))
    keys=['model','dataset','condition','metric','partition','unit']
    before=old_pooled['per_recording'].set_index(keys).sort_index()
    after=pooled['per_recording'].set_index(keys).sort_index()
    for value in ['raw_RMS_divergence','CV_partial_R2']:
        np.testing.assert_allclose(before[value],after[value],equal_nan=True)
    save(pooled,'pooled_behavior_cache.pkl')
    for quantity,stem in [('raw_RMS_divergence','pooled_behavior_absolute_divergence'),
                          ('CV_partial_R2','pooled_behavior_crossvalidated_divergence')]:
        export_pooled_figure(plot_pooled_divergence(pooled,quantity=quantity),pooled['output_dir'],stem)
    print('Re-pooled behavior; all per-recording outcomes unchanged.',flush=True)

    old=read('trial_stability_cache.pkl');folder=ROOT/'pooled_trial_stability'
    trajectory=pd.read_csv(folder/'chronological_prefix_trajectory.csv')
    trial=summarize_trial_stability_frames(folder_ids(old['prefix'],roots),folder_ids(old['disjoint'],roots),
        folder,settings('pooled_trial_stability'),trajectory=trajectory,status=old['status'])
    np.testing.assert_allclose(old['disjoint'].ARI,trial['disjoint'].ARI,equal_nan=True)
    save(trial,'trial_stability_cache.pkl')
    for cohort,stem in [('all available','pooled_trial_stability'),('matched','matched_cohort_trial_stability')]:
        export_pooled_figure(plot_trial_stability(trial,cohort),folder,stem)
    export_findings(pooled,pd.read_csv(ROOT/'pooled_behavior/movement_inclusion_counts.csv'))
    print('Re-pooled stability; all individual session-fit ARIs unchanged.',flush=True)

    original=repool_puffs(read('puff_response_comparison_cache.pkl'),roots,settings('puff_response_comparison',True))
    save(original,'puff_response_comparison_cache.pkl')
    export_pooled_figure(plot_puff_response_comparison(original,model_label='Historical combined'),
        original['output_dir'],'CS_vs_Vm_puff_response_separation')
    base='baseline_only_comparison';matched=read(base+'/baseline_comparison_cache.pkl')
    for model,old in matched['comparisons'].items():
        sub=str(Path(old['output_dir']).relative_to(ROOT))
        matched['comparisons'][model]=repool_puffs(old,roots,settings(sub,True))
    joint=pd.concat([item['paired'].assign(model=model) for model,item in matched['comparisons'].items()],ignore_index=True)
    joint['BH_q_across_model_window_metric_contrasts']=bh_fdr(joint.p_two_sided.to_numpy())
    joint.to_csv(ROOT/base/'all_model_puff_contrasts.csv',index=False)
    for model,item in matched['comparisons'].items():
        item['paired']=joint[joint.model==model].drop(columns='model').reset_index(drop=True)
        item['paired'].to_csv(Path(item['output_dir'])/'paired.csv',index=False)
        export_pooled_figure(plot_puff_response_comparison(item,model_label=model),item['output_dir'],'CS_vs_Vm_puff_response_violin')
    save(matched,base+'/baseline_comparison_cache.pkl')
    strict=read(base+'/long_mask_sensitivity/strict_mask_cache.pkl')
    sub=str(Path(strict['comparison']['output_dir']).relative_to(ROOT))
    strict['comparison']=repool_puffs(strict['comparison'],roots,settings(sub,True))
    export_pooled_figure(plot_puff_response_comparison(strict['comparison'],model_label='Baseline only; long exclusion (sensitivity)'),
        strict['comparison']['output_dir'],'CS_vs_Vm_puff_response_violin')
    save(strict,base+'/long_mask_sensitivity/strict_mask_cache.pkl')
    for model,item in [('historical_combined',original),*matched['comparisons'].items(),('baseline_long_mask',strict['comparison'])]:
        print('\n'+model,flush=True)
        print(item['paired'].query('response_stop_ms == 500')[['metric','mean','n_experiments','p_two_sided',
            'BH_q_across_reported_contrasts']+[c for c in ['BH_q_across_model_window_metric_contrasts'] if c in item['paired']]].to_string(index=False),flush=True)
    print('\nFolder-level reaggregation completed. No scientific fitting or response values changed.',flush=True)


if __name__=='__main__':main()
