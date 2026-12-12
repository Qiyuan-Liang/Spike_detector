"""Refresh held-out onset tables/figures without re-fitting or changing groups.

Uses completed full-inference caches from the explicitly dated exploration run.
The cluster stability results are unchanged; only behavioral readouts are updated.
"""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import pickle
import pandas as pd
from microzone.microzone_movement import augment_movement_report
from microzone.microzone_behavior import export_behavioral_figures
from microzone.microzone_pooled import (pool_behavior_divergence,plot_pooled_divergence,
    export_pooled_figure,block_bootstrap,POOLED_DEFAULTS)
from microzone.tools.benchmark import load_dataset

ROOT=ACTIVE_OUTPUT_DIR


def refresh():
    bank=load_cache((ROOT/'bank_cache.pkl').open('rb'))
    behavior=load_cache((ROOT/'behavior_combined_cache.pkl').open('rb'))
    counts=[]
    for name,report in behavior['reports'].items():
        print('Refreshing',name,flush=True)
        result=bank['results'][name]
        augment_movement_report(report,result['dataset'],result['settings'])
        export_behavioral_figures(report)
        catalog=report['tables']['movement_catalog']
        counts.append(dict(dataset=name,all_complete_onsets=len(catalog),
            **{k:int((catalog.movement_class==k).sum()) if not catalog.empty else 0
               for k in ['puff-associated','puff-free','other overlap']}))
    pickle.dump(behavior,(ROOT/'behavior_combined_cache.pkl').open('wb'))
    control=load_cache((ROOT/'control_cache.pkl').open('rb'))
    settings=next(iter(bank['results'].values()))['settings']
    for report in control['reports'].values():
        print('Refreshing no-puff control',flush=True)
        dataset=load_dataset(report['manifest']['source_recording'],min_cs_rate_hz=.2,min_cs_snr_mean=4.5,
            initial_blank_ms=150.,final_blank_ms=50.)
        augment_movement_report(report,dataset,settings)
        export_behavioral_figures(report)
    pickle.dump(control,(ROOT/'control_cache.pkl').open('wb'))
    pooled=pool_behavior_divergence({'combined_spectral':behavior,'no_puff_control':control},ROOT/'pooled_behavior')
    pickle.dump(pooled,(ROOT/'pooled_behavior_cache.pkl').open('wb'))
    for quantity,stem in [('raw_RMS_divergence','pooled_behavior_absolute_divergence'),
                          ('CV_partial_R2','pooled_behavior_crossvalidated_divergence')]:
        fig=plot_pooled_divergence(pooled,quantity=quantity)
        export_pooled_figure(fig,pooled['output_dir'],stem)
    pd.DataFrame(counts).to_csv(ROOT/'pooled_behavior/movement_inclusion_counts.csv',index=False)
    export_findings(pooled,pd.DataFrame(counts))
    print(pd.DataFrame(counts).to_string(index=False),flush=True)


def export_findings(pooled,counts):
    """Recording-level paired comparisons, never an alignment of group numbers."""
    folder=ROOT/'pooled_behavior';per=pooled['per_recording']
    stability=pd.read_csv(ROOT/'pooled_trial_stability/matched_cohort_actual_trials.csv')
    stability=stability[(stability.metric=='disjoint_ARI')&(stability.trial_bin==20)&(stability['mode']=='fixed k')]
    wide=stability.pivot(index=['dataset','subject_block'],columns='signal',values='value').reset_index()
    wide=wide.rename(columns={'CS':'CS_disjoint_ARI','Vm':'Vm_disjoint_ARI'})
    wide['Vm_minus_CS_ARI']=wide.Vm_disjoint_ARI-wide.CS_disjoint_ARI
    summaries=[dict(metric='Vm minus CS disjoint ARI; ≥20 complete trials per arm',
        **block_bootstrap(wide,'Vm_minus_CS_ARI',POOLED_DEFAULTS))]
    for metric,label in [('Vm all-movement onset profile','Vm_movement'),
                         ('CS puff probability change','CS_puff_probability')]:
        f=per[(per.condition=='puff recordings')&(per.metric==metric)]
        paired=f.pivot(index=['dataset','subject_block'],columns='partition',values='CV_partial_R2').reset_index()
        paired=paired.rename(columns={'CS':label+'_CS_groups_CV_R2','Vm':label+'_Vm_modules_CV_R2'})
        wide=wide.merge(paired,on=['dataset','subject_block'],how='left',validate='one_to_one')
        value=label+'_Vm_minus_CS_CV_R2'
        paired[value]=paired[label+'_Vm_modules_CV_R2']-paired[label+'_CS_groups_CV_R2']
        summaries.append(dict(metric=value,**block_bootstrap(paired,value,POOLED_DEFAULTS)))
    wide=wide.merge(counts,on='dataset',how='left',validate='one_to_one')
    wide.to_csv(folder/'key_findings_per_recording.csv',index=False)
    pd.DataFrame(summaries).to_csv(folder/'paired_partition_comparisons.csv',index=False)


if __name__=='__main__':refresh()
