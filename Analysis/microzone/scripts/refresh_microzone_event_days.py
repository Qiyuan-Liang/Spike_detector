"""Add full-window puff responses and export every experiment day from real fits.

No classifier refit, QC change, or behavioral label re-selection is performed.
Uses the current completed 500-bootstrap/100-null full-inference bank caches.
"""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import pickle
import pandas as pd
from microzone.microzone_puff import augment_puff_report,export_experiment_day_figures,plot_puff_stratified
from microzone.microzone_pooled import export_pooled_figure

ROOT=ACTIVE_OUTPUT_DIR


def refresh():
    bank=load_cache((ROOT/'bank_cache.pkl').open('rb'))
    behavior=load_cache((ROOT/'behavior_combined_cache.pkl').open('rb'))
    for name,report in behavior['reports'].items():
        print('Puff response:',name,flush=True)
        result=bank['results'][name]
        augment_puff_report(report,result['dataset'],result['settings'])
        export_pooled_figure(plot_puff_stratified(report),report['output_dir'],
                            'CS_Vm_puff_all_and_movement_stratified')
    pickle.dump(behavior,(ROOT/'behavior_combined_cache.pkl').open('wb'))
    prefix=pd.read_csv(ROOT/'pooled_trial_stability/prefix_bootstrap_per_recording.csv')
    inventory=export_experiment_day_figures(behavior,ROOT/'per_experiment_day',prefix=prefix)
    print(inventory.drop(columns='figure_folder').to_string(index=False),flush=True)
    print('Gallery:',ROOT/'per_experiment_day/index.html',flush=True)


if __name__=='__main__':refresh()
