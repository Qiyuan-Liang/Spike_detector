"""Quantify existing frozen-label puff-response plots and refresh the day gallery."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import pickle
import pandas as pd
from microzone.microzone_puff_comparison import quantify_puff_response_separation,plot_puff_response_comparison
from microzone.microzone_puff import export_experiment_day_figures,plot_puff_stratified
from microzone.microzone_pooled import export_pooled_figure

ROOT=ACTIVE_OUTPUT_DIR


def main():
    behavior=load_cache((ROOT/'behavior_combined_cache.pkl').open('rb'))
    result=quantify_puff_response_separation(behavior,ROOT/'puff_response_comparison')
    pickle.dump(result,(ROOT/'puff_response_comparison_cache.pkl').open('wb'))
    export_pooled_figure(plot_puff_response_comparison(result),result['output_dir'],'CS_vs_Vm_puff_response_separation')
    for report in behavior['reports'].values():
        export_pooled_figure(plot_puff_stratified(report),report['output_dir'],'CS_Vm_puff_all_and_movement_stratified')
    prefix=pd.read_csv(ROOT/'pooled_trial_stability/prefix_bootstrap_per_recording.csv')
    export_experiment_day_figures(behavior,ROOT/'per_experiment_day',prefix=prefix)
    print('POOLED',flush=True)
    print(result['summary'].query('response_stop_ms == 500').round(4).to_string(index=False),flush=True)
    print('PAIRED',flush=True)
    print(result['paired'].query('response_stop_ms == 500').round(4).to_string(index=False),flush=True)


if __name__=='__main__':main()
