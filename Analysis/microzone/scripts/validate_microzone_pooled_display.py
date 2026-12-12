"""Render the current notebooks using freshly completed full-inference fit caches.

Only derived display-validation copies are written. Their fitting cells are
explicitly replaced with saved real-data results; this is not a fast-mode fit.
"""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ANALYSIS=Path(__file__).resolve().parents[2]
ROOT=ACTIVE_OUTPUT_DIR
OUT=ROOT/'notebook_validation'


def source_for_display(source):
    if 'from microzone.notebook_config import notebook_settings' in source:
        return source+f'''\n# Display validation deliberately forces the non-inline backend.
import matplotlib, pickle, pandas as pd
matplotlib.use('Agg')
CACHE_ROOT=Path({str(ROOT)!r})
DISPLAY_ROOT=Path({str(OUT)!r})
DISPLAY_ROOT.mkdir(parents=True,exist_ok=True)
OUTPUT_DIR=DISPLAY_ROOT/'explore_figures'
OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
'''
    if source.startswith('RESULT = run_microzone_analysis'):
        return '''# Reuse a completed full-inference fit only if it matches selected methods.
if SETTINGS['microzone']['clustering']['cs_clusters']==SETTINGS['microzone']['clustering']['vm_clusters']=='auto':
    RESULT=dict(load_cache((CACHE_ROOT/'automatic_K_fullrange_20261125'/'single_notebook_dispatch'/'result_cache.pkl').open('rb')))
    assert RESULT['settings']['microzone']['clustering']['cs_clusters']==RESULT['settings']['microzone']['clustering']['vm_clusters']=='auto'
elif SETTINGS['microzone']['cs']['primary_model']=='baseline_spectral':
    RESULT=dict(load_cache((CACHE_ROOT/'single_baseline_validation_cache.pkl').open('rb')))
else:
    bank=load_cache((CACHE_ROOT/'bank_cache.pkl').open('rb'))
    RESULT=dict(next(r for r in bank['results'].values() if r['root'].resolve()==Path(DATA_FOLDER).resolve()))
assert RESULT['root'].resolve()==Path(DATA_FOLDER).resolve()
assert RESULT['summary'].set_index('signal').loc['CS','primary_model']==SETTINGS['microzone']['cs']['primary_model']
assert RESULT['settings']['microzone']['vm']['method']==SETTINGS['microzone']['vm']['method']
RESULT['output_dir']=DISPLAY_ROOT/'single_exports'
RESULT['output_dir'].mkdir(parents=True,exist_ok=True)
display(RESULT['summary'])
display(RESULT['dataset'].roi_qc)
'''
    if source.startswith('BANK = run_bank'):
        return '''# Historical combined cache: refuse to relabel it as a baseline-default run.
assert SETTINGS['microzone']['cs']['primary_model']=='combined_spectral', 'This historical pooled display cache uses combined groups; run the baseline notebook normally instead.'
assert SETTINGS['microzone']['vm']['method']=='combined'
BANK=load_cache((CACHE_ROOT/'bank_cache.pkl').open('rb'))
display(BANK['status'])
display(BANK['summary'])
'''
    if 'BASELINE_MODEL_COMPARISON = compare_baseline_models' in source:
        prefix=source[:source.index('BASELINE_MODEL_COMPARISON = None')]
        return prefix+'''# Matched full-inference clean-baseline fits; only display is rerun here.
BASELINE_MODEL_COMPARISON=load_cache((CACHE_ROOT/'baseline_only_comparison'/'baseline_comparison_cache.pkl').open('rb'))
display(BASELINE_MODEL_COMPARISON['status'])
display(BASELINE_MODEL_COMPARISON['membership_comparison'])
for model,comparison in BASELINE_MODEL_COMPARISON['comparisons'].items():
    display(comparison['summary'])
    display(comparison['paired'])
    display_figure(plot_puff_response_comparison(comparison,model_label=model))
LONG_MASK_COMPARISON=load_cache((CACHE_ROOT/'baseline_only_comparison'/'long_mask_sensitivity'/'strict_mask_cache.pkl').open('rb'))
display(LONG_MASK_COMPARISON['status'])
display_figure(plot_puff_response_comparison(LONG_MASK_COMPARISON['comparison'],model_label='Baseline only; long exclusion (sensitivity)'))
'''
    if '\nBEHAVIOR_COMBINED = run_behavioral_bank' in source:
        prefix=source[:source.index('BEHAVIOR_OUTPUT_DIR =')]
        return prefix+'''# The train/held-out fits were computed separately on the actual recordings.
BEHAVIOR_COMBINED=load_cache((CACHE_ROOT/'behavior_combined_cache.pkl').open('rb'))
BEHAVIOR=BEHAVIOR_COMBINED
BEHAVIOR_BASELINE=dict(reports={},status=None)
RUN_WARD_BEHAVIOR_COMPARISON=False
display(BEHAVIOR_COMBINED['status'])
'''
    if 'REFERENCE = compare_reference_recording' in source:
        return '''# These comparison models were separately refitted; display their saved outputs.
from IPython.display import Image
ref_dir=CACHE_ROOT/'October29_same_data_comparison'
REFERENCE=dict(summary=pd.read_csv(ref_dir/'same_data_CS_method_comparison.csv'))
display(REFERENCE['summary'])
display(Image(filename=str(ref_dir/'CS_same_data_comparison.png')))
'''
    if source.startswith('REFERENCE_INPUT ='):
        return '''# Reuse the two completed, independently fitted reference sensitivities.
REFERENCE_BEHAVIOR={k:load_cache((CACHE_ROOT/('reference_'+k+'_cache.pkl')).open('rb'))
    for k in ['baseline','historical_combined']}
BEHAVIOR_SUMMARY=summarize_behavioral_exploration({
    'bank_baseline':BEHAVIOR_BASELINE,'bank_combined':BEHAVIOR_COMBINED,
    'reference_baseline':REFERENCE_BEHAVIOR['baseline'],
    'reference_combined':REFERENCE_BEHAVIOR['historical_combined']},OUTPUT_DIR/'behavioral_method_comparison')
display(BEHAVIOR_SUMMARY['coverage'])
for report in REFERENCE_BEHAVIOR['historical_combined']['reports'].values():
    for draw in [plot_behavioral_recording,plot_puff_crossed_groups,plot_movement_descriptive,plot_behavior_coverage]:
        display_figure(draw(report))
'''
    if 'CONTROL_BEHAVIOR = run_behavioral_bank' in source:
        return '''# This no-puff dataset is a separate control; no cross-folder neuron transfer.
CONTROL_BEHAVIOR=load_cache((CACHE_ROOT/'control_cache.pkl').open('rb'))
display(CONTROL_BEHAVIOR['status'])
for report in CONTROL_BEHAVIOR['reports'].values():
    display(report['tables']['coverage'])
    display(report['tables']['state_contrasts'])
    for draw in [plot_behavioral_recording,plot_movement_descriptive,plot_state_matrices,plot_onset_coupling]:
        display_figure(draw(report))
'''
    if 'POOLED_BEHAVIOR = pool_behavior_divergence' in source:
        prefix=source[:source.index('PRIMARY_BEHAVIOR =')]
        return prefix+'''# The computed pooled effects retain all valid experiment folders as separate units.
PRIMARY_BEHAVIOR=BEHAVIOR_COMBINED
POOLED_BEHAVIOR=load_cache((CACHE_ROOT/'pooled_behavior_cache.pkl').open('rb'))
display(POOLED_BEHAVIOR['inventory'])
display(POOLED_BEHAVIOR['summary'])
display(POOLED_BEHAVIOR['per_recording'])
for quantity,stem in [('raw_RMS_divergence','pooled_behavior_absolute_divergence'),
                      ('CV_partial_R2','pooled_behavior_crossvalidated_divergence')]:
    figure=plot_pooled_divergence(POOLED_BEHAVIOR,quantity=quantity)
    export_pooled_figure(figure,OUTPUT_DIR/'pooled_behavior',stem)
    display_figure(figure)
'''
    if 'TRIAL_STABILITY = pool_trial_stability' in source:
        prefix=source[:source.index('TRIAL_STABILITY =')]
        return prefix+'''# Fresh fixed/reselected-k fits on paired bootstrap draws and disjoint sessions.
TRIAL_STABILITY=load_cache((CACHE_ROOT/'trial_stability_cache.pkl').open('rb'))
display(TRIAL_STABILITY['status'])
display(TRIAL_STABILITY['summary'])
for cohort,stem in [('all available','pooled_trial_stability'),('matched','matched_cohort_trial_stability')]:
    figure=plot_trial_stability(TRIAL_STABILITY,cohort=cohort)
    export_pooled_figure(figure,OUTPUT_DIR/'pooled_trial_stability',stem)
    display_figure(figure)
'''
    return source


def validate(name):
    notebook=nbformat.read(ANALYSIS/name,as_version=4)
    for cell in notebook.cells:
        if cell.cell_type=='code':cell.source=source_for_display(cell.source)
    notebook.metadata['display_validation']='Fresh real-data fit caches reused; fitting cells explicitly replaced; Agg backend forced.'
    NotebookClient(notebook,timeout=900,kernel_name='python3',resources={'metadata':{'path':str(ANALYSIS)}}).execute()
    count=sum('image/png' in output.get('data',{}) for cell in notebook.cells if cell.cell_type=='code'
        for output in cell.get('outputs',[]))
    assert count>=(7 if name=='microzone.ipynb' else 55),f'{name}: only {count} figures'
    OUT.mkdir(parents=True,exist_ok=True)
    nbformat.write(notebook,OUT/(Path(name).stem+'.executed.ipynb'))
    print(name,count,'inline PNG figures, no cell errors',flush=True)


if __name__=='__main__':
    validate('microzone.ipynb')
    validate('explore_microzone.ipynb')
