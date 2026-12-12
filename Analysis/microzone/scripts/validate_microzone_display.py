"""Execute plot cells using completed real-data fits; never edit source notebooks.

This validates MIME display, not a new scientific fit. Scientific held-out fits
and reference comparisons must already exist in the dated validation directory.
"""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ANALYSIS=Path(__file__).resolve().parents[2]
VALIDATION=(ARCHIVE_DIR / 'behavioral_microzone_validation_20261124')


def validate(name):
    notebook=nbformat.read(ANALYSIS/name,as_version=4)
    for cell in notebook.cells:
        if cell.cell_type!='code':continue
        s=cell.source
        if 'from microzone.notebook_config import notebook_settings' in s:
            cell.source+='\nimport matplotlib\nmatplotlib.use("Agg")  # Deliberately test a non-inline backend.\n'
        elif s.startswith('RESULT = run_microzone_analysis'):
            cell.source=f'''# Display validation: reuse the completed full-inference B39 fit, not fast mode.
import pickle
RESULT = load_cache(open(ARCHIVE_DIR / 'explore_microzone_output/20261104_B39_MZ_MZ/result_cache.pkl','rb'))
assert str(RESULT['dataset'].root) == str(Path(DATA_FOLDER))
RESULT['output_dir'] = Path({str(VALIDATION/'single_exports')!r})
RESULT['output_dir'].mkdir(parents=True, exist_ok=True)
display(RESULT['summary'])
'''
        elif s.startswith('BANK = run_bank'):
            cell.source=f'''# Display validation: reuse the completed seven-recording full-inference bank.
import pickle, pandas as pd
cache = (ARCHIVE_DIR / 'explore_microzone_output')
OUTPUT_DIR = Path({str(VALIDATION/'explore_display_exports')!r})
OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
BANK = dict(results={{p.parent.name:load_cache(p.open('rb')) for p in cache.glob('*/result_cache.pkl')}},
    output_dir=OUTPUT_DIR)
for key,filename in {{'summary':'CS_Vm_cluster_summary.csv','qc':'ROI_quality_control.csv',
    'comparison':'CS_method_comparison.csv','search':'CS_parameter_sensitivity.csv',
    'status':'recording_status.csv','membership':'cluster_membership.csv'}}.items():
    BANK[key]=pd.read_csv(cache/filename)
display(BANK['status'])
'''
        elif '\nBEHAVIOR = run_behavioral_bank' in s:
            prefix=s[:s.index('BEHAVIOR = run_behavioral_bank')]
            cell.source=prefix+f'''# Display validation: actual held-out fits were computed separately, with no test-session fitting.
import pickle
BEHAVIOR = load_cache(open({str(VALIDATION/'behavioral_baseline_cache.pkl')!r},'rb'))
BEHAVIOR_COMBINED = load_cache(open({str(VALIDATION/'behavioral_historical_combined_cache.pkl')!r},'rb'))
display(BEHAVIOR['status'])
display(BEHAVIOR_COMBINED['status'])
'''
        elif 'REFERENCE = compare_reference_recording' in s:
            cell.source=f'''# The same-data models were already refitted; display their saved numeric result and figure.
from IPython.display import Image
REFERENCE = dict(summary=pd.read_csv({str(VALIDATION/'October29_comparison/same_data_CS_method_comparison.csv')!r}))
display(REFERENCE['summary'])
display(Image(filename={str(VALIDATION/'October29_comparison/CS_same_data_comparison.png')!r}))
'''
        elif s.startswith('REFERENCE_INPUT ='):
            cell.source=f'''# Display validation reuses the two completed training/held-out reference fits.
REFERENCE_BEHAVIOR = {{
    'baseline':load_cache(open({str(VALIDATION/'reference_baseline_cache.pkl')!r},'rb')),
    'historical_combined':load_cache(open({str(VALIDATION/'reference_historical_combined_cache.pkl')!r},'rb'))}}
BEHAVIOR_SUMMARY = summarize_behavioral_exploration({{
    'bank_baseline':BEHAVIOR,'bank_combined':BEHAVIOR_COMBINED,
    'reference_baseline':REFERENCE_BEHAVIOR['baseline'],
    'reference_combined':REFERENCE_BEHAVIOR['historical_combined']}}, OUTPUT_DIR/'behavioral_method_comparison')
display(BEHAVIOR_SUMMARY['coverage'])
display(BEHAVIOR_SUMMARY['tests'])
for ref_report in REFERENCE_BEHAVIOR['historical_combined']['reports'].values():
    for draw in [plot_behavioral_recording, plot_puff_crossed_groups,
                 plot_movement_descriptive, plot_behavior_coverage]:
        display_figure(draw(ref_report))
'''
        elif 'CONTROL_BEHAVIOR = run_behavioral_bank' in s:
            cell.source=f'''# Independent no-puff control was already fitted; display the completed held-out result.
CONTROL_BEHAVIOR=load_cache(open({str(VALIDATION/'nonpuff_control_cache.pkl')!r},'rb'))
display(CONTROL_BEHAVIOR['status'])
for report in CONTROL_BEHAVIOR['reports'].values():
    display(report['tables']['coverage'])
    display(report['tables']['state_contrasts'])
    for draw in [plot_behavioral_recording,plot_movement_descriptive,plot_state_matrices,plot_onset_coupling]:
        display_figure(draw(report))
'''
    notebook.metadata['validation_note']='Display validation using full real-data fit caches; fitting cells explicitly replaced, Agg backend forced.'
    NotebookClient(notebook,timeout=900,kernel_name='python3',resources={'metadata':{'path':str(ANALYSIS)}}).execute()
    images=sum('image/png' in o.get('data',{}) for c in notebook.cells if c.cell_type=='code' for o in c.get('outputs',[]))
    assert images >= (7 if name=='microzone.ipynb' else 22),f'{name}: only {images} inline images'
    nbformat.write(notebook,VALIDATION/(Path(name).stem+'.display_validated.ipynb'))
    print(name,':',images,'inline PNG images; zero execution errors',flush=True)


if __name__=='__main__':
    validate('microzone.ipynb')
    validate('explore_microzone.ipynb')
