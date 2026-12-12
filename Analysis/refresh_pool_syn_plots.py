"""Refresh pooled figure formatting from verified current saved result tables.

No signal processing, fitting, permutation tests or CCG null tests are rerun.
The notebook's original data-analysis code remains runnable for future full runs.
"""
from pathlib import Path
import nbformat
from nbclient import NotebookClient


def main():
    path = Path(__file__).resolve().with_name('Pool_syn.ipynb')
    notebook = nbformat.read(path, as_version=4)
    preamble = notebook.cells[1].source + '''
EXPORT_DIR = EXPERIMENT_PATHS[0] / 'pooled_syn_exports' / RUN_NAME
prior_metadata = json.loads((EXPORT_DIR/'run_config.json').read_text())
assert list(map(str, EXPERIMENT_PATHS)) == prior_metadata['notebook_input_paths'], 'Input bank differs from saved results'
assert {k:v for k,v in CONFIG.items() if k!='plot_format'} == {k:v for k,v in prior_metadata['config'].items() if k!='plot_format'}, 'Scientific settings differ from saved results'
'''
    distance = '''
distance_model_pairs = pd.read_csv(EXPORT_DIR/'pooled_spatial_session_pair_summary.csv')
distance_summary = pd.read_csv(EXPORT_DIR/'pooled_distance_association_summary.csv')
distance_pair_audit = pd.read_csv(EXPORT_DIR/'pooled_distance_pair_eligibility_audit.csv')
display(distance_summary)
display(distance_pair_audit.groupby(['included_cs_distance','reason']).size().rename('pairs').reset_index())
pool.plot_distance(distance_model_pairs, distance_summary, CONFIG, EXPORT_DIR)
plt.show()
print(pool.rho_caption(distance_summary))
'''
    timing = '''
pool.plot_axes(CONFIG, EXPORT_DIR)
plt.show()
model_outputs = {}
for kind in ('ss', 'cs'):
    effects = pd.read_csv(EXPORT_DIR/f'multiscale_{kind}_model_effects.csv')
    refits = pd.read_csv(EXPORT_DIR/f'multiscale_{kind}_loeo_refits.csv')
    coverage = pd.read_csv(EXPORT_DIR/'multiscale_cs_model_coverage.csv') if kind=='cs' else pd.DataFrame()
    model_outputs[kind] = (effects, refits, coverage)
    display(effects)
    pool.plot_associations(effects, refits, coverage, kind, CONFIG, EXPORT_DIR)
    plt.show()
'''
    vm = '''
vm_effects = pd.read_csv(EXPORT_DIR/'pooled_vm_correlation_model_effects.csv')
vm_refits = pd.read_csv(EXPORT_DIR/'pooled_vm_correlation_loeo_refits.csv')
display(vm_effects)
pool.plot_vm_associations(vm_effects, vm_refits, CONFIG, EXPORT_DIR)
plt.show()
vm_influence = pd.read_csv(EXPORT_DIR/'pooled_vm_correlation_influence_audit.csv')
display(vm_influence.head(6))
'''
    metadata = '''
prior_metadata['config']['plot_format'] = CONFIG['plot_format']
prior_metadata['plot_refresh'] = '2026-11-25: compact reference layout, cached whole-session results; no refitting'
(EXPORT_DIR/'run_config.json').write_text(json.dumps(prior_metadata, indent=2, default=str))
'''
    cells = [nbformat.v4.new_code_cell(source) for source in
             (preamble, distance, timing, vm, notebook.cells[19].source, metadata)]
    refresh = nbformat.v4.new_notebook(cells=cells)
    client = NotebookClient(refresh, timeout=600, kernel_name='python3',
                            resources={'metadata': {'path': str(path.parent)}})
    client.execute()
    for original_index, refreshed_index in ((11, 1), (13, 2), (15, 3), (19, 4)):
        notebook.cells[original_index].outputs = refresh.cells[refreshed_index].outputs
        notebook.cells[original_index].metadata['plot_refresh'] = '2026-11-25: verified cached results; no refit'
    # The settings cell now includes the explicit format controls.
    notebook.cells[1].outputs = refresh.cells[0].outputs
    nbformat.write(notebook, path)
    print('Refreshed distance panels, forests, axis diagram and six-panel summary; updated notebook outputs.')


if __name__ == '__main__':
    main()
