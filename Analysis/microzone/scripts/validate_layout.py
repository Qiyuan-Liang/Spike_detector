"""Validate relocated imports/notebook plots from real caches, without fitting."""
from pathlib import Path
import ast,copy,hashlib,json
import nbformat
from microzone.paths import ANALYSIS_DIR,PACKAGE_DIR,OUTPUTS_DIR,ACTIVE_OUTPUT_DIR,load_cache
from microzone.notebook_config import settings_from_notebook
from microzone.scripts.validate_microzone_autok_display import execute


def literal_controls(nb):
    values={}
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.parse(''.join(cell['source'])).body:
            if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):continue
            try:values[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError,SyntaxError):pass
    return values


def main():
    out=OUTPUTS_DIR/'layout_validation_20261203';out.mkdir(parents=True,exist_ok=True)
    snapshot=ANALYSIS_DIR.parent/'Backup/microzone_versions/layout_20261203_before/Analysis'
    for name in ['microzone.ipynb','explore_microzone.ipynb']:
        before=json.loads((snapshot/name).read_text());after=json.loads((ANALYSIS_DIR/name).read_text())
        old=literal_controls(before);new=literal_controls(after)
        for key,value in old.items():assert new[key]==value,f'{name}: changed control {key}'
        for c in after['cells']:
            if c['cell_type']=='code':ast.parse(''.join(c['source']))
    settings=settings_from_notebook();folder=Path(settings['data']['experiment_folders'][0])
    name=f'{folder.parent.name}_{folder.name}'.replace(' ','_')
    cache=ACTIVE_OUTPUT_DIR/'automatic_K_fullrange_20261125'/name/'result_cache.pkl'
    before_hash=hashlib.sha256(cache.read_bytes()).hexdigest();result=load_cache(cache)
    assert result['root'].resolve()==folder.resolve()
    source=nbformat.read(ANALYSIS_DIR/'microzone.ipynb',as_version=4)
    notebook=copy.deepcopy(source)
    for cell in notebook.cells:
        if cell.cell_type!='code':continue
        cell.outputs=[];cell.execution_count=None
        if cell.source.startswith('from pathlib import Path'):
            cell.source="import matplotlib\nmatplotlib.use('Agg')\n"+cell.source
            # This checks layout/imports, not external data completeness or fits.
            cell.source=cell.source.replace("INPUT_AUDIT = audit_recording_bank(SETTINGS['data']['experiment_folders'], base_dir=ANALYSIS_DIR)",
                "import pandas as pd\nINPUT_AUDIT = {'recordings':pd.DataFrame([{'status':'External data audit not rerun in cache-only layout validation'}])}")
        if cell.source.startswith('RESULT = run_microzone_analysis'):
            rest=cell.source.split('\n',1)[1]
            cell.source=f'''# Layout-only validation: historical cache, not a new fit.
RESULT=load_cache(Path({str(cache)!r}))
assert RESULT['root'].resolve()==Path(DATA_FOLDER).resolve()
SETTINGS=RESULT['settings']  # Display the cache's own fitting settings honestly.
RESULT['output_dir']=Path({str(out/'single_exports')!r})
RESULT['output_dir'].mkdir(parents=True,exist_ok=True)
print('Cache-only layout check: original cached settings restored; no new clustering.')
'''+rest
    notebook=execute(notebook)
    images=sum('image/png' in o.get('data',{}) for c in notebook.cells if c.cell_type=='code' for o in c.outputs)
    assert images==8
    notebook.metadata['layout_validation']='Cache-only display using original cached fitting settings. Source notebook settings and code were not replaced.'
    nbformat.write(notebook,out/'microzone.cached_display.ipynb')
    explore=nbformat.read(ANALYSIS_DIR/'explore_microzone.ipynb',as_version=4)
    maintenance=next(c.source for c in explore.cells if c.cell_type=='code' and 'RUN_MICROZONE_TESTS = False' in c.source)
    mini=nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
        f'from pathlib import Path\nANALYSIS_DIR=Path({str(ANALYSIS_DIR)!r})\n'+maintenance)])
    mini=execute(mini);nbformat.write(mini,out/'explore.maintenance_display.ipynb')
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==before_hash
    record=dict(scientific_notebook_controls_unchanged=True,real_legacy_cache_loaded=True,
        source_cache=str(cache),source_cache_sha256=before_hash,main_notebook_inline_figures=images,
        explore_maintenance_cell_executed=True,refitted=False,source_notebook_outputs_not_overwritten=True)
    (out/'layout_validation.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
