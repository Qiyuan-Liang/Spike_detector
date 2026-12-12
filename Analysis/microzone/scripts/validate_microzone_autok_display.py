"""Execute all main plots and the completed bank audit display, without refits.

Derived executed notebooks retain explicit cache-reuse provenance. --embed copies
only verified outputs/IDs into source notebooks through apply_patch, preserving
their real fitting code and notebook-owned settings.
"""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import argparse,copy,difflib,json,re,shutil,subprocess,sys,uuid
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ANALYSIS=Path(__file__).resolve().parents[2]
ROOT=ACTIVE_OUTPUT_DIR/'automatic_K_fullrange_20261125'
OUT=ROOT/'notebook_validation'


def execute(nb):
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv[0]=sys.executable
    try:
        return NotebookClient(nb,km=km,timeout=900,resources={'metadata':{'path':str(ANALYSIS)}}).execute()
    finally:
        if km.has_kernel:km.shutdown_kernel(now=True)


def apply_notebook(path,data):
    old=path.read_text();new=json.dumps(data,ensure_ascii=False,indent=1)+'\n'
    diff=list(difflib.unified_diff(old.splitlines(True),new.splitlines(True),n=3))
    if diff:
        hunks=re.sub(r'^@@[^\n]*@@\n','@@\n',''.join(diff[2:]),flags=re.MULTILINE)
        patch='*** Begin Patch\n*** Update File: '+str(path)+'\n'+hunks+'*** End Patch\n'
        done=subprocess.run([shutil.which('apply_patch')],input=patch,text=True,capture_output=True)
        if done.returncode:raise RuntimeError((done.stdout+done.stderr)[-4000:])


def main(embed=False):
    OUT.mkdir(parents=True,exist_ok=True)
    path=ANALYSIS/'microzone.ipynb';raw=json.loads(path.read_text())
    for cell in raw['cells']:cell.setdefault('id',uuid.uuid4().hex[:8])
    nb=nbformat.from_dict(copy.deepcopy(raw))
    for c in nb.cells:
        if isinstance(c.source,list):c.source=''.join(c.source)
        if c.cell_type!='code':continue
        c.outputs=[];c.execution_count=None
        if c.source.startswith('from pathlib import Path'):
            c.source="import matplotlib\nmatplotlib.use('Agg')\n"+c.source
        if c.source.startswith('RESULT = run_microzone_analysis'):
            rest=c.source.split('\n',1)[1]
            c.source=f'''# Display validation: completed, separately validated automatic-K fit.
import pickle
RESULT=load_cache(open({str(ROOT/'single_notebook_dispatch'/'result_cache.pkl')!r},'rb'))
assert RESULT['root'].resolve()==Path(DATA_FOLDER).resolve()
assert RESULT['settings']['microzone']['clustering']['cs_clusters']==RESULT['settings']['microzone']['clustering']['vm_clusters']=='auto'
RESULT['output_dir']=Path({str(OUT/'main_exports')!r})
RESULT['output_dir'].mkdir(parents=True,exist_ok=True)
'''+rest
    nb=execute(nb)
    count=sum('image/png' in o.get('data',{}) for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    assert count==8,f'Expected eight inline figures, got {count}'
    nb.metadata['display_validation']='Completed full-inference automatic-K evidence/fit reused only for display; actual notebook fitting code is retained in source.'
    nbformat.write(nb,OUT/'microzone.executed.ipynb')
    if embed:
        for original,done in zip(raw['cells'],nb.cells):
            if original['cell_type']=='code':
                original['outputs']=done.outputs;original['execution_count']=done.execution_count
        raw['metadata']['display_validation']=nb.metadata['display_validation']
        apply_notebook(path,raw)

    # Execute only the new audit-display section; historical fixed-two analyses
    # must not be rerun/relabelled merely to show multi-K results.
    explore=ANALYSIS/'explore_microzone.ipynb';bank_raw=json.loads(explore.read_text())
    index=next(i for i,c in enumerate(bank_raw['cells']) if c['cell_type']=='code' and 'AUTO_K_BANK = None' in ''.join(c['source']))
    code=f'''from pathlib import Path
import json,pandas as pd
from IPython.display import display,Image
root=Path({str(ROOT)!r})
display(pd.read_csv(root/'recording_status.csv'))
display(pd.read_csv(root/'automatic_K_all_recordings.csv'))
selection=json.loads((root/'representative_selection.json').read_text())
print(selection['qualification']);print(selection['warning'])
example=root/selection['dataset']
for stem in ['02c_CS_Vm_automatic_K_selection','04_CS_Vm_spatial_clustering_raw_XY']:
    display(Image(filename=str(example/(stem+'.png'))))
print('Completed automatic-K audit; display reused without refitting historical behavioral labels.')
'''
    display_nb=execute(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)]))
    assert sum('image/png' in o.get('data',{}) for o in display_nb.cells[0].outputs)==2
    nbformat.write(display_nb,OUT/'automatic_bank_display.executed.ipynb')
    if embed:
        for c in bank_raw['cells']:c.setdefault('id',uuid.uuid4().hex[:8])
        bank_raw['cells'][index]['outputs']=display_nb.cells[0].outputs
        bank_raw['cells'][index]['execution_count']=None
        bank_raw['metadata']['automatic_K_display_validation']='Completed full-inference audit tables/figures embedded; historical fixed-two behavioral sections not rerun.'
        apply_notebook(explore,bank_raw)
    print('Main notebook: eight inline figures; bank addon: two example figures; no cell errors.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--embed',action='store_true')
    main(parser.parse_args().embed)
