"""Run the notebook-owned automatic-K bank audit; no independent folder list."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path
from pathlib import Path
import ast,json
from microzone.notebook_config import settings_from_notebook
from microzone.microzone_autok_bank import run_auto_k_bank


def main():
    notebook=Path(__file__).resolve().parents[2]/'explore_microzone.ipynb'
    nb=json.loads(notebook.read_text());values={}
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        for node in ast.parse(''.join(c['source'])).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in {'EXPERIMENT_FOLDERS','AUTO_K_OPTIONS','AUTO_K_CONTROL_FOLDERS'}:
                values[node.targets[0].id]=ast.literal_eval(node.value)
    settings=settings_from_notebook(notebook);options=values['AUTO_K_OPTIONS']
    root=ACTIVE_OUTPUT_DIR
    result=run_auto_k_bank(settings,values['EXPERIMENT_FOLDERS'],root/options['output_subfolder'],root/options['cache_subfolder'],options,
        values['AUTO_K_CONTROL_FOLDERS'] if options['include_no_puff_control'] else [])
    print(result['status'].to_string(index=False),flush=True)
    print(result['summary'].to_string(index=False),flush=True)
    print('Selected example:',result['representative'],flush=True)


if __name__=='__main__':main()
