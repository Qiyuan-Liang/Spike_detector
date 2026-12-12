"""Compose notebook-owned microzone settings with shared plotting/IO settings."""
from __future__ import annotations
import ast
from pathlib import Path
from spike_analysis.config import load_settings, _merge, normalize_experiment_folder


def notebook_settings(analysis_dir, folders, microzone, vm_preprocessing, source_edges_ms, exploration=None):
    folders = [str(normalize_experiment_folder(p,analysis_dir)) for p in folders]
    overrides = dict(data=dict(experiment_folders=folders,
        analysis_initial_blank_ms=float(source_edges_ms[0]),analysis_final_blank_ms=float(source_edges_ms[1])),
        microzone=microzone,subthreshold=vm_preprocessing)
    if exploration:
        overrides.update(exploration)
    settings = load_settings(Path(analysis_dir)/'settings.yaml', overrides=overrides)
    settings['_input_source'] = 'notebook-local'
    settings['_notebook_dir'] = str(Path(analysis_dir).resolve())
    return settings


def settings_from_notebook(path=None, overrides=None):
    """Read literal settings only; never execute analysis cells (useful for tests)."""
    import json
    path = Path(path or Path(__file__).resolve().parents[1]/'microzone.ipynb')
    nb = json.loads(path.read_text())
    names = {'DATA_FOLDER','EXPERIMENT_FOLDERS','MICROZONE_SETTINGS','VM_PREPROCESSING',
             'SOURCE_EDGE_EXCLUSIONS_MS','EXPLORATION_SETTINGS'}
    values = {}
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in names:
                values[node.targets[0].id] = ast.literal_eval(node.value)
    local = notebook_settings(path.parent,values.get('EXPERIMENT_FOLDERS',[values.get('DATA_FOLDER')]),
        values['MICROZONE_SETTINGS'],values['VM_PREPROCESSING'],values['SOURCE_EDGE_EXCLUSIONS_MS'],
        values.get('EXPLORATION_SETTINGS'))
    if overrides:
        from spike_analysis.config import validate_settings
        local = _merge(local,overrides)
        validate_settings(local)
    return local
