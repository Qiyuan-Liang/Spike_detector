"""Organization changes must preserve imports, paths, caches and user controls."""
import importlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from microzone.paths import ANALYSIS_DIR,PACKAGE_DIR,OUTPUTS_DIR,ACTIVE_OUTPUT_DIR,ARCHIVE_DIR,load_cache,relocate_cached_paths,managed_output_dir


def test_microzone_sources_and_tests_are_not_scattered_in_analysis():
    assert not list(ANALYSIS_DIR.glob('*microzone*.py'))
    assert not (ANALYSIS_DIR/'microzone_tools').exists()
    assert not list((ANALYSIS_DIR/'spike_analysis').glob('microzone*.py'))
    assert (PACKAGE_DIR/'tests/test_microzone_outputs.py').is_file()
    assert (PACKAGE_DIR/'scripts/run_microzone_auto_k.py').is_file()
    assert (PACKAGE_DIR/'tools/benchmark.py').is_file()


def test_legacy_imports_resolve_to_the_same_implementation():
    for old,new in [('spike_analysis.microzone','microzone.microzone'),
                    ('spike_analysis.notebook_config','microzone.notebook_config'),
                    ('spike_analysis.cs_parallel','microzone.cs_parallel'),
                    ('microzone_tools.benchmark','microzone.tools.benchmark')]:
        assert importlib.import_module(old) is importlib.import_module(new)
    from spike_analysis import run_microzone_analysis
    from microzone import run_microzone_analysis as canonical
    assert run_microzone_analysis is canonical


def test_cache_relocation_changes_only_output_metadata(tmp_path):
    data_path=Path('/Volumes/T7 Shield/data/20261029_B25_MZ_Day1')
    source=dict(root=data_path,output_dir=ANALYSIS_DIR/'microzone_pooled_20261124_output'/'recording_bank',
        old_validation=str(ANALYSIS_DIR/'explore_microzone_output'/'example'),
        matrix=np.eye(3),dataset=SimpleNamespace(root=data_path))
    path=tmp_path/'cache.pkl'
    with path.open('wb') as stream:pickle.dump(source,stream)
    before=path.read_bytes();actual=load_cache(path)
    assert actual['output_dir']==ACTIVE_OUTPUT_DIR/'recording_bank'
    assert actual['old_validation']==str(ARCHIVE_DIR/'explore_microzone_output'/'example')
    assert actual['root']==actual['dataset'].root==data_path
    np.testing.assert_array_equal(actual['matrix'],source['matrix'])
    assert path.read_bytes()==before


def test_explore_owns_optional_tests_and_new_output_location():
    notebook=json.loads((ANALYSIS_DIR/'explore_microzone.ipynb').read_text())
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    assert 'OUTPUT_DIR = ACTIVE_OUTPUT_DIR' in code
    assert 'RUN_MICROZONE_TESTS = False' in code
    assert "PACKAGE_DIR / 'tests'" in code
    assert not "ANALYSIS_DIR / 'microzone_pooled_20261124_output'" in code


def test_old_helper_defaults_cannot_recreate_analysis_root_output_folders():
    assert managed_output_dir('new_timing_trial')==OUTPUTS_DIR/'new_timing_trial'
    assert managed_output_dir(ANALYSIS_DIR/'new_timing_trial')==OUTPUTS_DIR/'new_timing_trial'
    assert managed_output_dir(ANALYSIS_DIR/'explore_microzone_output')==ARCHIVE_DIR/'explore_microzone_output'
    external=Path('/Volumes/T7 Shield/data/example/microzone_output')
    assert managed_output_dir(external)==external


def test_rebuilder_emits_consolidated_imports_and_maintenance_without_execution():
    from microzone.microzone_notebook_updates import upgrade_cells
    from microzone.scripts.rebuild_explore_microzone_notebook import CELLS
    pairs=upgrade_cells(CELLS,explore=True)
    code='\n'.join(s for k,s in pairs if k=='code')
    assert 'from microzone.paths import PACKAGE_DIR, ACTIVE_OUTPUT_DIR, load_cache' in code
    assert 'OUTPUT_DIR = ACTIVE_OUTPUT_DIR' in code
    assert 'RUN_MICROZONE_TESTS = False' in code
    assert not 'from spike_analysis.microzone' in code
