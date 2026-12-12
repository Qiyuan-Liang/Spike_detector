"""One home for microzone outputs and portable historical-cache loading."""
from pathlib import Path
import pickle

PACKAGE_DIR=Path(__file__).resolve().parent
ANALYSIS_DIR=PACKAGE_DIR.parent
OUTPUTS_DIR=PACKAGE_DIR/'outputs'
ARCHIVE_DIR=OUTPUTS_DIR/'archive'
ACTIVE_OUTPUT_DIR=OUTPUTS_DIR/'microzone_pooled_20261124_output'
ARCHIVED_OUTPUT_NAMES=(
    'behavioral_microzone_validation_20261124','cs_parallel_validation_20261106_output',
    'explore_microzone_output','microzone_refinement_20261105_output',
    'microzone_single_QC_validation_20261124','microzone_single_QC_validation_20261124_primary_only',
    'microzone_standard_output_validation_20261106','microzone_updated_bank_20261104_output',
    'pipeline_recovery_validation_20261124',
)


def relocate_output_path(value):
    """Relocate only former Analysis-root outputs, never experimental data paths."""
    is_path=isinstance(value,Path)
    text=str(value)
    for name in ('microzone_pooled_20261124_output',)+ARCHIVED_OUTPUT_NAMES:
        former=str(ANALYSIS_DIR/name)
        if text==former or text.startswith(former+'/'):
            parent=OUTPUTS_DIR if name=='microzone_pooled_20261124_output' else ARCHIVE_DIR
            moved=str(parent/name)+text[len(former):]
            return Path(moved) if is_path else moved
    return value


def relocate_cached_paths(value):
    if isinstance(value,(str,Path)):return relocate_output_path(value)
    if isinstance(value,dict):return {k:relocate_cached_paths(v) for k,v in value.items()}
    if isinstance(value,list):return [relocate_cached_paths(v) for v in value]
    if isinstance(value,tuple):return tuple(relocate_cached_paths(v) for v in value)
    # Numerical arrays, dataframes and source-recording dataclasses are untouched.
    return value


def managed_output_dir(value):
    """Keep old helper defaults inside this container; preserve explicit external paths."""
    path=Path(value)
    if not path.is_absolute():
        if '..' in path.parts:raise ValueError('Microzone output paths must not escape outputs/')
        return OUTPUTS_DIR/path
    moved=relocate_output_path(path)
    if moved!=path:return moved
    if path.parent==ANALYSIS_DIR:return OUTPUTS_DIR/path.name
    return path


def load_cache(source,**kwargs):
    """Read an existing cache and rebase output metadata in memory only."""
    if hasattr(source,'read'):value=pickle.load(source,**kwargs)
    else:
        with Path(source).open('rb') as stream:value=pickle.load(stream,**kwargs)
    return relocate_cached_paths(value)
