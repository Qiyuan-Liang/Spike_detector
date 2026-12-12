"""Validate ordinary automatic-K dispatch with verified full-inference evidence.

Only evidence construction is reused; K fitting, bootstrap reselection, tables,
spatial tests and all eight standard exports run through the normal workflow.
No detection exports or external experiment outputs are modified.
"""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
from unittest.mock import patch
import json,pickle,platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import adjusted_rand_score
from microzone.notebook_config import settings_from_notebook
from microzone.microzone import run_microzone_analysis
from microzone.microzone_autok_bank import _fresh_cache

ROOT=ACTIVE_OUTPUT_DIR
OUT=ROOT/'automatic_K_fullrange_20261125'


def main():
    settings=settings_from_notebook()
    cfg=settings['microzone']['clustering']
    assert cfg['cs_clusters']==cfg['vm_clusters']=='auto'
    folder=Path(settings['data']['experiment_folders'][0]).resolve()
    name=f'{folder.parent.name}_{folder.name}'.replace(' ','_')
    source,provenance=_fresh_cache(folder,name,ROOT/'recording_bank',settings)
    assert source is not None,provenance
    dest=OUT/'single_notebook_dispatch'
    with patch('microzone.microzone._build_cs_evidence',return_value=source['cs_evidence']),\
         patch('microzone.microzone._build_vm_evidence',return_value=source['vm_evidence']):
        result=run_microzone_analysis(settings,dataset=source['dataset'],output_dir=dest)
    reference=load_cache((OUT/name/'result_cache.pkl').open('rb'))
    metrics=[]
    for signal in ['cs','vm']:
        a=result[signal+'_solution'];b=reference[signal+'_solution']
        np.testing.assert_allclose(a['similarity'],b['similarity'])
        assert adjusted_rand_score(a['labels'],b['labels'])==1
        assert set(result[signal+'_evidence'].views)=={'baseline_sttc'}
        assert len(a['automatic_k']['draws'])==500
        metrics.append(dict(signal=signal,K=len(np.unique(a['labels'])),membership_ARI_vs_bank=1))
    assert len(result['figure_paths'])==8
    with (dest/'result_cache.pkl').open('wb') as stream:pickle.dump(result,stream)
    (dest/'validation_provenance.json').write_text(json.dumps(dict(
        note='Verified full-inference baseline evidence reused; ordinary run_microzone_analysis dispatch refit automatic K and all bootstrap partitions, spatial tests and exports.',
        evidence=provenance,root=str(folder),python=platform.python_version(),pandas=pd.__version__,
        sklearn=sklearn.__version__,figures=len(result['figure_paths']),checks=metrics),indent=2))
    print(result['summary'].to_string(index=False),flush=True)
    print('Validated ordinary automatic-K dispatch and eight standard figures.',flush=True)


if __name__=='__main__':main()
