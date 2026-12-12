"""Full settings-dispatch validation of the new one-recording baseline option."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import pickle
import numpy as np
from sklearn.metrics import adjusted_rand_score
from microzone.notebook_config import settings_from_notebook
from microzone.microzone import run_microzone_analysis

ROOT=ACTIVE_OUTPUT_DIR


def main():
    settings=settings_from_notebook()
    assert settings['microzone']['cs']['primary_model']=='baseline_spectral'
    assert settings['microzone']['cs']['method']==settings['microzone']['vm']['method']=='baseline_only'
    source=load_cache((ROOT/'bank_cache.pkl').open('rb'))
    folder=Path(settings['data']['experiment_folders'][0]).resolve()
    name,record=next((n,r) for n,r in source['results'].items() if r['root'].resolve()==folder)
    result=run_microzone_analysis(settings,dataset=record['dataset'],output_dir=ROOT/'single_baseline_validation')
    for signal in ['cs','vm']:
        assert set(result[signal+'_evidence'].views)=={'baseline_sttc'}
        assert 'puff_peth' not in result[signal+'_evidence'].metadata['session_views']
    assert result['summary'].set_index('signal').loc['CS','primary_model']=='baseline_spectral'
    assert len(result['figure_paths'])==7
    cache=ROOT/'baseline_only_comparison'/'baseline_comparison_cache.pkl'
    if cache.is_file():
        benchmark=load_cache(cache.open('rb'))['baseline_bank']['results'][name]
        for signal in ['cs','vm']:
            np.testing.assert_allclose(result[signal+'_solution']['similarity'],benchmark[signal+'_solution']['similarity'])
            assert adjusted_rand_score(result[signal+'_solution']['labels'],benchmark[signal+'_solution']['labels'])==1
    pickle.dump(result,(ROOT/'single_baseline_validation_cache.pkl').open('wb'))
    print(result['summary'].to_string(index=False),flush=True)
    print('Validated full one-recording baseline dispatch and seven standard figures.',flush=True)


if __name__=='__main__':main()
