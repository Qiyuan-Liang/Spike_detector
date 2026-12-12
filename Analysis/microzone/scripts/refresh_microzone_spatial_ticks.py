"""Display-only spatial tick refresh of completed automatic-K results."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import hashlib,json,pickle,shutil
import matplotlib.pyplot as plt
from spike_analysis import apply_plot_style
from microzone.microzone import plot_spatial_clusters,plot_spatial_overlay,save_microzone_figure

ROOT=ACTIVE_OUTPUT_DIR/'automatic_K_fullrange_20261125'


def main():
    # Never refit K, null thresholds or statistical tests for an axis-format edit.
    numeric={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*.csv')}
    count=0
    for cache in sorted(ROOT.glob('*/result_cache.pkl')):
        result=load_cache(cache.open('rb'));result['output_dir']=cache.parent
        if result['coordinates'] is None:continue
        apply_plot_style(result['settings'])
        for draw,stem in [(plot_spatial_clusters,'04_CS_Vm_spatial_clustering_raw_XY'),
                          (plot_spatial_overlay,'04b_CS_Vm_combined_spatial_overlay_raw_XY')]:
            for ext in ['png','svg']:
                old=cache.parent/(stem+'.'+ext)
                saved=cache.parent/'previous_spatial_no_ticks'/old.name
                if old.exists() and not saved.exists():
                    saved.parent.mkdir(exist_ok=True);shutil.copy2(old,saved)
            fig=draw(result)
            save_microzone_figure(fig,result,stem,transparent=True);plt.close(fig)
        count+=1
        print('Tick refresh:',cache.parent.name,flush=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in numeric.items())
    (ROOT/'spatial_ticks_render_provenance.json').write_text(json.dumps(dict(
        display_only=True,recording_or_validation_results=count,numerical_CSVs_unchanged=True,
        numerical_input_sha256=numeric,previous_figures='previous_spatial_no_ticks under each result folder'),indent=2))
    print('All numerical tables unchanged; earlier spatial exports retained.',flush=True)


if __name__=='__main__':main()
