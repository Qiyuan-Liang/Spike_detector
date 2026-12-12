"""Refresh display-only regions and violin Y rulers; never refit any labels/tests."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from microzone.notebook_config import settings_from_notebook
from spike_analysis import apply_plot_style
from microzone.microzone import plot_spatial_clusters,plot_spatial_overlay,save_microzone_figure
from microzone.microzone_puff_comparison import plot_puff_response_comparison
from microzone.microzone_pooled import export_pooled_figure
from microzone.tools.benchmark import _load_coordinates_with_source

ROOT=ACTIVE_OUTPUT_DIR


def main(refresh_violins=True,output_subfolder='spatial_regions_filled_20261125'):
    # CSVs are portable across pandas versions; binary caches are not required.
    settings=settings_from_notebook();cfg=settings['microzone']['spatial']
    recorded=json.loads((ROOT/'recording_bank/run_settings.json').read_text())['settings']
    # Display current spatial controls but retain the recorded preprocessing band.
    settings['subthreshold']=recorded['subthreshold']
    apply_plot_style(settings)
    folders=pd.read_csv(ROOT/'pooled_behavior/pooled_recording_inventory.csv').drop_duplicates('root')
    out=ROOT/output_subfolder;inventory=[];inputs={}
    def remember(path):
        path=Path(path);inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for row in folders.itertuples():
        name=row.dataset;source=ROOT/'baseline_only_comparison/baseline_full_recordings'/name
        if not (source/'microzone_membership.csv').is_file():continue
        remember(source/'microzone_membership.csv')
        member=pd.read_csv(source/'microzone_membership.csv');names=member.cell.tolist()
        xy,coordinate_source=_load_coordinates_with_source(Path(row.root),names)
        if xy is None:continue
        remember(coordinate_source)
        result=dict(settings=settings,dataset=SimpleNamespace(cell_names=names),coordinates=xy)
        for signal in ['CS','Vm']:
            remember(source/(signal+'_clustering_matrix.csv'))
            affinity=pd.read_csv(source/(signal+'_clustering_matrix.csv'),index_col=0).reindex(index=names,columns=names).to_numpy(float)
            assert np.isfinite(affinity).all()
            result[signal.lower()+'_solution']=dict(labels=member[signal+'_cluster'].to_numpy(int),similarity=affinity)
        result['output_dir']=out/name;result['output_dir'].mkdir(parents=True,exist_ok=True)
        for draw,stem in [(plot_spatial_clusters,'04_CS_Vm_spatial_clustering_raw_XY'),
                          (plot_spatial_overlay,'04b_CS_Vm_combined_spatial_overlay_raw_XY')]:
            fig=draw(result)
            try:save_microzone_figure(fig,result,stem,transparent=True)
            finally:plt.close(fig)
        inventory.append(dict(dataset=name,source_recording=row.root,model='baseline_only',coordinate_source=str(coordinate_source),
            region_radius_setting_um=cfg['region_radius_um'],figure_folder=str(result['output_dir'])))
        print('Spatial regions:',name,flush=True)
    pd.DataFrame(inventory).to_csv(out/'figure_inventory.csv',index=False)
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in inputs.items())
    (out/'render_provenance.json').write_text(json.dumps(dict(
        display_only=True,region_fill_gaps=cfg.get('region_fill_gaps',True),region_alpha=cfg['region_alpha'],
        csv_and_coordinate_inputs_unchanged=True,input_sha256=inputs),indent=2))
    if not refresh_violins:
        print('Updated eight spatial previews only; all input matrices, labels and coordinates unchanged.',flush=True)
        return
    primary=json.loads((ROOT/'recording_bank/run_settings.json').read_text())['settings']['microzone']['cs']['method']
    for sub,label,stem in [
        ('baseline_only_comparison/baseline_only/puff_response_comparison','baseline_only','CS_vs_Vm_puff_response_violin'),
        ('baseline_only_comparison/combined/puff_response_comparison','combined','CS_vs_Vm_puff_response_violin'),
        ('puff_response_comparison',primary,'CS_vs_Vm_puff_response_separation'),
        ('baseline_only_comparison/long_mask_sensitivity/puff_response_comparison','Baseline only; long exclusion (sensitivity)','CS_vs_Vm_puff_response_violin')]:
        folder=ROOT/sub
        result=dict(per_recording=pd.read_csv(folder/'per_recording.csv'),paired=pd.read_csv(folder/'paired.csv'))
        export_pooled_figure(plot_puff_response_comparison(result,model_label=label),folder,stem)
    print('Updated all spatial previews and four violin figure sets; no labels or p/q values changed.',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--spatial-only',action='store_true')
    args=parser.parse_args();main(refresh_violins=not args.spatial_only)
