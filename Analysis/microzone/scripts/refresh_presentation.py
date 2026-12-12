"""Refresh slide figures from saved fits/tables, never refitting or overwriting inputs."""
from pathlib import Path
import base64,copy,hashlib,json,re,uuid
from html import escape
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from microzone.paths import ANALYSIS_DIR,OUTPUTS_DIR,ACTIVE_OUTPUT_DIR as ROOT,load_cache
from microzone.slide_style import save_slide_figure
from microzone.slide_panels import export_slide_panels
from microzone.microzone import (plot_selected_matrices,plot_clustering_matrices,
    plot_cluster_diagnostics,plot_cluster_feature_space,plot_spatial_clusters,plot_spatial_overlay)
from microzone.microzone_autok import plot_cluster_count_selection
from microzone.microzone_puff import plot_puff_stratified
from microzone.microzone_movement import plot_movement_stratified
from microzone.microzone_puff_comparison import plot_puff_response_comparison
from microzone.notebook_layout import update
from microzone.scripts.validate_microzone_autok_display import apply_notebook

OUT=OUTPUTS_DIR/'presentation_20261211'
INPUTS={};FIGURES=[]

def remember(path):
    path=Path(path);INPUTS[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();return path

def save(fig,folder,stem):
    paths=save_slide_figure(fig,folder,stem)
    FIGURES.append(str(paths[0].relative_to(OUT)))
    # Direct opaque rendering is for layout inspection, not a raster edit.
    if stem in {'04b_CS_Vm_combined_spatial_overlay_raw_XY','shape_r','Vm_puff'}:
        fig.savefig(Path('/private/tmp')/('microzone_'+folder.name+'_'+stem+'.png'),dpi=100,
                    facecolor='white',transparent=False,bbox_inches='tight')
    plt.close(fig);return paths[0]

def fit_figures(cache,folder,full=False,panels=False):
    result=load_cache(remember(cache));folder=OUT/folder
    draws=[('04_CS_Vm_spatial_clustering_raw_XY',lambda:plot_spatial_clusters(result)),
           ('04b_CS_Vm_combined_spatial_overlay_raw_XY',lambda:plot_spatial_overlay(result))]
    if full:
        draws=[('01_CS_Vm_selected_pair_matrices',lambda:plot_selected_matrices(result)),
            ('02_CS_Vm_clustering_stability',lambda:plot_cluster_diagnostics(result)),
            ('02a_CS_Vm_clustering_matrices',lambda:plot_clustering_matrices(result)),
            ('02b_CS_Vm_coupling_matrices_cluster_ordered',lambda:plot_selected_matrices(result,cluster_ordered=True)),
            ('03_CS_Vm_neuron_feature_space',lambda:plot_cluster_feature_space(result)),
            ('02c_CS_Vm_automatic_K_selection',lambda:plot_cluster_count_selection(result))]+draws
    paths={stem:save(draw(),folder,stem) for stem,draw in draws}
    if panels:
        exported=export_slide_panels(result,folder/'slide_panels')
        FIGURES.extend(str(Path(v[0]).relative_to(OUT)) for v in exported.values())
    print('Saved fitted-result figures:',folder.name,flush=True)
    return paths

def event_figures(folder,model):
    manifest=folder/'split_and_settings.json'
    if not manifest.exists():return
    keys=['puff_onset_catalog','CS_puff_stratified_PETH','Vm_puff_onset',
          'movement_catalog','CS_movement_PETH','Vm_onset_all']
    tables={}
    for k in keys:
        path=folder/(k+'.csv')
        if not path.exists():continue
        try:tables[k]=pd.read_csv(remember(path))
        except pd.errors.EmptyDataError:tables[k]=pd.DataFrame()
    report=dict(dataset=folder.name,manifest=json.loads(remember(manifest).read_text()),tables=tables)
    out=OUT/model/'events'/folder.name
    for stem,draw in [('puff_responses',lambda:plot_puff_stratified(report)),
                      ('movement_responses',lambda:plot_movement_stratified(report))]:
        save(draw(),out,stem)
    for signal,quantity in [('CS','CS_rate_hz'),('Vm','depolarization_SD')]:
        save(plot_puff_stratified(report,quantity=quantity,puff_class='all puffs'),out,signal+'_puff')
        save(plot_movement_stratified(report,quantity=quantity,movement_class='all movements'),out,signal+'_movement')
    print('Saved held-out event figures:',model,folder.name,flush=True)

def update_notebook(path,images,explore=False):
    original=json.loads(path.read_text());data=copy.deepcopy(original)
    pairs=update([(c['cell_type'],''.join(c['source'])) for c in original['cells']],explore=explore)
    def normal(source):
        return re.sub(r'V1\.0\.\d+','VERSION',source.split('\n# Display only: independent')[0]).strip()
    available=list(original['cells']);cells=[]
    for kind,source in pairs:
        match=next((c for c in available if c['cell_type']==kind and normal(''.join(c['source']))==normal(source)),None)
        if match is not None:
            cell=copy.deepcopy(match);available.remove(match)
        else:
            cell=dict(cell_type=kind,metadata={},id=uuid.uuid4().hex[:8])
            if kind=='code':cell.update(outputs=[],execution_count=None)
        cell['source']=source.splitlines(keepends=True);cells.append(cell)
    assert not available,'Do not drop an existing notebook cell'
    data['cells']=cells
    for cell in cells:
        if cell['cell_type']!='code':continue
        source=''.join(cell['source'])
        if explore:
            if 'AUTO_K_BANK = None' not in source:continue
            outputs=[o for o in cell.get('outputs',[]) if 'image/png' in o.get('data',{})]
            chosen=[images[k] for k in ['02c_CS_Vm_automatic_K_selection','04_CS_Vm_spatial_clustering_raw_XY']]
        else:
            chosen=[v for k,v in images.items() if k in source]
            outputs=[o for o in cell.get('outputs',[]) if 'image/png' in o.get('data',{})]
        assert len(chosen)==len(outputs),(source[:90],len(chosen),len(outputs))
        for output,image in zip(outputs,chosen):output['data']['image/png']=base64.b64encode(image.read_bytes()).decode()
    key='explore_version' if explore else 'microzone_version'
    data['metadata'].setdefault('spike_analysis',{})[key]='1.0.16' if explore else '1.0.18'
    data['metadata']['presentation_refresh']='2026-12-11: style-only saved-fit refresh; scientific controls unchanged. Rerun to apply edited K controls.'
    apply_notebook(path,data)

def main():
    from spike_analysis import apply_plot_style
    main_cache=ROOT/'automatic_K_fullrange_20261125/data_20261029_B25_MZ_Day1/result_cache.pkl'
    apply_plot_style(load_cache(main_cache)['settings'])
    main_images=fit_figures(main_cache,'automatic_K/main_Oct29',full=True,panels=True)
    selection=json.loads((ROOT/'automatic_K_fullrange_20261125/representative_selection.json').read_text())
    auto=ROOT/'automatic_K_fullrange_20261125'/selection['dataset']/'result_cache.pkl'
    auto_images=fit_figures(auto,'automatic_K/illustration_B39',full=True,panels=True)
    for cache in sorted((ROOT/'recording_bank').glob('*/result_cache.pkl')):
        fit_figures(cache,Path('baseline_fixed_two/spatial')/cache.parent.name,panels=True)
    for folder in sorted((ROOT/'behavior_baseline_only').glob('*')):
        if folder.is_dir():event_figures(folder,'baseline_fixed_two')
    # The historical example on the supplied slide has combined-label provenance.
    event_figures(ROOT/'behavior_combined/data_20261029_B25_MZ_Day1','combined_fixed_two')
    for sub,model in [('baseline_only_comparison/baseline_only/puff_response_comparison','baseline_fixed_two'),
                      ('baseline_only_comparison/combined/puff_response_comparison','combined_fixed_two')]:
        folder=ROOT/sub
        result={k:pd.read_csv(remember(folder/(v+'.csv'))) for k,v in [('per_recording','per_recording'),('paired','paired')]}
        for metric in [None,'shape_r','eta_squared','CV_R2']:
            save(plot_puff_response_comparison(result,model_label=model,metric=metric),OUT/model/'pooled',metric or 'all_metrics')
    update_notebook(ANALYSIS_DIR/'microzone.ipynb',main_images)
    update_notebook(ANALYSIS_DIR/'explore_microzone.ipynb',auto_images,explore=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in INPUTS.items())
    (OUT/'render_provenance.json').write_text(json.dumps(dict(display_only=True,
        numerical_inputs_unchanged=True,source_sha256=INPUTS,figures=FIGURES,
        note='Automatic-K fitted maps and historical fixed-two behavioral comparisons are separate. No refitting or new tests.'),indent=2))
    sections=[]
    for name in FIGURES:
        svg=Path(name).with_suffix('.svg')
        sections.append(f'<h2>{escape(name)}</h2><p><a href="{escape(str(svg))}">Editable SVG</a> · <a href="{escape(name)}">300-dpi PNG</a></p><img loading="lazy" src="{escape(name)}">')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Microzone slide figures</title>'
        '<style>body{font:17px Arial;margin:32px;color:#222}img{max-width:1200px;width:100%;height:auto;background:white}h2{font-size:20px;margin-top:48px}</style>'
        '<h1>Microzone: larger slide text and equal-size ROI circles</h1><p>Saved fits only; no changes to labels, coordinates, curves or significance tests. '
        'Use separate slide_panels and single response/violin panels instead of shrinking audit grids. Regions are illustrative, not anatomical boundaries. '
        'Automatic-K examples and historical fixed-two comparisons are explicitly separated.</p>'+''.join(sections))
    print('Gallery:',OUT/'index.html',flush=True)

if __name__=='__main__':main()
