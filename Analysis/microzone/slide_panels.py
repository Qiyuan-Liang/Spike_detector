"""Standalone slide panels from already fitted microzone results only."""
import matplotlib.pyplot as plt
from .microzone import plot_selected_matrices,plot_clustering_matrices,plot_spatial_panel
from .slide_style import save_slide_figure


def export_slide_panels(result,output_dir=None):
    from pathlib import Path
    out=Path(output_dir) if output_dir is not None else Path(result['output_dir'])/'slide_panels'
    paths={}
    for signal in ['CS','Vm']:
        plots=[('coupling',lambda:plot_selected_matrices(result,signal=signal,cluster_ordered=True)),
               ('affinity',lambda:plot_clustering_matrices(result,signal=signal))]
        if result['coordinates'] is not None:
            plots.append(('spatial',lambda:plot_spatial_panel(result,signal=signal)))
        for kind,draw in plots:
            fig=draw()
            try:paths[signal+'_'+kind]=list(map(str,save_slide_figure(fig,out,signal+'_'+kind)))
            finally:plt.close(fig)
    return paths
