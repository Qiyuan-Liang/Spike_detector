"""Display-only changes must not encode strength or alter numerical results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from microzone.tests.test_microzone_outputs import example_result
from microzone.slide_style import configure_plot_format,plot_format,slide_plot
from microzone.microzone import plot_spatial_clusters,plot_spatial_overlay,plot_spatial_panel,plot_clustering_matrices
from microzone.microzone_puff import plot_puff_stratified
from microzone.microzone_behavior import DEFAULTS

@pytest.mark.parametrize('draw,n',[(plot_spatial_clusters,3),(plot_spatial_overlay,1),(plot_spatial_panel,1)])
def test_uniform_spatial_marker_sizes_are_independent_of_vm_strength(tmp_path,draw,n):
    result=example_result(tmp_path)
    for scale in [1.,.001]:
        result['vm_solution']['similarity']*=scale
        fig=draw(result);fig.canvas.draw()
        for ax in fig.axes[:n]:
            sizes=np.concatenate([c.get_sizes() for c in ax.collections])
            np.testing.assert_array_equal(sizes,np.full(4,plot_format()['node_area_pt2']))
            assert all(t.get_fontsize()==plot_format()['roi_pt'] for t in ax.texts)
        labels=[t.get_text() for ax in fig.axes for t in ax.texts]
        labels += [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
        assert not any('strength' in t.lower() or 'node size' in t.lower() for t in labels)
        plt.close(fig)

def test_larger_text_is_local_and_single_matrix_matches_full_matrix(tmp_path):
    result=example_result(tmp_path);before=dict(plt.rcParams)
    both=plot_clustering_matrices(result);single=plot_clustering_matrices(result,signal='Vm')
    np.testing.assert_allclose(both.axes[1].collections[0].get_array(),single.axes[0].collections[0].get_array())
    assert both.axes[0].title.get_fontsize()==18
    assert both._suptitle.get_fontsize()==20
    assert dict(plt.rcParams)==before
    plt.close('all')

def test_single_vm_event_panel_keeps_same_session_averaging_and_sem():
    frame=pd.DataFrame(dict(session=['s1','s1','s2','s2'],cell=['a']*4,
        CS_cluster=[1]*4,Vm_cluster=[2]*4,time_ms=[0,50,0,50],
        puff_class=['all puffs']*4,depolarization_SD=[-1.,2.,1.,4.],power_session_variance=[1.,2.,3.,4.]))
    report=dict(dataset='example',manifest=dict(settings=DEFAULTS),tables=dict(Vm_puff_onset=frame))
    full=plot_puff_stratified(report)
    single=plot_puff_stratified(report,quantity='depolarization_SD',puff_class='all puffs')
    np.testing.assert_array_equal(full.axes[2].lines[0].get_ydata(),single.axes[0].lines[0].get_ydata())
    np.testing.assert_array_equal(single.axes[0].lines[0].get_ydata(),[0,3])
    np.testing.assert_array_equal(full.axes[2].collections[0].get_paths()[0].vertices,
                                  single.axes[0].collections[0].get_paths()[0].vertices)
    plt.close('all')

def test_display_settings_validate_without_changing_scientific_settings():
    try:
        with pytest.raises(ValueError):configure_plot_format({'node_area_pt2':0})
        with pytest.raises(ValueError):configure_plot_format({'sttc_dt_ms':100})
    finally:configure_plot_format()


def test_diagnostic_label_spacing_never_moves_markers():
    from matplotlib.text import Text
    @slide_plot
    def draw():
        fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
        xy=np.array([[0,0],[.001,.001],[.002,.002],[.003,.003]])
        ax.scatter(*xy.T,s=plot_format()['node_area_pt2'])
        for i,(x,y) in enumerate(xy):ax.text(x,y,str(i+1),gid='roi-label')
        ax.set(xlim=(-.1,.1),ylim=(-.1,.1));ax.set_gid('diagnostic-projection')
        return fig
    fig=draw();fig.canvas.draw();ax=fig.axes[0]
    np.testing.assert_array_equal(ax.collections[0].get_offsets(),[[0,0],[.001,.001],[.002,.002],[.003,.003]])
    boxes=[Text.get_window_extent(t,fig.canvas.get_renderer()) for t in ax.texts]
    assert not any(a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:])
    plt.close(fig)
