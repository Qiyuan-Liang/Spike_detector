"""Primary CS/Vm figures must remain independent of the CS comparison add-on."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from spike_analysis import AnalysisConfigError, load_settings
from microzone.notebook_config import settings_from_notebook as load_settings
from microzone.microzone import (
    export_microzone_figures,
    plot_clustering_matrices,
    plot_spatial_overlay,
    plot_spatial_clusters,
    save_microzone_figure,
)


def example_result(tmp_path):
    settings = load_settings(overrides={"plotting": {"export_dpi": 60}})
    cs = np.array([[1, .9, .2, .1], [.9, 1, .1, .2], [.2, .1, 1, .8], [.1, .2, .8, 1]])
    vm = np.array([[1, .2, .85, .1], [.2, 1, .1, .9], [.85, .1, 1, .2], [.1, .9, .2, 1]])
    return dict(
        settings=settings, output_dir=tmp_path,
        dataset=SimpleNamespace(cell_names=["ROI1_UG", "ROI2_UG", "ROI3_UG", "ROI4_UG"]),
        coordinates=np.array([[-100, 25], [0, -35], [75, 100], [200, -60]]),
        cs_solution=dict(labels=np.array([2, 2, 1, 1]), similarity=cs, coassignment=cs),
        vm_solution=dict(labels=np.array([1, 2, 1, 2]), similarity=vm, coassignment=vm),
        cs_parallel=None,
    )


def test_clustering_matrix_is_the_exact_fitted_affinity_in_cluster_order(tmp_path):
    result = example_result(tmp_path)
    originals = [result[f"{s}_solution"]["similarity"].copy() for s in ("cs", "vm")]
    fig = plot_clustering_matrices(result)
    fig.canvas.draw()
    for ax, signal, original in zip(fig.axes[:2], ("cs", "vm"), originals):
        labels = result[f"{signal}_solution"]["labels"]
        order = np.lexsort((np.arange(4), labels))
        actual = np.ma.filled(ax.collections[0].get_array(), np.nan).reshape(4, 4)
        expected = original[np.ix_(order, order)].copy()
        np.fill_diagonal(expected, np.nan)
        np.testing.assert_allclose(actual, expected, equal_nan=True)
        np.testing.assert_array_equal(result[f"{signal}_solution"]["similarity"], original)
        assert ax.collections[0].get_clim() == (0, 1)
        assert np.isclose(ax.get_window_extent().height, ax.child_axes[0].get_window_extent().height)
    plt.close(fig)


def test_spatial_overlay_preserves_raw_coordinates_equal_scale_and_transparency(tmp_path):
    result = example_result(tmp_path)
    fig = plot_spatial_overlay(result)
    fig.canvas.draw()
    ax = fig.axes[0]
    plotted = np.concatenate([collection.get_offsets() for collection in ax.collections])
    np.testing.assert_array_equal(plotted, result["coordinates"])
    assert ax.get_aspect() == 1
    assert np.isclose(np.diff(ax.get_xlim()), np.diff(ax.get_ylim())).all()
    assert np.isclose(ax.get_window_extent().width, ax.get_window_extent().height)
    for other in fig.axes[1:]:
        assert not ax.get_window_extent().overlaps(other.get_window_extent())
    paths = save_microzone_figure(fig, result, "overlay", transparent=True)
    png = next(path for path in paths if path.suffix == ".png")
    svg = next(path for path in paths if path.suffix == ".svg")
    assert np.asarray(Image.open(png).getchannel("A")).min() == 0
    assert "<text" in svg.read_text()
    assert len(ax.texts) == 4
    assert len(ax.lines)==0  # no ROI-to-ROI connections by default
    assert ax.patches and all('local-region' in patch.get_gid() for patch in ax.patches)
    plt.close(fig)


def test_region_views_have_identical_coordinates_limits_and_no_edges(tmp_path):
    result=example_result(tmp_path);before=result['coordinates'].copy()
    fig=plot_spatial_clusters(result);fig.canvas.draw();axes=fig.axes[:3]
    for ax in axes:
        assert len(ax.lines)==0 and len(ax.texts)==4
        assert len(ax.patches)>0
        assert ax.get_xlim()==axes[0].get_xlim() and ax.get_ylim()==axes[0].get_ylim()
        assert ax.get_aspect()==1
        np.testing.assert_array_equal(np.concatenate([c.get_offsets() for c in ax.collections]),before)
    np.testing.assert_array_equal(result['coordinates'],before)
    plt.close(fig)


@pytest.mark.parametrize('draw,n_axes',[(plot_spatial_clusters,3),(plot_spatial_overlay,1)])
def test_spatial_xy_tick_marks_override_seaborn_hidden_ticks(tmp_path,draw,n_axes):
    from spike_analysis import apply_plot_style
    result=example_result(tmp_path)
    apply_plot_style(result['settings'])
    with plt.rc_context({'xtick.bottom':False,'ytick.left':False}):
        fig=draw(result);fig.canvas.draw()
        for ax in fig.axes[:n_axes]:
            for axis in [ax.xaxis,ax.yaxis]:
                ticks=axis.get_major_ticks()
                assert len(ticks)>=3
                assert all(t.tick1line.get_visible() and t.tick1line.get_markersize()>0 for t in ticks)
                assert all(t.label1.get_visible() for t in ticks)
                assert all(not t.tick2line.get_visible() for t in ticks)
        plt.close(fig)


def test_legacy_local_regions_leave_gaps_and_do_not_invent_unassigned_groups():
    from microzone.microzone_regions import local_region_grid,draw_local_regions
    xy=np.array([[-10.,0.],[10.,0.]])
    grid=local_region_grid(xy,(-15,15),(-15,15),radius_um=3,resolution=61,fill_gaps=False)
    assert not grid['supported'][30,30]
    assert grid['supported'][30,10] and grid['supported'][30,50]
    fig,ax=plt.subplots()
    assert draw_local_regions(ax,grid,[0,0],['red','blue'])==[]
    plt.close(fig)


def test_filled_regions_close_interior_gaps_but_leave_exterior_transparent():
    from microzone.microzone_regions import local_region_grid
    xy=np.array([[-10.,-10.],[-10.,10.],[10.,-10.],[10.,10.]])
    grid=local_region_grid(xy,(-15,15),(-15,15),radius_um=1,resolution=61)
    assert grid['supported'][30,30] and grid['supported'][10:51,10:51].all()
    assert not grid['supported'][0,0] and not grid['supported'][0,30]
    old=local_region_grid(xy,(-15,15),(-15,15),radius_um=1,resolution=61,fill_gaps=False)
    np.testing.assert_array_equal(old['nearest'],grid['nearest'])
    assert not old['supported'][30,30]


def test_filled_collinear_envelope_and_single_roi_are_well_defined():
    from microzone.microzone_regions import local_region_grid
    grid=local_region_grid([[-10.,0.],[10.,0.]],(-15,15),(-15,15),radius_um=2,resolution=61)
    assert grid['supported'][30,30] and not grid['supported'][0,0]
    single=local_region_grid([[0.,0.]],(-15,15),(-15,15),radius_um=2,resolution=61)
    assert single['supported'][30,30] and not single['supported'][30,0]


def test_cs_markers_have_no_heavy_border_and_vm_rings_are_thin(tmp_path):
    result=example_result(tmp_path);fig=plot_spatial_clusters(result)
    for collection in fig.axes[0].collections:
        assert np.all(collection.get_linewidths()==0)
    for ax in fig.axes[1:3]:
        for collection in ax.collections:assert np.all(collection.get_linewidths()<=1.5)
    plt.close(fig)


def test_local_region_radius_is_shared_isotropic_and_handles_duplicate_xy():
    from microzone.microzone_regions import local_region_grid
    xy=np.array([[0.,0.],[0.,0.],[3.,4.]])
    grid=local_region_grid(xy,(-10,10),(-10,10),resolution=31)
    assert grid['radius_um']==5.
    swapped=local_region_grid(xy[:,::-1],(-10,10),(-10,10),resolution=31)
    np.testing.assert_array_equal(grid['supported'],swapped['supported'].T)


@pytest.mark.parametrize('field,value',[('region_alpha',-1),('region_alpha',1.2),('region_radius_um',0),('region_radius_um',float('nan'))])
def test_invalid_spatial_region_controls_fail_validation(field,value):
    with pytest.raises(AnalysisConfigError,match=field):
        load_settings(overrides={'microzone':{'spatial':{field:value}}})


def test_legacy_edges_remain_an_explicit_display_option(tmp_path):
    result=example_result(tmp_path)
    result['settings']['microzone']['spatial'].update(show_cs_edges=True,show_regions=False)
    fig=plot_spatial_overlay(result)
    assert len(fig.axes[0].lines)>0 and not fig.axes[0].patches
    plt.close(fig)


def test_missing_coordinates_skip_only_spatial_outputs(monkeypatch, tmp_path):
    from spike_analysis import microzone
    result = example_result(tmp_path)
    result["coordinates"] = None
    for name in ("plot_selected_matrices", "plot_cluster_diagnostics", "plot_clustering_matrices", "plot_cluster_feature_space"):
        monkeypatch.setattr(microzone, name, lambda *args, **kwargs: plt.figure())
    paths = export_microzone_figures(result)
    assert len(paths) == 5
    assert "no matching coordinate" in (tmp_path / "figure_manifest.json").read_text()
    assert all(not name.startswith("04") for name in paths)


@pytest.mark.parametrize("folder", [".", "", "../comparison", "/tmp/comparison"])
def test_addon_folder_cannot_replace_or_escape_primary_outputs(folder):
    with pytest.raises(AnalysisConfigError, match="relative child folder"):
        load_settings(overrides={"microzone": {"exports": {"cs_comparison_subfolder": folder}}})
