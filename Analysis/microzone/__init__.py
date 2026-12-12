"""Microzone-only workflows, experiments, tests and result management.

Use explore_microzone.ipynb as the experiment/benchmark entry point. Imports are
lazy so integrated syn analysis need not load any microzone code.
"""
from importlib import import_module
from .compat import install_legacy_imports

__version__ = '1.0.18'
__all__ = [
    'export_microzone_figures','plot_clustering_matrices','plot_cluster_diagnostics',
    'plot_cluster_count_selection','plot_cluster_feature_space','plot_selected_matrices',
    'plot_spatial_clusters','plot_spatial_overlay','run_microzone_analysis','save_microzone_figure',
]


def __getattr__(name):
    if name in __all__:
        value=getattr(import_module('.microzone',__name__),name)
        globals()[name]=value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


install_legacy_imports()
