"""Reusable algorithms for Spike Detector analysis notebooks."""

__version__ = "1.0.91"

from .bistability import paired_ss_state_rates, adaptive_state_trace, clean_state_switches, cs_transition_links, decode_adaptive_states, fit_state_model, puff_switch_trials, state_detection_trace

from .config import (
    AnalysisConfigError,
    load_settings,
    resolve_data_folders,
    resolve_named_data_folders,
    validate_settings,
    validate_bistability_settings,
)
from .events import (
    detect_locomotion_onsets,
    detect_rising_edges,
    event_config,
    event_locked_continuous,
    event_locked_rate,
    find_behavior_csv,
    load_behavior_velocity,
    modulation_metrics,
    pooled_event_locked_rate,
    session_event_times,
)
from .io import LoadResult, group_sessions_by_experiment, load_experiments, load_session, recording_observation_mask, prepare_output_directory
# Compatibility only; implementations live together under Analysis/microzone.
from microzone.compat import install_legacy_imports as _install_microzone_legacy_imports
_install_microzone_legacy_imports()

from .legacy import apply_legacy_settings
from .spatial_axes import pair_axis_separations
from .plotting import (
    plot_event_peth_heatmap,
    rolling_average_for_display,
    apply_plot_style,
    experiment_bootstrap_linear_band,
    format_probability,
    plot_correlation_matrix,
    plot_grouped_effect_forest,
    plot_state_spike_raster,
    save_figure,
    significance_stars,
    style_xy_axes,
)
from .subthreshold import build_subthreshold_dataset, vm_frequency_band_hz
from .synchrony import (
    bh_fdr,
    compute_correlogram,
    compute_segmented_correlogram,
    compute_synchrony_matrix,
    jitter_significance,
    pair_synchrony,
    segmented_jitter_significance,
    segmented_pair_synchrony,
    sttc,
)
from .workflows import (
    event_modulation_table,
    event_pair_correlogram_table,
    event_rate_curves_by_cell,
    event_ss_rate_correlation_table,
    event_vm_curves_by_cell,
    event_vm_standardized_curves_by_cell,
    event_vm_correlation_table,
    event_window_synchrony_table,
    pairwise_synchrony_table,
    session_summary,
    ss_rate_correlation_table,
    subthreshold_pair_table,
)

__all__ = [
    "paired_ss_state_rates",
    "prepare_output_directory",
    "validate_bistability_settings",
    "rolling_average_for_display",
    "AnalysisConfigError",
    "LoadResult",
    "__version__",
    "apply_legacy_settings",
    "apply_plot_style",
    "bh_fdr",
    "build_subthreshold_dataset",
    "adaptive_state_trace",
    "decode_adaptive_states",
    "fit_state_model",
    "clean_state_switches",
    "puff_switch_trials",
    "vm_frequency_band_hz",
    "compute_correlogram",
    "compute_segmented_correlogram",
    "compute_synchrony_matrix",
    "event_locked_rate",
    "event_locked_continuous",
    "event_modulation_table",
    "event_pair_correlogram_table",
    "event_rate_curves_by_cell",
    "event_ss_rate_correlation_table",
    "event_vm_curves_by_cell",
    "event_vm_standardized_curves_by_cell",
    "event_vm_correlation_table",
    "event_window_synchrony_table",
    "experiment_bootstrap_linear_band",
    "detect_rising_edges",
    "detect_locomotion_onsets",
    "event_config",
    "find_behavior_csv",
    "load_behavior_velocity",
    "format_probability",
    "group_sessions_by_experiment",
    "jitter_significance",
    "load_experiments",
    "load_session",
    "recording_observation_mask",
    "load_settings",
    "plot_cluster_diagnostics",
    "plot_cluster_count_selection",
    "export_microzone_figures",
    "plot_clustering_matrices",
    "plot_cluster_feature_space",
    "plot_grouped_effect_forest",
    "plot_state_spike_raster",
    "modulation_metrics",
    "pair_synchrony",
    "pair_axis_separations",
    "pairwise_synchrony_table",
    "plot_correlation_matrix",
    "plot_event_peth_heatmap",
    "plot_selected_matrices",
    "plot_spatial_clusters",
    "plot_spatial_overlay",
    "pooled_event_locked_rate",
    "resolve_data_folders",
    "resolve_named_data_folders",
    "run_microzone_analysis",
    "save_figure",
    "save_microzone_figure",
    "significance_stars",
    "segmented_jitter_significance",
    "segmented_pair_synchrony",
    "session_summary",
    "ss_rate_correlation_table",
    "session_event_times",
    "state_detection_trace",
    "sttc",
    "style_xy_axes",
    "subthreshold_pair_table",
    "validate_settings",
]


def __getattr__(name):
    from microzone import __all__ as microzone_exports
    if name in microzone_exports:
        from importlib import import_module
        value=getattr(import_module('microzone.microzone'),name)
        globals()[name]=value
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
