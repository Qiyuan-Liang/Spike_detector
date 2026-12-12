"""Compatibility adapter for notebooks that still expose local config dictionaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any, MutableMapping

from .config import load_settings, resolve_data_folders
from .plotting import apply_plot_style


def _update(namespace: MutableMapping[str, Any], name: str, values: dict[str, Any]) -> None:
    target = namespace.get(name)
    if isinstance(target, dict):
        target.update(values)


def apply_legacy_settings(
    namespace: MutableMapping[str, Any],
    settings_path: str | Path | None = None,
) -> dict[str, Any]:
    """Apply central settings to an older notebook's local config dictionaries."""
    analysis_dir = Path(__file__).resolve().parents[1]
    settings = load_settings(settings_path or analysis_dir / "settings.yaml")
    folders = resolve_data_folders(settings)
    pooled_only = len(folders) > 1 and bool(
        settings["data"]["pooled_only_for_multiple_experiments"]
    )

    for name in ("EXPERIMENT_PATHS", "DATA_FOLDERS", "DATA_FOLDERS_RESOLVED"):
        if name in namespace:
            namespace[name] = list(folders)
    if "EXCLUDED_SESSION_PATHS" in namespace:
        namespace["EXCLUDED_SESSION_PATHS"] = {
            Path(path).expanduser().resolve()
            for path in settings["data"].get("excluded_session_paths", [])
        }
    if "DATA_FOLDER" in namespace:
        namespace["DATA_FOLDER"] = folders[0]
    if "FOLDER_A" in namespace:
        namespace["FOLDER_A"] = folders[0]
    if "FOLDER_B" in namespace and len(folders) >= 2:
        namespace["FOLDER_B"] = folders[1]

    sync = settings["synchrony"]
    sig = settings["significance"]
    events = settings["events"]
    colors = settings["colors"]
    ss = sync["ss"]
    cs = sync["cs"]

    _update(namespace, "SYNC_CONFIG", {
        "sync_metric": sync["metric"],
        "ss_bin_ms": ss["sttc_dt_ms"] if sync["metric"] == "sttc" else ss["pearson_bin_ms"],
        "cs_bin_ms": cs["sttc_dt_ms"] if sync["metric"] == "sttc" else cs["pearson_bin_ms"],
        "ss_max_lag_ms": ss["ccg_window_ms"], "cs_max_lag_ms": cs["ccg_window_ms"],
    })
    _update(namespace, "CCG_PANEL", {
        "ss_acg_bin_ms": ss["acg_bin_ms"], "ss_acg_window_ms": ss["acg_window_ms"],
        "ss_ccg_bin_ms": ss["ccg_bin_ms"], "ss_ccg_window_ms": ss["ccg_window_ms"],
        "cs_acg_bin_ms": cs["acg_bin_ms"], "cs_acg_window_ms": cs["acg_window_ms"],
        "cs_ccg_bin_ms": cs["ccg_bin_ms"], "cs_ccg_window_ms": cs["ccg_window_ms"],
        "smooth_sigma_bins": sync["ccg"]["smooth_sigma_bins"],
    })
    _update(namespace, "CCG_CONFIG", {
        "ss_bin_ms": ss["ccg_bin_ms"], "ss_max_lag_ms": ss["ccg_window_ms"],
        "cs_bin_ms": cs["ccg_bin_ms"], "cs_max_lag_ms": cs["ccg_window_ms"],
        "smooth_sigma_bins": sync["ccg"]["smooth_sigma_bins"],
    })
    _update(namespace, "LOCOMOTION_SS_CCG_CONFIG", {
        "sttc_dt_ms": ss["sttc_dt_ms"], "ccg_bin_ms": ss["ccg_bin_ms"],
        "ccg_window_ms": ss["ccg_window_ms"], "n_null_shuffles": sig["n_null_shuffles"],
        "ss_jitter_ms": sig["ss_jitter_ms"],
    })
    _update(namespace, "SIGNIFICANCE_TEST_CONFIG", {
        "enabled": sig["enabled"], "null_method": sig["null_method"],
        "n_null_shuffles": sig["n_null_shuffles"], "seed": sig["seed"], "tail": sig["tail"],
        "ss_jitter_ms": sig["ss_jitter_ms"], "cs_jitter_ms": sig["cs_jitter_ms"],
        "p_floor_label": sig["minimum_display_value"],
    })
    _update(namespace, "SIGNIFICANCE_REPORT_CONFIG", {
        "metric": sig["report"], "alpha": sig["alpha"], "show_on_plot": sig["show_on_matrices"],
    })
    _update(namespace, "CORR_HEATMAP_SCALE", {
        "vmin": colors["matrices"]["correlation_vmin"],
        "vmax": colors["matrices"]["correlation_vmax"],
        "center": colors["matrices"]["correlation_center"],
    })
    _update(namespace, "EVENT_CONFIG", {
        "event_rate_window_ms": tuple(events["analysis_window_ms"]),
        "event_rate_bin_ms": events["ss"]["peth_bin_ms"],
        "ss_rate_baseline_ms": tuple(events["ss"]["baseline_ms"]),
        "ss_rate_response_ms": tuple(events["ss"]["response_ms"]),
        "ss_sync_baseline_ms": tuple(events["ss"]["synchrony_baseline_ms"]),
        "ss_sync_response_ms": tuple(events["ss"]["synchrony_response_ms"]),
        "ss_sync_bin_ms": ss["sttc_dt_ms"],
        "cs_rate_baseline_ms": tuple(events["cs"]["baseline_ms"]),
        "cs_rate_response_ms": tuple(events["cs"]["response_ms"]),
        "cs_sync_baseline_ms": tuple(events["cs"]["synchrony_baseline_ms"]),
        "cs_sync_response_ms": tuple(events["cs"]["synchrony_response_ms"]),
        "cs_sync_bin_ms": cs["sttc_dt_ms"],
    })
    _update(namespace, "POOLED_AIR_PUFF_CONFIG", {
        "aligned_window_ms": tuple(events["plot_window_ms"]),
        "spike_bin_ms": events["cs"]["peth_bin_ms"],
    })
    _update(namespace, "SIGNAL_CONFIG", {
        "plot_each_cell": not pooled_only,
        "ss_rate_smooth_ms": events["ss"]["peth_smoothing_ms"],
        "cs_peth_bin_ms": events["cs"]["peth_bin_ms"],
    })
    _update(namespace, "SPIKE_COLORS", {"SS": colors["ss"], "CS": colors["cs"]})
    _update(namespace, "SUBTH_COLORS", {
        "ss": colors["ss"], "cs": colors["cs"], "subthreshold": colors["vm"],
    })

    if isinstance(namespace.get("MOVEMENT_CONFIG"), dict):
        movement = events["locomotion"]
        namespace["MOVEMENT_CONFIG"].update({
            "threshold_cm_s": movement["threshold_cm_s"],
            "min_rest_s": movement["min_rest_s"],
            "min_run_s": movement["min_run_s"],
            "baseline_ms": tuple(movement["ss"]["baseline_ms"]),
            "response_ms": tuple(movement["ss"]["response_ms"]),
            "peth_window_ms": tuple(movement["plot_window_ms"]),
        })
    _update(namespace, "BEHAVIOR_CONFIG", {
        "time_column_candidates": list(events["locomotion"]["time_column_candidates"]),
        "velocity_column_candidates": list(events["locomotion"]["velocity_column_candidates"]),
        "use_absolute_velocity": events["locomotion"]["use_absolute_velocity"],
    })
    if isinstance(namespace.get("CS_MICROZONE_CONFIG"), dict):
        namespace["CS_MICROZONE_CONFIG"]["sttc_dt_ms"] = cs["sttc_dt_ms"]
    if isinstance(namespace.get("STTC_CONFIG"), dict):
        cfg = namespace["STTC_CONFIG"]
        cfg["primary_delta_ms"] = cs["sttc_dt_ms"]
        cfg["delta_ms"] = sorted(set(cfg.get("delta_ms", [])) | {cs["sttc_dt_ms"]})
    if isinstance(namespace.get("CS_MULTIVIEW_CONFIG"), dict):
        cfg = namespace["CS_MULTIVIEW_CONFIG"]
        cfg["primary_sttc_delta_ms"] = cs["sttc_dt_ms"]
        cfg["sttc_delta_ms"] = sorted(set(cfg.get("sttc_delta_ms", [])) | {cs["sttc_dt_ms"]})
    if isinstance(namespace.get("CS_CORR_CONFIG"), dict):
        namespace["CS_CORR_CONFIG"]["bin_ms"] = cs["pearson_bin_ms"]

    for output_name, config_name in (
        ("LOCOMOTION_OUTPUT_DIR", "OUTPUT_CONFIG"),
        ("FIGURE_OUTPUT_DIR", "FIGURE_OUTPUT_CONFIG"),
    ):
        cfg = namespace.get(config_name)
        if output_name in namespace and isinstance(cfg, dict):
            output_dir = folders[0] / str(cfg["folder_name"])
            output_dir.mkdir(parents=True, exist_ok=True)
            namespace[output_name] = output_dir

    namespace["ANALYSIS_SETTINGS"] = settings
    namespace["ANALYSIS_DATA_FOLDERS"] = folders
    namespace["ANALYSIS_POOLED_ONLY"] = pooled_only
    apply_plot_style(settings)
    return settings
