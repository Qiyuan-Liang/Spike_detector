"""Load and validate the centralized analysis settings."""

from __future__ import annotations

import copy
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping

import yaml


DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parents[1] / "settings.yaml"


class AnalysisConfigError(ValueError):
    """Raised when settings would make analyses scientifically inconsistent."""


def normalize_experiment_folder(value, base_dir=None) -> Path:
    """Normalize pasted mount paths; never guess an already-decoded escape."""
    if value is None:
        raise AnalysisConfigError('Experiment folder is not configured')
    text = os.fspath(value).strip().strip('"').strip("'")
    if not text:
        raise AnalysisConfigError('Experiment folder is empty')
    if any(ord(char)<32 or 127<=ord(char)<160 for char in text):
        raise AnalysisConfigError(
            'Folder path contains interpreted Python escape characters. '
            'Replace it with a forward-slash path, e.g. '
            "DATA_FOLDER = '/Volumes/T7 Shield/data/your_recording', "
            'or use a raw string (r before the opening quote). '
            'An ordinary string containing backslash followed by a date can turn '
            'the first three digits into an octal escape. Re-run the settings cell.')
    text = text.replace('\\_', '_').replace('\\', '/')
    if os.name != 'nt':
        if text.lower().startswith('volumes/'):
            text = '/Volumes/' + text[len('volumes/'):]
        if re.match(r'^[A-Za-z]:/',text):
            raise AnalysisConfigError('A Windows drive letter cannot be mapped to a macOS mount; use /Volumes/...')
    path = Path(os.path.expandvars(text)).expanduser()
    if base_dir is not None and not path.is_absolute():
        path = Path(base_dir)/path
    return path.resolve()


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merge(dict(out[key]), value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _positive(settings: Mapping[str, Any], path: str) -> float:
    value: Any = settings
    for part in path.split("."):
        value = value[part]
    value = float(value)
    if value <= 0:
        raise AnalysisConfigError(f"{path} must be > 0; received {value}")
    return value


def _nonnegative(settings: Mapping[str, Any], path: str) -> float:
    value: Any = settings
    for part in path.split("."):
        value = value[part]
    value = float(value)
    if value < 0:
        raise AnalysisConfigError(f"{path} must be >= 0; received {value}")
    return value


def validate_bistability_settings(bistability: Mapping[str, Any]) -> None:
    """Validate notebook-owned state settings independently of shared YAML."""
    if bistability.get('decoder', 'gmm') not in {'gmm', 'adaptive'}:
        raise AnalysisConfigError('bistability.decoder must be adaptive or gmm')
    if 'adaptive' in bistability:
        adaptive = bistability['adaptive']
        units = adaptive.get('threshold_units', 'noise')
        if units not in {'noise', 'percent_dff'}:
            raise AnalysisConfigError('Adaptive threshold_units must be noise or percent_dff')
        if units == 'percent_dff':
            if adaptive['mode'] == 'hysteresis':
                entry = float(adaptive['down_entry_percent'])
                recovery = float(adaptive['up_return_percent'])
                if not (math.isfinite(entry) and math.isfinite(recovery) and 0 <= recovery < entry):
                    raise AnalysisConfigError('Direct amplitude entry must exceed nonnegative return')
            else:
                prominence = float(adaptive['prominence_percent'])
                if not math.isfinite(prominence) or prominence <= 0:
                    raise AnalysisConfigError('Direct amplitude prominence must be positive')
        threshold_scale = float(adaptive.get('threshold_scale', 1.0))
        if not math.isfinite(threshold_scale) or threshold_scale <= 0:
            raise AnalysisConfigError('bistability.adaptive.threshold_scale must be positive')
        if (adaptive.get('mode') not in {'hysteresis', 'prominence'}
                or adaptive.get('baseline') not in {'median', 'upper75'}
                or adaptive.get('noise') not in {'mad', 'lower', 'band'}):
            raise AnalysisConfigError('Unknown bistability adaptive decoder option')
        for key in ('lp', 'window_ms'):
            value = float(adaptive[key])
            if not math.isfinite(value) or value <= 0:
                raise AnalysisConfigError(f'bistability.adaptive.{key} must be positive')
        if adaptive['mode'] == 'hysteresis':
            enter, leave = float(adaptive['enter']), float(adaptive['leave'])
            if not math.isfinite(enter+leave) or not 0 <= leave < enter:
                raise AnalysisConfigError('Adaptive entry must exceed nonnegative return threshold')
        elif (not math.isfinite(float(adaptive['threshold'])) or float(adaptive['threshold']) <= 0
              or not 0 < float(adaptive['rel_height']) <= 1):
            raise AnalysisConfigError('Adaptive prominence threshold/width setting is invalid')
    lower = float(bistability["threshold_lower_fraction"])
    upper = float(bistability["threshold_upper_fraction"])
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower < upper < 1):
        raise AnalysisConfigError(
            "bistability thresholds must satisfy 0 < lower < upper < 1"
        )
    for index, pair in enumerate(bistability.get("threshold_sensitivity_pairs", [])):
        if (len(pair) != 2 or not all(math.isfinite(float(value)) for value in pair)
                or not 0 < float(pair[0]) < float(pair[1]) < 1):
            raise AnalysisConfigError(
                f"bistability.threshold_sensitivity_pairs[{index}] must satisfy "
                "0 < lower < upper < 1"
            )
    puff = bistability["puff"]
    baseline = tuple(map(float, puff["baseline_ms"]))
    response = tuple(map(float, puff["response_ms"]))
    cs = tuple(map(float, puff["cs_response_ms"]))
    plot = tuple(map(float, puff["plot_window_ms"]))
    if any(len(window) != 2 or not all(map(math.isfinite, window))
           for window in (baseline, response, cs, plot)):
        raise AnalysisConfigError("bistability.puff windows must be finite pairs")
    if not (baseline[0] < baseline[1] <= 0 <= response[0] < response[1]
            and 0 <= cs[0] < cs[1] <= response[1]
            and plot[0] <= baseline[0] and plot[1] >= response[1]
            and math.isclose(baseline[1] - baseline[0], response[1] - response[0])):
        raise AnalysisConfigError(
            "bistability.puff requires equal-duration ordered baseline/response "
            "windows, a CS window within response, and a covering plot window"
        )
    onset_guard = float(puff.get("onset_guard_ms", 0.0))
    if not (math.isfinite(onset_guard) and 0 <= onset_guard < response[1] - response[0]
            and response[0] + onset_guard < cs[1]):
        raise AnalysisConfigError(
            "bistability.puff.onset_guard_ms must leave a nonempty response and CS window"
        )
    if not math.isfinite(float(puff["plot_bin_ms"])) or float(puff["plot_bin_ms"]) <= 0:
        raise AnalysisConfigError("bistability.puff.plot_bin_ms must be positive")


def validate_settings(settings: Mapping[str, Any]) -> None:
    for key in ("analysis_initial_blank_ms", "analysis_final_blank_ms"):
        value = float(settings.get("data", {}).get(key, 0.0))
        if not math.isfinite(value) or value < 0:
            raise AnalysisConfigError(f"data.{key} must be finite and nonnegative")
    if "bistability" in settings:
        # Compatibility for explicit caller overrides; no bistability YAML defaults.
        validate_bistability_settings(settings['bistability'])
    if 'ccg_null' in settings:
        cfg = settings['ccg_null']
        if cfg['spike_method'] not in {'interval_jitter', 'circular_shift', 'trial_shuffle'}:
            raise AnalysisConfigError('Unknown ccg_null.spike_method')
        if cfg['vm_method'] not in {'trial_shuffle', 'none'}:
            raise AnalysisConfigError('ccg_null.vm_method must be trial_shuffle or none')
        for key in ('ss_interval_ms', 'cs_interval_ms', 'n_surrogates'):
            value = _positive(settings, f'ccg_null.{key}')
            if not float('-inf') < value < float('inf'):
                raise AnalysisConfigError(f'ccg_null.{key} must be finite')
        if int(cfg['n_surrogates']) != cfg['n_surrogates'] or cfg['n_surrogates'] < 2:
            raise AnalysisConfigError('ccg_null.n_surrogates must be an integer >=2')
    if "vm_microzone_benchmark" in settings:
        benchmark = settings["vm_microzone_benchmark"]
        _positive(settings, "vm_microzone_benchmark.min_cs_rate_hz")
        for name in (
            "peth_step_ms", "screen_bootstraps", "refine_bootstraps",
            "final_bootstraps", "screen_shift_null_draws",
            "final_shift_null_draws", "shortlist_size", "top_method_count",
            "spatial_permutations",
        ):
            _positive(settings, f"vm_microzone_benchmark.{name}")
        for index, band in enumerate(benchmark["frequency_bands_hz"]):
            values = tuple(map(float, band))
            if len(values) != 2 or values[0] <= 0 or values[0] >= values[1]:
                raise AnalysisConfigError(
                    f"vm_microzone_benchmark.frequency_bands_hz[{index}] must be "
                    "an increasing positive [low, high] pair"
                )
        shared_band = [
            float(settings["subthreshold"]["highpass_cutoff_hz"]),
            float(settings["subthreshold"]["lowpass_cutoff_hz"]),
        ]
        configured_bands = [list(map(float, band)) for band in benchmark["frequency_bands_hz"]]
        if configured_bands != [shared_band]:
            raise AnalysisConfigError(
                "vm_microzone_benchmark.frequency_bands_hz must contain only the shared "
                f"subthreshold band {shared_band}"
            )
        for index, window in enumerate(benchmark["puff_mask_windows_ms"]):
            values = tuple(map(float, window))
            if len(values) != 2 or values[0] >= values[1]:
                raise AnalysisConfigError(
                    f"vm_microzone_benchmark.puff_mask_windows_ms[{index}] must be increasing"
                )
        allowed_transforms = {"null_excess", "positive_r", "population_residual"}
        unknown = set(map(str, benchmark["baseline_transforms"])) - allowed_transforms
        if unknown:
            raise AnalysisConfigError(
                f"Unknown vm_microzone_benchmark baseline transforms: {sorted(unknown)}"
            )
        allowed_metrics = {"pearson", "spearman"}
        unknown = set(map(str, benchmark["baseline_metrics"])) - allowed_metrics
        if unknown or not benchmark["baseline_metrics"]:
            raise AnalysisConfigError(
                "vm_microzone_benchmark.baseline_metrics must contain only pearson/spearman"
            )
        allowed_peth_metrics = {"pearson", "spearman", "cosine", "correlation"}
        unknown = {
            str(spec["metric"]) for spec in benchmark["peth_variants"]
        } - allowed_peth_metrics
        if unknown:
            raise AnalysisConfigError(
                f"Unknown vm_microzone_benchmark PETH metrics: {sorted(unknown)}"
            )

    if "microzone" in settings:
        microzone = settings["microzone"]
        exports = microzone.get("exports", {})
        if not isinstance(exports.get("save_standard_figures_on_run", True), bool):
            raise AnalysisConfigError("microzone.exports.save_standard_figures_on_run must be boolean")
        comparison_folder = Path(str(exports.get("cs_comparison_subfolder", "05_CS_method_comparison")))
        if comparison_folder.is_absolute() or ".." in comparison_folder.parts or str(comparison_folder) == ".":
            raise AnalysisConfigError("microzone.exports.cs_comparison_subfolder must be a relative child folder")
        allowed_methods = {"combined", "puff_ignorant", "puff_masked", "baseline_only"}
        if microzone['cs'].get('primary_model','configured') not in {'configured','combined_spectral','baseline_spectral','baseline_ward'}:
            raise AnalysisConfigError('microzone.cs.primary_model must be combined_spectral, baseline_spectral, baseline_ward or configured')
        for signal in ("cs", "vm"):
            method = str(microzone[signal]["method"]).lower()
            if method not in allowed_methods:
                raise AnalysisConfigError(
                    f"microzone.{signal}.method must be combined, puff_ignorant, "
                    f"puff_masked or baseline_only; received {method!r}"
                )
        _positive(settings, "microzone.min_cs_rate_hz")
        if microzone.get('min_cs_snr_mean') is not None:
            value=float(microzone['min_cs_snr_mean'])
            if not math.isfinite(value) or value<=0:
                raise AnalysisConfigError('microzone.min_cs_snr_mean must be positive and finite')
        _positive(settings, "microzone.cs.sttc_dt_ms")
        _positive(settings, "microzone.cs.peth_bin_ms")
        _positive(settings, "microzone.vm.peth_step_ms")
        _positive(settings, "microzone.clustering.bootstrap_replicates")
        _positive(settings, "microzone.clustering.shift_null_draws")
        _positive(settings, "microzone.spatial.spatial_permutations")
        for signal in ("cs", "vm"):
            mask = tuple(map(float, microzone[signal]["puff_mask_window_ms"]))
            baseline = tuple(map(float, microzone[signal]["peth_baseline_ms"]))
            response = tuple(map(float, microzone[signal]["peth_response_ms"]))
            if len(mask) != 2 or mask[0] >= mask[1]:
                raise AnalysisConfigError(
                    f"microzone.{signal}.puff_mask_window_ms must be increasing"
                )
            if len(baseline) != 2 or baseline[0] >= baseline[1]:
                raise AnalysisConfigError(
                    f"microzone.{signal}.peth_baseline_ms must be increasing"
                )
            if len(response) != 2 or response[0] >= response[1]:
                raise AnalysisConfigError(
                    f"microzone.{signal}.peth_response_ms must be increasing"
                )
        parallel=microzone["cs"].get("parallel",{})
        if parallel.get("enabled",False):
            if parallel.get("primary")!="baseline":
                raise AnalysisConfigError("microzone.cs.parallel.primary must be baseline")
            if parallel.get("baseline_scope") not in {"puff_masked","puff_ignorant"}:
                raise AnalysisConfigError("microzone.cs.parallel.baseline_scope must be puff_masked or puff_ignorant")
            if parallel.get("eventless_baseline") not in {"whole_recording","error"}:
                raise AnalysisConfigError("microzone.cs.parallel.eventless_baseline must be whole_recording or error")
            if parallel.get("algorithm") not in {"ward","kmeans"}:
                raise AnalysisConfigError("microzone.cs.parallel.algorithm must be ward or kmeans")
            count=parallel.get("clusters")
            if count!="auto" and (isinstance(count,bool) or not isinstance(count,int) or count<2):
                raise AnalysisConfigError("microzone.cs.parallel.clusters must be auto or an integer >=2")
            dimension=parallel.get("dimensions")
            if dimension not in {"full","variance90"} and (isinstance(dimension,bool) or not isinstance(dimension,int) or dimension<1):
                raise AnalysisConfigError("microzone.cs.parallel.dimensions must be full, variance90 or a positive integer")
            weight=float(parallel["combined_baseline_weight"])
            if not math.isfinite(weight) or not 0<weight<1:
                raise AnalysisConfigError("microzone.cs.parallel.combined_baseline_weight must be between 0 and 1")
            for field in ("disjoint_splits","functional_check_permutations"):
                value=parallel[field]
                if isinstance(value,bool) or not isinstance(value,int) or value<1:
                    raise AnalysisConfigError(f"microzone.cs.parallel.{field} must be a positive integer")
            for field in ("disjoint_ari_min","heldout_q_max","minimum_valid_fraction"):
                value=float(parallel[field])
                if not math.isfinite(value) or not 0<value<=1:
                    raise AnalysisConfigError(f"microzone.cs.parallel.{field} must be in (0,1]")
            cs=microzone["cs"];mask=cs["puff_mask_window_ms"];response=cs["peth_response_ms"]
            if float(cs["peth_baseline_ms"][1])>0:
                raise AnalysisConfigError("CS PETH baseline must end no later than puff onset")
            if mask[0]>response[0] or mask[1]<response[1] or response[0]<0:
                raise AnalysisConfigError("CS baseline mask must cover the complete puff response window")
            ratio=(float(response[1])-float(response[0]))/float(cs["peth_bin_ms"])
            if ratio<3 or not math.isclose(ratio,round(ratio)):
                raise AnalysisConfigError("CS puff response requires >=3 complete equal-width PETH bins")
        if not 0 < float(microzone["spatial"]["cs_edge_top_fraction"]) <= 1:
            raise AnalysisConfigError(
                "microzone.spatial.cs_edge_top_fraction must be in (0, 1]"
            )
        alpha=float(microzone['spatial'].get('region_alpha',.18))
        if not math.isfinite(alpha) or not 0<=alpha<=1:
            raise AnalysisConfigError('microzone.spatial.region_alpha must be in [0, 1]')
        radius=microzone['spatial'].get('region_radius_um')
        if radius is not None and (not math.isfinite(float(radius)) or float(radius)<=0):
            raise AnalysisConfigError('microzone.spatial.region_radius_um must be positive or None (automatic)')

    metric = str(settings["synchrony"]["metric"]).lower()
    if metric not in {"sttc", "pearson"}:
        raise AnalysisConfigError("synchrony.metric must be 'sttc' or 'pearson'")

    for spike_type in ("ss", "cs"):
        for name in (
            "sttc_dt_ms",
            "pearson_bin_ms",
            "acg_bin_ms",
            "acg_window_ms",
            "ccg_bin_ms",
            "ccg_window_ms",
        ):
            _positive(settings, f"synchrony.{spike_type}.{name}")

        pearson_bin = float(settings["synchrony"][spike_type]["pearson_bin_ms"])
        sttc_dt = float(settings["synchrony"][spike_type]["sttc_dt_ms"])
        if abs(pearson_bin - sttc_dt) > 1e-9:
            raise AnalysisConfigError(
                f"synchrony.{spike_type}.pearson_bin_ms must match sttc_dt_ms "
                "under the repository-wide timing rule"
            )

    rate_metric = str(settings["ss_rate_correlation"]["method"]).lower()
    if rate_metric != "spearman":
        raise AnalysisConfigError(
            "ss_rate_correlation.method must be 'spearman' for SS-rate co-modulation"
        )
    _positive(settings, "ss_rate_correlation.bin_ms")
    _positive(settings, "ss_rate_correlation.n_null_shuffles")
    _positive(settings, "ss_rate_correlation.minimum_shift_ms")

    analysis_window = tuple(map(float, settings["events"]["analysis_window_ms"]))
    plot_window = tuple(map(float, settings["events"]["plot_window_ms"]))
    if analysis_window != plot_window:
        raise AnalysisConfigError(
            "events.analysis_window_ms and events.plot_window_ms must match"
        )
    if len(analysis_window) != 2 or analysis_window[0] >= analysis_window[1]:
        raise AnalysisConfigError("event windows must be increasing [start, end] pairs")
    for event_type, event_cfg in (
        ("air_puff", settings["events"]),
        ("locomotion", settings["events"]["locomotion"]),
    ):
        for key in ("per_trial_synchrony_null", "compute_ccg_null_curves"):
            if not isinstance(event_cfg.get(key, False), bool):
                raise AnalysisConfigError(f"events.{event_type}.{key} must be true or false")
        pooled_draws = event_cfg.get(
            "pooled_ccg_n_null_shuffles", settings["significance"]["n_null_shuffles"]
        )
        if isinstance(pooled_draws, bool) or not isinstance(pooled_draws, int) or pooled_draws < 1:
            raise AnalysisConfigError(
                f"events.{event_type}.pooled_ccg_n_null_shuffles must be a positive integer"
            )
        event_analysis = tuple(map(float, event_cfg["analysis_window_ms"]))
        event_plot = tuple(map(float, event_cfg["plot_window_ms"]))
        if event_analysis != event_plot:
            raise AnalysisConfigError(
                f"events.{event_type} analysis_window_ms and plot_window_ms must match"
            )
        for spike_type in ("ss", "cs"):
            _positive(settings, f"events.{spike_type}.peth_bin_ms" if event_type == "air_puff" else f"events.locomotion.{spike_type}.peth_bin_ms")
            _nonnegative(settings, f"events.{spike_type}.peth_smoothing_ms" if event_type == "air_puff" else f"events.locomotion.{spike_type}.peth_smoothing_ms")
        vm_prefix = "events.vm" if event_type == "air_puff" else "events.locomotion.vm"
        _positive(settings, f"{vm_prefix}.peth_step_ms")
        _nonnegative(settings, f"{vm_prefix}.peth_smoothing_ms")
        vm_baseline = tuple(map(float, event_cfg["vm"]["baseline_ms"]))
        if len(vm_baseline) != 2 or vm_baseline[0] >= vm_baseline[1]:
            raise AnalysisConfigError(
                f"events.{event_type}.vm.baseline_ms must be an increasing [start, end] pair"
            )
        for name in ("correlation_baseline_ms", "correlation_response_ms"):
            window = tuple(map(float, event_cfg["vm"][name]))
            if len(window) != 2 or window[0] >= window[1]:
                raise AnalysisConfigError(
                    f"events.{event_type}.vm.{name} must be an increasing [start, end] pair"
                )

    _positive(settings, "subthreshold.highpass_cutoff_hz")
    _positive(settings, "subthreshold.highpass_order")
    _positive(settings, "subthreshold.lowpass_cutoff_hz")
    _positive(settings, "subthreshold.lowpass_order")
    _positive(settings, "subthreshold.filter_padding_ms")
    _positive(settings, "subthreshold.downsample_target_hz")
    _positive(settings, "subthreshold.n_null_shuffles")
    _positive(settings, "subthreshold.minimum_shift_ms")
    metrics = [str(value).lower() for value in settings["subthreshold"]["whole_recording_metrics"]]
    if metrics != ["pearson", "spearman"]:
        raise AnalysisConfigError(
            "subthreshold.whole_recording_metrics must be [pearson, spearman]"
        )
    if (
        bool(settings["subthreshold"]["downsample_enabled"])
        and float(settings["subthreshold"]["downsample_target_hz"])
        <= 2.0 * float(settings["subthreshold"]["lowpass_cutoff_hz"])
    ):
        raise AnalysisConfigError(
            "subthreshold.downsample_target_hz must exceed twice the low-pass cutoff"
        )

    report = str(settings["significance"]["report"]).lower()
    if report not in {"p", "q"}:
        raise AnalysisConfigError("significance.report must be 'p' or 'q'")
    tail = str(settings["significance"]["tail"]).lower()
    if tail not in {"two-sided", "right", "left"}:
        raise AnalysisConfigError("significance.tail must be two-sided, right, or left")
    _positive(settings, "significance.display_significant_digits")

    folders = settings["data"].get("experiment_folders", [])
    if isinstance(folders, (str, os.PathLike)):
        folders = [folders]
    if not isinstance(folders, (list, tuple)):
        raise AnalysisConfigError("data.experiment_folders must be a list")
    if not bool(settings["data"].get("pool_sessions_within_experiment", True)):
        raise AnalysisConfigError(
            "data.pool_sessions_within_experiment must remain true because sessions "
            "under one experiment folder are repeated recordings of the same cells"
        )


def load_settings(
    path: str | os.PathLike[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load YAML settings, apply optional nested overrides, and validate invariants."""
    settings_path = Path(path or os.environ.get("SPIKE_ANALYSIS_SETTINGS", DEFAULT_SETTINGS_PATH))
    if not settings_path.exists():
        raise FileNotFoundError(f"Analysis settings not found: {settings_path}")
    with settings_path.open("r", encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    if overrides:
        settings = _merge(settings, overrides)
    settings["_settings_path"] = str(settings_path.resolve())
    validate_settings(settings)
    return settings


def resolve_data_folders(settings: Mapping[str, Any]) -> list[Path]:
    """Resolve configured folders, with an environment override for portable runs."""
    env_value = '' if settings.get('_input_source') == 'notebook-local' else os.environ.get("ANALYSIS_DATA_FOLDERS", "").strip()
    raw = env_value.split(os.pathsep) if env_value else settings["data"].get("experiment_folders", [])
    if isinstance(raw, (str, os.PathLike)):
        raw = [raw]
    folders = [normalize_experiment_folder(item,settings.get('_notebook_dir')) for item in raw]
    if not folders:
        raise AnalysisConfigError("No experiment folders were resolved; select DATA_FOLDERS in the notebook")
    return folders


def resolve_named_data_folders(settings: Mapping[str, Any]) -> dict[str, str]:
    """Name caller-provided experiment folders without pooling cell identities.

    Microzone notebooks compose this list from their local settings. Integrated
    syn analysis supplies its input list from the notebook.
    """
    folders = resolve_data_folders(settings)
    output: dict[str, str] = {}
    for index, folder in enumerate(folders, 1):
        base = re.sub(r"[^A-Za-z0-9]+", "_", folder.name).strip("_") or f"experiment_{index}"
        parent = re.sub(r"[^A-Za-z0-9]+", "_", folder.parent.name).strip("_")
        # Folder basenames such as ``microzone`` recur frequently.  Including
        # the recording directory keeps tables and output filenames readable.
        label = f"{parent}_{base}" if parent else base
        suffix = 2
        candidate = label
        while candidate in output:
            candidate = f"{label}_{suffix}"
            suffix += 1
        output[candidate] = str(folder)
    return output
