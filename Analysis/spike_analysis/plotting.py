"""Consistent publication-oriented plotting and export helpers."""

from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import seaborn as sns
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import uniform_filter1d


def plot_event_peth_heatmap(time_ms, trials_by_cell, settings, signal, event_type="air_puff"):
    """Plot trial-averaged cells; return row identities and their sort values."""
    import pandas as pd
    from scipy.ndimage import gaussian_filter1d
    from .events import event_config

    cfg = event_config(settings, event_type)
    style = settings["plotting"]["event_peth"]
    time = np.asarray(time_ms, dtype=float)
    keys, means, counts = [], [], []
    for key, trials in trials_by_cell.items():
        trials = np.asarray(trials, dtype=float)
        if not trials.size or not np.isfinite(trials).any():
            continue
        keys.append(key)
        means.append(np.nanmean(trials, axis=0))
        counts.append(len(trials))
    if not means:
        raise ValueError("No valid cell trials available for event PETH")
    data = np.asarray(means)
    sigma = float(cfg[signal]["peth_smoothing_ms"]) / float(np.median(np.diff(time)))
    if sigma > 0:
        data = gaussian_filter1d(data, sigma, axis=1)
    if signal == "cs":
        start, stop = cfg["cs"]["response_ms"]
        response = (time >= start) & (time <= stop)
        score = np.nanmean(data[:, response], axis=1)
        order = np.argsort(-np.nan_to_num(score, nan=-np.inf), kind="stable")
        ylabel, colorlabel = "Cells sorted by CS response", "CS rate (Hz)"
        cmap, vmin, vmax, linecolor = style["cs_cmap"], 0, None, "white"
    elif signal == "vm":
        response = time >= 0
        post = np.where(np.isfinite(data[:, response]), data[:, response], -np.inf)
        peak = np.argmax(post, axis=1)
        score = np.where(np.max(post, axis=1) > 0, time[response][peak], np.inf)
        order = np.argsort(score, kind="stable")
        ylabel = "Cells sorted by Vm delay"
        colorlabel = ("Inverted raw baseline SD" if cfg["vm"]["display_inverted"]
                      else "Raw baseline SD")
        cmap, vmin, vmax, linecolor = style["vm_cmap"], -style["vm_limit_sd"], style["vm_limit_sd"], "black"
    else:
        raise ValueError("signal must be cs or vm")
    fig, ax = plt.subplots(figsize=(style["width_in"], style["height_in"]), layout="constrained")
    step = float(np.median(np.diff(time)))
    image = ax.imshow(data[order], aspect="auto", interpolation="nearest", cmap=cmap,
                      vmin=vmin, vmax=vmax,
                      extent=(time[0] - step/2, time[-1] + step/2, len(keys) + .5, .5))
    ax.set_xlim(*cfg["plot_window_ms"])
    ax.axvline(0, color=linecolor, linestyle="--", linewidth=1.4)
    event_label = "Puff-evoked" if event_type == "air_puff" else "Locomotion onset"
    ax.set_title(f"{event_label} {'CS' if signal == 'cs' else 'Vm'} PETH")
    ax.set_xlabel(f"Time from {'air puff' if event_type == 'air_puff' else 'locomotion onset'} (ms)")
    ax.set_ylabel(ylabel)
    ax.set_yticks([])
    style_xy_axes(ax)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=.12)
    fig.colorbar(image, cax=cax, label=colorlabel)
    rows = pd.DataFrame([{
        "row": row + 1, "experiment_folder": keys[index][0],
        "experiment": keys[index][1], "cell": keys[index][2],
        "n_trials": counts[index], "sort_value": score[index],
    } for row, index in enumerate(order)])
    return fig, ax, rows


def rolling_average_for_display(values: Any, fs: float, window_ms: float = 0.0, *,
                                window_frames: int | None = None) -> np.ndarray:
    """Return a centered display-only mean without changing the source array.

    Frame mode uses exactly the requested sample count (0 disables averaging).
    Legacy millisecond mode uses the nearest odd sample count;
    reflected edges avoid zero-padding artifacts. Average the retained recording
    before selecting a viewer viewport, so panning does not change the mean.
    Missing samples remain missing and are omitted from neighboring averages.
    This helper must not supply state detection, fits, or summary statistics.
    """
    source = np.asarray(values, dtype=float)
    if source.ndim != 1 or not np.isfinite(fs) or fs <= 0:
        raise ValueError('Display averaging requires a 1D trace and positive sample rate')
    if not np.isfinite(window_ms) or window_ms < 0:
        raise ValueError('Display average window must be finite and nonnegative')
    if window_frames is not None:
        if not np.isfinite(window_frames) or window_frames < 0 or int(window_frames) != window_frames:
            raise ValueError('Display average frames must be a nonnegative integer')
        if not len(source) or window_frames == 0:
            return source.copy()
        size = min(int(window_frames), len(source))
    else:
        if not len(source) or window_ms == 0:
            return source.copy()
        size = max(1, int(round(window_ms * fs / 1000.0)))
        if size % 2 == 0:
            size += 1
        size = min(size, len(source) if len(source) % 2 else max(1, len(source)-1))
    valid = np.isfinite(source)
    numerator = uniform_filter1d(np.where(valid, source, 0.0), size=size, mode='reflect')
    denominator = uniform_filter1d(valid.astype(float), size=size, mode='reflect')
    result = np.full(source.shape, np.nan)
    np.divide(numerator, denominator, out=result, where=valid & (denominator > 0))
    return result


def apply_plot_style(settings: Mapping[str, Any]) -> None:
    plot = settings["plotting"]
    sizes = plot["font_sizes"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [str(plot["font_family"]), "DejaVu Sans"],
            "font.size": float(sizes["label"]),
            "axes.titlesize": float(sizes["subtitle"]),
            "figure.titlesize": float(sizes["title"]),
            "axes.labelsize": float(sizes["label"]),
            "xtick.labelsize": float(sizes["note"]),
            "ytick.labelsize": float(sizes["note"]),
            "legend.fontsize": float(sizes["note"]),
            "axes.spines.top": bool(plot["show_top_spine"]),
            "axes.spines.right": bool(plot["show_right_spine"]),
            "axes.grid": bool(plot["grid"]),
            "figure.dpi": int(plot["figure_dpi"]),
            "svg.fonttype": "none" if bool(plot["svg_editable_text"]) else "path",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": float(plot["major_tick_length"]),
            "ytick.major.size": float(plot["major_tick_length"]),
            "xtick.minor.size": float(plot["minor_tick_length"]),
            "ytick.minor.size": float(plot["minor_tick_length"]),
            "axes.linewidth": float(plot["axis_line_width"]),
            "axes.titlepad": 8.0,
            "axes.labelpad": 5.0,
        }
    )
    sns.set_style("white")


def style_xy_axes(ax: plt.Axes, minor: bool = False) -> plt.Axes:
    ax.tick_params(axis="both", which="major", direction="out", bottom=True, left=True)
    if minor:
        ax.minorticks_on()
        ax.tick_params(axis="both", which="minor", direction="out", bottom=True, left=True)
    return ax


def plot_state_spike_raster(
    time_ms: Any,
    state_labels: Any,
    ss_times_ms: Any,
    cs_times_ms: Any = (),
    *,
    start_ms: float,
    row_duration_ms: float = 1000.0,
    n_rows: int = 20,
    show_up: bool = False,
    show_cs: bool = False,
    title: str = "Decoded states and spike raster",
    figure_width_in: float = 12.0,
) -> tuple[plt.Figure, plt.Axes, list[dict[str, Any]]]:
    """Draw consecutive equal-duration rows without joining across row edges.

    Each row uses relative time on X and absolute session time in its Y label.
    Red marks down-state intervals as in the paper-style reference; when up
    lines are hidden, gaps in that red line represent decoded up state.
    """
    t = np.asarray(time_ms, dtype=float).reshape(-1)
    labels = np.asarray(state_labels).reshape(-1)
    if (t.size < 2 or labels.shape != t.shape or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or not np.isin(labels, (0, 1)).all()):
        raise ValueError("State raster requires increasing times and matching binary labels")
    start_ms, row_duration_ms = float(start_ms), float(row_duration_ms)
    if (not np.isfinite([start_ms, row_duration_ms]).all() or row_duration_ms <= 0
            or int(n_rows) != n_rows or n_rows < 1):
        raise ValueError("Raster start, row duration, and row count must be valid")
    n_rows = int(n_rows)
    if not np.isfinite(figure_width_in) or figure_width_in <= 0:
        raise ValueError('Raster figure width must be positive')
    recording_stop = float(t[-1] + np.median(np.diff(t)))
    if start_ms < t[0] - 1e-6 or start_ms + n_rows * row_duration_ms > recording_stop + 1e-6:
        raise ValueError("Selected raster rows extend outside the analyzed recording")

    def finite_spikes(values: Any) -> np.ndarray:
        events = np.asarray(values, dtype=float).reshape(-1)
        return np.sort(events[np.isfinite(events)])

    ss, cs = finite_spikes(ss_times_ms), finite_spikes(cs_times_ms)
    cuts = np.r_[0, np.flatnonzero(np.diff(labels) != 0) + 1, len(labels)]
    run_starts = t[cuts[:-1]]
    run_stops = np.r_[t[cuts[1:-1]], recording_stop]
    run_labels = labels[cuts[:-1]].astype(int)

    fig, ax = plt.subplots(figsize=(figure_width_in, max(3.5, 1.8 + .33 * n_rows)))
    rows: list[dict[str, Any]] = []
    for row_index in range(n_rows):
        left_ms = start_ms + row_index * row_duration_ms
        right_ms = left_ms + row_duration_ms
        row = {"start_ms": left_ms, "stop_ms": right_ms,
               "down_intervals_s": [], "up_intervals_s": [],
               "ss_times_s": [], "cs_times_s": []}
        for run_start, run_stop, label in zip(run_starts, run_stops, run_labels):
            overlap_start = max(left_ms, float(run_start))
            overlap_stop = min(right_ms, float(run_stop))
            if overlap_stop <= overlap_start:
                continue
            interval = ((overlap_start - left_ms) / 1000.0,
                        (overlap_stop - left_ms) / 1000.0)
            key = "up_intervals_s" if label == 1 else "down_intervals_s"
            row[key].append(interval)
            if label == 0 or show_up:
                ax.hlines(row_index + .31, *interval,
                          colors="#4C78A8" if label == 1 else "#E45756",
                          linewidth=2.2, zorder=2)
        s0, s1 = np.searchsorted(ss, [left_ms, right_ms], side="left")
        ss_relative = (ss[s0:s1] - left_ms) / 1000.0
        row["ss_times_s"] = ss_relative.tolist()
        if len(ss_relative):
            ax.vlines(ss_relative, row_index - .17, row_index + .17,
                      color="#161616", linewidth=.7, zorder=3)
        c0, c1 = np.searchsorted(cs, [left_ms, right_ms], side="left")
        cs_relative = (cs[c0:c1] - left_ms) / 1000.0
        row["cs_times_s"] = cs_relative.tolist()
        if show_cs and len(cs_relative):
            ax.vlines(cs_relative, row_index - .43, row_index - .21,
                      color="#7F3C8D", linewidth=1.5, zorder=4)
        rows.append(row)

    ax.set_xlim(0, row_duration_ms / 1000.0)
    ax.set_ylim(n_rows - .43, -.62)
    ax.set_yticks(np.arange(n_rows), [f"{row['start_ms']/1000:.3f}" for row in rows])
    ax.set_xlabel("Time within row (s)")
    ax.set_ylabel("Row start in session (s)")
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    style_xy_axes(ax)
    handles = [Line2D([], [], color="#161616", linestyle="none", marker="|", ms=10, label="Simple spikes"),
               Line2D([], [], color="#E45756", lw=2.2, label="Down state")]
    if show_up:
        handles.append(Line2D([], [], color="#4C78A8", lw=2.2, label="Up state"))
    if show_cs:
        handles.append(Line2D([], [], color="#7F3C8D", linestyle="none", marker="|", ms=10, label="Complex spikes"))
    wrapped_title = "\n".join(textwrap.fill(line, width=max(30, int(100 * figure_width_in / 12)), break_long_words=False)
                              for line in title.splitlines())
    title_extra = .24 * wrapped_title.count("\n")
    legend_columns = min(len(handles), max(1, int(figure_width_in / 3)))
    legend_extra = .24 * (int(np.ceil(len(handles) / legend_columns)) - 1)
    fig.set_figheight(float(fig.get_figheight()) + title_extra + legend_extra + .25)
    height = float(fig.get_figheight())
    fig.suptitle(wrapped_title, y=1.0 - .07 / height, fontsize=14)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.0 - (.42 + title_extra) / height),
               ncol=legend_columns, frameon=False, fontsize=10)
    if not show_up:
        fig.text(.5, 1.0 - (.82 + title_extra + legend_extra) / height, "Gaps in the red state line indicate decoded up state",
                 ha="center", va="center", fontsize=9.5)
    fig.subplots_adjust(left=.13, right=.98, bottom=.75 / height,
                        top=1.0 - (1.08 + title_extra + legend_extra) / height)
    return fig, ax, rows


def plot_grouped_effect_forest(
    rows: Sequence[Mapping[str, Any]],
    outcome_groups: Sequence[tuple[str, str]],
    model_order: Sequence[str],
    model_labels: Mapping[str, str],
    model_colors: Mapping[str, str],
    title: str,
    subtitle: str,
    footnote: str = "",
    x_label: str = "Standalone standardized slope (β)",
) -> tuple[plt.Figure, plt.Axes]:
    """Draw a grouped coefficient forest with separate outcome/predictor gutters.

    ``rows`` contain outcome/model keys, estimate, CI limits, an annotation,
    and optional leave-one-experiment-out refit coefficients. Group labels are
    deliberately outside the numerical axis so long labels cannot crowd CIs.
    """
    if not outcome_groups or not model_order:
        raise ValueError("At least one outcome group and model are required")
    row_lookup = {(row["outcome"], row["model"]): row for row in rows}
    height = (3.0 + 0.38 * len(model_order)) if len(outcome_groups) == 1 else 8.6
    fig = plt.figure(figsize=(9.7, height))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.25, 2.0, 5.45),
        left=0.025, right=0.985, top=0.855,
        bottom=0.20 if len(outcome_groups)==1 else 0.115, wspace=0.015,
    )
    group_ax, label_ax, ax = (fig.add_subplot(grid[0, index]) for index in range(3))
    positions = []
    ci_values = [0.0]
    influence_rows = []
    model_count = len(model_order)
    for group_index, (outcome_key, outcome_label) in enumerate(outcome_groups):
        start = group_index * (model_count + 1)
        end = start + model_count - 1
        group_ax.text(0.85, (start + end) / 2, outcome_label, ha="right",
                      va="center", fontsize=11, fontweight="bold")
        group_ax.plot([0.97, 0.97], [start - 0.30, end + 0.30],
                      color="#222222", lw=2.4, solid_capstyle="butt")
        for model_index, model_key in enumerate(model_order):
            y_position = start + model_index
            positions.append(y_position)
            label_ax.text(0.98, y_position, model_labels[model_key],
                          ha="right", va="center", fontsize=10)
            row = row_lookup.get((outcome_key, model_key))
            if row is None:
                continue
            estimate = float(row.get("estimate", np.nan))
            if not np.isfinite(estimate):
                continue
            color = model_colors[model_key]
            refits = np.asarray(row.get("refits", ()), dtype=float).reshape(-1)
            refits = refits[np.isfinite(refits)]
            if refits.size:
                influence_rows.append((y_position, color, refits))
                ax.scatter(refits, y_position + np.linspace(-0.13, 0.13, refits.size),
                           s=17, color=color, alpha=0.27, edgecolor="none", zorder=1)
            ci_low = float(row.get("ci_low", np.nan))
            ci_high = float(row.get("ci_high", np.nan))
            if np.isfinite(ci_low) and np.isfinite(ci_high):
                ax.errorbar(
                    estimate, y_position,
                    xerr=np.array([[max(0.0, estimate - ci_low)],
                                   [max(0.0, ci_high - estimate)]]),
                    fmt="o", ms=7, color=color, ecolor=color, elinewidth=2,
                    capsize=3, markeredgecolor="white", markeredgewidth=0.7,
                    zorder=3,
                )
                ci_values.extend((ci_low, ci_high))
            else:
                ax.plot(estimate, y_position, "o", ms=7, color=color,
                        markeredgecolor="white", markeredgewidth=0.7, zorder=3)
                ci_values.append(estimate)
            annotation = str(row.get("annotation", ""))
            if annotation:
                ax.text(estimate, y_position - 0.26, annotation,
                        ha="center", va="bottom", fontsize=7.7, color="black")

    last_y = (len(outcome_groups) - 1) * (model_count + 1) + model_count - 1
    for gutter in (group_ax, label_ax, ax):
        gutter.set_ylim(last_y + 0.55, -0.55)
    for gutter in (group_ax, label_ax):
        gutter.set_xlim(0, 1)
        gutter.set_axis_off()
    ax.axvline(0, color="#777777", lw=1.1, ls="--", zorder=0)
    ax.set_yticks(positions)
    ax.set_yticklabels([""] * len(positions))
    ax.tick_params(axis="y", which="major", left=True, length=4, width=1.0)
    style_xy_axes(ax)
    finite_ci = np.asarray(ci_values, dtype=float)
    span = max(float(np.ptp(finite_ci)), 0.2)
    ax.set_xlim(float(np.min(finite_ci) - 0.12 * span),
                float(np.max(finite_ci) + 0.12 * span))
    # Preserve a readable coefficient scale without silently losing unstable
    # deletion refits: mark off-scale extremes explicitly at the axis edges.
    left, right = ax.get_xlim()
    edge_note = False
    for y_position, color, refits in influence_rows:
        for outside, boundary, marker, alignment in (
            (refits[refits < left], left, '<', 'left'),
            (refits[refits > right], right, '>', 'right'),
        ):
            if outside.size:
                edge_note = True
                location = boundary + (0.02 if alignment == 'left' else -0.02)*(right-left)
                extreme = outside.min() if alignment == 'left' else outside.max()
                ax.scatter(location, y_position, marker=marker, s=38, color=color, zorder=4)
                ax.text(location, y_position+0.22, f'LOEO {extreme:+.2f}', ha=alignment,
                        va='top', fontsize=7.2, color='black')
    if edge_note:
        footnote = (footnote+'\n' if footnote else '')+'Edge triangles: off-scale LOEO refits; extreme values shown.'
    ax.set_xlabel(x_label)
    ax.grid(False)
    sns.despine(ax=ax)
    fig.text(0.5, 0.972, title, ha="center", va="top", fontsize=15,
             fontweight="bold")
    fig.text(0.5, 0.929, subtitle, ha="center", va="top", fontsize=9.2,
             linespacing=1.35)
    if footnote:
        fig.text(0.5, 0.025, footnote, ha="center", va="center", fontsize=8,
                 color="#555555")
    return fig, ax


def format_probability(
    value: float,
    prefix: str,
    floor: float = 1e-5,
    significant_digits: int = 3,
) -> str:
    if not np.isfinite(value):
        return f"{prefix}=NA"
    if value < floor:
        decimals = max(0, int(round(-np.log10(floor))))
        return f"{prefix}<{floor:.{decimals}f}"
    digits = max(1, int(significant_digits))
    exponent = int(np.floor(np.log10(abs(value)))) if value else 0
    decimals = max(0, digits - exponent - 1)
    return f"{prefix}={value:.{decimals}f}"


def significance_stars(value: float) -> str:
    if not np.isfinite(value):
        return ""
    if value < 0.001:
        return "***"
    if value < 0.01:
        return "**"
    if value < 0.05:
        return "*"
    return ""


def experiment_bootstrap_linear_band(
    x: Any,
    y: Any,
    experiments: Any,
    x_grid: Any,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pointwise 95% CI for an OLS trend, resampling complete experiments.

    All pairs from a sampled experiment remain in the same bootstrap block.
    This describes uncertainty in the fitted mean trend, not a prediction
    interval for individual pairs or a CI for Spearman's rho.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    experiments = np.asarray(experiments).reshape(-1)
    x_grid = np.asarray(x_grid, dtype=float).reshape(-1)
    if len(x) != len(y) or len(x) != len(experiments):
        raise ValueError("x, y, and experiments must have equal lengths")
    if int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be positive")
    valid = np.isfinite(x) & np.isfinite(y)
    x, y, experiments = x[valid], y[valid], experiments[valid]
    groups = np.unique(experiments)
    missing = np.full(x_grid.shape, np.nan)
    if len(groups) < 2 or np.ptp(x) <= 1e-12:
        return missing.copy(), missing.copy(), 0

    blocks = [np.flatnonzero(experiments == group) for group in groups]
    predictions = []
    for _ in range(int(n_bootstrap)):
        sampled = rng.integers(len(groups), size=len(groups))
        indices = np.concatenate([blocks[index] for index in sampled])
        if np.ptp(x[indices]) <= 1e-12:
            continue
        slope, intercept = np.polyfit(x[indices], y[indices], deg=1)
        predictions.append(intercept + slope * x_grid)
    if len(predictions) < 20:
        return missing.copy(), missing.copy(), len(predictions)
    low, high = np.percentile(np.asarray(predictions), [2.5, 97.5], axis=0)
    return low, high, len(predictions)


def _annotation_color(value: float, vmin: float, vmax: float, cmap_name: str) -> str:
    if not np.isfinite(value) or vmax <= vmin:
        return "black"
    rgba = plt.get_cmap(cmap_name)(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return "white" if luminance < 0.48 else "black"


def plot_correlation_matrix(
    matrix: Any,
    labels: list[str],
    settings: Mapping[str, Any],
    title: str,
    p_values: Any | None = None,
    q_values: Any | None = None,
    colorbar_label: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    values = np.asarray(matrix, dtype=float).copy()
    np.fill_diagonal(values, np.nan)
    matrix_cfg = settings["colors"]["matrices"]
    plot_cfg = settings["plotting"]
    sig_cfg = settings["significance"]
    sizes = plot_cfg["font_sizes"]
    vmin = float(matrix_cfg["correlation_vmin"])
    vmax = float(matrix_cfg["correlation_vmax"])
    cmap = str(matrix_cfg["correlation"])
    matrix_n = max(1, len(labels))
    value_fontsize = min(float(sizes["matrix_value"]), max(6.0, 84.0 / matrix_n))
    stat_fontsize = min(float(sizes["matrix_stat"]), max(4.5, 60.0 / matrix_n))
    side = max(3.4, 0.55 * len(labels) + 1.7)
    fig, ax = plt.subplots(figsize=(side + 0.55, side))
    sns.heatmap(
        values,
        mask=~np.isfinite(values),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=float(matrix_cfg["correlation_center"]),
        square=True,
        linewidths=0.5,
        linecolor="white",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
    )
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.10)
    colorbar = fig.colorbar(ax.collections[0], cax=cax)
    colorbar.set_label(colorbar_label or "Correlation")

    selected = q_values if str(sig_cfg["report"]).lower() == "q" else p_values
    selected = None if selected is None else np.asarray(selected, dtype=float)
    prefix = str(sig_cfg["report"]).lower()
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if not np.isfinite(value):
                continue
            color = _annotation_color(value, vmin, vmax, cmap)
            ax.text(
                col + 0.5,
                row + 0.24,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=value_fontsize,
                fontweight="bold",
            )
            if selected is not None and bool(sig_cfg["show_on_matrices"]):
                label = format_probability(
                    float(selected[row, col]),
                    prefix,
                    float(sig_cfg["minimum_display_value"]),
                    int(sig_cfg.get("display_significant_digits", 3)),
                )
                ax.text(
                    col + 0.5,
                    row + 0.53,
                    label,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=stat_fontsize,
                )
                stars = significance_stars(float(selected[row, col]))
                if stars:
                    ax.text(
                        col + 0.5,
                        row + 0.81,
                        stars,
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=stat_fontsize,
                        fontweight="bold",
                    )
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    if selected is not None and bool(sig_cfg["show_on_matrices"]):
        fig.text(
            0.5,
            0.025,
            f"{prefix}: * < 0.05, ** < 0.01, *** < 0.001",
            ha="center",
            va="bottom",
            fontsize=float(sizes["matrix_stat"]),
        )
    fig.subplots_adjust(left=0.20, right=0.86, bottom=0.24, top=0.78)
    return fig, ax


def save_figure(fig: plt.Figure, output_dir: str | Path, stem: str, settings: Mapping[str, Any]) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(char if char.isalnum() or char in "-_" else "_" for char in stem).strip("_")
    paths = []
    if bool(settings["plotting"]["save_png"]):
        path = output_dir / f"{safe_stem}.png"
        fig.savefig(path, dpi=int(settings["plotting"]["export_dpi"]), bbox_inches="tight", facecolor="white")
        paths.append(path)
    if bool(settings["plotting"]["save_svg"]):
        path = output_dir / f"{safe_stem}.svg"
        fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
        paths.append(path)
    return paths
