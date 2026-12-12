"""Compact poster layout for the pooled distance and association figures.

Rendering only: callers supply already-computed statistics and refits.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
import numpy as np
from scipy.stats import linregress


DEFAULT_FORMAT = {
    'summary_width_in': 15.5, 'summary_height_in': 7.9,
    'distance_width_in': 15.5, 'distance_height_in': 4.1,
    'forest_width_in': 5.2, 'forest_height_in': 3.2,
    'title_pt': 13., 'subtitle_pt': 10., 'label_pt': 10.,
    'tick_pt': 9., 'significance_pt': 8.5, 'caption_pt': 8.,
    'export_dpi': 300, 'pad_inches': .035, 'transparent': True,
}


def format_settings(config):
    return {**DEFAULT_FORMAT, **config.get('plot_format', {})}


def panel_heading(ax, title, subtitle, style):
    ax.set_title(subtitle, fontsize=style['subtitle_pt'], pad=5., linespacing=1.1)
    ax.annotate(title, (.5, 1.), xycoords='axes fraction',
                xytext=(0, 7.+len(subtitle.splitlines())*style['subtitle_pt']*1.1),
                textcoords='offset points', ha='center', va='bottom',
                fontsize=style['title_pt'], fontweight='bold', annotation_clip=False)


def tidy_axis(ax, style):
    ax.spines[['top', 'right']].set_visible(False)
    for name in ('left', 'bottom'):
        ax.spines[name].set_linewidth(1.05)
    ax.tick_params(axis='both', direction='out', bottom=True, left=True,
                   labelsize=style['tick_pt'], length=3.5, width=.9, pad=2.5)
    ax.xaxis.label.set_size(style['label_pt'])
    ax.yaxis.label.set_size(style['label_pt'])
    ax.grid(False)


def coupling_label(kind, config):
    return (f'Vm Pearson r ({config["vm_band_hz"][0]:g}–{config["vm_band_hz"][1]:g} Hz)'
            if kind == 'vm' else f'{kind.upper()} STTC (Δt={config[f"{kind}_predictor_ms"]:g} ms)')


def draw_distance_panel(ax, pairs, row, kind, config):
    style = format_settings(config)
    label = coupling_label(kind, config)
    color = config.get('outcome_colors', {}).get(kind, {'vm': '#4C72B0', 'cs': '#009E73', 'ss': '#D55E00'}[kind])
    data = pairs[['distance_um', row.measure]].replace([np.inf, -np.inf], np.nan).dropna()
    ax.scatter(data.distance_um, data[row.measure], color=color, s=13,
               alpha=.8, edgecolor='white', linewidth=.3)
    if len(data) >= 3 and data.distance_um.nunique() > 1:
        fit = linregress(data.distance_um, data[row.measure])
        x = np.linspace(data.distance_um.min(), data.distance_um.max(), 100)
        ax.plot(x, fit.intercept+fit.slope*x, color='#222222', lw=1.8)
    has_xy_fallback = (pairs.distance_3d_um.isna() & pairs.distance_um.notna()).any()
    ax.set(xlabel='Physical distance (µm)' if has_xy_fallback else '3D distance (µm)', ylabel=label)
    significance = (f'q={row.q:.4g}' if np.isfinite(row.get('q', np.nan)) else
                    f'unadjusted p={row.p:.4g}' if np.isfinite(row.p) else 'p/q unavailable')
    panel_heading(ax, f'{label} vs physical distance',
                  f'n={row.n_pairs:g} unique pairs / {row.n_experiments:g} experiments\n'
                  f'ρ={row.rho:+.3f}, {significance}', style)
    tidy_axis(ax, style)


def rho_caption(stats):
    parts = []
    for kind, (_, row) in zip(('Vm', 'CS', 'SS'), stats.iterrows()):
        interval = f'[{row.ci_low:+.3f}, {row.ci_high:+.3f}]' if np.isfinite(row.ci_low) else 'unavailable'
        parts.append(f'{kind}: {interval}')
    return 'Spearman ρ, 95% experiment-bootstrap CI — '+ '; '.join(parts)+'.'


def row_colors(kind, models, config):
    base = np.asarray(to_rgb(config.get('outcome_colors', {}).get(kind, {'vm': '#4C72B0', 'cs': '#009E73', 'ss': '#D55E00'}[kind])))
    shades = np.linspace(.32, -.38, len(models)) if len(models) > 1 else [0.]
    return {name: to_hex(base*(1-w)+w if w >= 0 else base*(1+w)) for name, w in zip(models, shades)}


def significance_label(row):
    adjusted = np.isfinite(row.get('q', np.nan))
    value = row.get('q' if adjusted else 'p', np.nan)
    if not np.isfinite(value):
        return 'p/q unavailable'
    stars = '***' if value < .001 else '**' if value < .01 else '*' if value < .05 else 'ns'
    return f'{stars} {"q" if adjusted else "unadjusted p"}={value:.3g}'


def predictor_label(model, config):
    if model == 'CS STTC':
        return f'CS STTC\n({config["cs_predictor_ms"]:g} ms)'
    return (model.replace(' STTC (', ' STTC\n(')
                 .replace('Transverse distance', 'Transverse\ndistance')
                 .replace('Parasagittal distance', 'Parasagittal\ndistance'))


def draw_association_panel(ax, effects, refits, kind, config):
    """Keep the full CI scale; explicitly mark extreme off-scale influence dots."""
    style = format_settings(config)
    models = list(effects.model)
    colors = row_colors(kind, models, config)
    bounds = [0.]
    influence = []
    for y, row in enumerate(effects.to_dict('records')):
        estimate = float(row['estimate'])
        if not np.isfinite(estimate):
            continue
        color = colors[row['model']]
        dots = refits.loc[refits.model == row['model'], 'estimate'].dropna().to_numpy()
        influence.append((y, dots, color))
        ax.scatter(dots, y+np.linspace(-.1, .1, len(dots)), s=7,
                   color=color, alpha=.27, edgecolor='none', zorder=1)
        low, high = row.get('ci_low', np.nan), row.get('ci_high', np.nan)
        if np.isfinite(low) and np.isfinite(high):
            ax.errorbar(estimate, y, xerr=[[max(0., estimate-low)], [max(0., high-estimate)]],
                        fmt='o', ms=4.5, elinewidth=1.7, capsize=2., color=color,
                        markeredgecolor='white', markeredgewidth=.6, zorder=3)
            bounds.extend((low, high))
        else:
            ax.plot(estimate, y, 'o', ms=4.5, color=color)
            bounds.append(estimate)
        ax.annotate(significance_label(row), (estimate, y), xytext=(0, 9),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=style['significance_pt'], color='black')
    span = max(float(np.ptp(bounds)), .2)
    left, right = min(bounds)-.12*span, max(bounds)+.12*span
    ax.set_xlim(left, right)
    for y, dots, color in influence:
        for outside, boundary, marker, alignment in (
            (dots[dots < left], left, '<', 'left'), (dots[dots > right], right, '>', 'right')
        ):
            if len(outside):
                location = boundary+(.018 if alignment == 'left' else -.018)*(right-left)
                extreme = outside.min() if alignment == 'left' else outside.max()
                ax.scatter(location, y, marker=marker, s=20, color=color, zorder=4)
                ax.annotate(f'LOEO {extreme:+.2f}', (location, y), xytext=(0, -9),
                            textcoords='offset points', ha=alignment, va='top', fontsize=6.5)
    ax.set_ylim(len(models)-.45, -.55)
    ax.set_yticks(range(len(models)), [predictor_label(m, config) for m in models])
    ax.axvline(0, color='#777777', lw=1., ls='--', zorder=0)
    ax.set_xlabel('Standalone standardized slope (β)')
    title = 'Associations with Vm correlation' if kind == 'vm' else f'Associations with {kind.upper()} timing'
    panel_heading(ax, title, f'Bars: 95% clustered t CI; q: BH-FDR across {len(effects)} slopes', style)
    tidy_axis(ax, style)


def forest_caption(effects, kind, config):
    interval = 'whole-session' if config.get('main_analysis_window') == 'session' else f'{config["model_window_ms"]/1000:g}-s'
    text = (f'Separate single-predictor regressions on {interval} observations; physiological factors are centered within biological ROI pair, '
            'distances use one eligible outcome mean per pair. Bars are approximate experiment-clustered 95% t confidence intervals; '
            'pale dots are leave-one-experiment-out coefficient refits using fixed all-data scaling. '
            'Edge triangles and labels preserve off-scale refits. Stars use BH-FDR q values across the displayed slopes. '
            'These are associations, without joint adjustment or causal inference.\n')
    if kind == 'vm':
        text += 'Vm outcome: Fisher-z transformed Pearson correlation.\n'
    text += effects[[c for c in ['model', 'n_observations', 'n_pairs', 'n_experiments'] if c in effects]].to_string(index=False)+'\n'
    return text


def make_forest(effects, refits, kind, config):
    style = format_settings(config)
    fig, ax = plt.subplots(figsize=(style['forest_width_in'], style['forest_height_in']), layout='constrained')
    draw_association_panel(ax, effects, refits, kind, config)
    return fig


def make_distance(pairs, stats, config):
    style = format_settings(config)
    fig, axes = plt.subplots(1, 3, figsize=(style['distance_width_in'], style['distance_height_in']), layout='constrained')
    for ax, (_, row), kind in zip(axes, stats.iterrows(), ('vm', 'cs', 'ss')):
        draw_distance_panel(ax, pairs, row, kind, config)
    fig.supxlabel(rho_caption(stats), fontsize=style['caption_pt'])
    return fig


def make_summary(pairs, stats, effects_by_kind, refits_by_kind, config):
    style = format_settings(config)
    fig, axes = plt.subplots(2, 3, figsize=(style['summary_width_in'], style['summary_height_in']), layout='constrained',
                             gridspec_kw={'height_ratios': [1.2, 1.]})
    fig.get_layout_engine().set(h_pad=.06, w_pad=.07, hspace=.10, wspace=.05)
    for col, ((_, row), kind) in enumerate(zip(stats.iterrows(), ('vm', 'cs', 'ss'))):
        draw_distance_panel(axes[0, col], pairs, row, kind, config)
        draw_association_panel(axes[1, col], effects_by_kind[kind], refits_by_kind[kind], kind, config)
    fig.supxlabel(rho_caption(stats), fontsize=style['caption_pt'])
    return fig


def write_caption(output, stem, caption):
    (Path(output)/f'{stem}_caption.txt').write_text(caption.strip()+'\n')
