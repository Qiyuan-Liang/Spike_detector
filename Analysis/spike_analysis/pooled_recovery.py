"""Reconstructed pooled SS/CS analysis. Original exports remain authoritative references."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.ndimage import gaussian_filter1d
from scipy.stats import linregress, rankdata, spearmanr, t as student_t

from .io import load_session
from .events import session_event_times, event_locked_rate, event_locked_continuous
from .subthreshold import build_subthreshold_dataset
from .synchrony import sttc, bh_fdr, compute_segmented_correlogram, jitter_significance
from .spatial_axes import pair_axis_separations
from .plotting import plot_grouped_effect_forest, style_xy_axes, apply_plot_style
from .pooled_plot_format import (format_settings, make_forest, make_distance,
                                 make_summary, forest_caption, rho_caption, write_caption)


def finite_mean(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else np.nan


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def fisher_mean(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.tanh(np.mean(np.arctanh(np.clip(values, -.999999, .999999))))) if len(values) else np.nan


def stable_seed(key, seed):
    return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:4], 'little') ^ int(seed)


def save_plot(fig, output, stem, config=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    style = format_settings(config or {})
    with plt.rc_context({'svg.fonttype': 'none'}):
        for suffix in ('png', 'svg'):
            fig.savefig(output / f'{stem}.{suffix}', dpi=style['export_dpi'],
                        bbox_inches='tight', pad_inches=style['pad_inches'],
                        transparent=style['transparent'])


def coordinate_table(root, session_name, names):
    """Validate explicit ROI identity; per-session export then shared-file fallback."""
    root = Path(root)
    candidates = sorted((p for p in root.glob('*coordinates*.csv') if not p.name.startswith('._')), key=lambda p: p.name)
    exact = root / f'{session_name}_coordinates.csv'
    candidates = ([exact] if exact.exists() else []) + [p for p in candidates if p != exact]
    reasons = []
    for path in candidates:
        try:
            table = pd.read_csv(path)
            if not {'Center_um_X', 'Center_um_Y'}.issubset(table):
                raise ValueError('physical Center_um_X/Y columns unavailable')
            key = next((key for key in ('ROI', 'cell_name', 'Cell', 'Name') if key in table), None)
            if key is None:
                raise ValueError('ROI identity column unavailable; row-order guessing disabled')
            def roi_key(value):
                text = str(value).strip().casefold()
                match = re.match(r'roi\s*(\d+)(?:\D|$)', text)
                return f'roi{int(match.group(1))}' if match else text
            ids = table[key].map(roi_key)
            if ids.duplicated().any():
                raise ValueError('ambiguous duplicate ROI identifiers')
            table = table.assign(_roi=ids).set_index('_roi')
            xyz = []
            for name in names:
                row = table.loc[roi_key(name)]
                xyz.append([pd.to_numeric(row.get(f'Center_um_{axis}', np.nan), errors='coerce')
                            for axis in ('X', 'Y', 'Z')])
            xyz = np.asarray(xyz, float)
            # Missing coordinates are handled pairwise, so one bad ROI cannot lose all others.
            return xyz, str(path), ('matched_session' if path == exact else 'shared_coordinates'), ''
        except Exception as exc:
            reasons.append(f'{path.name}: {exc}')
    return np.full((len(names), 3), np.nan), '', 'unavailable', '; '.join(reasons) or 'No coordinate CSV'


def load_bank(paths, settings, config):
    """Use notebook paths only. Preserve source masks and warn about every excluded file."""
    sessions, inventory, coordinates = [], [], []
    seen = set()
    excluded_paths = {str(Path(p).expanduser().resolve()) for p in config.get('excluded_session_paths', [])}
    local_settings = copy.deepcopy(settings)
    local_settings['subthreshold']['highpass_cutoff_hz'] = config['vm_band_hz'][0]
    local_settings['subthreshold']['lowpass_cutoff_hz'] = config['vm_band_hz'][1]
    for folder in map(Path, paths):
        folder = folder.expanduser().resolve()
        if str(folder) in seen:
            warnings.warn(f'Duplicate experiment ignored: {folder}')
            continue
        seen.add(str(folder))
        files = sorted(p for p in folder.glob('spike_detection/*_analyzed.npz') if not p.name.startswith('._'))
        if not files:
            inventory.append(dict(experiment=str(folder), session='', status='failed', reason='No analyzed NPZ files'))
            warnings.warn(f'Cannot load experiment: {folder}')
            continue
        print(f'Loading {folder.name}: {len(files)} source sessions', flush=True)
        for file in files:
            if str(file.resolve()) in excluded_paths:
                inventory.append(dict(experiment=str(folder), session=file.stem, status='excluded', reason='Notebook exclusion'))
                continue
            try:
                session = load_session(file, folder,
                                       initial_blank_ms=config['initial_blank_ms'],
                                       final_blank_ms=config['final_blank_ms'])
                # Process one session at a time to keep full-resolution intermediate arrays bounded.
                processed = build_subthreshold_dataset([session], local_settings)[0]
                xyz, coord_path, coord_status, reason = coordinate_table(folder, session['session_name'], session['cell_names'])
                try:
                    events = session_event_times(session, local_settings, 'air_puff')
                    event_reason = '' if len(events) else 'No automatic puff events'
                except Exception as exc:
                    events, event_reason = [], str(exc)
                compact = {key: session[key] for key in (
                    'session_name', 'experiment_folder', 'experiment_name', 'npz_path',
                    'cell_names', 'fs', 'duration_ms', 'spike_times_ss', 'spike_times_cs')}
                compact.update(start=float(session['time_ms'][0]), end=float(session['time_ms'][-1]),
                               vm_time=processed['analysis_vm_time_ms'], vm=processed['analysis_vm'],
                               xyz=xyz, events=np.asarray(events), coordinate_path=coord_path,
                               # Raw baseline SD defines the poster's peri-puff Vm unit.
                               raw_time=session['time_ms'], raw_dff=processed['normalized_dff'])
                sessions.append(compact)
                coordinates.append(dict(experiment=str(folder), session=session['session_name'],
                                        status=coord_status, coordinate_path=coord_path,
                                        finite_xy=int(np.isfinite(xyz[:, :2]).all(axis=1).sum()),
                                        finite_xyz=int(np.isfinite(xyz).all(axis=1).sum()), reason=reason))
                inventory.append(dict(experiment=str(folder), session=session['session_name'], status='loaded',
                                      n_rois=len(session['cell_names']), duration_s=session['duration_ms']/1000,
                                      fs_hz=session['fs'], n_puffs=len(events), reason=event_reason))
                del session, processed
            except Exception as exc:
                inventory.append(dict(experiment=str(folder), session=file.stem, status='failed', reason=str(exc)))
                warnings.warn(f'{file}: {exc}')
    if not sessions:
        raise RuntimeError('No valid recordings. Inspect EXPERIMENT_PATHS in the notebook.')
    return sessions, pd.DataFrame(inventory), pd.DataFrame(coordinates), local_settings


def rate_corr(a, b, start, end, bin_ms):
    edges = np.arange(start, end + 1e-7, bin_ms)
    if len(edges) < 5:
        return np.nan, np.nan, np.nan
    ca, cb = np.histogram(a, edges)[0], np.histogram(b, edges)[0]
    return pearson(ca, cb), float(np.mean(ca == 0)), float(np.mean(cb == 0))


def pair_tables(sessions, config):
    session_rows, window_rows = [], []
    for s in sessions:
        for i, j in combinations(range(len(s['cell_names'])), 2):
            names = sorted((s['cell_names'][i], s['cell_names'][j]))
            pair_id = json.dumps([s['experiment_folder'], *names])
            base = dict(experiment=s['experiment_folder'], experiment_name=s['experiment_name'],
                        pair_id=pair_id, session=s['session_name'], cell_i=s['cell_names'][i],
                        cell_j=s['cell_names'][j], i=i, j=j, fs_hz=s['fs'], duration_s=(s['end']-s['start'])/1000)
            delta = s['xyz'][j] - s['xyz'][i]
            xy = float(np.linalg.norm(delta[:2])) if np.isfinite(delta[:2]).all() else np.nan
            xyz = float(np.linalg.norm(delta)) if np.isfinite(delta).all() else np.nan
            axes = pair_axis_separations(s['xyz'][i], s['xyz'][j],
                                        config['transverse_deg'], config['parasagittal_deg']) if np.isfinite(xy) else (np.nan, np.nan)
            row = {**base, 'distance_xy_um': xy, 'distance_3d_um': xyz,
                   'distance_um': xyz if np.isfinite(xyz) else xy,
                   'distance_dimension': '3D' if np.isfinite(xyz) else ('2D XY' if np.isfinite(xy) else 'missing'),
                   'transverse_um': axes[0], 'parasagittal_um': axes[1],
                   'coordinate_path': s['coordinate_path'], 'vm_r': pearson(s['vm'][:, i], s['vm'][:, j])}
            for kind, windows in (('ss', config['ss_sttc_ms']), ('cs', config['cs_sttc_ms'])):
                a, b = s[f'spike_times_{kind}'][i], s[f'spike_times_{kind}'][j]
                row[f'{kind}_count_i'], row[f'{kind}_count_j'] = len(a), len(b)
                for dt in windows:
                    row[f'{kind}_{dt:g}ms'] = sttc(a, b, s['start'], s['end'], dt)
            # CS time-coverage diagnostics accompany the long coincidence window.
            from .synchrony import _covered_fraction
            for dt in config['cs_sttc_ms']:
                row[f'cs_coverage_{dt:g}ms'] = max(_covered_fraction(s['spike_times_cs'][k], s['start'], s['end'], dt) for k in (i, j))
            session_rows.append(row)
            whole_session = config.get('main_analysis_window') == 'session'
            spans = ([(s['start'], s['end'])] if whole_session else
                     [(start, start+config['model_window_ms']) for start in
                      np.arange(s['start'], s['end']-config['model_window_ms']+1e-6, config['model_step_ms'])])
            for start, end in spans:
                width = end-start
                mask = (s['vm_time'] >= start) & (s['vm_time'] < end)
                w = {**row, 'start_ms': start, 'end_ms': end,
                     'duration_s':width/1000 if whole_session else config['model_window_ms']/1000,
                     'session_duration_s':base['duration_s'],
                     'analysis_window': 'whole_session' if whole_session else f'{width/1000:g}s',
                     'vm_r': row['vm_r'] if whole_session else pearson(s['vm'][mask, i], s['vm'][mask, j]),
                     'transverse_um': axes[0], 'parasagittal_um': axes[1]}
                for kind, windows in (('ss', config['ss_sttc_ms']), ('cs', [config['cs_predictor_ms']])):
                    a, b = [spikes[(spikes >= start) & (spikes < end)] for spikes in
                            (s[f'spike_times_{kind}'][i], s[f'spike_times_{kind}'][j])]
                    w[f'{kind}_count_i'],w[f'{kind}_count_j']=len(a),len(b)
                    for dt in windows:
                        w[f'{kind}_{dt:g}ms'] = row[f'{kind}_{dt:g}ms'] if whole_session else sttc(a, b, start, end, dt)
                        if kind=='cs':
                            w[f'cs_coverage_{dt:g}ms']=max(_covered_fraction(t,start,end,dt) for t in (a,b))
                    if config.get('include_rate_predictors',True):
                        w[f'{kind}_rate_i'], w[f'{kind}_rate_j'] = len(a)*1000/width, len(b)*1000/width
                        for bin_ms in config.get('rate_bins_ms',[]):
                            value, zero_i, zero_j = rate_corr(a, b, start, end, bin_ms)
                            w[f'{kind}_rate_{bin_ms:g}ms'] = value
                            w[f'{kind}_zero_{bin_ms:g}ms'] = np.nanmean([zero_i, zero_j])
                window_rows.append(w)
    pair_session = pd.DataFrame(session_rows)
    windows = pd.DataFrame(window_rows)
    metrics = [c for c in pair_session if c.startswith(('ss_', 'cs_')) and c.endswith('ms')]
    agg = {**{key: (key, 'mean') for key in metrics}, 'vm_r': ('vm_r', fisher_mean),
           'n_sessions': ('session', 'nunique'),
           **{key: (key, 'median') for key in ('distance_xy_um', 'distance_3d_um', 'distance_um', 'transverse_um', 'parasagittal_um')}}
    pairs = pair_session.groupby(['experiment', 'experiment_name', 'pair_id', 'cell_i', 'cell_j'], as_index=False).agg(**agg)
    pairs['distance_um'] = pairs.distance_3d_um.fillna(pairs.distance_xy_um)
    return pair_session, windows, pairs


def centered_fit(data, target, predictor, reference_scale=None):
    import statsmodels.api as sm
    frame = data[[target, predictor, 'experiment']].replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 4 or frame['experiment'].nunique() < 3:
        return None, frame
    x, y = frame[predictor], frame[target]
    if min(x.std(ddof=1), y.std(ddof=1)) < 1e-12:
        return None, frame
    sx,sy = reference_scale if reference_scale is not None else (x.std(ddof=1),y.std(ddof=1))
    x, y = (x-x.mean())/sx, (y-y.mean())/sy
    return sm.OLS(y, x.to_frame()).fit(cov_type='cluster', use_t=True,
                                      cov_kwds=dict(groups=frame['experiment'], use_correction=True, df_correction=True)), frame


def observation_keys(table):
    """Never join two five-second observations by session identity alone."""
    keys=['experiment','pair_id','session']
    if {'start_ms','end_ms'}.issubset(table.columns):keys+=['start_ms','end_ms']
    return keys


def observation_duration_mask(table,config):
    source_duration=table['session_duration_s'] if 'session_duration_s' in table else table.duration_s
    # Timestamp subtraction can turn 5 s into 4.999999999999999 s. This
    # tolerance is a billionth of a second, not permission for incomplete tails.
    tolerance_s=1e-9
    return ((source_duration>=config.get('min_session_duration_s',config.get('min_cs_duration_s',9.))-tolerance_s) &
            (table.duration_s>=config.get('min_window_duration_s',0.)-tolerance_s))


def main_pair_observations(pair_sessions,windows,config):
    if config.get('main_analysis_window')=='fixed':
        expected=config['model_window_ms']
        if not np.allclose(windows.end_ms-windows.start_ms,expected):
            raise ValueError('Main model rows must have the configured exact window duration')
        return windows
    return pair_sessions


def main_window_label(config):
    return f'{config["model_window_ms"]/1000:g}s' if config.get('main_analysis_window')=='fixed' else 'whole_session'


def effect_interval(fit,n_experiments,config):
    """Display approximate uncertainty separately from significance eligibility."""
    threshold=config.get('min_ci_experiments',config['min_inference_experiments'])
    available=fit is not None and n_experiments>=threshold
    interval=fit.conf_int().iloc[0].to_numpy() if available else np.array([np.nan,np.nan])
    exploratory=available and n_experiments<config['min_inference_experiments']
    return interval,bool(exploratory)


def effect_annotation(row):
    if np.isfinite(row['q']):return qlabel(row['q'])
    if np.isfinite(row.get('p',np.nan)):return f'p={row["p"]:.3g} (unadjusted)'
    return 'NA'


def timing_session_data(pair_session, target, kind, config, predictor=None):
    """Eligible matched observations, with predictor-specific complete cases.

    Never replicate a session-wide predictor over shorter spike windows. The
    same matched sessions define both pair means in each within-pair fit.
    """
    minimum=config.get(f'min_{kind}_events',20 if kind=='ss' else 5)
    keep=observation_duration_mask(pair_session,config)
    keep &= (pair_session[f'{kind}_count_i']>=minimum)&(pair_session[f'{kind}_count_j']>=minimum)
    if predictor and predictor.startswith(('ss_','cs_')):
        other=predictor[:2]
        other_min=config.get(f'min_{other}_events',20 if other=='ss' else 5)
        keep &= (pair_session[f'{other}_count_i']>=other_min)&(pair_session[f'{other}_count_j']>=other_min)
    columns=[target]+([predictor] if predictor else [])
    data=pair_session.loc[keep].replace([np.inf,-np.inf],np.nan).dropna(subset=columns).copy()
    if predictor=='vm_r':data=data[data.vm_r.abs()<1-1e-10]
    n_sessions=config.get('min_sessions_per_pair',config.get('min_cs_sessions',3))
    return data[data.groupby('pair_id').session.transform('nunique')>=n_sessions].copy()


def association_models(pair_session, windows, pairs, kind, config, rate_table=None, rate_config=None):
    """Matched-window within-pair slopes and pair-mean distance slopes."""
    observations=main_pair_observations(pair_session,windows,config)
    window_label=main_window_label(config)
    rows, refits, coverage = [], [], []
    timing = config[f'{kind}_sttc_ms']
    for dt in timing:
        target = f'{kind}_{dt:g}ms'
        other = f'cs_{config["cs_predictor_ms"]:g}ms' if kind=='ss' else f'ss_{config["ss_predictor_ms"]:g}ms'
        activity=[('Vm r','vm_r'),('CS STTC' if kind=='ss' else f'SS STTC ({config["ss_predictor_ms"]:g} ms)',other)]
        data=timing_session_data(observations,target,kind,config)
        pair_data=data.groupby(['experiment','pair_id'],as_index=False).agg(
            **{target:(target,'mean'),'transverse_um':('transverse_um','median'),'parasagittal_um':('parasagittal_um','median')})
        if kind=='cs':
            coverage.append(dict(outcome=target, n_observations=len(data), n_pairs=data.pair_id.nunique(),
                                 n_experiments=data.experiment.nunique(),
                                 near_saturated_fraction=float(np.mean(data[f'cs_coverage_{dt:g}ms'] >= .95))))
        specs=[]
        for name,predictor in activity:
            matched=timing_session_data(observations,target,kind,config,predictor)
            for column in (target,predictor):
                matched[f'{column}_within']=matched[column]-matched.groupby('pair_id')[column].transform('mean')
            specs.append((name,f'{target}_within',f'{predictor}_within',matched,'within_pair_window' if window_label!='whole_session' else 'within_pair_session'))
        if rate_table is not None:
            if rate_config is None:
                raise ValueError('Rate predictor eligibility requires rate_config')
            for rate_kind in ('ss', 'cs'):
                rate_data, width = timing_rate_frame(observations, rate_table, target, kind, rate_kind, rate_config)
                specs.append((f'{rate_kind.upper()} rate r ({width:g} ms)', 'target', 'predictor',
                              rate_data, 'within_pair_window' if window_label!='whole_session' else 'within_pair_session'))
        specs += [(name, target, pred, pair_data, 'between_pair') for name, pred in
                  (('Transverse distance', 'transverse_um'), ('Parasagittal distance', 'parasagittal_um'))]
        for name, y, x, table, unit in specs:
            fit, complete = centered_fit(table, y, x)
            n_exp = complete.experiment.nunique()
            inferential = fit is not None and n_exp >= config['min_inference_experiments']
            interval,ci_exploratory=effect_interval(fit,n_exp,config)
            row = dict(outcome=target, model=name, dt_ms=dt, unit=unit, analysis_window=window_label, n_observations=len(complete),
                       n_pairs=table.loc[complete.index, 'pair_id'].nunique(), n_experiments=n_exp,
                       estimate=float(fit.params.iloc[0]) if fit is not None else np.nan,
                       ci_low=interval[0], ci_high=interval[1],ci_exploratory=ci_exploratory,
                       p=float(fit.pvalues.iloc[0]) if inferential else np.nan)
            rows.append(row)
            for experiment in sorted(complete.experiment.unique()):
                refit, _ = centered_fit(table[table.experiment != experiment], y, x,
                                       reference_scale=(complete[x].std(ddof=1),complete[y].std(ddof=1)))
                refits.append(dict(outcome=target, model=name, omitted=experiment,
                                   estimate=float(refit.params.iloc[0]) if refit is not None else np.nan))
    effects, loeo = pd.DataFrame(rows), pd.DataFrame(refits)
    effects['q'] = bh_fdr(effects.p.to_numpy())
    effects['fdr_family'] = f'{len(effects)} standalone {kind.upper()} timing slopes'
    return effects, loeo, pd.DataFrame(coverage)


def qlabel(q):
    if not np.isfinite(q):
        return 'desc.'
    stars = '***' if q < .001 else '**' if q < .01 else '*' if q < .05 else 'ns'
    return f'{stars}  q={q:.3g}'


def outcome_model_colors(kind,models,config):
    """Predictor rows vary in lightness within their outcome's canonical hue."""
    bases={'ss':'#D55E00','cs':'#009E73','vm':'#4C72B0'}
    base=np.asarray(to_rgb(config.get('outcome_colors',bases).get(kind,bases[kind])))
    shades=np.linspace(.32,-.38,len(models)) if len(models)>1 else [0.]
    return {name:to_hex(base*(1-weight)+weight if weight>=0 else base*(1+weight))
            for name,weight in zip(models,shades)}


def plot_associations(effects, refits, coverage, kind, config, output):
    if effects.outcome.nunique() == 1:
        fig = make_forest(effects, refits, kind, config)
        stem = f'multiscale_{kind}_model_effects'
        save_plot(fig, output, stem, config)
        write_caption(output, stem, forest_caption(effects, kind, config))
        return fig
    rows = []
    for row in effects.to_dict('records'):
        row['annotation'] = effect_annotation(row)
        row['refits'] = refits.loc[(refits.outcome == row['outcome']) & (refits.model == row['model']), 'estimate'].dropna().to_numpy()
        rows.append(row)
    model_order = list(effects.model.drop_duplicates())
    colors=outcome_model_colors(kind,model_order,config)
    groups = [(f'{kind}_{dt:g}ms', f'{kind.upper()} STTC\n({dt:g} ms)') for dt in config[f'{kind}_sttc_ms']]
    foot = (f'All physiological factors: matched {config["model_window_ms"]/1000:g}-s windows; distances: one mean per biological pair.'
            if config.get('main_analysis_window')=='fixed' else
            'All physiological factors: matched whole-session within-pair changes; distances: one mean per biological pair.')
    fig, ax = plot_grouped_effect_forest(rows, groups, model_order, {name:name for name in model_order}, colors,
        title=f'Associations with {kind.upper()} timing (up to {effects.n_pairs.max()} pairs; {effects.n_experiments.max()} experiments)',
        subtitle='Separate single-predictor linear regressions; activity within pair, distances between pairs\n'
                 f'Bars: approximate 95% clustered t CI; pale dots: omit-one-folder refits; q: BH-FDR across {len(effects)} slopes', footnote=foot)
    save_plot(fig, output, f'multiscale_{kind}_model_effects')
    return fig


def signflip_p(gains, rng, draws=10000, two_sided=False):
    gains = np.asarray(gains, float)
    gains = gains[np.isfinite(gains)]
    n = len(gains)
    if n < 3:
        return np.nan
    observed = gains.sum()
    if n <= 15:
        signs = 2*((np.arange(2**n)[:, None] >> np.arange(n)) & 1)-1
        null = signs @ gains
        return float(np.mean(np.abs(null) >= abs(observed)-1e-12) if two_sided else np.mean(null >= observed-1e-12))
    signs = rng.choice([-1, 1], size=(draws, n))
    null = signs @ gains
    return float((1+np.sum(np.abs(null) >= abs(observed) if two_sided else null >= observed))/(draws+1))


def ridge_prediction(windows, pair_session, kind, config):
    """Complete-experiment outer folds; imputation/scaling/tuning inside training only."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold, GridSearchCV
    rows, predictions = [], []
    for dt in config[f'{kind}_sttc_ms']:
        target = f'{kind}_{dt:g}ms'
        data = timing_session_data(main_pair_observations(pair_session,windows,config),target,kind,config)
        activity = ({'Vm r':'vm_r','CS STTC':f'cs_{config["cs_predictor_ms"]:g}ms'} if kind=='ss' else
                    {'Vm r':'vm_r',f'SS STTC ({config["ss_predictor_ms"]:g} ms)':f'ss_{config["ss_predictor_ms"]:g}ms'})
        data = data.dropna(subset=[target, 'transverse_um', 'parasagittal_um']).reset_index(drop=True)
        models = {**activity, 'Transverse distance':'transverse_um', 'Parasagittal distance':'parasagittal_um'}
        groups = data.experiment.to_numpy()
        if len(np.unique(groups)) < 4:
            continue
        for name, predictor in models.items():
            y = data[target].to_numpy()
            pred, baseline = np.full(len(data), np.nan), np.full(len(data), np.nan)
            for experiment in sorted(set(groups)):
                train, test = groups != experiment, groups == experiment
                xtrain, xtest = data.loc[train, [predictor]], data.loc[test, [predictor]]
                if xtrain.notna().sum().iloc[0] == 0:
                    pred[test] = np.mean(y[train]); baseline[test] = np.mean(y[train]); continue
                pipeline = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge())
                cv = GroupKFold(n_splits=min(5, len(set(groups[train]))))
                search = GridSearchCV(pipeline, {'ridge__alpha':config['ridge_alphas']}, cv=cv, scoring='neg_mean_squared_error', n_jobs=1)
                search.fit(xtrain, y[train], groups=groups[train])
                pred[test], baseline[test] = search.predict(xtest), np.mean(y[train])
            losses, base_losses = (y-pred)**2, (y-baseline)**2
            gains = np.array([(base_losses[groups == g]-losses[groups == g]).sum() for g in sorted(set(groups))])
            score = 1-float(losses.sum()/base_losses.sum()) if base_losses.sum() > 0 else np.nan
            p = signflip_p(gains, np.random.default_rng(config['seed'])) if len(set(groups))>=config['min_inference_experiments'] else np.nan
            rows.append(dict(outcome=target, model=name, analysis_window=main_window_label(config),oof_r2=score,p=p,
                             n_observations=len(data),n_pairs=data.pair_id.nunique(),n_experiments=len(set(groups))))
            for index in range(len(data)):
                predictions.append(dict(outcome=target, model=name, experiment=groups[index], pair_id=data.pair_id.iloc[index],
                                        session=data.session.iloc[index],analysis_window=main_window_label(config),
                                        start_ms=data.start_ms.iloc[index] if 'start_ms' in data else np.nan,
                                        end_ms=data.end_ms.iloc[index] if 'end_ms' in data else np.nan,
                                        observation=index, observed=y[index], predicted=pred[index], baseline=baseline[index]))
    scores, predicted = pd.DataFrame(rows), pd.DataFrame(predictions)
    if not scores.empty:
        scores['q'] = bh_fdr(scores.p.to_numpy())
    return scores, predicted


def plot_prediction(scores, predicted, kind, config, output):
    if scores.empty:
        return None
    models = list(scores.model.drop_duplicates())
    palette=outcome_model_colors(kind,models,config)
    colors=[palette[name] for name in models]
    outcomes = list(scores.outcome.drop_duplicates())
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={'height_ratios':[2,1]}, sharex=True)
    fig.subplots_adjust(top=.78, bottom=.13, hspace=.50)
    x, width = np.arange(len(outcomes)), .18
    for m, name in enumerate(models):
        sub = scores[scores.model == name].set_index('outcome').reindex(outcomes)
        positions = x+(m-(len(models)-1)/2)*width
        axes[0].bar(positions, sub.oof_r2, width, label=name, color=colors[m])
        spread = max(float(scores.oof_r2.max()-scores.oof_r2.min()), .02)
        for position, (_, row) in zip(positions, sub.iterrows()):
            axes[0].text(position, row.oof_r2 + (.03*spread if row.oof_r2 >= 0 else -.03*spread), f'{row.oof_r2:+.3f}', ha='center', va='bottom' if row.oof_r2 >= 0 else 'top', fontsize=8)
            axes[0].text(position, max(0,row.oof_r2)+.12*spread, qlabel(row.q).split()[0] if np.isfinite(row.q) else 'NA', ha='center', va='bottom', color='black', fontsize=9, weight='bold')
    contrast_rows = []
    for outcome in outcomes:
        sub = predicted[predicted.outcome == outcome]
        a, b = [sub[sub.model == name].set_index('observation') for name in ('Transverse distance','Parasagittal distance')]
        gain = (a.observed-a.predicted)**2 - (b.observed-b.predicted)**2
        gains = gain.groupby(a.experiment).sum().to_numpy()
        delta = scores[(scores.outcome == outcome)&(scores.model == 'Parasagittal distance')].oof_r2.iloc[0]-scores[(scores.outcome == outcome)&(scores.model == 'Transverse distance')].oof_r2.iloc[0]
        contrast_rows.append(dict(outcome=outcome, delta_oof_r2=delta,n_experiments=len(gains),
                                 p=signflip_p(gains,np.random.default_rng(config['seed']),two_sided=True) if len(gains)>=config['min_inference_experiments'] else np.nan))
    contrasts = pd.DataFrame(contrast_rows)
    contrasts['q'] = bh_fdr(contrasts.p.to_numpy())
    axes[1].bar(x, contrasts.delta_oof_r2, color=colors[-1], width=.45)
    contrast_span = max(float(contrasts.delta_oof_r2.max()-contrasts.delta_oof_r2.min()),
                        float(contrasts.delta_oof_r2.abs().max()), .02)
    for position, row in contrasts.iterrows():
        axes[1].annotate(f'{row.delta_oof_r2:+.3f}', (position, row.delta_oof_r2),
                         xytext=(0,5 if row.delta_oof_r2>=0 else -5), textcoords='offset points',
                         ha='center', va='bottom' if row.delta_oof_r2>=0 else 'top', fontsize=8)
        axes[1].text(position, max(0,row.delta_oof_r2)+.28*contrast_span,
                     qlabel(row.q) if np.isfinite(row.q) else 'p/q unavailable',
                     ha='center', va='bottom', fontsize=8, color='black')
    for ax in axes:
        ax.axhline(0, color='#777777', lw=1)
        ax.margins(y=.35)
        style_xy_axes(ax); sns.despine(ax=ax)
    axes[0].set_ylabel('Complete-experiment OOF R²')
    axes[1].set_ylabel('Δ OOF R²')
    axes[1].set_title('Parasagittal minus transverse: paired experiment sign-flip test', fontsize=10)
    axes[1].set_ylim(min(0,float(contrasts.delta_oof_r2.min()))-.35*contrast_span,
                     max(0,float(contrasts.delta_oof_r2.max()))+.65*contrast_span)
    axes[1].set_xticks(x, [f'{kind.upper()} STTC, {dt:g} ms' for dt in config[f'{kind}_sttc_ms']])
    fig.suptitle(f'Generalization to held-out experiments: {kind.upper()} timing', fontsize=15)
    fig.text(.5,.92,'Nested ridge; baseline: training-fold mean; stars: BH-FDR corrected experiment sign-flip tests', ha='center', fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5,.88), ncol=4, frameon=False)
    save_plot(fig, output, f'multiscale_{kind}_grouped_prediction')
    contrasts.to_csv(Path(output)/f'multiscale_{kind}_axis_model_comparison.csv', index=False)
    # Full score grid is a diagnostic complement to the grouped bars.
    heatfig, heat = plt.subplots(figsize=(7,3.8), constrained_layout=True)
    sns.heatmap(scores.pivot(index='model', columns='outcome', values='oof_r2').reindex(models), annot=True, fmt='+.3f', center=0, cmap='vlag', ax=heat, cbar_kws={'label':'OOF R²'})
    heat.set(xlabel='Timing outcome', ylabel='', title='Single-predictor nested ridge scores')
    save_plot(heatfig, output, f'multiscale_{kind}_all_ridge_models')
    return fig, heatfig


def plot_axes(config, output):
    fig, ax = plt.subplots(figsize=(5.8, 5))
    for end in ((1.5, 0), (0, 1.5)):
        ax.annotate('', end, (-end[0], -end[1]), arrowprops=dict(arrowstyle='->', color='#aaaaaa', lw=1))
    for angle, label, color in ((config['transverse_deg'], 'Transverse distance', '#D55E00'),
                                (config['parasagittal_deg'], 'Parasagittal distance', '#7A5195')):
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        ax.plot([-direction[0], direction[0]], [-direction[1], direction[1]], color=color, lw=2.5)
        ax.annotate('', direction, .7*direction, arrowprops=dict(arrowstyle='->', color=color, lw=2.5))
        ax.text(direction[0], direction[1]+.14, f'{label}\n{angle:g}° from +X', color=color, ha='left' if direction[0]>0 else 'right', fontsize=10)
    ax.text(1.5,-.05,'+X'); ax.text(.05,1.5,'+Y')
    ax.set(xlim=(-1.9,1.9), ylim=(-1.65,1.8), aspect='equal')
    ax.axis('off')
    fig.suptitle('Assumed image-plane distance axes', fontsize=14)
    fig.text(.5,.02,'Absolute XY projections; FOV convention, not anatomical registration', ha='center', fontsize=8)
    save_plot(fig, output, 'pooled_spatial_axis_definition')
    return fig


def model_distance_summary(windows,config):
    """One biological-pair mean of eligible matched-window coupling estimates."""
    keys=['experiment','experiment_name','pair_id','cell_i','cell_j']
    geometry=['distance_xy_um','distance_3d_um','distance_um','transverse_um','parasagittal_um']
    result=windows.groupby(keys,as_index=False).agg(**{key:(key,'median') for key in geometry})
    for metric,kind in [('vm_r',None),(f'ss_{config["ss_predictor_ms"]:g}ms','ss'),(f'cs_{config["cs_predictor_ms"]:g}ms','cs')]:
        if kind:
            eligible=timing_session_data(windows,metric,kind,config)
        else:
            eligible=windows[observation_duration_mask(windows,config)].dropna(subset=[metric]).copy()
            eligible=eligible[eligible.vm_r.abs()<1-1e-10]
            eligible=eligible[eligible.groupby('pair_id').session.transform('nunique')>=config['min_sessions_per_pair']]
        grouped=eligible.groupby(['experiment','pair_id'],as_index=False).agg(
            **{metric:(metric,fisher_mean if metric=='vm_r' else 'mean'),
               f'{metric}_n_windows':('session','size')})
        result=result.merge(grouped,on=['experiment','pair_id'],how='left',validate='one_to_one')
    return result


def distance_pair_eligibility_audit(windows,pairs,config):
    """Explain missing CS points without changing the selection or restoring data."""
    target=f'cs_{config["cs_predictor_ms"]:g}ms'
    keys=['experiment','pair_id']
    audit=pairs[['experiment','experiment_name','pair_id','cell_i','cell_j','distance_um',target]].copy()
    audit=audit.rename(columns={target:'whole_session_cs_sttc'})
    flags=windows.copy()
    flags['finite_cs']=np.isfinite(flags[target])
    flags['event_eligible']=(flags.finite_cs & observation_duration_mask(flags,config) &
                             (flags.cs_count_i>=config['min_cs_events']) & (flags.cs_count_j>=config['min_cs_events']))
    counts=flags.groupby(keys,as_index=False).agg(n_observations=('session','size'),
                                                n_finite_cs_observations=('finite_cs','sum'),
                                                n_cs_event_eligible_observations=('event_eligible','sum'))
    sources=flags[flags.event_eligible].groupby(keys).session.nunique().rename('n_eligible_source_sessions').reset_index()
    eligible=timing_session_data(windows,target,'cs',config)
    included=set(eligible.pair_id)
    audit=audit.merge(counts,on=keys,how='left',validate='one_to_one').merge(sources,on=keys,how='left',validate='one_to_one')
    audit['n_eligible_source_sessions']=audit.n_eligible_source_sessions.fillna(0).astype(int)
    audit['analysis_window']=main_window_label(config)
    interval='window' if config.get('main_analysis_window')=='fixed' else 'session'
    audit['included_cs_distance']=audit.pair_id.isin(included)&np.isfinite(audit.distance_um)
    audit['reason']=np.select(
        [audit.included_cs_distance,~np.isfinite(audit.distance_um),audit.n_finite_cs_observations.eq(0),
         audit.n_cs_event_eligible_observations.eq(0)],
        ['included','coordinates unavailable',f'no finite CS STTC in a {interval}',
         f'fewer than required CS events or duration in at least one ROI per {interval}'],
        default='fewer than required qualifying distinct source sessions')
    return audit


def distance_statistics(pairs, config):
    rows = []
    rng = np.random.default_rng(config['seed'])
    for measure in ('vm_r', f'cs_{config["cs_predictor_ms"]:g}ms', f'ss_{config["ss_predictor_ms"]:g}ms'):
        data = pairs[['experiment','distance_um',measure]].dropna().reset_index(drop=True)
        if len(data) < 4 or data.distance_um.nunique() < 2:
            rows.append(dict(measure=measure, rho=np.nan,p=np.nan,ci_low=np.nan,ci_high=np.nan,n_pairs=len(data),n_experiments=data.experiment.nunique()))
            continue
        groups = [block.index.to_numpy() for _, block in data.groupby('experiment', sort=True)]
        x, y = data.distance_um.to_numpy(), data[measure].to_numpy()
        rho = float(spearmanr(x,y).statistic)
        if len(groups)<config.get('min_ci_experiments',config['min_inference_experiments']):
            rows.append(dict(measure=measure,rho=rho,p=np.nan,ci_low=np.nan,ci_high=np.nan,
                             n_pairs=len(data),n_experiments=len(groups)))
            continue
        boot = []
        for _ in range(config['bootstrap_draws']):
            idx = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
            if np.ptp(x[idx]) > 1e-10 and np.ptp(y[idx]) > 1e-10:
                boot.append(float(np.corrcoef(rankdata(x[idx]),rankdata(y[idx]))[0,1]))
        # Exchange entire distance blocks among experiments with the same pair count.
        strata = {}
        for block in groups:
            strata.setdefault(len(block), []).append(block)
        null = []
        for _ in range(config['permutation_draws'] if len(groups)>=config['min_inference_experiments'] else 0):
            xp = x.copy()
            for blocks in strata.values():
                for destination, source in zip(blocks, rng.permutation(len(blocks))):
                    xp[destination] = x[blocks[source]]
            null.append(float(np.corrcoef(rankdata(xp),rankdata(y))[0,1]))
        interval = np.percentile(boot, [2.5,97.5]) if boot else [np.nan,np.nan]
        rows.append(dict(measure=measure, rho=rho,p=(1+np.sum(np.abs(null)>=abs(rho)-1e-12))/(len(null)+1) if null else np.nan,
                         ci_low=interval[0],ci_high=interval[1],n_pairs=len(data),n_experiments=len(groups)))
    result=pd.DataFrame(rows)
    result['q']=bh_fdr(result.p.to_numpy())
    return result


def plot_distance(pairs, stats, config, output):
    fig = make_distance(pairs, stats, config)
    stem = 'pooled_vm_cs_ss_vs_physical_distance'
    save_plot(fig, output, stem, config)
    write_caption(output, stem, rho_caption(stats)+'\nOne point per eligible biological pair; descriptive OLS line. Physical distance uses XYZ, with XY fallback when Z is missing. Experiment-block tests and BH-FDR across three panels.')
    return fig


def lag_counts(a, b, bin_ms, half_window):
    """Exact event-time histogram with vectorized candidate-pair enumeration."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    edges = np.arange(-half_window-bin_ms/2, half_window+bin_ms, bin_ms)
    if not len(a) or not len(b):
        return (edges[:-1]+edges[1:])/2, np.zeros(len(edges)-1)
    left, right = np.searchsorted(b, a-half_window), np.searchsorted(b,a+half_window,side='right')
    lengths = right-left
    count = int(lengths.sum())
    if not count:
        return (edges[:-1]+edges[1:])/2,np.zeros(len(edges)-1)
    starts = np.cumsum(lengths)-lengths
    indices = np.repeat(left-starts,lengths)+np.arange(count)
    differences = b[indices]-np.repeat(a,lengths)
    return (edges[:-1]+edges[1:])/2,np.histogram(differences,edges)[0].astype(float)


def pooled_ccg(segments, bin_ms, half_window, sigma=1):
    counts, n_reference = None, 0
    for a,b,start,end in segments:
        lags, values = lag_counts(a,b,bin_ms,half_window)
        counts = values if counts is None else counts+values
        n_reference += len(a)
    if counts is None:
        raise ValueError('No segments')
    curve = counts/max(n_reference,1)
    return lags, gaussian_filter1d(curve,sigma) if sigma>0 else curve


def ccg_and_pair_nulls(sessions, pairs, config, settings):
    rows, curves = [], {}
    for _, pair in pairs.iterrows():
        members = [s for s in sessions if s['experiment_folder']==pair.experiment
                   and pair.cell_i in s['cell_names'] and pair.cell_j in s['cell_names']]
        for kind in ('ss','cs'):
            print(f'CCG + null: {pair.experiment_name}, {pair.cell_i}/{pair.cell_j}, {kind.upper()}',flush=True)
            segments = []
            for s in members:
                i,j = s['cell_names'].index(pair.cell_i), s['cell_names'].index(pair.cell_j)
                segments.append((s[f'spike_times_{kind}'][i],s[f'spike_times_{kind}'][j],s['start'],s['end']))
            bin_ms, half_window = config[f'{kind}_ccg_bin_ms'], config[f'{kind}_ccg_half_window_ms']
            lags, curve = pooled_ccg(segments,bin_ms,half_window,config['ccg_smooth_bins'])
            curves[(pair.pair_id,kind)] = (lags,curve)
            observed = float(np.max(curve))
            rng = np.random.default_rng(stable_seed((pair.pair_id,kind),config['seed']))
            null = []
            for _ in range(config['ccg_null_draws']):
                shifted=[]
                for a,b,start,end in segments:
                    duration=end-start
                    minimum=config['shift_min_ms']
                    if duration<=2*minimum:
                        continue
                    shifted.append((a,np.sort((b-start+rng.uniform(minimum,duration-minimum))%duration+start),start,end))
                if shifted:
                    _, null_curve=pooled_ccg(shifted,bin_ms,half_window,config['ccg_smooth_bins'])
                    null.append(float(null_curve.max()))
            sd=np.std(null,ddof=1) if len(null)>1 else np.nan
            z=(observed-np.mean(null))/sd if np.isfinite(sd) and sd>0 else np.nan
            p=(1+np.sum(np.asarray(null)>=observed))/(len(null)+1) if null else np.nan
            # Optional scalar STTC jitter test; distinct from max-corrected peak inference.
            from .synchrony import segmented_jitter_significance
            result = segmented_jitter_significance(segments,kind,settings,rng=rng) if config['compute_sttc_null'] else {'p':np.nan,'z':np.nan}
            rows.append(dict(pair_id=pair.pair_id,experiment=pair.experiment,cell_i=pair.cell_i,cell_j=pair.cell_j,spike_type=kind.upper(),
                             sttc=pair[f'{kind}_{config["ss_predictor_ms"] if kind=="ss" else config["cs_predictor_ms"]:g}ms'],
                             peak_z=z,peak_p=p,n_peak_null=len(null),sttc_p=result['p'],sttc_z=result['z']))
    table=pd.DataFrame(rows)
    for column in ('peak_p','sttc_p'):
        table[column.replace('_p','_q')]=np.nan
        for kind in ('SS','CS'):
            idx=table.spike_type==kind
            table.loc[idx,column.replace('_p','_q')]=bh_fdr(table.loc[idx,column])
    return table,curves


def violin_points(ax, values, position, color, rng):
    values=np.asarray(values,float); values=values[np.isfinite(values)]
    if not len(values):
        return
    if len(values)>2 and np.ptp(values)>1e-10:
        parts=ax.violinplot(values,positions=[position],widths=.65,showextrema=False)
        for body in parts['bodies']:
            body.set(facecolor=color,edgecolor='#333333',alpha=.65,linewidth=1.2)
    ax.scatter(position+rng.uniform(-.10,.10,len(values)),values,s=22,color=color,alpha=.7,edgecolor='white',linewidth=.4)
    q1,median,q3=np.percentile(values,[25,50,75])
    ax.plot([position,position],[q1,q3],color='black',lw=2)
    ax.scatter([position],[median],s=40,facecolor='white',edgecolor='black',zorder=5)
    ax.margins(y=.14)


def plot_distributions(table, config, output):
    figs=[]
    for kind,color in (('ss','#444444'),('cs','#009E73')):
        data=table[table.spike_type==kind.upper()]
        fig,ax=plt.subplots(figsize=(5.6,4.5)); right=ax.twinx()
        rng=np.random.default_rng(config['seed'])
        violin_points(ax,data.sttc,0,color,rng)
        violin_points(right,data.peak_z,1,'#7A5195',rng)
        ax.set(xlim=(-.6,1.6),xticks=[0,1],xticklabels=['STTC','CCG peak z'],xlabel='Pair synchrony metric',ylabel=f'STTC (Δt={config["ss_predictor_ms"] if kind=="ss" else config["cs_predictor_ms"]:g} ms)')
        right.set_ylabel('Max-null-corrected CCG peak z',color='#7A5195')
        ax.set_title(f'Pooled {kind.upper()} pair synchrony distributions\nn={len(data)} pairs; peak z uses {config["ccg_null_draws"]} circular-shift maxima',fontsize=11)
        ax.tick_params(axis='y',colors=color); right.tick_params(axis='y',colors='#7A5195',right=True,direction='out')
        style_xy_axes(ax); ax.spines['top'].set_visible(False);right.spines['top'].set_visible(False)
        fig.tight_layout();save_plot(fig,output,f'pooled_{kind}_sttc_ccg_peak_z_distribution');figs.append(fig)
    return figs


def plot_top_ccgs(table, curves, config, output):
    figs=[]
    requested=int(config.get('top_ccg_pairs',6))
    if requested<1:
        raise ValueError('top_ccg_pairs must be positive')
    for kind,color in (('ss','#333333'),('cs','#009E73')):
        top=table[table.spike_type==kind.upper()].nlargest(requested,'sttc')
        top.to_csv(Path(output)/f'pooled_top{requested}_{kind}_ccg_pairs.csv',index=False)
        columns=min(3,max(1,len(top)))
        nrows=max(1,int(np.ceil(len(top)/columns)))
        fig,axes=plt.subplots(nrows,columns,figsize=(3.5*columns,3.4*nrows),squeeze=False,constrained_layout=True)
        for ax,(_,row) in zip(axes.ravel(),top.iterrows()):
            lag,curve=curves[(row.pair_id,kind)]
            ax.fill_between(lag,0,curve,color=color,alpha=.2);ax.plot(lag,curve,color=color,lw=1.6)
            ax.axvline(0,ls='--',color='#999999',lw=.8)
            ax.set(xlabel='Lag (ms)',ylabel=f'{kind.upper()} Coinc. Prob.',xlim=(-config[f'{kind}_ccg_half_window_ms'],config[f'{kind}_ccg_half_window_ms']))
            ax.set_title(f'{Path(row.experiment).parent.name}/{Path(row.experiment).name}\n{row.cell_i} vs {row.cell_j}\nSTTC={row.sttc:+.3f}; peak q={row.peak_q:.3g}',fontsize=8)
            style_xy_axes(ax);sns.despine(ax=ax)
        for ax in axes.ravel()[len(top):]:
            ax.set_visible(False)
        fig.suptitle(f'Pooled selected experiments | {kind.upper()}-CCG')
        save_plot(fig,output,f'pooled_top{requested}_{kind}_ccg');figs.append(fig)
    return figs


def plot_matrices(pairs, nulls, output, config):
    figs=[]
    for experiment,data in pairs.groupby('experiment',sort=False):
        names=list(dict.fromkeys([*data.cell_i,*data.cell_j]))
        fig,axes=plt.subplots(1,2,figsize=(8,3.6),constrained_layout=True)
        for ax,kind in zip(axes,('ss','cs')):
            matrix=np.full((len(names),len(names)),np.nan);annotations=np.full(matrix.shape,'',object)
            for _,pair in data.iterrows():
                a,b=names.index(pair.cell_i),names.index(pair.cell_j)
                value=pair[f'{kind}_{config["ss_predictor_ms"] if kind=="ss" else config["cs_predictor_ms"]:g}ms']
                null=nulls[(nulls.pair_id==pair.pair_id)&(nulls.spike_type==kind.upper())].iloc[0]
                text=f'{value:.3f}\n{qlabel(null.sttc_q)}' if np.isfinite(null.sttc_q) else f'{value:.3f}\nnull disabled'
                matrix[a,b]=matrix[b,a]=value;annotations[a,b]=annotations[b,a]=text
            sns.heatmap(matrix,mask=np.eye(len(names),dtype=bool),annot=annotations,fmt='',cmap='vlag',vmin=-.1,vmax=.1,xticklabels=names,yticklabels=names,ax=ax,annot_kws={'fontsize':7},square=True,cbar_kws={'label':'Mean session STTC'})
            ax.set_title(kind.upper());ax.tick_params(axis='x',labelrotation=45)
        fig.suptitle(Path(experiment).name)
        # Absolute experiment identity hash prevents PairA/PairB filename collisions.
        save_plot(fig,Path(output)/'matrices',f'{Path(experiment).name}_{stable_seed(experiment,0):08x}')
        figs.append(fig)
    return figs


def puff_responses(sessions,settings,config,output):
    cfg=settings['events']; trials={kind:{} for kind in ('ss','cs','vm')}; reports=[]
    vm_grid=np.arange(cfg['plot_window_ms'][0],cfg['plot_window_ms'][1]+.5*cfg['vm']['peth_step_ms'],cfg['vm']['peth_step_ms'])
    grids={'vm':vm_grid}
    for s in sessions:
        events=s['events'];good=events[(events+cfg['plot_window_ms'][0]>=s['start'])&(events+cfg['plot_window_ms'][1]<=s['end'])]
        reports.append(dict(experiment=s['experiment_folder'],session=s['session_name'],n_detected=len(events),n_complete=len(good)))
        for cell,name in enumerate(s['cell_names']):
            key=(s['experiment_folder'],name)
            for event in good:
                for kind in ('ss','cs'):
                    grid,rate=event_locked_rate(s[f'spike_times_{kind}'][cell],event,cfg['plot_window_ms'],cfg[kind]['peth_bin_ms'])
                    grids[kind]=grid;trials[kind].setdefault(key,[]).append(rate)
                left,right=cfg['vm']['baseline_ms']
                baseline=(vm_grid>=left)&(vm_grid<=right)
                raw_mask=(s['raw_time']>=event+left)&(s['raw_time']<=event+right)
                scale=np.std(s['raw_dff'][raw_mask,cell],ddof=1)
                curve=event_locked_continuous(s['vm_time'],s['vm'][:,cell],event,vm_grid)
                if np.isfinite(scale) and scale>1e-12:
                    polarity=-1 if cfg['vm']['display_inverted'] else 1
                    trials['vm'].setdefault(key,[]).append(polarity*(curve-np.mean(curve[baseline]))/scale)
    figs=[];table=[]
    for kind,color,label,title in (('cs','#009E73','CS rate (Hz)','Population CS response'),('vm','#4C72B0','Vm (baseline SD)','Population Vm response'),('ss','#D55E00','SS rate (Hz)','Population SS rate')):
        if not trials[kind]:
            warnings.warn(f'No complete puff trials for {kind.upper()}');continue
        # One trial-mean per experiment/cell; equal cell weighting recovers the historical display.
        curves=np.array([np.mean(curves,axis=0) for curves in trials[kind].values()])
        mean=curves.mean(axis=0);sem=curves.std(axis=0,ddof=1)/np.sqrt(len(curves)) if len(curves)>1 else np.zeros_like(mean)
        grid=grids[kind];fig,ax=plt.subplots(figsize=(5.3,3.8),constrained_layout=True)
        ax.plot(grid,mean,color=color,lw=2.4);ax.fill_between(grid,mean-sem,mean+sem,color=color,alpha=.25)
        ax.axvline(0,color='#555555',ls='--',lw=1.5)
        if kind=='vm':ax.axhline(0,color='#999999',lw=1)
        ax.set(xlabel='Time from puff onset (ms)',ylabel=label,title=title)
        ax.text(.98,.98,f'n={len(curves)} experiment/cells',transform=ax.transAxes,ha='right',va='top',fontsize=8)
        style_xy_axes(ax);sns.despine(ax=ax);save_plot(fig,output,f'pooled_air_puff_{kind}_response');figs.append(fig)
        table.extend(dict(measure=kind,time_ms=time,mean=value,sem=error,n_cells=len(curves)) for time,value,error in zip(grid,mean,sem))
    return figs,pd.DataFrame(reports),pd.DataFrame(table)


def rate_sensitivity(windows,config,output):
    rows=[];refits=[]
    for bin_ms in config['rate_bins_ms']:
        target=f'ss_rate_{bin_ms:g}ms'
        for name,predictor in [('Vm r','vm_r'),('CS rate r',f'cs_rate_{bin_ms:g}ms')]:
            data=windows.copy()
            for column in (target,predictor):
                data[column]=data[column]-data.groupby('pair_id')[column].transform('mean')
            fit,complete=centered_fit(data,target,predictor)
            ci=fit.conf_int().iloc[0] if fit is not None else [np.nan,np.nan]
            rows.append(dict(bin_ms=bin_ms,model=name,estimate=fit.params.iloc[0] if fit is not None else np.nan,
                             p=fit.pvalues.iloc[0] if fit is not None else np.nan,ci_low=ci[0],ci_high=ci[1],n_observations=len(complete)))
    table=pd.DataFrame(rows);table['q']=bh_fdr(table.p)
    fig,axes=plt.subplots(1,2,figsize=(9,4.1),constrained_layout=True)
    for name,color in [('Vm r','#0072B2'),('CS rate r','#009E73')]:
        sub=table[table.model==name]
        axes[0].plot(sub.bin_ms,sub.estimate,'o-',color=color,label=name)
        for _,row in sub.iterrows():
            axes[0].annotate(qlabel(row.q),(row.bin_ms,row.estimate),xytext=(0,8),textcoords='offset points',ha='center',fontsize=7)
    for kind,color in [('ss','#333333'),('cs','#009E73')]:
        axes[1].plot(config['rate_bins_ms'],[windows[f'{kind}_zero_{b:g}ms'].median() for b in config['rate_bins_ms']],'o-',color=color,label=kind.upper())
    axes[0].axhline(0,color='#888888',ls='--');axes[0].set(ylabel='Standardized slope (β)',title='Separate single-predictor rate models\nExploratory BH-FDR across six tests')
    axes[1].set(ylabel='Median zero-bin fraction',title='Count sparsity diagnostic')
    for ax in axes:ax.set_xlabel('Rate bin (ms)');ax.legend(frameon=False);style_xy_axes(ax);sns.despine(ax=ax);ax.margins(y=.25)
    save_plot(fig,output,'multiscale_ss_rate_bin_sensitivity')
    return fig,table


def binned_pair_rate_metrics(a, b, start, end, bin_ms):
    """Pearson correlation of counts in complete, session-bounded equal-time bins.

    Dividing both count trains by the constant bin duration gives the same r.
    The incomplete final bin is discarded and constant/all-zero trains yield NaN.
    """
    if bin_ms <= 0 or end <= start:
        raise ValueError('Positive bin width and observed duration are required')
    n_bins = int(np.floor((end-start)/bin_ms + 1e-10))
    edges = start + np.arange(n_bins+1)*bin_ms
    stop = edges[-1]
    a, b = np.asarray(a,float), np.asarray(b,float)
    # Left-closed/right-open complete bins avoid including an event from the tail.
    ca = np.histogram(a[(a >= start) & (a < stop)], edges)[0] if n_bins else np.array([])
    cb = np.histogram(b[(b >= start) & (b < stop)], edges)[0] if n_bins else np.array([])
    return dict(r=pearson(ca,cb), n_bins=n_bins,
                count_i=int(ca.sum()), count_j=int(cb.sum()),
                zero_i=float(np.mean(ca==0)) if n_bins else np.nan,
                zero_j=float(np.mean(cb==0)) if n_bins else np.nan,
                jointly_occupied_bins=int(np.sum((ca>0)&(cb>0))),
                observed_bin_duration_s=n_bins*bin_ms/1000)


def session_rate_table(sessions, pair_sessions, rate_config):
    """Rate estimates measured in exactly each supplied observation's interval."""
    by_session = {(s['experiment_folder'],s['session_name']):s for s in sessions}
    rows=[]
    for _,pair in pair_sessions.iterrows():
        session=by_session[(pair.experiment,pair.session)]
        for bin_ms in rate_config['bins_ms']:
            row={key:pair[key] for key in ('experiment','experiment_name','pair_id','session',
                                          'cell_i','cell_j','duration_s','fs_hz','vm_r',
                                          'transverse_um','parasagittal_um')}
            row['bin_ms']=float(bin_ms)
            for key in ('start_ms','end_ms','analysis_window','session_duration_s'):
                if key in pair.index:row[key]=pair[key]
            start=pair['start_ms'] if 'start_ms' in pair.index else session['start']
            end=pair['end_ms'] if 'end_ms' in pair.index else session['end']
            for kind in ('ss','cs'):
                metrics=binned_pair_rate_metrics(session[f'spike_times_{kind}'][int(pair.i)],
                                                session[f'spike_times_{kind}'][int(pair.j)],
                                                start,end,bin_ms)
                row.update({f'{kind}_{key}':value for key,value in metrics.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def _eligible_rate_frame(table, kind, predictor, config):
    """Match complete cases before pair centering; retain zeros as real counts."""
    target=f'{kind}_r'
    minimum=config[f'min_{kind}_events']
    keep=observation_duration_mask(table,config) & (table[f'{kind}_n_bins'] >= config['min_bins'])
    keep &= (table[f'{kind}_count_i'] >= minimum) & (table[f'{kind}_count_j'] >= minimum)
    if predictor in ('ss_r','cs_r'):
        other=predictor[:2]
        other_minimum=config[f'min_{other}_events']
        keep &= (table[f'{other}_count_i'] >= other_minimum) & (table[f'{other}_count_j'] >= other_minimum)
        keep &= table[f'{other}_n_bins'] >= config['min_bins']
    frame=table.loc[keep].replace([np.inf,-np.inf],np.nan).dropna(subset=[target,predictor]).copy()
    # Extreme tiny-count sample correlations cannot be stabilized by clipping.
    epsilon=config['perfect_correlation_tolerance']
    frame=frame[np.abs(frame[target]) < 1-epsilon]
    if predictor in ('vm_r','ss_r','cs_r'):
        frame=frame[np.abs(frame[predictor]) < 1-epsilon]
    frame=frame[frame.groupby('pair_id')['session'].transform('nunique') >= config['min_sessions_per_pair']].copy()
    frame['target_z']=np.arctanh(frame[target])
    frame['predictor_z']=np.arctanh(frame[predictor]) if predictor in ('vm_r','ss_r','cs_r') else frame[predictor]
    return frame


def selected_rate_bins(kind,config):
    return list(config.get('outcome_bins_ms',{}).get(kind,config['bins_ms']))


def matched_rate_block(rate_table,kind,bin_ms,config):
    """Join the counterpart's selected timescale by exact pair/session identity."""
    other='cs' if kind=='ss' else 'ss'
    other_bins=selected_rate_bins(other,config)
    other_bin=bin_ms if bin_ms in other_bins else other_bins[0]
    block=rate_table[rate_table.bin_ms==bin_ms].copy()
    if other_bin!=bin_ms:
        keys=observation_keys(rate_table)
        columns=[c for c in rate_table.columns if c.startswith(f'{other}_')]
        counterpart=rate_table.loc[rate_table.bin_ms==other_bin,keys+columns]
        block=block.drop(columns=columns).merge(counterpart,on=keys,how='left',validate='one_to_one')
    return block,float(other_bin)


def timing_rate_frame(pair_sessions, rate_table, target, timing_kind, rate_kind, config):
    """Match STTC and rate coupling by exact session AND interval boundaries."""
    keys = observation_keys(pair_sessions)
    width = selected_rate_bins(rate_kind, config)[0]
    fields = [f'{rate_kind}_{field}' for field in ('r', 'n_bins', 'count_i', 'count_j')]
    counterpart = rate_table.loc[rate_table.bin_ms == width, keys + fields].rename(
        columns={field: f'rate_{field}' for field in fields})
    data = pair_sessions.merge(counterpart, on=keys, how='left', validate='one_to_one')
    rate_column = f'rate_{rate_kind}_r'
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[target, rate_column])
    keep = observation_duration_mask(data,config)
    keep &= data[f'rate_{rate_kind}_n_bins'] >= config['min_bins']
    keep &= np.abs(data[rate_column]) < 1-config['perfect_correlation_tolerance']
    for suffix in ('i', 'j'):
        keep &= data[f'{timing_kind}_count_{suffix}'] >= config[f'min_{timing_kind}_events']
        keep &= data[f'rate_{rate_kind}_count_{suffix}'] >= config[f'min_{rate_kind}_events']
    data = data.loc[keep].copy()
    data = data[data.groupby('pair_id')['session'].transform('nunique') >= config['min_sessions_per_pair']].copy()
    data['rate_z'] = np.arctanh(data[rate_column])
    data['target'] = data[target]-data.groupby('pair_id')[target].transform('mean')
    data['predictor'] = data.rate_z-data.groupby('pair_id').rate_z.transform('mean')
    return data, float(width)


def paired_rate_models(rate_table, config):
    """Fisher-z coupling slopes: within-pair physiology, between-pair geometry.

    All selected outcome/predictor slopes form one BH-FDR family. Higher event thresholds
    must be fitted/reported separately as sensitivity checks, never selected.
    """
    rows,refits,coverage_rows=[],[],[]
    for kind in ('ss','cs'):
        other='cs' if kind=='ss' else 'ss'
        for bin_ms in selected_rate_bins(kind,config):
            block,other_bin=matched_rate_block(rate_table,kind,bin_ms,config)
            other_label=f'{other.upper()} rate r ({other_bin:g} ms)' if 'outcome_bins_ms' in config else f'{other.upper()} rate r'
            model_specs=[('Vm r','vm_r','within_pair'),(other_label,f'{other}_r','within_pair'),
                         ('Transverse distance','transverse_um','between_pair'),
                         ('Parasagittal distance','parasagittal_um','between_pair')]
            outcome=f'{kind}_rate_{bin_ms:g}ms'
            for name,predictor,unit in model_specs:
                eligible=_eligible_rate_frame(block,kind,predictor,config)
                if unit=='within_pair':
                    data=eligible.copy()
                    # Center both variables on the exact same eligible sessions.
                    data['target']=data.target_z-data.groupby('pair_id').target_z.transform('mean')
                    data['predictor']=data.predictor_z-data.groupby('pair_id').predictor_z.transform('mean')
                else:
                    data=eligible.groupby(['experiment','pair_id'],as_index=False).agg(
                        target=('target_z','mean'),predictor=('predictor_z','median'))
                fit,complete=centered_fit(data,'target','predictor')
                n_exp=complete.experiment.nunique()
                inferential=fit is not None and n_exp>=config['min_inference_experiments']
                interval,ci_exploratory=effect_interval(fit,n_exp,config)
                window_label='5s' if config.get('min_window_duration_s')==5 else 'whole_session'
                rows.append(dict(kind=kind,outcome=outcome,bin_ms=bin_ms,model=name,unit=unit,analysis_window=window_label,
                                 estimate=float(fit.params.iloc[0]) if fit is not None else np.nan,
                                 ci_low=interval[0],ci_high=interval[1],ci_exploratory=ci_exploratory,
                                 p=float(fit.pvalues.iloc[0]) if inferential else np.nan,
                                 n_observations=len(complete),n_pair_sessions=len(eligible[['experiment','pair_id','session']].drop_duplicates()),
                                 n_pairs=eligible.pair_id.nunique(),n_experiments=n_exp,
                                 status='fit' if inferential else 'descriptive_few_experiments' if fit is not None else 'insufficient_experiments' if n_exp<3 else 'insufficient_variation'))
                coverage_rows.append(dict(kind=kind,bin_ms=bin_ms,model=name,n_pair_sessions=len(eligible),
                                          n_pairs=eligible.pair_id.nunique(),n_experiments=eligible.experiment.nunique(),
                                          median_min_event_count=finite_mean([]) if eligible.empty else float(np.minimum(eligible[f'{kind}_count_i'],eligible[f'{kind}_count_j']).median()),
                                          median_zero_bin_fraction=finite_mean([]) if eligible.empty else float(eligible[[f'{kind}_zero_i',f'{kind}_zero_j']].mean(axis=1).median()),
                                          median_jointly_occupied_bins=eligible[f'{kind}_jointly_occupied_bins'].median(),
                                          target_exact_or_near_perfect_rows=int((np.abs(block[f'{kind}_r'])>=1-config['perfect_correlation_tolerance']).sum())))
                for omitted in sorted(data.experiment.unique()):
                    refit,_=centered_fit(data[data.experiment!=omitted],'target','predictor',
                                        reference_scale=(complete.predictor.std(ddof=1),complete.target.std(ddof=1)))
                    refits.append(dict(kind=kind,outcome=outcome,model=name,omitted=omitted,
                                       estimate=float(refit.params.iloc[0]) if refit is not None else np.nan))
    effects=pd.DataFrame(rows)
    effects['q']=bh_fdr(effects.p.to_numpy())
    effects['fdr_family']=f'{len(effects)} primary paired-rate slopes'
    return effects,pd.DataFrame(refits,columns=['kind','outcome','model','omitted','estimate']),pd.DataFrame(coverage_rows)


def plot_paired_rate_models(effects, refits, coverage, kind, config, output):
    sub=effects[effects.kind==kind]
    other='cs' if kind=='ss' else 'ss'
    rows=[]
    for row in sub.to_dict('records'):
        row['refits']=refits.loc[(refits.kind==kind)&(refits.outcome==row['outcome'])&(refits.model==row['model']),'estimate'].dropna().to_numpy()
        row['annotation']=effect_annotation(row)
        rows.append(row)
    models=list(sub.model.drop_duplicates())
    colors=outcome_model_colors(kind,models,config)
    groups=[(f'{kind}_rate_{width:g}ms',f'{kind.upper()} rate r\n({width:g} ms)') for width in selected_rate_bins(kind,config)]
    fig,ax=plot_grouped_effect_forest(rows,groups,models,{name:name for name in models},colors,
        title=f'Associations with {kind.upper()} rate correlation (up to {sub.n_pairs.max()} pairs; {sub.n_experiments.max()} experiments)',
        subtitle='Separate linear regressions on Fisher-z correlations; Vm/spikes within pair, distances between pairs\n'
                 f'Bars: approximate 95% clustered t CI; pale dots: omit-one-folder refits; q: BH-FDR across {len(effects)} slopes',
        footnote=f'{"Matched 5-s" if config.get("min_window_duration_s")==5 else "Whole-session"} count correlations; ≥{config["min_ss_events"]} SS / ≥{config["min_cs_events"]} CS events per ROI; ≥{config["min_bins"]} full bins; counts in CSV.',
        x_label='Standalone standardized slope (β; Fisher-z coupling)')
    save_plot(fig,output,f'pooled_{kind}_rate_correlation_model_effects')
    return fig


def vm_association_models(pair_sessions,rate_table,config,rate_config=None):
    """Vm is the Fisher-z outcome; rate factors are optional legacy analyses."""
    if rate_config is None:rate_config=config
    data=pair_sessions.copy()
    keys=observation_keys(pair_sessions)
    include_rates=config.get('include_rate_predictors',True)
    for kind in (('ss','cs') if include_rates else ()):
        width=selected_rate_bins(kind,rate_config)[0]
        columns=[c for c in rate_table if c.startswith(f'{kind}_')]
        counterpart=rate_table.loc[rate_table.bin_ms==width,keys+columns]
        # Avoid collisions with session STTC/count metadata.
        counterpart=counterpart.rename(columns={c:f'rate_{c}' for c in columns})
        data=data.merge(counterpart,on=keys,how='left',validate='one_to_one')
    ss_dt,cs_dt=config['ss_predictor_ms'],config['cs_predictor_ms']
    specs=[(f'SS STTC ({ss_dt:g} ms)',f'ss_{ss_dt:g}ms','ss','sttc'),
           (f'CS STTC ({cs_dt:g} ms)',f'cs_{cs_dt:g}ms','cs','sttc')]
    if include_rates:
        specs += [(f'SS rate r ({selected_rate_bins("ss",rate_config)[0]:g} ms)','rate_ss_r','ss','rate'),
                  (f'CS rate r ({selected_rate_bins("cs",rate_config)[0]:g} ms)','rate_cs_r','cs','rate')]
    specs += [('Transverse distance','transverse_um',None,'distance'),
           ('Parasagittal distance','parasagittal_um',None,'distance')]
    rows,refits=[],[]
    epsilon=rate_config['perfect_correlation_tolerance']
    for name,predictor,kind,mode in specs:
        eligible=data[observation_duration_mask(data,rate_config)].replace([np.inf,-np.inf],np.nan).dropna(subset=['vm_r',predictor]).copy()
        eligible=eligible[np.abs(eligible.vm_r)<1-epsilon]
        if kind:
            prefix='rate_' if mode=='rate' else ''
            minimum=rate_config[f'min_{kind}_events']
            eligible=eligible[(eligible[f'{prefix}{kind}_count_i']>=minimum)&(eligible[f'{prefix}{kind}_count_j']>=minimum)]
        if mode=='rate':
            eligible=eligible[(eligible[f'rate_{kind}_n_bins']>=rate_config['min_bins'])&(np.abs(eligible[predictor])<1-epsilon)]
        eligible=eligible[eligible.groupby('pair_id')['session'].transform('nunique')>=rate_config['min_sessions_per_pair']].copy()
        eligible['target_z']=np.arctanh(eligible.vm_r)
        eligible['x']=np.arctanh(eligible[predictor]) if mode=='rate' else eligible[predictor]
        if mode=='distance':
            frame=eligible.groupby(['experiment','pair_id'],as_index=False).agg(target=('target_z','mean'),predictor=('x','median'))
        else:
            frame=eligible.copy()
            frame['target']=frame.target_z-frame.groupby('pair_id').target_z.transform('mean')
            frame['predictor']=frame.x-frame.groupby('pair_id').x.transform('mean')
        fit,complete=centered_fit(frame,'target','predictor')
        n_exp=complete.experiment.nunique()
        inferential=fit is not None and n_exp>=rate_config['min_inference_experiments']
        interval,ci_exploratory=effect_interval(fit,n_exp,rate_config)
        status='fit' if inferential else 'descriptive_few_experiments' if fit is not None else 'insufficient_data'
        rows.append(dict(outcome='vm_r',model=name,unit='between_pair' if mode=='distance' else 'within_pair',analysis_window=main_window_label(config),
                         estimate=float(fit.params.iloc[0]) if fit is not None else np.nan,
                         ci_low=interval[0],ci_high=interval[1],ci_exploratory=ci_exploratory,
                         p=float(fit.pvalues.iloc[0]) if inferential else np.nan,
                         n_observations=len(complete),n_pair_sessions=len(eligible[['experiment','pair_id','session']].drop_duplicates()),n_pairs=eligible.pair_id.nunique(),
                         n_experiments=n_exp,status=status))
        for omitted in sorted(frame.experiment.unique()):
            refit,_=centered_fit(frame[frame.experiment!=omitted],'target','predictor',
                                reference_scale=(complete.predictor.std(ddof=1),complete.target.std(ddof=1)))
            refits.append(dict(outcome='vm_r',model=name,omitted=omitted,estimate=float(refit.params.iloc[0]) if refit is not None else np.nan))
    effects=pd.DataFrame(rows)
    effects['q']=bh_fdr(effects.p.to_numpy())
    effects['fdr_family']=f'{len(effects)} standalone Vm association slopes'
    return effects,pd.DataFrame(refits,columns=['outcome','model','omitted','estimate'])


def plot_vm_associations(effects, refits, config, output):
    fig = make_forest(effects, refits, 'vm', config)
    stem = 'pooled_vm_correlation_model_effects'
    save_plot(fig, output, stem, config)
    write_caption(output, stem, forest_caption(effects, 'vm', config))
    return fig


def plot_association_summary(pairs, stats, vm_effects, vm_refits, model_outputs, config, output):
    effects = {'vm': vm_effects, **{kind: result[0] for kind, result in model_outputs.items()}}
    refits = {'vm': vm_refits, **{kind: result[1] for kind, result in model_outputs.items()}}
    fig = make_summary(pairs, stats, effects, refits, config)
    stem = 'pooled_association_summary'
    save_plot(fig, output, stem, config)
    caption = rho_caption(stats)+'\nTop: one point per eligible pair; descriptive OLS line, XYZ distance with XY fallback if needed.\n'
    for kind in ('vm', 'cs', 'ss'):
        caption += '\n'+kind.upper()+': '+forest_caption(effects[kind], kind, config)
    write_caption(output, stem, caption)
    return fig


def recovery_audit(reference, output):
    """Compare surviving historical tables with recomputation; never replace old results."""
    reference, output = Path(reference), Path(output)
    rows = []
    old_path = reference/'multiscale_ss_pair_distance_coverage.csv'
    new_path = output/'pooled_spatial_unique_pair_summary.csv'
    if old_path.exists() and new_path.exists():
        old, new = pd.read_csv(old_path), pd.read_csv(new_path)
        matched = old.merge(new, left_on=['experiment','cell_i','cell_j'],
                            right_on=['experiment_name','cell_i','cell_j'], suffixes=('_old','_new'))
        for label, old_key, new_key in (
            ('Physical distance (µm)','distance_model_um','distance_um'),
            ('Mean session SS STTC, 1 ms','ss_sttc','ss_1ms'),
            ('Mean session CS STTC, 10 ms','cs_sttc','cs_10ms'),
            ('Fisher-pooled Vm Pearson r','vm_r_old','vm_r_new'),
        ):
            delta = (matched[old_key]-matched[new_key]).abs().dropna()
            rows.append(dict(measure=label,n_matched=len(delta),
                             median_absolute_difference=delta.median(),max_absolute_difference=delta.max()))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output/'recovery_numerical_comparison.csv', index=False)
    ledger = reference/'recovered_export_manifest.csv'
    if ledger.exists():
        manifest=pd.read_csv(ledger)
        manifest=manifest[~manifest.source.map(lambda p:Path(p).name.startswith('._'))].copy()
        manifest['local_hash_matches'] = manifest.apply(lambda row: hashlib.sha256(Path(row.local_copy).read_bytes()).hexdigest()==row.sha256, axis=1)
        manifest['source_still_matches'] = manifest.apply(lambda row: hashlib.sha256(Path(row.source).read_bytes()).hexdigest()==row.sha256 if Path(row.source).exists() else False, axis=1)
        manifest.to_csv(output/'historical_export_integrity.csv', index=False)
        if not manifest.local_hash_matches.all() or not manifest.source_still_matches.all():
            warnings.warn('Historical-export integrity mismatch; inspect historical_export_integrity.csv')
    return comparison
