"""Exploratory, matched-interval Vm band/window sensitivity for the pooled bank."""
from __future__ import annotations

import copy
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .io import load_session
from .subthreshold import build_subthreshold_dataset, _sos_filter_with_padding, _downsample
from .synchrony import sttc, bh_fdr
from . import pooled_recovery as pool


def band_key(band):
    return f'{band[0]:g}–{band[1]:g} Hz'


def intervals(start, end, seconds):
    """Complete non-overlapping intervals, or the one observed whole session."""
    if seconds == 'session':
        return [(float(start), float(end))]
    width = float(seconds)*1000
    count = int(np.floor((end-start)/width+1e-10))
    return [(start+k*width, start+(k+1)*width) for k in range(count)]


def mask_first_dataset(raw, settings):
    """Sensitivity control: interpolate spikes before any frequency filtering.

    The canonical pipeline high-passes before interpolation. This alternative
    prevents that high-pass operation from spreading spike transients outside
    their exclusion masks. It is reported separately, not silently substituted.
    """
    local=copy.deepcopy(settings)
    local['subthreshold'].update(highpass_enabled=False,lowpass_enabled=False,downsample_enabled=False)
    processed=build_subthreshold_dataset([raw],local)[0]
    cfg=settings['subthreshold'];values=processed['despiked'].copy()
    for column in range(values.shape[1]):
        trace=values[:,column]
        if cfg['highpass_enabled']:
            trace=_sos_filter_with_padding(trace,raw['fs'],cfg['highpass_cutoff_hz'],cfg['highpass_order'],'highpass',cfg['filter_padding_ms'])
        if cfg['lowpass_enabled']:
            trace=_sos_filter_with_padding(trace,raw['fs'],cfg['lowpass_cutoff_hz'],cfg['lowpass_order'],'lowpass',cfg['filter_padding_ms'])
        values[:,column]=trace
    if cfg['downsample_enabled']:
        values,time,_=_downsample(values,raw['time_ms'],raw['fs'],cfg['downsample_target_hz'])
    else:time=raw['time_ms']
    return dict(analysis_vm=values,analysis_vm_time_ms=time)


def extract(sessions, settings, config, sweep, output):
    """Reload each raw acquisition once; apply each band to its original trace.

    Filtering uses the shared spike-masked, source-mask-aware representation on
    the full observed session, never a previously band-passed Vm or each short
    window independently. All bands share exactly the same intervals/targets.
    """
    rows, report = [], []
    bands = sweep['bands_hz']
    for number, compact in enumerate(sessions, 1):
        print(f'Vm sweep preprocessing {number}/{len(sessions)}: '
              f'{compact["experiment_name"]}/{compact["session_name"]}', flush=True)
        raw = load_session(Path(compact['npz_path']), Path(compact['experiment_folder']),
                           initial_blank_ms=config['initial_blank_ms'], final_blank_ms=config['final_blank_ms'])
        local_rows = []
        for i, j in combinations(range(len(raw['cell_names'])), 2):
            names = sorted((raw['cell_names'][i], raw['cell_names'][j]))
            for seconds in sweep['windows_s']:
                for start, end in intervals(float(raw['time_ms'][0]), float(raw['time_ms'][-1]), seconds):
                    row = dict(experiment=compact['experiment_folder'], pair_id=json.dumps([compact['experiment_folder'], *names]),
                               session=compact['session_name'], i=i, j=j,
                               window='whole session' if seconds == 'session' else f'{seconds:g} s',
                               start_ms=start, end_ms=end, duration_s=(end-start)/1000,
                               session_duration_s=(raw['time_ms'][-1]-raw['time_ms'][0])/1000)
                    for kind, dt, rate_bin in (('ss', 1., 100.), ('cs', 10., 1000.)):
                        trains = [np.asarray(raw[f'spike_times_{kind}'][k]) for k in (i,j)]
                        a,b = [t[(t>=start)&(t<end)] for t in trains]
                        row[f'{kind}_count'] = min(len(a),len(b))
                        row[f'{kind}_sttc'] = sttc(a,b,start,end,dt)
                        metrics = pool.binned_pair_rate_metrics(a,b,start,end,rate_bin)
                        row[f'{kind}_rate'] = metrics['r']
                        row[f'{kind}_bins'] = metrics['n_bins']
                        row[f'{kind}_rate_count'] = min(metrics['count_i'],metrics['count_j'])
                    local_rows.append(row)
        for band in bands:
            key = band_key(band)
            local_settings = copy.deepcopy(settings)
            local_settings['subthreshold'].update(highpass_cutoff_hz=band[0],lowpass_cutoff_hz=band[1])
            if band[1] >= raw['fs']/2:
                raise ValueError(f'{key} exceeds Nyquist for {raw["npz_path"]}')
            try:
                processed = (mask_first_dataset(raw,local_settings) if sweep.get('mask_before_filter',False)
                             else build_subthreshold_dataset([raw],local_settings)[0])
                time, vm = processed['analysis_vm_time_ms'], processed['analysis_vm']
                for row in local_rows:
                    left,right = np.searchsorted(time,[row['start_ms'],row['end_ms']])
                    row[key] = pool.pearson(vm[left:right,row['i']],vm[left:right,row['j']])
                report.append(dict(experiment=compact['experiment_folder'],session=compact['session_name'],band=key,status='processed'))
                del processed
            except Exception as exc:
                # Explicit failures; no silent drop of a band-specific session.
                for row in local_rows:row[key]=np.nan
                report.append(dict(experiment=compact['experiment_folder'],session=compact['session_name'],band=key,status='failed',reason=str(exc)))
        rows.extend(local_rows)
        del raw
    table,report = pd.DataFrame(rows),pd.DataFrame(report)
    table.to_csv(Path(output)/'vm_band_window_observations.csv',index=False)
    report.to_csv(Path(output)/'vm_band_window_preprocessing.csv',index=False)
    return table,report


def nested_ridge(x, y, groups, alphas):
    """Exact univariate ridge; scaling and alpha choice use training folds only.

    Vectorize independent band predictors and penalties to avoid tens of
    thousands of identical sklearn pipeline constructions. No band/window is
    selected inside or outside this routine; all prespecified cells are reported.
    """
    x,y,groups = np.asarray(x,float),np.asarray(y,float),np.asarray(groups)
    alphas=np.asarray(alphas,float)
    prediction=np.full_like(x,np.nan)
    baseline=np.full(len(y),np.nan)
    selections=[]
    def predict(train,test):
        mean=x[train].mean(axis=0)
        scale=x[train].std(axis=0)
        scale=np.where(scale<1e-12,1.,scale)
        a=(x[train]-mean)/scale
        b=(x[test]-mean)/scale
        ym=y[train].mean()
        coefficient=(a.T@(y[train]-ym))[:,None]/((a*a).sum(axis=0)[:,None]+alphas[None,:])
        return ym+b[:,:,None]*coefficient[None,:,:]
    for experiment in sorted(set(groups)):
        train=np.flatnonzero(groups!=experiment);test=np.flatnonzero(groups==experiment)
        cv=GroupKFold(n_splits=min(5,len(set(groups[train]))))
        loss=np.zeros((x.shape[1],len(alphas)))
        for a,b in cv.split(x[train],y[train],groups[train]):
            inner_train,inner_test=train[a],train[b]
            proposed=predict(inner_train,inner_test)
            loss+=((y[inner_test,None,None]-proposed)**2).sum(axis=0)
        best=loss.argmin(axis=1)
        proposed=predict(train,test)
        prediction[test]=proposed[:,np.arange(x.shape[1]),best]
        baseline[test]=y[train].mean()
        selections.extend(dict(omitted=experiment,band_index=k,alpha=alphas[v]) for k,v in enumerate(best))
    return prediction,baseline,pd.DataFrame(selections)


def fit(table, sweep, rate_config, output):
    """Band-matched cohorts at each outcome/window; all tests corrected jointly."""
    bands=[band_key(b) for b in sweep['bands_hz']]
    outcomes=['ss_sttc','cs_sttc','ss_rate','cs_rate']
    results,folds,coverage,fold_errors=[],[],[],[]
    epsilon=rate_config['perfect_correlation_tolerance']
    windows=['whole session' if s=='session' else f'{s:g} s' for s in sweep['windows_s']]
    for outcome in outcomes:
        kind=outcome[:2]
        is_rate=outcome.endswith('rate')
        for window in windows:
            source=table[table.window==window].copy()
            keep=(source.session_duration_s>=rate_config['min_session_duration_s'])
            keep &= source[f'{kind}_rate_count' if is_rate else f'{kind}_count']>=rate_config[f'min_{kind}_events']
            if is_rate:
                keep &= source[f'{kind}_bins']>=rate_config['min_bins']
                keep &= source[outcome].abs()<1-epsilon
            # The identical complete-case cohort is used across bands in this cell.
            data=source[keep].replace([np.inf,-np.inf],np.nan).dropna(subset=[outcome,*bands]).copy()
            data=data[(data[bands].abs()<1-epsilon).all(axis=1)]
            data=data[data.groupby('pair_id').session.transform('nunique')>=rate_config['min_sessions_per_pair']].copy()
            coverage.append(dict(outcome=outcome,window=window,n_candidate=len(source),n_eligible=len(data),
                                 n_pairs=data.pair_id.nunique(),n_experiments=data.experiment.nunique(),
                                 reason='fewer than required full rate bins' if is_rate and not source.empty and source[f'{kind}_bins'].max()<rate_config['min_bins'] else ''))
            data['target']=np.arctanh(data[outcome]) if is_rate else data[outcome]
            for band in bands:data[band]=np.arctanh(data[band])
            # Within-pair centering is an association operation only. Prediction
            # uses absolute coupling; no held-out target/pair mean is available.
            centered=data.copy()
            for column in ['target',*bands]:
                centered[column]=data[column]-data.groupby('pair_id')[column].transform('mean')
            n_exp=data.experiment.nunique()
            can_predict=n_exp>=4 and len(data)>n_exp
            if can_predict:
                predicted,baseline,selected=nested_ridge(data[bands].to_numpy(),data.target.to_numpy(),
                                                        data.experiment.to_numpy(),sweep['ridge_alphas'])
                selected['outcome'],selected['window']=outcome,window
                selected['band']=selected.band_index.map(dict(enumerate(bands)))
                folds.extend(selected.to_dict('records'))
            for k,band in enumerate(bands):
                fitted,complete=pool.centered_fit(centered,'target',band)
                infer=fitted is not None and n_exp>=rate_config['min_inference_experiments']
                ci=fitted.conf_int().iloc[0].to_numpy() if infer else [np.nan,np.nan]
                score,p,lo,hi,balanced=np.nan,np.nan,np.nan,np.nan,np.nan
                if can_predict:
                    loss=(data.target.to_numpy()-predicted[:,k])**2
                    base_loss=(data.target.to_numpy()-baseline)**2
                    exp=data.experiment.to_numpy()
                    sums=np.array([(loss[exp==e].sum(),base_loss[exp==e].sum()) for e in sorted(set(exp))])
                    sizes=np.array([np.sum(exp==e) for e in sorted(set(exp))])
                    balanced=1-np.mean(sums[:,0]/sizes)/np.mean(sums[:,1]/sizes) if sums[:,1].sum()>1e-20 else np.nan
                    for index,experiment in enumerate(sorted(set(exp))):
                        fold_errors.append(dict(outcome=outcome,window=window,band=band,experiment=experiment,
                                                n_observations=sizes[index],squared_error=sums[index,0],
                                                baseline_squared_error=sums[index,1],
                                                error_improvement=sums[index,1]-sums[index,0]))
                    if sums[:,1].sum()>1e-20:
                        score=1-sums[:,0].sum()/sums[:,1].sum()
                        if n_exp>=rate_config['min_inference_experiments']:
                            p=pool.signflip_p(sums[:,1]-sums[:,0],np.random.default_rng(sweep['seed']))
                        rng=np.random.default_rng(sweep['seed'])
                        draws=sums[rng.integers(0,n_exp,(sweep['bootstrap_draws'],n_exp))].sum(axis=1)
                        boot=1-draws[:,0]/np.where(draws[:,1]>1e-20,draws[:,1],np.nan)
                        lo,hi=np.nanquantile(boot,[.025,.975])
                low=sweep['bands_hz'][k][0]
                median_cycles=low*data.duration_s.median() if len(data) else np.nan
                results.append(dict(outcome=outcome,window=window,band=band,n_observations=len(data),
                                    n_pairs=data.pair_id.nunique(),n_experiments=n_exp,
                                    beta=float(fitted.params.iloc[0]) if fitted is not None else np.nan,
                                    ci_low=ci[0],ci_high=ci[1],p=float(fitted.pvalues.iloc[0]) if infer else np.nan,
                                    oof_r2=score,experiment_balanced_oof_r2=balanced,
                                    p_prediction=p,oof_ci_low=lo,oof_ci_high=hi,
                                    median_low_cutoff_cycles=median_cycles,short_for_low_cutoff=bool(median_cycles<3),
                                    status='fit' if infer else 'descriptive_few_experiments' if fitted is not None else 'insufficient_data'))
            print(f'Vm sweep fitted {outcome}, {window}: {len(data)} observations / {n_exp} folders',flush=True)
    results=pd.DataFrame(results)
    results['q']=bh_fdr(results.p.to_numpy())
    results['q_prediction']=bh_fdr(results.p_prediction.to_numpy())
    results.to_csv(Path(output)/'vm_band_window_model_results.csv',index=False)
    pd.DataFrame(folds).to_csv(Path(output)/'vm_band_window_selected_penalties.csv',index=False)
    pd.DataFrame(fold_errors).to_csv(Path(output)/'vm_band_window_heldout_errors.csv',index=False)
    pd.DataFrame(coverage).to_csv(Path(output)/'vm_band_window_eligibility.csv',index=False)
    return results,pd.DataFrame(coverage)


def plot(results,sweep,output):
    bands=[band_key(b) for b in sweep['bands_hz']]
    windows=['whole session' if s=='session' else f'{s:g} s' for s in sweep['windows_s']]
    names={'ss_sttc':'SS STTC (1 ms)','cs_sttc':'CS STTC (10 ms)',
           'ss_rate':'SS rate r (100 ms)','cs_rate':'CS rate r (1000 ms)'}
    for metric,stem,title in [('beta','vm_band_window_associations','Within-pair association with Vm coupling'),
                              ('oof_r2','vm_band_window_prediction','Prediction of coupling in held-out experiments')]:
        fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
        maximum=max(.1,float(np.nanmax(np.abs(results[metric]))) if results[metric].notna().any() else .1)
        for ax,(outcome,name) in zip(axes.flat,names.items()):
            sub=results[results.outcome==outcome]
            values=sub.pivot(index='band',columns='window',values=metric).reindex(index=bands,columns=windows)
            shown=values.to_numpy()
            cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#eeeeee')
            # No significant-looking rescaling separately for each outcome.
            mesh=ax.imshow(np.ma.masked_invalid(shown),cmap=cmap,vmin=-maximum,vmax=maximum,aspect='auto')
            for i,band in enumerate(bands):
                for j,window in enumerate(windows):
                    row=sub[(sub.band==band)&(sub.window==window)].iloc[0]
                    q=row.q if metric=='beta' else row.q_prediction
                    mark='*' if np.isfinite(q) and q<.05 else ''
                    value=shown[i,j]
                    caution='†' if row.n_experiments<10 else ''
                    label=f'{value:+.2f}{mark}{caution}' if np.isfinite(value) else 'NA'
                    ax.text(j,i,label,ha='center',va='center',fontsize=9,
                            color='white' if np.isfinite(value) and abs(value)>.65*maximum else 'black')
            counts=sub.groupby('window').n_experiments.first()
            ax.set_xticks(range(len(windows)),[f'{w}\n{int(counts[w])} folders' for w in windows],fontsize=9)
            ax.set_yticks(range(len(bands)),bands)
            ax.tick_params(bottom=True,left=True,direction='out',length=4)
            ax.set_title(name,fontsize=12)
            ax.set_xlabel('Matched Vm / spike analysis interval')
        fig.colorbar(mesh,ax=axes.ravel().tolist(),shrink=.65,label='Standardized slope β' if metric=='beta' else 'OOF R² relative to training-fold mean')
        fig.suptitle(title+' — exploratory band/window sweep\n'
                     '* BH-FDR across the full sweep; † <10 folders (descriptive only); gray = insufficient data\n'
                     'Cohort matched across bands within each column; window lengths can have different cohorts',fontsize=12)
        pool.save_plot(fig,output,stem)
    return results.sort_values('oof_r2',ascending=False)
