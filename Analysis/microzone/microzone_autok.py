"""Activity-only K selection and post-hoc, explicitly descriptive band geometry."""

from .slide_style import slide_plot
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, silhouette_score
from microzone.tools import benchmark as b


def select_affinity_k(affinity,k_values,algorithm,minimum_size,seed):
    """Maximum silhouette among size-valid partitions; lowest K breaks ties."""
    if not np.isfinite(affinity).all():return None
    n=len(affinity);values=affinity[np.triu_indices(n,1)]
    if not len(values) or np.ptp(values)<=1e-10:return None
    choices=[]
    for k in k_values:
        if k<2 or k>=n or k*minimum_size>n:continue
        labels,distance,_=b.cluster_similarity(affinity,k,algorithm,seed)
        if len(np.unique(labels))!=k or min(np.sum(labels==g) for g in np.unique(labels))<minimum_size:continue
        score=float(silhouette_score(distance,labels,metric='precomputed'))
        if np.isfinite(score):choices.append(dict(k=int(k),labels=labels,silhouette=score))
    return min(choices,key=lambda x:(-x['silhouette'],x['k'])) if choices else None


def reselected_bootstrap(evidence,config,k_values,full_labels,minimum_size,seed):
    """Repeat the entire K search on each paired-session/null-refitted draw."""
    names=b._view_subset(evidence,True,config);n=len(full_labels)
    count=min(evidence.bootstrap_views[name].shape[0] for name in names)
    rows=[];co=np.zeros((n,n));valid=0
    for draw in range(count):
        views={name:evidence.bootstrap_views[name][draw] for name in names}
        variable=all(np.isfinite(m).all() for m in views.values()) and any(np.ptp(m[np.triu_indices(n,1)])>1e-10 for m in views.values())
        fitted=None
        if variable:
            affinity=b.fuse_views(views,config['fusion'],config['weight_scheme'],evidence.reliability,config['snf_neighbors'])
            fitted=select_affinity_k(affinity,k_values,config['algorithm'],minimum_size,seed+draw+1)
        if fitted is None:rows.append(dict(draw=draw,k=np.nan,ARI=np.nan,status='no size-valid variable partition'));continue
        labels=fitted['labels'];co+=(labels[:,None]==labels[None,:]);valid+=1
        rows.append(dict(draw=draw,k=fitted['k'],ARI=adjusted_rand_score(full_labels,labels),status='valid'))
    frame=pd.DataFrame(rows);co=co/valid if valid else np.full_like(co,np.nan)
    values=co[np.triu_indices(n,1)]
    return dict(draws=frame,coassignment=co,valid_fraction=valid/max(1,count),
        median_ARI=float(frame.ARI.median()) if valid else np.nan,
        PAC=float(np.mean((values>.1)&(values<.9))) if valid else np.nan)


@slide_plot
def plot_cluster_count_selection(result):
    fig,axes=plt.subplots(2,2,figsize=(13,10),layout='constrained')
    for column,(signal,color) in enumerate([('CS','#009E73'),('Vm','#4C72B0')]):
        key=signal.lower();table=result.get(key+'_candidates',pd.DataFrame());solution=result[key+'_solution']
        selected=int(result['summary'].set_index('signal').loc[signal,'k'])
        if not table.empty and 'k' in table:
            good=table.get('K_size_eligible',pd.Series(True,index=table.index)).astype(bool)
            ordered=table.sort_values('k')
            eligible=good.reindex(ordered.index)
            axes[0,column].plot(ordered.k,ordered.silhouette.where(eligible),'o-',color=color,label='Size-valid silhouette')
            if (~good).any():axes[0,column].scatter(table.loc[~good,'k'],table.loc[~good,'silhouette'],marker='x',color='gray',zorder=4,label='Excluded: undersized group')
            axes[0,column].axvline(selected,color='0.3',ls='--',lw=1,label=f'Selected K={selected}')
            axes[0,column].set_xticks(sorted(table.k.unique()));axes[0,column].legend(frameon=False,fontsize=8)
        axes[0,column].set(title=f'{signal}: activity-only K selection',xlabel='Candidate K',ylabel='Silhouette')
        diagnostic=solution.get('automatic_k')
        if diagnostic is not None:
            frame=diagnostic['draws'];counts=frame.k.value_counts().sort_index()/len(frame)
            axes[1,column].bar(counts.index,counts.values,color=color,width=.65)
            axes[1,column].set_xticks(sorted(table.k.unique()))
            axes[1,column].text(.02,.98,f'Reselected ARI={diagnostic["median_ARI"]:.2f}; PAC={diagnostic["PAC"]:.2f}\nValid draws={diagnostic["valid_fraction"]:.1%}',transform=axes[1,column].transAxes,va='top',fontsize=9)
        else:axes[1,column].text(.5,.5,'Fixed K; no automatic search',ha='center',transform=axes[1,column].transAxes)
        axes[1,column].set(xlabel='K reselected in session bootstrap',ylabel='Fraction of all bootstrap draws',ylim=(0,1.16))
        for ax in axes[:,column]:
            ax.spines[['top','right']].set_visible(False);ax.tick_params(direction='out')
    fig.suptitle('Automatic K: selection versus reproducibility\nCoordinates never select K; a winning candidate need not be a supported subdivision',fontsize=13)
    return fig


def band_geometry(xy,labels,ml_angle_deg=45.,parasagittal_angle_deg=135.):
    """Post-hoc geometry on raw points, NOT on the filled visualization polygons."""
    xy=np.asarray(xy,float)[:,:2];labels=np.asarray(labels);groups=np.unique(labels)
    if len(groups)<2 or not np.isfinite(xy).all():return dict(band_score=np.nan,ML_eta2=np.nan,P_eta2=np.nan,within_P_over_ML=np.nan)
    angles=np.deg2rad([ml_angle_deg,parasagittal_angle_deg]);projection=xy@np.column_stack([np.cos(angles),np.sin(angles)]).T
    total=((projection-projection.mean(axis=0))**2).sum(axis=0);within=np.zeros(2)
    for group in groups:
        x=projection[labels==group];within+=((x-x.mean(axis=0))**2).sum(axis=0)
    eta=np.divide(total-within,total,out=np.full(2,np.nan),where=total>1e-12)
    return dict(band_score=float(eta[0]-eta[1]),ML_eta2=float(eta[0]),P_eta2=float(eta[1]),
        within_P_over_ML=float(np.sqrt(within[1]/within[0])) if within[0]>1e-12 else np.nan)


def band_permutation_test(xy,labels,draws,seed,ml_angle_deg=45.,parasagittal_angle_deg=135.):
    observed=band_geometry(xy,labels,ml_angle_deg,parasagittal_angle_deg);rng=np.random.default_rng(seed)
    if not np.isfinite(observed['band_score']):return dict(observed,band_permutation_p=np.nan)
    null=np.array([band_geometry(xy,rng.permutation(labels),ml_angle_deg,parasagittal_angle_deg)['band_score'] for _ in range(draws)])
    return dict(observed,band_permutation_p=float((1+np.sum(null>=observed['band_score']))/(draws+1)))
