"""Ozden-style event-sequence meta-k-means control, explicitly an adaptation.

Unlike calcium movies, these inputs are detected CS trains binned at 50/100 ms.
Spherical k-means starts at k=3, repeats 1,000 random initializations, retains
complete-link >80% co-assignment cores, and greedily merges to improve Dunn's
index. Singleton cores remain unassigned. Initialization agreement is NOT a
session bootstrap; the main bank provides sampling-stability validation.
"""

from microzone.paths import managed_output_dir
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from spike_analysis.config import load_settings, resolve_named_data_folders
from microzone.tools import benchmark as b


def meta_partition(correlation, n_starts=1000, seed=19):
    n=len(correlation); rng=np.random.default_rng(seed)
    values,vectors=np.linalg.eigh(correlation)
    features=vectors*np.sqrt(np.maximum(values,0))[None,:]
    features/=np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
    k=min(3,n)
    centers=features[np.argsort(rng.random((n_starts,n)),axis=1)[:,:k]]
    old=None
    for _ in range(100):
        labels=np.einsum('nd,rkd->rnk',features,centers).argmax(axis=2)
        if old is not None and np.array_equal(old,labels): break
        weights=labels[:,:,None]==np.arange(k)[None,None,:]
        updated=np.einsum('rnk,nd->rkd',weights.astype(float),features)
        norms=np.linalg.norm(updated,axis=2,keepdims=True)
        centers=np.where(norms>1e-12,updated/np.maximum(norms,1e-12),centers)
        old=labels.copy()
    co=np.mean(labels[:,:,None]==labels[:,None,:],axis=0)
    distance=np.clip(1-correlation,0,2); np.fill_diagonal(distance,0)
    core=fcluster(linkage(squareform(1-co,checks=False),method='complete'),.199999,criterion='distance')
    groups=[np.flatnonzero(core==v) for v in np.unique(core) if np.sum(core==v)>=2]
    def dunn(parts):
        if len(parts)<2: return np.nan
        diameter=max(np.max(distance[np.ix_(g,g)]) for g in parts)
        separation=min(np.min(distance[np.ix_(parts[i],parts[j])])
                       for i in range(len(parts)) for j in range(i))
        return float(separation/max(diameter,1e-12))
    score=dunn(groups)
    while len(groups)>2:
        choices=[]
        for i in range(len(groups)):
            for j in range(i):
                merged=[g for q,g in enumerate(groups) if q not in [i,j]]+[np.r_[groups[i],groups[j]]]
                choices.append((dunn(merged),merged))
        best,merged=max(choices,key=lambda item:item[0])
        if best<=score: break
        score=best; groups=merged
    final=np.zeros(n,int)
    for i,g in enumerate(groups,1): final[g]=i
    return final,co,score


def run_control():
    settings=load_settings(); cfg=dict(settings['microzone_benchmark'])
    cfg['datasets']=resolve_named_data_folders(settings)
    out=managed_output_dir(Path(settings['_settings_path']).parent/cfg['output_folder'])
    rows=[]
    for name,path in cfg['datasets'].items():
        try:
            d=b.load_dataset(path,name,min_cs_rate_hz=cfg['min_cs_rate_hz'],min_cs_snr_mean=cfg.get('min_cs_snr_mean'))
        except FileNotFoundError as exc:
            rows.append(dict(dataset=name,status='UNAVAILABLE',reason=str(exc)))
            continue
        for width in [50.,100.]:
            for masked in [False,True]:
                blocks=[]
                for s in d.sessions:
                    edges=np.arange(s.time_ms[0],s.time_ms[-1],width)
                    counts=np.asarray([np.histogram(t,edges)[0] for t in s.spike_times_cs],float)
                    keep=np.ones(counts.shape[1],bool)
                    if masked:
                        for event in s.puff_times_ms:
                            keep &= ~((edges[1:]>event+cfg['puff_mask_window_ms'][0]) &
                                      (edges[:-1]<event+cfg['puff_mask_window_ms'][1]))
                    blocks.append(counts[:,keep])
                corr=b._profile_similarity(np.concatenate(blocks,axis=1))
                labels,co,score=meta_partition(corr)
                assigned=labels>0; groups=len(np.unique(labels[assigned]))
                row=dict(dataset=name,bin_ms=width,puff_masked=masked,k=groups,
                         assigned_cells=int(assigned.sum()),total_cells=len(labels),Dunn_index=score,
                         inference='initialization consensus only; no session-bootstrap claim')
                if groups>=2 and d.coordinates_xy_um is not None:
                    row.update(b.spatial_compactness_test(d.coordinates_xy_um[assigned],labels[assigned],n_permutations=10000))
                rows.append(row)
                pd.DataFrame(dict(cell=d.cell_names,cluster=labels,assigned=assigned)).to_csv(
                    out/f'{name}_metakmeans_{int(width)}ms_mask{int(masked)}_memberships.csv',index=False)
                print('META-KMEANS',name,width,masked,'groups',groups,'assigned',int(assigned.sum()),flush=True)
    table=pd.DataFrame(rows)
    from microzone.tools.benchmark_bank import fdr
    table['spatial_q_BH']=fdr(table.get('spatial_permutation_p_compact',pd.Series(np.nan,index=table.index)))
    table.to_csv(out/'publication_metakmeans_controls.csv',index=False)
    return table


if __name__=='__main__': run_control()
