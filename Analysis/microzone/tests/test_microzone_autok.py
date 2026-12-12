from types import SimpleNamespace
import numpy as np
import pytest
from microzone.tools.benchmark import DatasetEvidence
from microzone.microzone_autok import select_affinity_k,reselected_bootstrap,band_geometry
from microzone.microzone import _method_configuration,_cluster_evidence


def blocks(k,n_each=4):
    a=np.full((k*n_each,k*n_each),.05)
    for group in range(k):a[group*n_each:(group+1)*n_each,group*n_each:(group+1)*n_each]=.9
    np.fill_diagonal(a,1.)
    return a


def test_activity_only_auto_k_recovers_three_blocks_and_rejects_singletons():
    fitted=select_affinity_k(blocks(3),range(2,7),'spectral',2,123)
    assert fitted['k']==3
    assert min(np.unique(fitted['labels'],return_counts=True)[1])>=2
    assert select_affinity_k(np.full((8,8),.5),range(2,5),'spectral',2,123) is None


def test_reselection_does_not_hide_k_uncertainty_or_invalid_draws():
    three=blocks(3);two=blocks(2,n_each=6);constant=np.full((12,12),.1);np.fill_diagonal(constant,1.)
    evidence=DatasetEvidence(SimpleNamespace(cell_names=list(range(12))),{'baseline_sttc':three},
        {'baseline_sttc':np.asarray([three,two,three,two,constant])},{},{})
    config=_method_configuration('baseline_only','spectral',{})
    labels=select_affinity_k(three,range(2,5),'spectral',2,1)['labels']
    d=reselected_bootstrap(evidence,config,range(2,5),labels,2,1)
    assert set(d['draws'].k.dropna())=={2,3}
    assert d['valid_fraction']==.8 and d['draws'].ARI.isna().sum()==1
    assert d['median_ARI']<1 and 0<d['PAC']<1


def test_geometry_is_posthoc_directional_and_label_invariant():
    ml=np.array([-45,-40,-35,35,40,45.]);p=np.tile([-80,0,80.],2)
    xy=np.column_stack([(ml-p)/np.sqrt(2),(ml+p)/np.sqrt(2)]);labels=np.repeat([1,2],3)
    score=band_geometry(xy,labels)
    assert score['band_score']>.9 and score['within_P_over_ML']>5
    assert band_geometry(xy,3-labels)['band_score']==pytest.approx(score['band_score'])
    assert band_geometry(xy,labels,135,45)['band_score']==pytest.approx(-score['band_score'])


def test_no_size_valid_auto_k_has_no_invalid_fallback(monkeypatch):
    import pandas as pd
    from microzone.notebook_config import settings_from_notebook
    import microzone.microzone as m
    settings=settings_from_notebook();cfg=settings['microzone'];e=DatasetEvidence(SimpleNamespace(cell_names=list(range(8))),{'baseline_sttc':blocks(2)}, {},{}, {})
    monkeypatch.setattr(m.benchmark,'evaluate_configuration',lambda *a,**kw:(pd.DataFrame({'k':[2,3],'silhouette':[.9,.8],'min_cluster_size':[1,1]}),{}))
    with pytest.raises(RuntimeError,match='minimum cluster size'):
        _cluster_evidence(e,'baseline_only','auto',cfg['clustering'],'CS',cfg['cs'])


def test_single_notebook_auto_default_and_bank_addon_preserves_controls():
    from pathlib import Path
    from microzone.notebook_config import settings_from_notebook
    root=Path(__file__).resolve().parents[2]
    single=settings_from_notebook(root/'microzone.ipynb')['microzone']['clustering']
    historical=settings_from_notebook(root/'explore_microzone.ipynb')['microzone']['clustering']
    assert single['cs_clusters']==single['vm_clusters']=='auto'
    # User-edited notebook limits are settings, not a repository invariant.
    assert single['maximum_clusters']>=single['minimum_clusters']>=2
    assert historical['cs_clusters']==historical['vm_clusters']==2


def test_excluded_silhouette_is_not_drawn_as_an_eligible_candidate():
    import pandas as pd
    import matplotlib.pyplot as plt
    from microzone.microzone_autok import plot_cluster_count_selection
    table=pd.DataFrame(dict(k=[2,3,4],silhouette=[.4,.7,.5],K_size_eligible=[True,False,True]))
    result=dict(summary=pd.DataFrame(dict(signal=['CS','Vm'],k=[4,4])))
    for key in ['cs','vm']:
        result[key+'_candidates']=table
        result[key+'_solution']={}
    fig=plot_cluster_count_selection(result)
    for ax in fig.axes[:2]:
        assert np.isnan(ax.lines[0].get_ydata()[1])
    plt.close(fig)
