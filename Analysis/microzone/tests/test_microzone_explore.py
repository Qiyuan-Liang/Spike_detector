import numpy as np
import pandas as pd
from microzone.microzone_explore import finalize_bank_reports


def test_method_summary_uses_same_puff_eligible_recordings_and_reports_failed_fits(tmp_path):
    rows=[]
    for name in ['A','B','no_puff']:
        for method in ['baseline','puff','combined']:
            skipped=name=='no_puff' and method!='baseline'
            invalid=skipped or (name=='B' and method=='baseline')
            rows.append(dict(dataset=name,variant=method,n_sessions=0 if skipped else 6,
                k=0 if invalid else 2,activity_gate_pass=not invalid,
                silhouette=np.nan if invalid else .4,bootstrap_ARI_median=np.nan if invalid else .8,
                PAC=np.nan if invalid else .2,split_reselected_ARI=np.nan if invalid else .7))
    bank=dict(comparison=pd.DataFrame(rows),summary=pd.DataFrame(dict(spatial_permutation_p_compact=[.01,.03,np.nan])))
    result=finalize_bank_reports(bank,tmp_path).set_index('method')
    assert result.loc['baseline','eligible_recordings']==2
    assert result.loc['baseline','fitted_recordings']==1
    assert result.loc['baseline','defined_ARI_recordings']==1
    assert result.loc['combined','fitted_recordings']==2
    assert np.isnan(bank['summary'].spatial_bank_BH_q.iloc[2])
