"""Refresh automatic-K report metadata and plots from completed fits, no refit."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
from copy import deepcopy
import json,pickle,platform,hashlib
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from microzone.microzone import save_microzone_figure
from microzone.microzone_autok import plot_cluster_count_selection
from microzone.microzone_autok_bank import write_auto_k_report
from spike_analysis.plotting import apply_plot_style

ROOT=ACTIVE_OUTPUT_DIR/'automatic_K_fullrange_20261125'


def main():
    info=json.loads((ROOT/'run_settings.json').read_text())
    settings=deepcopy(info['settings']);options=info['options']
    settings['microzone']['clustering'].update(cs_clusters='auto',vm_clusters='auto',maximum_clusters=options['maximum_clusters'])
    status=pd.read_csv(ROOT/'recording_status.csv');frames=[];checks=[]
    for row in status.itertuples(index=False):
        if row.status!='complete':continue
        out=ROOT/row.dataset;cache=out/'result_cache.pkl'
        result=load_cache(cache.open('rb'));table=pd.read_csv(out/'automatic_K_summary.csv')
        for signal in ['CS','Vm']:
            table.loc[table.signal==signal,'n_sessions']=len(result[signal.lower()+'_evidence'].dataset.sessions)
        table['n_sessions_loaded']=len(result['dataset'].sessions)
        table.to_csv(out/'automatic_K_summary.csv',index=False);frames.append(table)
        result['dataset'].roi_qc.to_csv(out/'ROI_quality_control.csv',index=False)
        result['dataset'].session_qc.to_csv(out/'session_ROI_quality_control.csv',index=False)
        apply_plot_style(result['settings'])
        fig=plot_cluster_count_selection(result)
        save_microzone_figure(fig,result,'02c_CS_Vm_automatic_K_selection');plt.close(fig)
        checks.append(dict(dataset=row.dataset,cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
            observed_graph_components=table.graph_connected_components.tolist()))
    summary=pd.concat(frames,ignore_index=True)
    report=write_auto_k_report(summary,status,ROOT,settings,info['folders'],options,info['control_folders'])
    selected=summary[(summary.dataset==report['representative'])]
    caption='''<h3>Interpretation of the selected example</h3>
    <p>B39 (2026-11-04): CS K=2; Vm K=4. The CS candidate is the most band-like
    under the stated post-hoc directional score, not an anatomically validated
    microband. Median independent-session ARI is approximately 0.263 for CS
    versus 0.795 for Vm; directional CS spatial BH q is approximately 0.170.
    None of the eight puff CS partitions passed the automatic activity-support
    gate. The maps interpolate between observed ROIs; the filled areas are not
    measured tissue boundaries. No spatial score changed the activity fit.</p>
    <p>Evidence: full-resolution baseline components with 500 session-block
    bootstrap draws and refitted null/rank transformations; 100 disjoint session
    splits; 5000 spatial label permutations. Earlier fixed-two behavioral plots
    remain historical controls and are not relabeled using these new fits.</p>'''
    path=ROOT/'automatic_K_report.html';body=path.read_text()
    body=body.replace('<h2>Full audit: every experiment</h2>',caption+'<h2>Full audit: every experiment</h2>')
    path.write_text(body)
    (ROOT/'report_provenance.json').write_text(json.dumps(dict(
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
        note='Presentation-only finalization of completed automatic-K fits; no new inference. Raw-source cache provenance checked by bank runner.',
        selected_example=report['selection'],cache_checks=checks),indent=2))
    print(summary[['dataset','signal','k','reselected_bootstrap_ARI_median','reselected_PAC','disjoint_reselected_median_ARI','activity_gate_pass']].to_string(index=False))
    print('Report:',path,flush=True)


if __name__=='__main__':main()
