"""Redraw October 29 movement plots from saved tables; never rerun fitting."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path
from pathlib import Path
import hashlib,json,shutil
import pandas as pd
import matplotlib.pyplot as plt
from spike_analysis import apply_plot_style
from microzone.notebook_config import settings_from_notebook
from microzone.microzone_movement import plot_movement_stratified
from microzone.microzone_puff import experiment_day_label

ROOT=ACTIVE_OUTPUT_DIR
STEM='CS_Vm_movement_all_and_puff_stratified'


def save(fig,folder,stem):
    for ext in ['png','svg']:
        target=folder/(stem+'.'+ext);old=folder/'previous_movement_no_ticks'/target.name
        if target.exists() and not old.exists():
            old.parent.mkdir(exist_ok=True);shutil.copy2(target,old)
        fig.savefig(target,dpi=300,bbox_inches='tight',pad_inches=.035,transparent=True)


def main():
    apply_plot_style(settings_from_notebook())
    hashes={};updated=[]
    for manifest in sorted(ROOT.rglob('split_and_settings.json')):
        if 'previous_' in str(manifest):continue
        info=json.loads(manifest.read_text())
        if '20261029_B25_MZ_Day1' not in info.get('source_recording',''):continue
        folder=manifest.parent
        if not (folder/(STEM+'.png')).exists():continue
        paths=[folder/(k+'.csv') for k in ['movement_catalog','CS_movement_PETH','Vm_onset_all']]
        if not all(p.is_file() for p in paths):continue
        report=dict(dataset=folder.name,manifest=info,tables={p.stem:pd.read_csv(p) for p in paths})
        for p in paths+[manifest]:hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        fig=plot_movement_stratified(report)
        with plt.rc_context({'svg.fonttype':'none'}):save(fig,folder,STEM)
        plt.close(fig);updated.append(str(folder/(STEM+'.png')))
        if folder==ROOT/'behavior_combined/data_20261029_B25_MZ_Day1':
            for base in [ROOT/'per_experiment_day',ROOT/'notebook_validation/explore_figures/per_experiment_day']:
                day=base/'data_20261029_B25_MZ_Day1'
                if not day.is_dir():continue
                fig=plot_movement_stratified(report)
                fig._suptitle.set_text(experiment_day_label(report)+'\n'+fig._suptitle.get_text())
                with plt.rc_context({'svg.fonttype':'none'}):save(fig,day,'movement_responses')
                plt.close(fig);updated.append(str(day/'movement_responses.png'))
    assert updated,'No matching saved movement figures'
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (ROOT/'movement_axis_ticks_render_provenance.json').write_text(json.dumps(dict(
        display_only=True,numerical_inputs_unchanged=True,input_sha256=hashes,updated_figures=updated),indent=2))
    print('\n'.join(updated),flush=True)
    print('Numerical tables and manifests unchanged.',flush=True)


if __name__=='__main__':main()
