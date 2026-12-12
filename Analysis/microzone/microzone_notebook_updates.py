"""Versioned notebook presentation additions shared with the rebuild scripts."""
from spike_analysis.notebook_display import update_plot_cells

BEHAVIOR_CELLS = [
('markdown', '''## Behavioral channel tests — frozen groups, disjoint sessions

This is an **add-on**, not a replacement for the correlation/cluster matrices and
spatial maps above. Fit baseline CS groups and the configured Vm groups on one
seeded half of sessions; freeze them and test only the other half. No neuron
matching across recordings. Full-recording rate/SNR QC is held fixed, so this is
conditional validation, not a completely independent replication.

CS: probability of ≥1 CS in 0–200 ms versus −200–0 ms, early/late phase, and
first-CS latency **among responders only**. Nonresponses never become zero latency.
Conditional neuron-label permutations ask about CS identity controlling for Vm,
and vice versa; confounded partitions are explicitly marked unidentifiable.

Vm: negative band-limited dF/F / session SD (upward = depolarization proxy),
squared band-limited signal / session variance (power proxy, not a PSD), movement
onsets and puff-excluded speed/state epochs. A high-pass trace cannot establish
tonic membrane potential or mV. No fit or preprocessing band is changed here.

Reconfiguration: equal-exposure stationary/running epochs and equal-duration
pre/post puff windows. Export both total and trial-mean-removed puff correlations
so a shared evoked waveform is not mistaken for increased noise coupling.
Intervals resample **sessions**, not the many overlapping neuron pairs.

These observations test associations, not causality or a proven double dissociation.
“Significant for CS but not Vm” is not itself a significant difference. Group
numbers are arbitrary per recording; do not pool “CS 1” across animals.'''),
('code', '''from microzone.microzone_behavior import (
    DEFAULTS as BEHAVIOR_DEFAULTS, run_behavioral_bank, plot_behavioral_recording,
    plot_state_matrices, plot_puff_crossed_groups, plot_movement_crossed_groups, plot_onset_coupling,
    plot_behavior_coverage, plot_movement_descriptive, summarize_behavioral_exploration,
)
# All behavioral timing/settings are owned by this notebook, not settings.yaml.
BEHAVIOR_SETTINGS = dict(BEHAVIOR_DEFAULTS,
    seed=19021, train_fraction=0.5, permutations=1999, bootstrap_replicates=2000,
    puff_response_ms=[0.0,200.0], puff_baseline_ms=[-200.0,0.0],
    puff_bin_ms=50.0, threshold_cm_s=0.3, min_rest_s=0.5, min_run_s=0.5,
    motor_puff_guard_ms=[-100.0,300.0], onset_correlation_window_ms=200.0,
    cs_training_method='baseline', vm_training_method='combined')
BEHAVIOR_OUTPUT_DIR = OUTPUT_DIR / 'behavioral_holdout'
BEHAVIOR = run_behavioral_bank(BANK, BEHAVIOR_SETTINGS, BEHAVIOR_OUTPUT_DIR)
display(BEHAVIOR['status'])
# Same split/QC; only CS training evidence changes. No labels are fitted on test trials.
BEHAVIOR_COMBINED = run_behavioral_bank(BANK,
    dict(BEHAVIOR_SETTINGS, cs_training_method='historical_combined'),
    OUTPUT_DIR / 'behavioral_holdout_combined_CS')
display(BEHAVIOR_COMBINED['status'])'''),
('code', '''BEHAVIOR_EXPERIMENT = next(iter(BEHAVIOR['reports']), None)
if BEHAVIOR_EXPERIMENT is not None:
    REPORT = BEHAVIOR['reports'][BEHAVIOR_EXPERIMENT]
    display(REPORT['tables']['membership'])
    display(REPORT['tables']['CS_Vm_contingency'])
    display(REPORT['tables']['coverage'])
    display(REPORT['tables']['conditional_tests'])
    display(REPORT['tables']['state_contrasts'])
    for draw in [plot_behavioral_recording, plot_puff_crossed_groups, plot_state_matrices,
                 plot_movement_crossed_groups, plot_onset_coupling,
                 plot_behavior_coverage, plot_movement_descriptive]:
        display_figure(draw(REPORT))
else:
    print('No identifiable held-out CS/Vm partitions. See status; no groups were fabricated.')'''),
('markdown', '''## October 29 historical-output check (separate from the seven-recording bank)

The old output used combined, rank-normalized baseline/puff similarities with
geometric fusion and spectral clustering. The current primary CS method is
baseline-only Ward clustering of full null-excess STTC profiles. These are not
the same model, and their silhouettes are not measured in the same geometry.
This cell applies both models to the **same recording and same current QC**.
It never overwrites the historical output or chooses the prettiest spatial map.'''),
('code', '''from microzone.microzone_explore import compare_reference_recording
REFERENCE_RECORDING = '/Volumes/T7 Shield/data/20261029_B25_MZ_Day1'
REFERENCE = compare_reference_recording(SETTINGS, REFERENCE_RECORDING,
                                      OUTPUT_DIR / 'October29_same_data_comparison')
display(REFERENCE['summary'])
display_figure(REFERENCE['figure'])'''),
('markdown', '''### Held-out behavioral check of the October 29 reference

The same train/test split is used for baseline CS and historical combined CS.
Compare the **size and timing** of puff responses, not only whether a trace rises.
The all-onset Vm plot is explicitly descriptive: frequent puffs can trigger
movement, making sensory and motor effects inseparable. The stricter motor test
requires a puff-free baseline/response core; contaminated outer PETH bins stay
missing. A blank clean-onset plot is a coverage result, not a plotting failure.

Use `BH_q` for the within-recording outcome family, `bank_BH_q` within each model's
bank, and `exploration_BH_q` for the larger family including both models and the
reference experiment. No significant/non-significant contrast is interpreted as
a formal behavioral double-dissociation interaction. These are exploratory
conditional cell tests, not biological replication across mice.'''),
('code', '''REFERENCE_INPUT = dict(results={'October29_reference':
    dict(dataset=REFERENCE['dataset'], settings=SETTINGS)})
REFERENCE_BEHAVIOR = {}
for cs_model in ['baseline','historical_combined']:
    REFERENCE_BEHAVIOR[cs_model] = run_behavioral_bank(REFERENCE_INPUT,
        dict(BEHAVIOR_SETTINGS, cs_training_method=cs_model),
        OUTPUT_DIR / ('October29_behavior_' + cs_model))
BEHAVIOR_SUMMARY = summarize_behavioral_exploration({
    'bank_baseline':BEHAVIOR, 'bank_combined':BEHAVIOR_COMBINED,
    'reference_baseline':REFERENCE_BEHAVIOR['baseline'],
    'reference_combined':REFERENCE_BEHAVIOR['historical_combined']},
    OUTPUT_DIR / 'behavioral_method_comparison')
display(BEHAVIOR_SUMMARY['coverage'])
display(BEHAVIOR_SUMMARY['tests'])
for ref_report in REFERENCE_BEHAVIOR['historical_combined']['reports'].values():
    for draw in [plot_behavioral_recording, plot_puff_crossed_groups,
                 plot_movement_descriptive, plot_behavior_coverage]:
        display_figure(draw(ref_report))'''),
('markdown', '''## Optional previously supplied no-puff locomotion control

This folder is a **separate experiment and condition** and is not silently inserted
into the seven-recording puff bank. Its groups are fitted independently; identical
ROI numbers in different folders do not establish neuron identity. No puff-trained
CS/Vm labels are transferred. This assesses motor associations without stimulus
confounding but cannot identify the same sensory microbands across recordings.
Only four sessions are available: two train/two test, so session-bootstrap state
intervals remain undefined rather than presenting a misleading narrow interval.'''),
('code', '''from microzone.tools.benchmark import load_dataset
CONTROL_FOLDER = '/Volumes/T7 Shield/data/20260827_B6_benchmark_tri_MZ/Microzone_nonpuff'
CONTROL_DATASET = load_dataset(CONTROL_FOLDER,
    min_cs_rate_hz=MICROZONE_SETTINGS['min_cs_rate_hz'],
    min_cs_snr_mean=MICROZONE_SETTINGS['min_cs_snr_mean'],
    initial_blank_ms=SOURCE_EDGE_EXCLUSIONS_MS[0], final_blank_ms=SOURCE_EDGE_EXCLUSIONS_MS[1])
CONTROL_BEHAVIOR = run_behavioral_bank(dict(results={'B6_nonpuff_control':
    dict(dataset=CONTROL_DATASET,settings=SETTINGS)}),
    dict(BEHAVIOR_SETTINGS, cs_training_method='baseline',known_no_puff_control=True),
    OUTPUT_DIR / 'nonpuff_locomotion_control')
display(CONTROL_BEHAVIOR['status'])
for report in CONTROL_BEHAVIOR['reports'].values():
    display(report['tables']['coverage'])
    display(report['tables']['state_contrasts'])
    for draw in [plot_behavioral_recording,plot_movement_descriptive,plot_state_matrices,plot_onset_coupling]:
        display_figure(draw(report))
BEHAVIOR_SUMMARY = summarize_behavioral_exploration({
    'bank_baseline':BEHAVIOR, 'bank_combined':BEHAVIOR_COMBINED,
    'reference_baseline':REFERENCE_BEHAVIOR['baseline'],
    'reference_combined':REFERENCE_BEHAVIOR['historical_combined'],
    'nonpuff_control':CONTROL_BEHAVIOR}, OUTPUT_DIR / 'behavioral_method_comparison')
display(BEHAVIOR_SUMMARY['coverage'])''')]


def upgrade_cells(cells, explore=False):
    pairs=[]
    for kind,source in cells:
        source=update_plot_cells(source) if kind=='code' else source
        if kind=='code' and 'from microzone.notebook_config import notebook_settings' in source:
            if 'from spike_analysis.notebook_display import display_figure' not in source:
                source+='\nfrom spike_analysis.notebook_display import display_figure\n'
        if kind=='markdown' and source.startswith('# '):
            import re
            source=re.sub(r'V1\.0\.\d+', 'V1.0.2' if explore else 'V1.0.9',source,count=1)
            if not explore and 'Display fix V1.0.9' not in source:
                source+='\nDisplay fix V1.0.9: figures render explicitly even with an Agg kernel.\n'
                source+='Primary CS = baseline-only Ward while `cs.parallel.enabled=True`. '
                source+='For historical combined spectral CS, set `cs.parallel.enabled=False` and `cs.method="combined"`.\n'
        pairs.append((kind,source))
    if explore and not any('Behavioral channel tests — frozen groups' in s for _,s in pairs):
        pairs.extend(BEHAVIOR_CELLS)
    from .microzone_notebook_v103 import update
    from .microzone_notebook_baseline import update as baseline_update
    from .microzone_notebook_autok import update as autok_update
    from .notebook_layout import update as layout_update
    return layout_update(autok_update(baseline_update(update(pairs,explore=explore),explore=explore),explore=explore),explore=explore)
