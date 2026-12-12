"""Notebook-local controls and pooled add-ons for Microzone V1.0.10/explore V1.0.6."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path
import ast
import pprint
import re

DAY_CELLS=[('markdown','''## Puff and movement responses for every experiment day

The three rows show CS rate by CS group, inverted Vm depolarization by Vm
module, and normalized Vm power by Vm module. Both event types use 50-ms
unsmoothed display bins and mean ± SEM across held-out sessions. Groups were
fitted on separate training sessions; labels and neurons are never aligned
across recording days. All dates retain their own full-resolution PNG and
editable SVG files in `per_experiment_day/`, with an HTML gallery and CSV index.

Puff columns: all complete puffs and puffs without a new detected movement
onset in 0–500 ms. The followed-by-movement column is hidden; its events are
still included in all puffs. No new onset does not imply stationary.
Missing behavior stays unknown and contributes only to all-puff
curves. Movement columns retain all / puff-associated / strict puff-free onsets.
These timing strata are observational, not a causal sensory/motor decomposition.
Full-window display trials can differ from shorter-window probability/latency
tests; each plot and catalog reports its own complete-event count.

The per-day stability figure explains why “more trials” did not always mean
steadily higher stability: bootstrap ARI can rise, fall or plateau as chronological
sessions accumulate. Each prefix has its own reference partition. Trial count,
session composition and elapsed recording time change together; this is not a
random-trial power curve or proof that recording longer harms classification.
ARI higher is better; PAC lower is better. Keep fixed and reselected k separate.
'''),('code','''from IPython.display import Image, Markdown
from microzone.microzone_puff import export_experiment_day_figures

DISPLAY_ALL_EXPERIMENT_DAYS = True
DAY_OUTPUT_DIR = OUTPUT_DIR / 'per_experiment_day'
DAY_INVENTORY = export_experiment_day_figures(BEHAVIOR_COMBINED, DAY_OUTPUT_DIR,
    prefix=TRIAL_STABILITY['prefix'])
display(DAY_INVENTORY)
print(f"All experiment-day figures: {DAY_OUTPUT_DIR / 'index.html'}")
if DISPLAY_ALL_EXPERIMENT_DAYS:
    for day in DAY_INVENTORY.itertuples():
        display(Markdown('### ' + day.experiment_day))
        for stem in ['puff_responses','movement_responses','trial_stability']:
            display(Image(filename=str(Path(day.figure_folder) / (stem + '.png'))))
''')]

PUFF_COMPARISON_CELLS=[('markdown',r'''## Mathematical estimator and CS versus Vm puff-response claim

These event figures use the **combined spectral** CS and Vm labels fitted only
on training sessions; all response quantification uses held-out sessions.
They do not use the optional baseline-Ward sensitivity labels.

For signal $X\in\{CS,V_m\}$, define baseline pair coupling in session $s$ as
$K^{CS,s}_{ij}=\mathrm{STTC}_{\Delta t=10\,ms}(i,j)$ or
$K^{V_m,s}_{ij}=\mathrm{corr}_t(v_i,v_j)$. Baseline excludes −100…300 ms around
each puff. Vm is the unchanged spike-masked/interpolated, currently 0.5–100-Hz
filtered fluorescence trace, not a calibrated membrane voltage.

$$B^X_{ij}=\left\langle
\frac{[K^{X,s}_{ij}-q^X_{.95,ij}]_+}
{\max_{a<b}[K^{X,s}_{ab}-q^X_{.95,ab}]_+}
\right\rangle_s,\qquad
P^X_{ij}=\left\langle\mathrm{corr}_t(\phi^{X,s}_i,\phi^{X,s}_j)\right\rangle_s.$$

Here $q_{.95}$ is the pair-specific 95th percentile of the independently
session-shifted baseline null, calibrated using training sessions only.
Zero-excess sessions contribute zero off-diagonal baseline affinity.
$\phi$ is the trial-averaged, baseline-subtracted puff profile over 0–300 ms:
50-ms bins for CS rate, 10-ms sampling for Vm (the figures use 50-ms bins).
Puff-shape Pearson correlation does not directly encode response amplitude.

$$A^X_{ij}=R(B^X_{ij})\quad\text{(baseline default)},\qquad
A^{X,\mathrm{combined}}_{ij}=\sqrt{R(B^X_{ij})R(P^X_{ij})}\quad\text{(optional)},$$
$$
L^X=I-D^{-1/2}A^X_{\mathrm{offdiag}}D^{-1/2},\qquad
\hat c^X=\mathrm{QR\ discretize}(U_k(L^X)),\ k=2.$$

$R$ is the average-tie rank among off-diagonal pairs divided by their number;
$D$ contains off-diagonal row sums. Spectral embedding followed by `cluster_qr`
produces the current two groups. No XY coordinates enter the fit. Rank fusion
and fixed $k$ can partition weak evidence, so groups are candidates, not proof
of anatomical microzones. Bootstrap resamples whole paired sessions and refits
null calibration, ranks and groups (also fusion when combined is selected).
Under the baseline default, $P$ is not computed or used to fit the groups;
puff profiles are reserved for held-out behavioral validation.

To quantify the visual trend, compare each signal with its own partition using
the SAME held-out puffs, neurons, 50-ms bins and disjoint session splits. For a
cell's baseline-relative response vector $y_i$, report group-shape correlation,
descriptive $\eta^2=\sum_g n_g\|\bar y_g-\bar y\|^2/\sum_i\|y_i-\bar y\|^2$,
and cross-validated prediction:

$$R^2_{CV}=\frac12\sum_{(a,b)\in\{(A,B),(B,A)\}}
\left[1-\frac{\|Y_b-X\hat\beta_a\|_F^2}
{\|Y_b-X_0\hat\beta_{0,a}\|_F^2}\right].$$

$X$ is intercept plus group identity; $X_0$ is intercept only. The secondary
partial score also controls the other partition. Each response half is centered
across cells to remove common population shifts. Negative scores stay visible.
Raw Hz and Vm-SD differences must not be directly compared. Primary window:
0–500 ms; 0–200 and 0–300 ms are reported sensitivities, not optimized choices.

Each canonical data folder is one experiment, even when B-codes match. Report
equal-experiment bootstrap intervals, exact two-sided paired experiment sign-flip
tests, leave-one-experiment-out means and BH correction across all reported
window/metric contrasts. Few experiments, a single train/test split, sparse CS counts,
and uncertain group membership limit generalization. High shape correlation or
a nonsignificant difference does NOT establish CS equivalence without a
predefined biological equivalence margin. This is exploratory, not a proven
sensory/motor double dissociation. This recording bank was used for historical
method tuning; held-out sessions are not a new external animal cohort, and
full-recording rate/SNR QC remains fixed. Confirmatory claims need new data.

**Stability interpretation:** no universal ARI threshold establishes biological
validity. A conservative proposed reporting target for this study is median
session-bootstrap ARI ≥0.8 (preferably ≥0.9), 10th percentile ≥0.6, PAC ≤0.1,
and independent-session median ARI ≥0.6, with fixed/reselected-k agreement and
appropriate null/spatial/functional checks. These are proposed study-specific
criteria, NOT literature-calibrated cutoffs and are not silently applied to the
current exploratory gate. ARI is not percent of neurons correctly classified.
See [Hennig's stability assessment](https://doi.org/10.1016/j.csda.2006.11.025),
[von Luxburg's overview](https://arxiv.org/abs/1007.1075), and
[validation-data framework](https://arxiv.org/abs/2103.01281).
'''),('code','''from microzone.microzone_puff_comparison import (
    DEFAULTS as PUFF_COMPARISON_DEFAULTS, quantify_puff_response_separation,
    plot_puff_response_comparison,
)
PUFF_COMPARISON_SETTINGS = dict(PUFF_COMPARISON_DEFAULTS,
    response_windows_ms=[[0.0,500.0],[0.0,200.0],[0.0,300.0]], baseline_ms=[-600.0,-100.0],
    seed=19021, bootstrap_replicates=2000, session_bootstrap_replicates=2000,
    maximum_behavior_splits=20, minimum_cells=6,
    experimental_unit='folder')
PUFF_RESPONSE_COMPARISON = quantify_puff_response_separation(BEHAVIOR_COMBINED,
    OUTPUT_DIR / 'puff_response_comparison', PUFF_COMPARISON_SETTINGS)
display(PUFF_RESPONSE_COMPARISON['per_recording'])
display(PUFF_RESPONSE_COMPARISON['summary'])
display(PUFF_RESPONSE_COMPARISON['paired'])
figure=plot_puff_response_comparison(PUFF_RESPONSE_COMPARISON,model_label=PRIMARY_BEHAVIOR_MODEL)
export_pooled_figure(figure,PUFF_RESPONSE_COMPARISON['output_dir'],'CS_vs_Vm_puff_response_separation')
display_figure(figure)
''')]

PRIMARY_TEXT=r'''## 3. Neurons and the clustering feature space

1. **Learning problem:** unsupervised, activity-defined groups; each qualified
   neuron is a sample. No XY prior, anatomical label, or forced PCA dimension.
2. **Default CS and Vm representation:** puff-masked baseline coupling above its
   shift null ONLY. CS uses 10-ms STTC outside −100…300 ms; Vm uses Pearson
   correlation on the unchanged preprocessed trace over retained baseline samples.
   Puff-response shapes and XY coordinates do not determine the default groups.
3. **Affinity and estimator:** rank off-diagonal baseline strengths, then use
   $A_{ij}=R(B_{ij})$ with spectral clustering (Laplacian eigenvectors + QR labels).
   “Spectral” refers to the network, not the Vm frequency band. Cluster
   count comes from `clustering.cs_clusters`/`vm_clusters`: the single-recording
   default is now `auto` (maximum size-valid silhouette, K=2…min(12, floor(N/2))).
   K is reselected within each session bootstrap. A winning K can still be unsupported;
   no supported subdivision does not prove that the true biological K is 1.
4. **Combined option:** select CS `primary_model='combined_spectral'`,
   CS `method='combined'`, Vm `method='combined'` to use
   $A_{ij}=\sqrt{R(B_{ij})R(P_{ij})}$, adding puff-response shape similarity.
   Select `cs.primary_model='baseline_ward'` to use
   the full baseline null-excess STTC profiles and Ward clustering with the
   configured automatic k. It does not consume puff-response similarity.
   The optional feature-Ward comparison in explore_microzone.ipynb is separate.
5. **Display:** the two plotted coordinates are diagnostic affinity embeddings,
   not the fitted dimensionality or evidence for two anatomical microzones.
6. **Evaluation:** paired session bootstrap recomputes the shift-null threshold,
   normalization, ranks and labels. ARI/PAC measure reproducibility, not
   anatomical validity. Spatial evidence is post-hoc. The explore notebook adds
   independent-session recovery at fixed/reselected k along actual trial counts.
'''

POOLED_CELLS=[('markdown','''## Pooled behavioral divergence across all valid recordings

Use the primary **combined spectral** held-out groups by default. Group numbers
are arbitrary: do not average “CS 1” or “Vm 1” across recordings. We instead
report the RMS between-group centroid difference per recording, in percentage
points / milliseconds / Hz / Vm session SD / normalized power units.

Absolute differences are descriptive and positive-biased. The companion score is
the extra prediction of one held-out session half from the other, controlling
for the other partition: $R^2_{CV}=1-SSE_{full}/SSE_{reduced}$, averaged in both
directions. Negative scores are retained. All groups were fitted on separate
training sessions. Missing responses/states remain undefined, never zero.

Each dot is one experiment folder. Mean/95% intervals resample folders with
equal experiment weight. Matching B-codes never merge different folders; the
eight puff folders are eight experiments, not eight verified mice. No-puff
controls are separate experiments/conditions; neuron identities never transfer. October 29
is included once in the main eight-recording puff bank, not duplicated by its
reference sensitivity panel.'''),
('code','''from microzone.microzone_pooled import (
    POOLED_DEFAULTS, STABILITY_DEFAULTS, pool_behavior_divergence,
    plot_pooled_divergence, pool_trial_stability, plot_trial_stability, export_pooled_figure,
)
POOLED_SETTINGS = dict(POOLED_DEFAULTS, seed=19021, bootstrap_replicates=2000,
    minimum_cells=6, maximum_behavior_splits=20, experimental_unit='folder')
PRIMARY_BEHAVIOR = BEHAVIOR_COMBINED
POOLED_BEHAVIOR = pool_behavior_divergence({
    'combined_spectral': PRIMARY_BEHAVIOR,
    'no_puff_control': CONTROL_BEHAVIOR,
}, OUTPUT_DIR / 'pooled_behavior', POOLED_SETTINGS)
display(POOLED_BEHAVIOR['inventory'])
display(POOLED_BEHAVIOR['summary'])
display(POOLED_BEHAVIOR['per_recording'])
for quantity,stem in [('raw_RMS_divergence','pooled_behavior_absolute_divergence'),
                      ('CV_partial_R2','pooled_behavior_crossvalidated_divergence')]:
    figure=plot_pooled_divergence(POOLED_BEHAVIOR,quantity=quantity)
    export_pooled_figure(figure,POOLED_BEHAVIOR['output_dir'],stem)
    display_figure(figure)'''),
('markdown','''## Pooled CS/Vm stability along accumulated puff trials

Trial counts are evaluated at **whole-session boundaries**, not by treating
correlated trials inside a session as independent replications. Prefix bootstrap
ARI and PAC summarize convergence; the stronger validation is ARI between
**non-overlapping session sets** with comparable trial counts. Counts per arm,
natural recording-number order, valid-fit fractions and contributing recordings
are exported. Trials missing complete response windows are not counted.

Each resample/subset refits the baseline null threshold, normalization, geometric
rank fusion and spectral groups using only its own sessions. Report fixed k
versus independently reselected k separately. Constant evidence, undersized or
invalid fits are unassigned and not scored as perfect stability. One/two-session
prefixes do not get a degenerate bootstrap confidence claim. Displayed trial bins
contain nearby actual counts; no extrapolation to recordings lacking that many
trials. Pooled ribbons require at least three contributing experiment folders.
The second figure holds the contributing recording cohort constant across trial
targets, so a trend cannot arise just because longer recordings replace shorter
ones. Actual whole-session counts at each target are exported.'''),
('code','''TRIAL_STABILITY_SETTINGS = dict(STABILITY_DEFAULTS,
    seed=19021, bootstrap_replicates=100, disjoint_splits=100,
    minimum_bootstrap_sessions=3, minimum_valid_fraction=0.8,
    trial_bins=[5,10,20,30,40,50,60,80,100], bootstrap_pool_replicates=2000,
    matched_prefix_trials=[30,40], matched_disjoint_trials=[10,20],
    experimental_unit='folder')
TRIAL_STABILITY = pool_trial_stability(BANK, OUTPUT_DIR / 'pooled_trial_stability',
                                     TRIAL_STABILITY_SETTINGS)
display(TRIAL_STABILITY['status'])
display(TRIAL_STABILITY['summary'])
display(TRIAL_STABILITY['prefix'])
figure=plot_trial_stability(TRIAL_STABILITY)
export_pooled_figure(figure,TRIAL_STABILITY['output_dir'],'pooled_trial_stability')
display_figure(figure)
figure=plot_trial_stability(TRIAL_STABILITY,cohort='matched')
export_pooled_figure(figure,TRIAL_STABILITY['output_dir'],'matched_cohort_trial_stability')
display_figure(figure)''')]


def _settings_source(source,explore):
    lines=source.splitlines(True);edits=[]
    for node in ast.parse(source).body:
        if not isinstance(node,ast.Assign) or not isinstance(node.targets[0],ast.Name):continue
        name=node.targets[0].id
        if name not in {'MICROZONE_SETTINGS','EXPERIMENT_FOLDERS','PARAMETER_SENSITIVITY'}:continue
        value=ast.literal_eval(node.value)
        if name=='MICROZONE_SETTINGS':
            cs=value['cs'];fresh='primary_model' not in cs
            cs.setdefault('primary_model','baseline_spectral');cs.setdefault('eventless_method','puff_ignorant')
            if fresh:
                cs['method']='baseline_only'
                value['vm']['method']='baseline_only'
                if not explore:
                    value.setdefault('clustering',{}).update(cs_clusters='auto',vm_clusters='auto',maximum_clusters=12)
            spatial=value.setdefault('spatial',{})
            for key,default in dict(show_cs_edges=False,show_regions=True,region_alpha=.18,region_radius_um=None,region_fill_gaps=True).items():
                spatial.setdefault(key,default)
        elif name=='EXPERIMENT_FOLDERS':
            path='/Volumes/T7 Shield/data/20261029_B25_MZ_Day1'
            if path not in value:value.append(path)
        else:value['enabled']=False  # Explicit optional historical search, not required for pooled results.
        start=sum(map(len,lines[:node.value.lineno-1]))+node.value.col_offset
        end=sum(map(len,lines[:node.value.end_lineno-1]))+node.value.end_col_offset
        edits.append((start,end,pprint.pformat(value,sort_dicts=False,width=100)))
    for start,end,value in reversed(edits):source=source[:start]+value+source[end:]
    if explore:
        source=source.replace("OUTPUT_DIR = (ARCHIVE_DIR / 'explore_microzone_output')",
            "OUTPUT_DIR = ACTIVE_OUTPUT_DIR")
        source=source.replace('BANK = run_bank(SETTINGS, EXPERIMENT_FOLDERS, OUTPUT_DIR,',
            "BANK = run_bank(SETTINGS, EXPERIMENT_FOLDERS, OUTPUT_DIR / 'recording_bank',")
    return source


def update(cells,explore=False):
    result=[]
    for kind,source in cells:
        if kind=='code' and 'MICROZONE_SETTINGS =' in source:source=_settings_source(source,explore)
        if kind=='code' and explore:
            source=source.replace('BANK = run_bank(SETTINGS, EXPERIMENT_FOLDERS, OUTPUT_DIR,',
                "BANK = run_bank(SETTINGS, EXPERIMENT_FOLDERS, OUTPUT_DIR / 'recording_bank',")
            if '\nBEHAVIOR = run_behavioral_bank' in source:
                source=source[:source.index('BEHAVIOR_OUTPUT_DIR =')]
                source=source.replace("cs_training_method='baseline', vm_training_method='combined'",
                    "cs_training_method='historical_combined', vm_training_method='combined'")
                source+='''BEHAVIOR_OUTPUT_DIR = OUTPUT_DIR / 'behavior_combined'
BEHAVIOR_COMBINED = run_behavioral_bank(BANK, BEHAVIOR_SETTINGS, BEHAVIOR_OUTPUT_DIR)
BEHAVIOR = BEHAVIOR_COMBINED  # Primary model alias.
display(BEHAVIOR_COMBINED['status'])
RUN_WARD_BEHAVIOR_COMPARISON = False  # Optional sensitivity; not needed for primary pooled results.
if RUN_WARD_BEHAVIOR_COMPARISON:
    BEHAVIOR_BASELINE = run_behavioral_bank(BANK,
        dict(BEHAVIOR_SETTINGS, cs_training_method='baseline'), OUTPUT_DIR / 'behavior_ward_optional')
else:
    BEHAVIOR_BASELINE = dict(reports={}, status=None)
'''
            source=source.replace("'bank_baseline':BEHAVIOR,", "'bank_baseline':BEHAVIOR_BASELINE,")
        if kind=='code' and source.startswith('RESULT = run_microzone_analysis') and 'Actual fitted methods:' not in source:
            source+='\nprint("Actual fitted methods:")\ndisplay(RESULT["summary"][["signal","method","algorithm","k"]])\n'
        if kind=='markdown' and source.startswith('# '):
            source=re.sub(r'V1\.0\.\d+','V1.0.6' if explore else 'V1.0.10',source,count=1)
            if not explore:
                source=re.sub(r'Primary CS uses baseline-only.*?Candidate activity groups are not confirmed anatomical microzones\.',
                    "Default CS and Vm use puff-masked baseline coupling only, rank affinity and spectral clustering. Combined baseline/puff clustering remains an option; see settings below. Vm preprocessing is unchanged. XY never forces groups, and candidate groups are not confirmed anatomical microzones.",source,flags=re.S)
                source=source.split('Display fix V1.0.9:')[0]
                source=source.replace('seven-recording bank','updated recording bank')
            else:source=source.replace('seven','eight')
        if kind=='markdown' and source.startswith('## 3. Neurons'):source=PRIMARY_TEXT
        if kind=='markdown':
            source=source.replace('updated seven-recording bank','updated eight-recording puff bank')
            source=source.replace('Baseline remains primary.','Baseline-only spectral is primary; these feature-Ward models are optional sensitivities, not the primary estimator.')
            source=source.replace('Fit baseline CS groups and the configured Vm groups','Fit each selected CS model and the configured Vm groups')
            source=source.replace('The current primary CS method is\nbaseline-only Ward clustering of full null-excess STTC profiles.',
                'The default primary CS and Vm method is baseline-only spectral;\nthis historical combined spectral method remains an option.')
            source=source.replace('separate from the seven-recording bank','also present once in the eight-recording puff bank')
            source=source.replace('not silently inserted\ninto the seven-recording puff bank','not silently inserted\ninto the eight-recording puff bank')
        if kind=='code' and source.startswith('BEHAVIOR_EXPERIMENT ='):
            source=source.replace("BEHAVIOR['reports']","BEHAVIOR_COMBINED['reports']")
        if explore and kind=='code' and 'BEHAVIOR_SETTINGS =' in source:
            source=source.replace("    cs_training_method=", "    include_puff_evoked_movement=True, movement_puff_association_ms=[0.0,500.0],\n    cs_training_method=") if 'include_puff_evoked_movement=' not in source else source
            if 'from microzone.microzone_movement import' not in source:
                source='from microzone.microzone_movement import plot_movement_stratified\n'+source
            if 'puff_display_window_ms=' not in source:
                source=source.replace('    include_puff_evoked_movement=',
                    '    puff_display_window_ms=[-1000.0,1500.0], puff_display_baseline_ms=[-600.0,-100.0],\n'
                    '    puff_movement_association_ms=[0.0,500.0],\n    include_puff_evoked_movement=')
        if explore and kind=='code' and source.startswith('BEHAVIOR_EXPERIMENT ='):
            source=source.replace('plot_behavior_coverage, plot_movement_descriptive]:',
                                  'plot_behavior_coverage, plot_movement_descriptive, plot_movement_stratified]:')
        if explore and kind=='markdown' and source.startswith('## Behavioral channel tests'):
            if 'Puff-associated movements are INCLUDED' not in source:
                source+='''\n\n**Puff-associated movements are INCLUDED in the main onset views.**
CS rate and Vm depolarization/power have separate axes and 50-ms display bins.
The added stratified figure shows all complete onsets, onsets 0–500 ms after a
puff (timing association, not proof of causation), and strict puff-free onsets.
Original puff-free curves remain in `Vm_onset_puff_free`; puff-excluded speed/state
controls are unchanged. Shared sensory responses can contribute to total
onset correlations, so inclusion does not establish a motor-specific effect.

Mean Fisher z means average transformed correlation,
$\\bar z=\\langle\\operatorname{atanh}(r_{ij})\\rangle$; it is not a significance
score or z-scored Vm. Transform back with $r=\\tanh(\\bar z)$ if desired.
'''
        if explore and kind=='markdown' and source.startswith('## Pooled CS/Vm stability'):
            if '20-trial-per-arm' not in source:
                source+='''\n\nA **≥20-trial-per-arm** target requires at least 20 complete puff trials
in EACH of two non-overlapping session sets. Each set independently fits the
groups. Whole sessions are retained, so actual counts can exceed 20. This is a
validation-subsample size, not an experimental treatment arm or a recommendation
that 20 trials guarantees adequate stability.\n'''
        if explore and kind=='markdown' and source.startswith('## Puff and movement responses for every experiment day'):
            source=source.replace('Puff columns: all complete puffs, puffs followed by a detected movement onset\n0–500 ms later, and puffs without a new detected onset. The last group need not\nbe stationary.',
                'Puff columns: all complete puffs and puffs without a new detected movement\nonset in 0–500 ms. The followed-by-movement column is hidden; its events are\nstill included in all puffs. No new onset does not imply stationary.')
        if explore and kind=='markdown' and source.startswith('# '):
            source=source.replace('No pooled inferential p-value is claimed.',
                'The puff-response add-on reports exploratory experiment-folder-level inference, not independent-neuron tests.')
        result.append((kind,source))
    if explore and not any('## Pooled behavioral divergence across all valid recordings' in s for _,s in result):
        result.extend(POOLED_CELLS)
    if explore and not any('## Puff and movement responses for every experiment day' in s for _,s in result):
        result.extend(DAY_CELLS)
    if explore and not any('## Mathematical estimator and CS versus Vm puff-response claim' in s for _,s in result):
        result.extend(PUFF_COMPARISON_CELLS)
    return result
