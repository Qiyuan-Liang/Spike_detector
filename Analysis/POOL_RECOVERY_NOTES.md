# Pool_syn recovery — 2026-11-24

## Compact poster format and reusable check-plot skill — 2026-11-25

The user's six-panel reference now controls the pooled distance/association
layout: Vm/CS/SS columns, distance plots above coefficient forests. Single-
outcome forests use wrapped y tick labels instead of empty group-label gutters.
Short headings show actual distance-pair/experiment counts and rho/q values;
Spearman experiment-bootstrap intervals remain in a one-line caption. Model
definitions, row-level sample sizes and influence-dot definitions accompany
the figures in `_caption.txt` files. Full CIs, all estimable coefficients,
influence refits and existing q values are preserved. An off-scale CS
parasagittal influence refit remains explicitly marked as a triangle/value.

`Analysis/spike_analysis/pooled_plot_format.py` owns the compact rendering;
the live notebook and rebuild source expose sizes under `CONFIG['plot_format']`.
Defaults: 15.5 x 7.9-inch summary; 15.5 x 4.1-inch distance strip; 5.2 x 3.2-inch
single forest. Title 13 pt, subtitle/labels 10 pt, ticks 9 pt, significance
8.5 pt, captions 8 pt. These are a reproducible approximation of the approved
reference's text proportions. Exports are 300-dpi PNG and editable-text SVG,
with transparent backgrounds, tight bounding boxes and 0.035-inch padding.
The new summary is `pooled_association_summary.png/.svg`; existing distance
and three forest filenames are refreshed in place and embedded notebook
outputs updated. The output directory stays unchanged.

`Analysis/refresh_pool_syn_plots.py` verifies saved input/config provenance and
redraws these plots from the current whole-session result tables, without
rerunning signal processing, fitting, permutations or CCG null tests. All 32
pre-existing numerical CSVs are byte-for-byte unchanged. Eighteen focused tests
passed; principal exports were visually checked, alpha corners verified
transparent and SVG text verified editable. The 17 expected plot stems have
both PNG and SVG. Prior figures/notebook/methods are backed up in
`Backup/pool_before_compact_plot_format_20261125/`.

The `check-plot` skill is installed at `~/.codex/skills/check-plot`, with a
readable project copy at `skills/check-plot` and portable archive
`skills/check_plot.skill`. It includes the user's exact reference image,
layout/text/color/export preferences and numerical-preservation checks. Invoke
it as `$check-plot` for future scientific plot reviews or corrections.

## Consistent whole-session fitting — 2026-11-25

The user now requests whole sessions for ALL fitting. The live notebook and
rebuild source set `main_analysis_window='session'`; the optional 5000-ms
fixed-window settings are inactive. SS STTC stays at 1 ms, CS STTC at 10 ms,
Vm at 2–100 Hz, with no paired-rate or combination models. The five-PC A62
folder is explicitly restored in the saved input cell to match the user's
latest instruction and the preceding 16-folder run's provenance. Both A62
folders remain loaded; the exact misplaced PairC acquisition exclusion remains.

Every main SS/CS/Vm association and held-out prediction now uses one matched
measurement per biological pair/source session, with the same edge blanks and
saved masks. Physiological slopes compare within-pair changes BETWEEN sessions.
Distances use one mean of eligible session outcomes per biological pair. Event
minima (20 SS / 5 CS per ROI) apply per session; qualifying source duration is
at least 9 s and >=3 qualifying sessions per pair. No short-window event gate
is used. Rows are not concatenated across sessions or experiments.

Validation: 17 focused tests pass; all ten notebook code cells executed in
ASAP7 without errors on 159 loaded sessions/43 raw biological pairs/16 folders.
The model table has 407 unique pair-session observations and exactly reuses
session-table Vm/SS/CS values. All three forest tables, both prediction score
tables and all OOF rows are labelled `whole_session`; no OOF model repeats a
pair/session. SS and Vm distance panels retain 38 pairs/16 folders; CS recovers
35 pairs/15 folders. CS physiological fits use 323 observations, with Vm
beta=0.020259, q=0.661946 and SS beta=0.048816, q=0.373957. The SS Vm row uses
402 observations/38 pairs/16 folders, beta=0.231933, q=0.000599. SS transverse
distance has beta=-0.634086, q=0.000488. These are separate regressions, not
jointly adjusted or causal effects. Held-out SS scores are 0.039382 for Vm and
0.231827 for transverse distance; all held-out CS scores are negative. These
remain exploratory results under the existing experiment-level sign-flip tests.

All 16 expected plot stems have regenerated PNG/SVG pairs. Principal forests,
distance panels and prediction plots were visually checked; principal SVGs
retain editable text. Existing output root remains the first loaded folder's
`pooled_syn_exports/reconstructed_20261124`. The neutral observation CSV is
`pooled_model_pair_observations.csv`; legacy `pooled_model_pair_windows.csv`
contains the same whole-session rows for compatibility. The active distance
table is `pooled_spatial_session_pair_summary.csv`. The old 5-s distance table
and four diagnostic comparison CSVs were moved to
`archived_5s_analysis_20261125/`, so they cannot be mistaken for active results.
The complete pre-change notebook, methods and exports are preserved in
`Backup/pool_before_consistent_sessions_20261125/`.

## Audit after restoring the A62 five-PC folder — 2026-11-25

The current user run includes BOTH `20260509_A62_5PCs` and
`20260513_A62_bestSS_4PCs/4PCs`. Older statements below describe the bank at
their respective run times; they do not describe the current 16-folder bank.
No active estimator, threshold, notebook setting or plot was changed by this
audit.

Current CS selection: 843 finite 5-s pair-window estimates cover 39 pairs in
16 folders. Requiring >=5 CS in EACH ROI within each 5-s window leaves 335
observations/30 pairs/14 folders. Requiring qualifying windows from >=3 source
sessions per pair leaves 318 observations/20 pairs/7 folders. This explains
the sparse middle distance panel without a coordinate-loading failure. Vm and
SS distance panels contain 38 pairs/16 folders under their own eligibility.

On the SAME current recording bank, whole-session CS fits reproduce the saved
older nonsignificant physiological associations: Vm beta=0.020259, q=0.661946;
SS STTC beta=0.048816, q=0.373957; 323 observations/35 pairs/15 folders.
The current matched 5-s fits give Vm beta=0.100324, q=0.000428 and SS STTC
beta=0.060119, q=0.020159. Thus this is a changed time scale AND cohort, not
merely a new plot style. The five-event threshold was formerly per session
and is now per 5-s window. Restoring the five-PC folder supplies 267/318
(84%) of eligible current observations; without it, the 5-s Vm and SS slopes
have q=0.624549 (51 observations/10 pairs/6 folders).

A diagnostic 10,000-draw recording-folder bootstrap, resampling entire folders
and recalculating standardized within-pair slopes, gives 95% percentile
intervals [-0.076075, 0.173681] for Vm and [-0.110311, 0.254655] for SS.
Both include zero despite the current analytic clustered-t stars. Only seven
folders and strong weighting imbalance make those stars fragile; this audit
does not establish absence of association or substitute a new confirmatory
test. Eligibility conditions preferentially retain high-CS windows. Do not
interpret the current fit as representative of every loaded pair or as causal
modulation.

Diagnostic CSVs are saved beside the active exports in
`pooled_syn_exports/reconstructed_20261124/`: `cs_window_definition_comparison.csv`,
`cs_window_selection_stages.csv`, `cs_window_experiment_contributions.csv`, and
`cs_window_cluster_sensitivity.csv`. Earlier changes also restored reporting
for fewer than ten folders and removed rate predictors (four-test FDR family);
these reporting changes alone do not explain the changed slope estimates.

## No paired-rate models; consistent significance — 2026-11-25

The latest request removes the paired SS/CS rate-correlation analysis section
and both rate predictors from SS STTC, CS STTC and Vm-r fitting. The live
notebook now contains four factors per forest: the two applicable Vm/spike
coupling factors, transverse distance and parasagittal distance. No rate table,
rate model, rate sensitivity or inactive frequency-search section is executed
or displayed. Prior population air-puff response plots remain a separate
stimulus-response analysis. Historical rate functions remain available in the
package for recovery, but are not called by the dedicated notebook.

The arbitrary ten-folder significance suppression is removed. For estimable
clustered fits, approximate t-test p-values and BH-FDR q-values are reported
consistently, with four hypotheses in each forest. Solid 95% CIs and outcome
palettes remain. The implementation needs at least three folders to compute
its clustered fit; this is not a guarantee of well-calibrated small-sample
inference. Small-folder results remain exploratory. No folder-count codes
replace significance labels; unavailable adjustment falls back to an explicitly
labelled unadjusted p only when that p is available. Distance tests use a
three-test BH-FDR family and held-out models a four-test family.

Missing CS distance points are a selection issue, not coordinate loss. The
older screenshot had 39 CS pairs/16 folders. Removing the A62 five-PC folder
removes ten pairs, leaving 29 pairs with finite whole-session CS STTC in the
current 15-folder bank. There are finite 5-s CS values for those same 29 pairs;
requiring at least five CS per ROI within a window leaves 68 windows/20 pairs,
and requiring qualifying windows from at least three distinct source sessions
leaves 51 windows/10 pairs/6 folders. This selection is unchanged by the rate
removal. The new `pooled_distance_pair_eligibility_audit.csv` records each pair's
counts and exclusion reason. The user's 2–100 Hz / 5-s fitting settings and
recording exclusions remain unchanged.

The pre-change notebook and all exports are backed up in
`Backup/pool_before_no_rates_consistent_significance_20261125/`.

Validation completed: all ten code cells executed without errors on the same
149 sessions/382 complete pair-windows. Each of the three forest tables has
exactly four predictors, finite p/q and CIs, and no rate rows or folder-count
replacement annotations. Remaining coefficient estimates and CI bounds match
the pre-change tables within 1e-12; q-values are recalculated for the new
four-test families. Seventeen tests passed, including six-folder no-rate fits.
Representative SS/Vm layouts were visually checked. All expected PNG/SVG
exports are present, with editable SVG text. Ten obsolete rate-analysis files
were archived recoverably in `archived_rate_analysis_20261125/` with a hash
manifest; none are active notebook inputs or displays.

## Solid CI bars and dot definitions — 2026-11-25

The user's latest styling instruction removes all dashed confidence-bar
styling. The coefficient/CI/p/q tables are byte-for-byte unchanged by this
plot-only edit. All forest bars are solid and outcome-colored, and the notebook
explains that the ≥10-folder p/q-reporting cutoff was a reconstruction-era
conservative heuristic, not a universal statistical requirement or an inference
validity guarantee. Low-folder intervals remain approximate regardless of line
style. No p-value method or threshold was silently changed during this edit.

Large dots are all-data coefficient estimates; pale dots are leave-one-folder-
out influence refits on fixed all-data scales, not independent pairs/sessions/
windows or a bootstrap/posterior sampling distribution. A violin of those pale
dots would be misleading as coefficient uncertainty. The forest is retained;
raw coupling distributions can use a separate violin. PNG/SVG and embedded
notebook figures were redrawn and representative layouts visually checked.

## Restored historical Vm band and confidence bars — 2026-11-25

The latest user request restores **2–100 Hz Vm with 5-s non-overlapping
windows** across all main fitting, superseding the 0.5–100 Hz setting below.
The historical significant SS Vm row in
`Backup/pool_rate_predictors_20261124/multiscale_ss_model_effects.csv` used
882 observations, 43 pairs and 16 folders (beta=0.170984, q=0.000062442).
That bank included `20260509_A62_5PCs`, since excluded by the user. The archived
15-folder, 2–100 Hz, 5-s run already had beta=0.120499, q=0.381635, 382
observations/33 pairs. Thus changing the band back does not restore the old
cohort or guarantee significance. No removed folder, mask or event threshold
is reintroduced or relaxed in this restoration.

The former `desc.`/missing-bar display coupled uncertainty to the ≥10-folder
significance threshold. These are now separate notebook settings:
`min_ci_experiments=3` and `min_inference_experiments=10`. Clustered OLS fits
with 3–9 folders display their approximate 95% t intervals as **dashed bars**,
with `G` showing folder count; small-cluster coverage is uncertain and p/q
remain omitted. With ≥10 folders, solid intervals and existing q labels apply.
The CSV flag `ci_exploratory` records the difference. This is uncertainty
display, not increased evidence. Rate and Vm forests follow the same rule.
Distance-bootstrap intervals with 3–9 folders are also labelled exploratory;
their p-values remain omitted. Outcome palettes and fixed-scale influence
refits are retained. Seventeen tests pass, including an explicit check that
restoring low-cluster CIs changes neither estimates nor p/q eligibility.

The prior notebook and complete 0.5–100 Hz outputs are preserved in
`Backup/pool_before_restored_vm_and_CIs_20261125/`.

Completed restoration: the entire notebook executed without errors on 149
sessions/382 complete 5-s pair-windows; all expected PNG/SVG exports validate.
All fitted 3–9-folder rows have finite exploratory CI bounds with p/q still
missing. CS and SS forest layouts, dashed intervals, palette shades and black
labels were visually checked. The current SS Vm coefficient is 0.120499,
CI [-0.092195,0.333193], q=0.325899, with 377 observations/28 pairs/15 folders.
The positive association does not pass the current FDR criterion. The historical
16-folder, post-A62-exclusion, and current results (including their differing
counts of finite tests) are explicitly exported in
`vm_setting_restoration_audit.csv`; no significant result was forced by altering
cohort eligibility or reinstating excluded data.

## Current fitting: 5-second windows and outcome palettes — 2026-11-25

The user's latest instruction supersedes the whole-session change below. All
main SS/CS timing, Vm-outcome, paired-rate and held-out prediction models now
use matched complete, non-overlapping 5-s intervals, with Vm fixed at 0.5–100 Hz.
Counts, STTC, Vm correlation and rate correlations are measured in the same
interval. Joins include experiment/pair/session **and start/end**; whole-session
predictors are never replicated across windows. Main distance scatter/trend
fits also use pair summaries of eligible 5-s estimates. Descriptive whole-
session CCGs/distributions retain their original calculation.

Source-session eligibility remains ≥9 s and ≥3 distinct sessions per pair.
Window event thresholds remain ≥20 SS or ≥5 CS per ROI as applicable. The rate
minimum is explicitly five complete bins, reduced from eight to accommodate
five 1000-ms CS count bins in a 5-s interval. SS supplies 50 100-ms bins. Exact/
near-perfect or constant sample correlations are still excluded before Fisher
transformation. Five-bin CS correlations are noisy; fewer than ten folders
suppress p/q/CI, including held-out prediction significance and distance trends.

Color now identifies each fitting **outcome**, with predictor-specific lightness
shades: SS orange (#D55E00), CS green (#009E73), Vm blue (#4C72B0). This applies
to timing/rate forests, the Vm forest, prediction bars and the axis prediction
contrast. Significance annotations stay black. Source paths and exclusions are
unchanged. Frequency exploration is disabled for now; its optional settings are
also limited to 5 s / 0.5–100 Hz. Seventeen focused tests pass.

The previous notebook and entire whole-session export bank are backed up in
`Backup/pool_before_five_seconds_and_palettes_20261125/`. The new main model
tables are `pooled_model_pair_windows.csv` and `pooled_rate_pair_windows.csv`.

Final validation retained all 382 complete pair-windows from 149 source
sessions. A rounding-only duration exclusion was corrected: fixed-window
duration is stored canonically as 5 s and eligibility tolerates 1e-9 s of
timestamp arithmetic, while genuinely incomplete windows are still rejected.
All affected fits and distance summaries were rerun after that correction;
17 tests pass, including the rounding regression check. The SS Vm row uses
377 qualified windows from 28 pairs/15 folders; CS Vm uses 51 windows from
10 pairs/6 folders and is descriptive. All expected PNG/SVG exports and the
executed notebook validate without errors; representative palettes/layouts
were visually reviewed. Black `desc.` labels replace long low-sample messages.
Off-scale LOEO values are explicitly shown with edge triangles and numeric
labels rather than compressing the coefficient axis or silently hiding them.
Obsolete whole-session model tables and the paused frequency sweep exports
were moved recoverably into `archived_before_5s_20261125/` in the output folder.

## Whole-session main models — 2026-11-25

All main SS/CS/Vm coupling analyses now use matched whole recording sessions.
The main SS forest and SS held-out ridge models no longer consume 5-s rows.
`CONFIG['main_analysis_window']='session'` produces one model row per biological
pair/source session; `pooled_model_pair_sessions.csv` explicitly records the
interval endpoints and `analysis_window=whole_session`. Main SS and CS forest
and prediction CSVs also record the analysis window; prediction rows include
source session identity. Full recordings are never concatenated across sessions.
SS STTC remains 1 ms, CS STTC 10 ms, SS rate r 100-ms bins, CS rate r 1000-ms
bins, and the primary Vm band remains 0.5–100 Hz.

Main synchrony models require ≥9-s sessions, ≥20 SS / ≥5 CS events per ROI as
applicable, and ≥3 matched sessions per biological pair. Predictor-specific
complete cases are selected before calculating either pair mean; missing CS
does not discard an otherwise usable Vm/SS association. Distance models use
one mean outcome over target-eligible sessions per pair. These eligibility and
weighting changes are explicit, so changes from the former 5-s SS coefficients
cannot be attributed solely to the Vm estimator's duration. Main Vm-outcome
and rate models already used whole sessions and retain their methods.

The frequency exploration now defaults to whole sessions only (8 bands ×
4 outcomes = 32 tests per association/prediction family). Its earlier 160-cell
window grid is preserved in `Backup/pool_before_whole_sessions_20261125/`, along
with the entire prior notebook/export snapshot. Smaller-family q-values are
exploratory rather than new independent evidence. Six tests remain in each
main synchrony forest and six in the Vm forest; rate forests retain their
joint eight-test family. Fixed-scale LOEO influence dots remain enabled.

Sixteen focused tests pass, including a check that every main forest/prediction
ignores an intentionally invalid stale 5-s table, and exact identity of Vm/STTC
values between the whole-session observation and model tables.

The complete 12-code-cell notebook ran without errors on all 149 sessions and
307 whole pair-sessions. All 20 expected PNG/SVG figure pairs exist and the main
forests/prediction layouts were visually checked. SS model rows retain up to 28
pairs/15 folders, CS up to 25/14. At the unchanged default 0.5–100 Hz band, the
SS forest's Vm slope is beta=0.106, q=0.491 and its held-out Vm R²=-0.00556.
Transverse distance is negatively associated with SS (beta=-0.599, q=0.00622)
and CS (beta=-0.515, q=0.00582); these are separate associations. The obsolete
generated `multiscale_pair_windows.csv` was moved recoverably into
`archived_before_whole_sessions_20261125/`; the current model table is
`pooled_model_pair_sessions.csv`.

## Latest update: Vm band/window sensitivity

The notebook now defaults to the requested 0.5–100 Hz Vm band. The removed
`20260509_A62_5PCs` folder remains excluded: 149 source sessions, 33 biological
pairs before model eligibility, and 15 recording folders. The separate
`20260513_A62_bestSS_4PCs/4PCs` folder is retained. The previous 2–100 Hz exports
and notebook are backed up in `Backup/pool_before_vm_sweep_20261124/`.

The notebook-owned `VM_SWEEP_CONFIG` compares eight bands (0.5–100, 2–100,
0.5–5, 0.5–10, 2–20, 5–30, 10–100 and 20–100 Hz), at non-overlapping 1/2/5/10-s
and whole-session intervals. Raw acquisitions are reloaded once per session;
each band uses the shared full-session despiking/filtering/downsampling pipeline.
The four unchanged spike targets are calculated in the same interval as Vm.
All bands share a complete-case cohort within each outcome/window. Different
window lengths may have different cohorts; no window ranking is a paired
comparison across identical observations. CS rate fits for 1/2/5-s intervals
are explicitly unavailable because eight full 1-s count bins are required.

Associations are separate within-pair standardized regressions on Fisher-z Vm
correlation (with raw STTC or Fisher-z rate-correlation outcomes). Experiment-
clustered t inference requires ten folders, and BH-FDR covers the full sweep.
The primary forests keep their separate existing FDR families. Held-out ridge
prediction uses absolute coupling, outer experiment folds and inner grouped
penalty tuning, with training-only scaling. The fast univariate implementation
is checked against sklearn. All bands are reported rather than selecting and
rebranding a winner as validated. OOF bootstrap CIs resample fixed experiment
error blocks; they do not repeat training or correct for hyperparameter/grid
selection. Low-cutoff cycles <3 are flagged as an interpretation caution.

LOEO influence dots in the primary forests now use fixed all-data standard
deviations; each deletion still recenters its fitting data. This corrects the
previous compressed dot spread caused by separately restandardizing each
deletion. All-data estimates, clustered CIs and primary p-values are unchanged
by this display correction. Fifteen focused tests pass.

Completed run: all 12 code cells executed without errors. All 149 sessions ×
8 bands (1192 preprocessing checks) succeeded. The grid has 160 combinations,
80 association and 80 prediction tests with sufficient experiment clusters;
the other cells are unavailable or descriptive. Both heatmaps report eligible
folder counts and mark fewer-than-ten-folder estimates with a dagger. All 20
expected figure stems have PNG and editable SVG exports. Individual outer-fold
errors and an equal-folder-weighted prediction score are also exported.

For SS STTC (1 ms), whole-session 10–100 Hz is the strongest descriptive Vm
prediction: beta=0.300, full-sweep association q=0.0283, OOF R²=0.1748; the
fixed-error experiment-bootstrap 95% interval is [0.0325,0.2955]. This fit uses
302 pair-sessions, 28 pairs, 15 folders. The reference 0.5–100 Hz has OOF
R²=0.00585, versus 0.0774 for 2–100 Hz and 0.1450 for 20–100 Hz. The 10–100 Hz
5-s estimate has OOF R²=0.0464 and association q=0.504. Prediction-grid
improvement is not FDR significant (10–100 Hz whole-session q=0.778), so the
selected best score is preliminary. Nine of fifteen folders improve; the largest
net gain contribution is 20260828_B7_pair_dendrite_GrC/PairA (~40%). OOF R² with
equal folder weighting is 0.213, so this result is not simply due to the largest
folder's row count. CS synchrony and SS/CS rate correlations have no convincing
held-out improvement in this sweep.

Targeted processing-order sensitivity removes spikes before high-pass filtering
with otherwise identical settings. The 10–100 Hz whole-session SS fit remains
positive: beta=0.289, OOF R²=0.158. Reference 0.5–100 Hz remains ~0.006. The
cohort is identical. This sensitivity does not prove all signal contamination is
absent or provide independent confirmation; it checks one specific processing
interaction. Its tables are in `vm_band_window_sensitivity/mask_first_control/`
and `vm_mask_order_comparison.csv`. The requested main default remains
0.5–100 Hz; the exploratory winner is not silently promoted to the primary band.

## Current selected-timescale scope

This update supersedes the multi-window fitting sections described below.
Association outcomes now consist only of SS STTC at 1 ms, CS STTC at 10 ms,
SS paired rate correlation at 100 ms, CS paired rate correlation at 1000 ms,
and whole-session Vm Pearson correlation. The notebook's recording list and
other preprocessing choices remain notebook-owned. Each selected synchrony
forest now has six separate predictors (including both selected rate correlations);
the two selected rate forests together
form an eight-slope FDR family. These reduced families replace the earlier
exploratory multi-window families, so their new q-values are not an independent
confirmation of the previous window search.

Vm has six separate predictors: SS STTC (1 ms), CS STTC (10 ms), SS rate
correlation (100 ms), CS rate correlation (1000 ms), transverse distance and
parasagittal distance. Its outcome is Fisher-z Vm coupling. Physiological slopes
use matched full-session within-pair changes; distance slopes use biological-pair
means. Six Vm tests form one FDR family, with experiment-clustered t CIs and
leave-one-experiment-out influence refits. These are associations, not causal
determinants or a combined-predictor fit.

The rate counterpart uses its own selected timescale: CS 1000-ms coupling
predicts SS 100-ms coupling, and SS 100-ms coupling predicts CS 1000-ms coupling.
Cross-timescale values are joined by exact experiment/pair/session keys. The
eight-full-bin minimum retains roughly 10-s recordings (nine full 1-s bins after
source-edge exclusions); sparse-event and limited-bin uncertainty remains
important and is exported. Other event/session/cluster thresholds are retained.

CCG examples now show six highest-STTC pairs per spike type in two rows of three,
with the parent recording folder included in titles. SS CCG binning stays 0.9 ms,
independent of its 1-ms STTC window. Pair-selection CSVs accompany both figures.
Ten focused tests pass, including the selected-scale session join, Vm model, and
both six-factor timing forests with complete-case rate matching.

The new synchrony rate rows match whole-session STTC to SS 100-ms / CS 1000-ms
rate correlations by experiment/pair/session, then Fisher-transform rate r and
center both variables on the same eligible sessions. SS/CS event, duration,
minimum-eight-bin and minimum-three-session criteria apply as appropriate.
Existing SS Vm/CS rows retain 5-s windows; CS Vm/SS rows retain whole sessions.
Whole-session estimates avoid treating a CS rate correlation based on only five
1-s bins per 5-s window as equivalent to the current Vm analysis. Each timing
forest's six slopes form its own BH-FDR family. Rate forests already include
the counterpart's rate correlation; no rate outcome is regressed on itself.

The circled Vm transverse-distance pale dot is the refit omitting the entire
`20260509_A62_5PCs` folder (10 biological pairs), not an outlying raw observation.
Its beta is -0.486331 versus -0.329484 with all folders included. No folder was
removed. `pooled_vm_correlation_influence_audit.csv` maps every refit to its full
omitted path and change from the all-data estimate.

Both expanded timing forests were refitted from the unchanged current-bank
session/window/rate exports and visually checked in PNG, with editable SVG also
saved. Existing slope estimates are unchanged; q-values now reflect six tests
per timing forest. New SS timing rate slopes are SS rate beta=0.0587, q=0.513 and
CS rate beta=0.0913, q=0.0129. New CS timing rate slopes are SS rate beta=-0.1417,
q=0.0714 and CS rate beta=0.1279, q=0.201. These are separate exploratory
associations, not jointly adjusted effects. Input settings are preserved exactly;
the pre-expansion notebook and timing exports are in
`Backup/pool_rate_predictors_20261124/`.

Final selected-scale validation: all 11 code cells executed without errors on
159 sessions from the preserved 16-folder input list. All 16 expected figure
stems have both PNG and SVG exports. Both top-six selection tables contain six
pairs. The new Vm forest retains up to 38 pairs/16 experiments; none of its six
slopes passes FDR correction (minimum q=0.110 for SS STTC, beta=0.236). Figure
spacing and six-pair CCG layouts were visually checked after execution. Obsolete
top-three and superseded multi-window generated exports were moved recoverably
to `archived_before_selected_scales_20261124` within the reconstructed output
folder; the original September exports were preserved.

## Current working-notebook update: paired rate correlation

The live notebook no longer loads or displays the historical recovery gallery.
Its figure cells use the current `EXPERIMENT_PATHS` list; the user's expanded
recording list and existing configuration were preserved. A pre-edit notebook
snapshot is in `Backup/pool_rate_models_20261124/`. The archived original figures
remain on disk, and the historical recovery report below describes that earlier
13-experiment validation, not the current expanded-bank results.

The former SS-only, five-second rate-sensitivity display is replaced with two
grouped coefficient forests for whole-session paired SS/CS count correlation
at 100/250/500 ms. The outcome is paired rate correlation, not individual-cell
rate in Hz. Separate Fisher-z standardized linear models relate each outcome
to Vm correlation, the other spike type's same-bin rate correlation, transverse
distance and parasagittal distance. Activity slopes use matched-session
within-pair changes; distance slopes use one Fisher-z pair mean. No combination
model is fitted. Experiment-clustered t intervals, leave-one-experiment-out
refits and one 24-slope primary BH-FDR family are reported in the forest style.

Eligibility requires >=9-s observed sessions, >=10 complete bins, >=20 SS or
>=5 CS events per ROI as applicable, and >=3 eligible sessions per pair. Zero
bins are retained; constant or perfect correlations are excluded before Fisher
transformation. Event counts, joint occupancy, zero-bin fractions and per-row
sample counts are exported. With fewer than ten experiments, estimates are
descriptive and p/q/CIs are suppressed. CS >=10/20-event sensitivities are
reported separately without primary q-values. All thresholds belong to the
notebook's `RATE_MODEL_CONFIG`, and the export directory still derives from
the first successfully loaded recording.

New plot stems: `pooled_ss_rate_correlation_model_effects` and
`pooled_cs_rate_correlation_model_effects`, each PNG plus editable SVG.

Validation of the expanded notebook input list: 159 sessions from 16 recording
folders, 43 biological ROI pairs before model-specific qualification; one exact
misplaced source file remains excluded. All 159 sessions matched coordinates.
AppleDouble `._` files are ignored as metadata. The full notebook executed
without cell errors, followed by a cohort-identity check and focused rerun of
loading/rate reporting after metadata filtering. All seven focused recovery/rate
tests passed. Both new forests were visually checked, and their SVG text is editable.

Primary SS rate models retain up to 38 pairs/16 experiments (402 pair-sessions);
CS rate models retain 35 pairs/15 experiments (323 pair-sessions at 100/250 ms,
320 at 500 ms). No primary slope passes the 24-test FDR threshold (minimum
q=0.0836). CS 100-ms Vm coupling is positive (beta=0.134, q=0.0836), and several
CS distance slopes are negative, but these remain exploratory associations.
Median CS empty-bin fractions are 90.7%, 78.2%, and 60.5% at 100/250/500 ms.
The >=10-CS-event sensitivity retains only seven experiments; >=20 retains two.
Those thresholds therefore cannot provide a well-powered independent-cluster
confirmation. They are reported with reduced-cluster/insufficient-data labels,
and no primary q-value. A shared-puff-masked rate-coupling control would be a useful
next analysis before interpreting whole-session coupling as spontaneous coupling.

`Pool_syn.ipynb` is reconstructed from this chat, the surviving shared analysis
package and the actual September exports. It is not a verbatim recovery of the
lost `Pooled_syn.ipynb`. Its `EXPERIMENT_PATHS` list is the input authority;
`settings.yaml` supplies common defaults but its input-folder list is overridden
in memory. No shared YAML inputs or source recordings were edited for this work.

## Preserved original figures

The originals survive at:

`/Volumes/T7 Shield/data/20260611_A64_BestSS_2PCs/PairB_MC/pooled_syn_exports`

All 12 PNGs, 12 editable SVGs and seven surviving CSVs have local byte-identical
copies in `Analysis/pooled_recovery_reference_20261124/`. A hash manifest records
each source and copy. The notebook displays the original figures before any
recomputation. They remain the historical record for the September results.

## Recomputed outputs

The completed reconstruction run writes to:

`/Volumes/T7 Shield/data/20260611_A64_BestSS_2PCs/PairB_MC/pooled_syn_exports/reconstructed_20261124`

The run loaded 135 sessions from all 13 historical folders, yielding 35 biological
ROI pairs and 853 non-overlapping five-second pair-windows. Every session matched
a coordinate export. Exactly one misplaced duplicate was excluded by full path;
the identically named valid acquisition inside PairC was retained. There were no
failed session loads. Automatic puff matching supplied 430 complete session-puff
windows; the population plots include 24 experiment/cell means.

The notebook regenerated 29 PNG/SVG figure pairs: the 12 principal historical
plot families, two ranked CCG figures, 13 experiment matrices and two additional
CS prediction diagnostics. It also saves loading, coordinate, puff and model
tables, individual held-out predictions, all CCG curves, effective settings,
configuration and numerical/integrity audits. No historical export was replaced.

Recovered methods include SS/CS STTC, 0.9-ms SS CCGs, session-wise circular-shift
CCG peak nulls (500 draws), pooled-component STTC jitter tests (1,000 draws),
separate SS/CS STTC-plus-peak-z distributions, three air-puff response figures,
3D distance with pairwise XY fallback, fixed 45°/135° axis projections, grouped
SS/CS standalone-regression forests, leave-one-experiment-out refits,
experiment-clustered t intervals, BH-FDR, nested experiment-held-out ridge,
paired axis prediction contrasts and 100/250/500-ms count-correlation sensitivity.
The 1000-ms CS coverage/saturation sensitivity is retained.

## Numerical agreement and limits

All 35 pair distances exactly match the surviving historical summary. Comparing
those pair rows, absolute differences have the following medians/maxima:

| Measure | Median absolute difference | Maximum absolute difference |
| --- | ---: | ---: |
| Physical distance, µm | 0 | 0 |
| Mean SS STTC, 1 ms | 0.000616 | 0.001433 |
| Mean CS STTC, 10 ms | 0.000215 | 0.001936 |
| Fisher-pooled Vm r | 0.016662 | 0.069810 |

Reconstruction explicitly restores the old 2–100 Hz Vm band, but uses today's
shared source-mask-aware loader with 150/50-ms minimum edge blanks. It produces
853 SS windows rather than the September score table's 1,231. The lost loader,
complete-case rules and all original inference draws cannot be certified identical.
The old and new results therefore must not be silently substituted for each other.
The originals are available for exact figure recovery; new results are clearly
labelled reconstruction. The original SS coefficient CSV did not survive.

The distance line is descriptive OLS. Spearman's experiment-bootstrap 95% CI
remains in each title; no confidence shading is drawn. The resampling and
permutation tests answer different questions, so their intervals and p-values
need not agree. Anatomical-axis names remain fixed image-FOV conventions.

## Verification and use

The full notebook executed all 11 code cells without errors on the real bank.
All 12 required principal PNG/SVG pairs exist; the main figures were visually
inspected, and SVG text remains editable. Source and local reference hashes
match all 31 original scientific exports. All five focused reconstruction tests passed. They cover
exact CCG agreement with the shared histogram, ROI identity/XY fallback,
standardized clustered regression, exact sign flips and full-path exclusion.
The broader shared-analysis run had 40 passes and two failures in existing
microzone tests because current shared settings lack a `microzone` section.
That separate workflow was not changed to resolve the pooled reconstruction.

Open `Pool_syn.ipynb`, edit its first code cell and Run All. Set `RECOMPUTE=False`
to display only the recovered original figures without loading recordings.
`run_pool_syn_recovery.py` runs the notebook with completed-cell checkpoints.
`rebuild_pool_syn_notebook.py` is the source generator and refuses to overwrite an
existing notebook, protecting later notebook-specific edits.
