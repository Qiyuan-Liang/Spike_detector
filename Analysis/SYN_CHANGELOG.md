# Shared Analysis Change Log

Current shared analysis version: `1.0.91`.

## 2026-12-12 - Source publication checks

- Publish the current notebooks together with their shared Python modules and
  settings; shared algorithm version remains 1.0.91. Correct stale regression
  expectations for the selected 1-ms SS CCG bins, baseline-only microzone
  notebook methods and count-free cluster annotations. Preserve all scientific
  settings, computed values and notebook outputs.

## 2026-12-11 - 1.0.91 (D-selected duration, frequency and event panels)

- Restrict requested fragment-duration and state-switch frequency summaries in
  both notebooks to strict D > 2 cell-sessions. Pool each cell's switches AND
  observation time only over selected sessions; omit cells with no selected
  session and retain qualifying zero-switch recordings. Keep complete-fragment
  edge censoring and linear duration axes.
- Apply identical scoped D selection to puff and CS switching panels, including
  matched background, directional supplementary counts, phase sensitivity and
  PETHs. Controls come from the same selected cell/session, never failed ones.
  Record selected coverage in headers/metadata and preserve 100-ms outcomes.
- Preserve the full analyses collection and all-fit D-prevalence denominator.
  Viewer/raster, waveform, circular-shift null and SS/Vm populations are not
  silently changed. Optional puff threshold robustness uses the fixed primary
  D-selected population. Add a non-mutating shared selection helper and test.
- Recompute both notebooks on the current 5-s preprocessing: 37/168 selected
  cell-sessions from 11 cells. Validate all duration, frequency, puff/CS trial,
  matched-control and PETH tables against the same selected identities and
  selected-time denominators, with the full 168 analyses preserved. Refresh
  the four notebook outputs and save independent d_selected_panels_20261211
  artifacts in each notebook's output directory, preserving prior exports.
- Validation: 16 focused tests pass; both notebooks also skip empty D-selected
  populations safely and clear stale controls. Inspect all four actual plot
  groups and verify transparent PNG and editable SVG exports.

## 2026-12-11 - 1.0.90 (Single Ashman-D summary violin)

- Show only each cell's fraction of valid sessions with D > 2. Remove the
  complementary non-passing violin; use a neutral cell-axis label so dots at
  zero are not mistaken for cells already classified as bimodal.
- Keep the overall cell-session numerator/denominator and percentage prominently
  in the title, with opaque cell points and median/IQR. Refresh both notebook
  outputs and PNG/SVG exports from verified tables without refitting or changing
  numerical counts. Preserve the earlier two-category figures in an archive.

## 2026-12-11 - 1.0.89 (Ashman-D cell-session bimodality summary)

- Replace the requested switch-containing 1-s-window violin in both bistability
  notebooks with whole-cell/session amplitude classification by strict D > 2.
  D equal to 2 does not pass; no BIC, weight, occupancy or switch-count gate.
- Count bimodal/non-passing sessions for each experiment/cell, show per-cell
  valid-session fractions as opaque dots/violins with median/IQR, and annotate
  pooled cell-session counts. Missing/invalid fits are separately reported and
  excluded from valid denominators. Identically named ROIs in different input
  experiments remain separate. No arbitrary whole-cell cutoff is introduced.
- Add reusable summary and rendering functions and session/cell/population CSV
  exports. This is a descriptive amplitude summary only: state decoding, source
  masks, preprocessing and all downstream CS/SS/puff inclusion remain unchanged.
- Recompute current 5-s fits for both notebooks: all 168 cell-sessions / 21
  cells available, 37 (22.0%) pass D > 2 and 131 (78.0%) do not. Both methods
  have identical D because the amplitude-fit input is identical. Refresh only
  this notebook panel; export fresh QC/parameters and summaries under each
  output folder's ashman_d_summary_20261211 subfolder, preserving prior runs.
- Validation: 15 focused summary/event/rate tests pass; verify strict threshold,
  invalid-fit denominators and experiment identity, notebook syntax, actual
  PNG/SVG layout and matching D values across the two decoder notebooks.

## 2026-12-11 - 1.0.88 (Plateau-preserving Gaussian baseline option)

- Reproduce the illustrated MZ_puff_3 / ROI3_UG 5-s Gaussian result. Compare
  5/10/15-s rolling medians and a constant session reference with identical
  spike masks, low-pass, Gaussian thresholds and duration cleanup. A local
  median can subtract sustained state levels; this is not one sensitivity
  threshold problem. No manual labels or cell-specific calibration are fitted.
- Add explicit session_median preprocessing to the Gaussian notebook and shared
  helper. This constant reference preserves long plateaus but does not correct
  bleaching/drift. Keep the requested rolling-median 5000-ms default in BOTH
  notebooks; do not alter adaptive decoding or primary parameters.
- Make viewer baseline labels and parameter exports reflect the actual choice;
  add a known long-plateau preservation regression test and explanatory notes.
  Baseline comparisons are diagnostics, not validation of biological states or
  a model-selection optimization using the largest BIC.

## 2026-12-11 - 1.0.87 (Five-second state median in both notebooks)

- Set the default centered local-median window to 5000 ms in bistability.ipynb
  and bistability_gaussian.ipynb, with the same preprocessing rule for all
  cells/sessions. Update descriptions, including approximately +/-2.5-s support.
- Preserve low-pass, masks, Gaussian fractions, adaptive thresholds, duration
  minimum, summary windows and event analyses. Update the companion-settings
  regression check to require the common 5-s window.
- Clear cached outputs/execution counts in both notebooks to avoid displaying
  old shorter-window results with new settings. Historical exports are retained
  and have not been recomputed; rerun each notebook for 5-s results.

## 2026-12-11 - 1.0.86 (Separate Gaussian state notebook)

- Add bistability_gaussian.ipynb as a companion, leaving bistability.ipynb
  unchanged. Fit one/two Gaussian amplitude models and decode with fitted-mean
  gap hysteresis (adjustable 25/75 fractions), using the same spike-masked
  10-Hz low-pass + 3-s local median preprocessing as the adaptive notebook.
- Keep all decoded cells and diagnostic-only Gaussian QC; retain 100-ms minimum
  states, 1-s summaries, automatic raster, 3-frame display average, CS/SS and
  puff analyses, matched controls and common event PETH settings. Disable extra
  mean-gap switch-amplitude rejection by default for a decoder comparison.
- Use independent bistability_gaussian_output and Gaussian-specific environment
  overrides. Document fit-vs-occupancy differences and offline timing limitations;
  make additional threshold sensitivity refits explicitly optional.
- Ensure an explicit zero switch-amount fraction truly disables amplitude
  cleanup; positive-fraction behavior remains covered. Update the tests' pure
  notebook-settings parser for the existing named event-window constants.
- Validate the complete B53 notebook: eight sessions, 21 cells, 168 successful
  cell-session fits, no fit errors; verify identical state preprocessing versus
  the adaptive notebook, Gaussian thresholds, masked fit samples and duration
  minima. Inspect actual viewer and matched-event PNG/SVG exports. Save executed
  outputs separately under B53 MZ/bistability_gaussian_output. 48 tests pass;
  three existing synchrony/microzone expectation tests remain failing.

## 2026-12-11 - 1.0.85 (Three-second state local median)

- Set notebook BISTABILITY_SETTINGS['adaptive']['window_ms'] to 3000 ms,
  applying the same centered 3-s median baseline to every cell/session. Update
  the method description and explain its approximately +/-1.5-s support.
- Preserve the 10-Hz low-pass, thresholds, spike masks, edge blanks, 100-ms
  state minimum and event endpoints, and separate 1-s summary windows.
- Clear cached notebook outputs and execution counts because the previous
  figures/statistics used a 1-s state baseline. Existing exported results are
  preserved as historical runs; they have not been recomputed with 3 s.
- Validate notebook structure/code and settings consistency. No source data,
  shared YAML or detector implementation changes.

## 2026-12-11 - 1.0.84 (Parallel event-versus-baseline panels)

- Replace “Above state/age control” with “Puff: change from baseline” and
  use parallel “After puff/CS vs matched baseline” labels. Explain baseline as
  separate 100-ms windows with the same starting state and elapsed duration;
  retain available puff-phase matching for CS. Baseline is not synonymous
  with the immediate pre-event interval.
- Pool CS-present/absent puff trials before each cell's state-specific summary;
  show only up-to-down and down-to-up groups. Use verified state-only tables,
  with trial-weighted pooling for legacy stratified renderer inputs. Keep audit
  tables and original reciprocal CS fractions as descriptive supplements.
- Explain why P(CS before | switch) differs from P(switch after | CS). The
  main CS and puff rows use the latter event-centered rationale, common 100-ms
  outcomes and +/-300-ms PETHs. No detector, masks, matching, source data or
  numerical result-table changes. Redraw saved current tables and refresh the
  notebook outputs without refitting states or rerunning null simulations.

## 2026-12-11 - 1.0.83 (Common 100-ms outcomes and CS matched controls after puff)

- Introduce notebook-local EVENT_RESPONSE_MS=100, used for the puff response,
  equal-duration pre-puff baseline, puff-associated CS, reciprocal CS links and
  all primary/matched-control outcomes. Remove the active multi-horizon and
  shorter onset-guard analyses. Keep +/-300-ms PETH context with 25-ms bins;
  shade only 0–100 ms. State decoding, 100-ms duration minimum, SS/CS masks,
  source 150/50-ms blanks and YAML remain unchanged.
- Present the puff matched row first and the CS matched row immediately after.
  Both compare observed versus background risk and excess probability. Apply
  within-cell/session state/age matching to CS too; additionally match available
  nearest-puff phase within +/-25 ms and exclude +/-100 ms around CS from
  background candidates. Report coverage without relaxing calipers. Keep
  original reciprocal fractions as a descriptive companion export. Export a
  combined slide with puff above CS, without repeated notebook display.
- Compare phase-matched and age-only controls on the same CS and also report
  broader age-only coverage. CS exposure exclusions and known puff context are
  distinct from matching on pre-event state; no future state duration or next
  switch selects a control. Matched-risk and all-event PETH denominators are
  explicitly distinguished in captions.
- Current B53 bank: raw before/after 100-ms puff switch fractions 13.294% /
  28.770%. Puff matching covers 1,398/1,512 trials, with cell-mean observed /
  control probabilities 29.293% / 16.969%. Strict CS matching covers 1,019/5,807
  CS (20 cells): up-start excess +7.059 pp; down-start -3.162 pp. Those CS
  estimates apply only to the matched subset. Age-only sensitivity covers
  5,207 CS and retains a near-zero down-start excess (+0.670 pp).
- Validation: ten focused tests pass, including known phase-matching recovery
  and explicit no-puff fallback. Reuse all 168 exact saved state sequences;
  reciprocal raw CS result tables remain equal. Execute the new puff-first
  workflow and inspect its actual PNG/SVG exports. All active outcome tables
  use 100 ms and no panels carry letter labels. Original exports are preserved.
- New artifacts: bistability_output/response100ms_20261211/ under B53 MZ.
  Settings and methodology remain in the notebook; findings are summarized in chat.

## 2026-12-10 - 1.0.82 (Common event PETHs and normal-recovery controls)

- Remove the six event-panel letters. Replace the CS pair-count histogram with
  the same switch-rate PETH method as puff: all direction-specific switches
  per event/bin, sessions pooled within cell, equal-cell mean/SEM, 25-ms bins
  over -300 to +300 ms, complete-window exposure, matched axes and colors.
  EVENT_PETH_CONFIG is the single notebook setting; legacy puff display fields
  derive from it for validation compatibility. The reciprocal 100-ms CS
  fractions remain unchanged and have their own denominators.
- Keep the original 300-ms before/after-puff result, and replace the saturated
  middle puff plot with excess switch probability over matched background.
  Match same cell/session, pre-event state and elapsed age within +/-25 ms;
  use all valid 5-ms grid times outside -300/+600 ms around actual puffs.
  Never match future state duration, next-switch time or future CS. Exclude
  unknown initial-run age and report unmatched coverage. Use the same matched
  events/candidates at 50/100/150/300 ms and show a separate sensitivity figure.
  Export trial, cell, state/CS-stratum, age-error and event-coverage tables plus
  CS-before-first-switch ordering for the CS-presence and full-response windows.
- Simplify the upper viewer trace to raw fluorescence plus its display mean;
  remove all upper switch markers. Lower trace retains SS/CS interpolation,
  decoded spans and switch markers, with no span outlines. Explicitly label
  raw unmasked vs processed masked traces. Close before one explicit display,
  show the UI before its initial render, and close the prior UI on rerun.
- Current B53 bank: 5,672 eligible CS and 1,512 cell-puff trials for PETHs.
  State/age controls match 1,397/1,512 trials (17 unknown initial ages; 98 no
  matches). Down-start 300-ms risk is 98.19% observed vs 94.96% background;
  100-ms risk is 61.80% vs 55.48%. These are descriptive cell means, not proof
  of CS necessity or stimulus causation. Caliper checks at 10/25/50 ms on
  1,392 common events preserve the small 300-ms down-state excess (~3 pp).
- Validation: eight focused tests pass (PETH exposure/weights/zeros, natural
  recovery, censoring, paired SS rates and actual SS/CS peak interpolation).
  Reuse all 168 exact saved label sequences; the selected viewer refit matches
  those labels exactly. Six existing reciprocal-CS/raw-puff result tables are
  unchanged. Inspect PNG/SVG event, sensitivity and clean-viewer figures. No
  detector, 100-ms duration minimum, filter, edge-blank or YAML changes.
- New artifacts: bistability_output/event_controls_20261210/ under B53 MZ;
  preserve the earlier slides_20261210/ exports. Updated figures are embedded
  in the notebook; interpretation remains in chat.

## 2026-12-10 - 1.0.81 (Slide-readable bistability figures and coordinated event panels)

- Set the notebook input to the requested /Volumes/T7 Shield/data/20261201_B53/MZ
  recording. Add notebook-owned PLOT_CONFIG and reusable bistability_plotting.py
  renderers. Enlarge titles, labels, ticks, legends and annotations throughout
  the notebook, wrap long labels, and export transparent 300-dpi PNG / editable
  SVG. Preserve the 3-frame display average and narrower, automatically updating
  raster; apply formatting to its direct display/export path too.
- Display one coordinated six-panel CS/puff figure: association probability,
  pre-state dependence and timing columns. Keep blue up-to-down and red
  down-to-up; use gray/purple for before/after-puff comparisons. Export each
  standalone row without repeated notebook display. Explicitly distinguish
  cell means from pooled event/trial counts, 100-ms CS links, 0–300-ms puff
  responses and 0–150-ms puff-associated CS. Preserve 5-ms CS histogram bins,
  25-ms puff PETH bins, all event pairs, existing eligibility and uncertainty.
- Export the plotted CS lags and puff timing mean/SEM table. Keep CS-only
  output when no eligible behavior trials exist. Shorten SS figure headings
  and align transition-direction colors without changing its paired test or
  10-ms binning. No state-fitting, duration-gate, filtering, masks or YAML edits.
- Validation: all 168 B53 cell/session fits match the previous saved QC; ten
  existing scientific result tables compare equal after rerendering. Inspect
  the actual summary, viewer, waveform, null, CS and puff figures. Verify
  transparent PNGs / editable SVGs. Separately execute SS plots and raster on
  the 22-cell high-rate dataset, including the no-behavior CS-only fallback.
- B53 overview: 21 ROIs, eight sessions, 72 unique puff onsets (1,512 cell-puff
  trials). Before/after switch-trial fractions 36.177% / 42.130%; immediate-onset
  guard leaves a 2.778-percentage-point difference. CS near-switch enrichment
  remains 1.394-fold, circular-shift P=0.001996. This bank has no saved SS events.
  Refreshed figures are in bistability_output/slides_20261210/ under that bank;
  previous exports are preserved. Interpretation is provided in chat.

## 2026-12-10 - 1.0.80 (Notebook duration gate and inhibitory-response interpretation)

- Restore notebook-local STATE_MIN_DURATION_MS to 100 ms for both decoded
  labels, consistently across all cells/sessions. Document 80 ms as a less
  strict sensitivity check; preserve the amplitude thresholds, filters,
  SS/CS masks, 150/50-ms edge exclusions and all-cell population.
- Explain that the gate merges short decoded runs, rather than proving an
  inhibitory input or a classical SS-silent down state. Cite the Loewenstein
  100-ms short-state exclusion and Oldfield interneuron-induced switching
  study; distinguish this adaptive decoder from those physiological methods.
- Current 22-cell duration-only comparison: 647 / 411 / 294 total switches at
  50 / 80 / 100 ms. Of complete down fragments, 25/317, 6/201 and 5/141 contain
  zero detected SS, respectively. Longer persistence alone does not validate
  these optical labels as classical quiescent down states.
- Preserve the comparison tables and exact settings under
  Analysis/bistability_duration_gate_20261210/. Clear saved notebook outputs
  derived from the old 50-ms setting to prevent mixed-setting figures; rerun
  settings and downstream cells for the selected minimum. No source-data,
  YAML, GUI or shared decoder-default changes.
- Validation: the saved 100-ms setting passed the full notebook fitter for
  all 22 cells, with identical amplitude thresholds across comparisons; all
  decoded runs meet the requested floor. All notebook code parses, and three
  focused paired-rate tests pass. Data exports were redirected to /tmp during
  validation; the input recording was not modified.

## 2026-12-09 - 1.0.79 (Bistability SS-state significance and 10-ms PETH)

- Add a two-sided paired Wilcoxon signed-rank test to the left SS-state rate
  panel. Pool repeated sessions per cell by total spike count / observed state
  duration, retaining experiment-folder identity and excluding missing-state
  pairs. Preserve genuine zero firing rates and handle all-zero differences.
  Export exact P, statistic, cell counts, exclusions and median up-minus-down
  rate difference; retain the existing session-level tables. This is one
  unadjusted cell-level contrast, not independent-animal inference.
- Set notebook-local VIEW_CONFIG.ss_rate_bin_ms to 10 ms. Preserve the existing
  +/-500-ms PETH window, eligible transitions and transition-level mean/SEM.
  Export the 100-bin-per-direction PETH table and transparent 300-dpi PNG plus
  editable-text SVG; show the result in the saved notebook output.
- Current 22-cell recording: W=15, P=0.00006532669067382812; median up-minus-down
  difference 7.768 Hz. PETH includes 295 down-to-up and 293 up-to-down events.
  Review artifacts: Analysis/bistability_ss_state_20261209/.
- Validation: three focused pooling/zero/missing-state tests pass; the affected
  figure executed on all 22 current cells and was visually inspected. The
  broader shared run had 39 passes and two unrelated settings-expectation
  failures (SS CCG bin 1 vs expected 0.9 ms; microzone baseline_only vs expected
  combined). Those settings were not changed. No state-detection, source-data,
  input-path or GUI changes.

## 2026-12-04 - 1.0.78 (GrC SS-triggered PC SS regularity)

- Extend Syn's final regularity block to analyze GrC SS events separately from
  CS-labelled burst proxies, with identical editable windows and plotting rules.
  Retain all four SS/CS-triggered PC SS/CS rate PETHs and legacy CS-proxy exports.
  Add per-trigger event/session tables and a descriptive session-weighted summary.
- Use the same mask-aware PC SS CV2 calculation for both trigger classes. No
  changes to null methods, detector GUI version, microzone.ipynb or source data.
- Validation: both appended blocks ran on 1PC+1GrC (nine repeated sessions),
  with 473 GrC SS triggers and 84 CS-labelled proxies. Paired CV2 is available
  for 280 SS triggers and 50 proxies. Checked PNG/SVG rendering and editable
  text. Shared regression suite: 85 passed, two pre-existing historical-default
  assertions excluded. SS-triggered session-mean CV2: 0.941 before vs 0.918
  after; five sessions decrease and four increase. These are descriptive
  repeated-cell observations, not independent-cell inference.

## 2026-12-04 - 1.0.77 (Syn GC-PC triggered activity and regularity)

- Append two experimental blocks to Syn: four GC SS/CS-triggered PC SS/CS
  rate PETHs, followed by PC SS local CV2 around GC CS-labelled burst proxies.
  ROI1 is PC and ROI2 is GC by default; role mapping and regularity windows
  are editable in the appended cells. GC CS labels are proxies, not a claim
  that granule cells generate Purkinje-like complex spikes.
- Pool counts and observed exposure within sessions without cross-session
  spike pairs. Respect saved detector exclusion masks and recording edges;
  use native-frame-compatible rate bins and export an exposure audit.
- CV2 triplets cannot cross masked gaps. Paired before/after summaries require
  complete triplets inside each phase and are shown per repeated session,
  without independent-cell or causal inference. Existing null tests unchanged.
- Validation: executed both blocks on 1PC+1GrC (nine sessions), with 473 GC SS
  and 84 GC CS triggers. Fifty burst proxies provide paired CV2 observations.
  Verified PNG and editable-text SVG exports; 83 shared-analysis tests passed.
  Two pre-existing assertions for historical timing/microzone defaults were
  excluded. Detector GUI version and microzone.ipynb were not changed.

## 2026-12-03 — 1.0.75 (source-scoped Behavior matching)

- Resolve Behavior CSVs inside each NPZ's source acquisition folder first.
  A selected parent container no longer mixes same-named recordings' event files.
  Allow an explicit direct parent Behavior folder as fallback, but never borrow
  a sibling acquisition's events. Ignore metadata sidecars and retain ambiguity
  errors with full paths when multiple matches exist inside the source folder.
- Added regressions for source priority, sibling isolation, shared fallback,
  same-folder ambiguity and sidecars. Recording files and timing settings unchanged.
- Validation: 38 focused shared-function tests passed. Every Syn code cell ran
  at configured inference counts in 64.3 s on the supplied parent folder: nine
  PCs sessions, four ROIs, six pairs per spike type, 27 puff and 21 locomotion
  events. puff_4 resolves to PCs/behavior/B53_puff_4_20261203_155412.csv.
  The broader shared test run passed 42 tests; a separate timing assertion
  expects the historical 0.9-ms SS CCG bin while the user settings now use 1 ms.

## 2026-12-02 — 1.0.74 (macOS output cleanup race)

- Replace Syn's direct rmtree with a shared output-directory helper that ignores
  FileNotFoundError during cleanup, including disappearing AppleDouble figure
  sidecars. Permission, device and other filesystem errors remain visible.
  Preserve the configured clear/no-clear behavior and update the generator.
- Added deterministic sidecar-race, permission-error, missing-directory and
  no-clear regression checks. Scientific settings and raw recordings are unchanged.
- Validation: five cleanup/single-ROI tests passed. All six Syn code cells ran
  on GrC2 with normal cleanup enabled in 10.2 seconds; verified regenerated
  PNG/SVG puff and locomotion rate/Vm responses and CS/Vm heatmaps.

## 2026-12-02 — 1.0.73 (Syn single-ROI support and notebook-owned inputs)

- Syn selects `DATA_FOLDERS` (one path or a list) and optional session exclusions
  in its first code cell. The YAML no longer selects Syn's recordings or session
  exclusions; observation bounds, loading conventions and scientific parameters
  remain shared. Notebook selection overrides the legacy input environment variable.
- Pairwise workflow tables retain their column schemas when there are no pairs.
  Single-ROI experiments skip synchrony/correlation matrices and pair distributions
  while retaining ACGs, SS/CS rates, preprocessing, both puff/locomotion workflows,
  individual-cell responses, population curves, heatmaps and CSV/PNG/editable-SVG exports.
- Validation: all six Syn code cells completed on GrC2 (six single-ROI sessions,
  18 puff events and 18 locomotion onsets) in 7.0 seconds at the configured settings.
  Both event tables have 36 spike-modulation rows and empty pair tables. Verified
  response curves, individual-cell panels and heatmaps for both events. Source
  recordings and previous outputs were preserved during execution.
- Shared-analysis regression run: 68 tests passed, including new single-ROI and
  notebook-path ownership checks. One unrelated assertion expects the old combined
  microzone setting while explore_microzone currently selects baseline_only; its
  notebook and setting were left intact. GUI code/version unchanged.

## 2026-11-25 — 1.0.61 (microzone-only revision)

- Explicit combined-spectral CS default and retained baseline-Ward selector.
  Refit null calibration in paired session bootstrap; add reusable pooled
  behavioral-divergence and trial-stability modules and regression tests.
- B10 behavior is repaired and verified; the puff bank now includes eight
  recordings. No changes to syn.ipynb, Vm preprocessing, detector data or GUI.


## 2026-11-24 — 1.0.60 (microzone-only presentation and exploration)

- Removed import-time Agg backend changes from benchmark modules; added explicit
  rich notebook figure display. No modification to syn.ipynb or its estimator.
- Added same-data historical-CS comparison and training/held-out behavioral
  analysis helpers, scientific controls, exportable diagnostics and tests.
  Microzone V1.0.9 / explore V1.0.2 retain notebook-local inputs/settings.


## 2026-11-24 — 1.0.59

- Normalize notebook, bank and direct-loader folder paths consistently: pasted
  raw backslashes, missing leading slash before Volumes, quoted paths and escaped
  underscores are supported. Relative paths use the notebook directory. Reject
  already-interpreted Python control/octal escapes with an actionable forward-
  slash/raw-string message rather than guessing the intended folder.
- Both notebooks now display an early input/completeness preflight while
  preserving user-owned paths and scientific settings. Notebook versions are
  single-recording V1.0.8 and explorer V1.0.1.
- Added session-level required spike/SNR/trace validation, actual behavior-file
  matching with time/velocity/puff-state checks, coordinate and raw-export
  coverage, plus standalone CSV reports under `explore_microzone_output`.
- Mounted-bank verification: all 62 raw recordings have analyzed NPZ exports and
  required spike statistics; usable matched behavior exists for 52/62. Aug17 B6
  lacks puff_1's behavioral CSV; Sep03 B10 lacks all nine. Extra behavior-only
  files remain explicitly inventoried. All detected matched puffs lie inside
  the corresponding saved imaging bounds. No scientific model/QC changes.
- Verified B25 through the exact raw backslash-style input: 11 sessions, 17
  qualified cells, 99 puff events. Focused regression tests cover path aliases,
  corrupted octal escapes, missing statistics versus missing/invalid behavior,
  and direct-loader path handling.

Validation: 108 focused tests pass. Completeness reports verify 62/62 raw-to-NPZ
matches and required-statistics checks, 52/62 usable matched behavioral streams,
coordinates for all seven experiments, and no matched puff outside saved imaging
bounds. B10's immediate parent has no shared Behavior folder either; sibling
FOV behavior is not borrowed. No folders are guessed, moved or rewritten.

## 2026-11-24 — 1.0.58

- Added joint ROI qualification: pooled observed CS rate >=0.2 Hz and mean saved
  detector CS event SNR >=4.5. The event-weighted finite-event arithmetic mean
  matches Spike Statistics and preserves each session's saved rolling averaging.
  Missing/misaligned SNR exports fail explicitly; aligned NaNs follow the GUI's
  finite-value convention. The same qualified ROIs enter CS and Vm analysis.
- Export full ROI/session QC, exclusion reasons and detector averaging/SNR policy
  provenance. Rate exposure counts observed samples rather than endpoint span.
- Moved microzone input paths and scientific settings out of shared YAML into
  `microzone.ipynb` (one recording, V1.0.7) and `explore_microzone.ipynb` (seven-folder
  bank, V1.0.0). Shared plotting defaults remain shared. Prior search grids are
  retained in the explorer with QC-specific cache/output names; original files
  are preserved in `Backup/microzone_notebook_local_20261124/`.
- Added independent per-recording bank analysis, matched CS-method summaries,
  clearly labeled parameter sensitivities and explicit no-puff Vm fallback.
  No cross-experiment neuron matrix is formed and no puff events are fabricated.
- GUI and syn notebook sources and scientific clustering estimators are unchanged.

Validation: 96 focused tests pass, including detector-compatible pooled SNR means,
threshold equality, missing/misaligned metrics, observed-duration rates, notebook
input isolation and matched comparisons with undefined fits. Both notebooks
execute successfully: the bank covers 62 updated sessions and 130 ROIs, retaining
106; B39's full single-recording visualization uses 15 retained ROIs. Verified
qualified cell identities in every CS/Vm matrix, symmetry, all seven PNG/SVG
primary exports, editable SVG text and transparent spatial maps. Saved detector
provenance is available for all 62 sessions (53 use rolling average of 3 frames,
9 use 4). The bank has three CS reproducibility-gate passes and four Vm gate
passes; no primary CS group has spatial support after bank-wide correction.
Results are under `explore_microzone_output`; the separate single-notebook
verification is in `microzone_single_QC_validation_20261124_primary_only`. The
single notebook fits only the primary CS variant (plus independent functional
validation); it does not compute or display exploratory puff/combined partitions.
Its B39 numerical matrices agree with the bank fit, with no comparison directory.
Detection files
and historical drive outputs were not modified.

## Recovery notice

The original changelog was not recovered. This is a partial reconstruction from
the surviving source, validation manifests, and this project's conversation.
It is not a verbatim replacement for the lost history. GUI versioning is separate.

## 2026-11-24 — 1.0.57

- Restored the compact `microzone.ipynb` from its surviving generator, with
  independent notebook version V1.0.6. Preserved its older recovered copy in
  `Backup/analysis_recovery_20261124/` before replacement.
- Restored primary raw/cluster-ordered correlation matrices, clustering affinities,
  bootstrap diagnostics, feature-space displays, separate raw-XY maps and the
  square combined overlay. The three-method CS comparison remains an add-on.
- Corrected the notebook's obsolete CS estimator description: primary parallel
  CS uses Ward coupling profiles; Vm retains its configured spectral graph fit.
  Graph embeddings are diagnostic visualizations, not the CS Ward fit itself.
- Scientific settings, inputs, QC, preprocessing, clustering calculations, GUI,
  syn, and historical puff/locomotion notebooks were not changed.
- Recreated the missing project analysis-schema reference from surviving code.

Validation: 84 focused tests pass. The restored notebook executed all eight code
cells at full inference settings on B39 (22 cells, eight sessions, 72 puffs),
exporting seven primary PNG/SVG pairs plus the CS comparison. Six numerical
matrices match the untouched November drive outputs to 1e-12; both membership
ARIs are 1.0. Transparent spatial PNGs, editable SVG text, matrix/spatial layout
and output completeness were checked. All nine historical bank folders load
(76 sessions; 163 initial/152 retained cells); seven have detected puff streams.
Nine missing historical local figure files were copied non-destructively from
the corresponding untouched drive output. Source recordings were not changed.
Current verification outputs are in `pipeline_recovery_validation_20261124`.

## Reconstructed earlier milestones

- **1.0.56 (2026-11-06):** automatic seven-figure primary CS/Vm export bundle;
  separate `05_CS_method_comparison`; equal-scale transparent raw-coordinate maps.
  Historical validation: 82 focused tests and a full B39 run.
- **1.0.55 (2026-11-06):** baseline-primary CS, puff-only and combined comparators;
  10-ms STTC, baseline-only exposure shift null, magnitude-preserving puff PETH,
  and disjoint-session frozen-baseline-label functional validation.
- **1.0.54 (2026-11-05):** reproducibility-first parameter/QC benchmark, fixed and
  reselected disjoint-session checks, learning curves and post-hoc spatial checks.

Earlier detailed shared/syn revisions are not fully reconstructable from the
remaining files. See surviving benchmark manifests and this chat for context.
