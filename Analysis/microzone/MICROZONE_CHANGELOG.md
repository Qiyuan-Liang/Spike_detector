# Microzone Analysis Change Log

Current notebook version: `V1.0.18`; explore notebook: `V1.0.16`.

## Microzone V1.0.18 / explore V1.0.16 — slide-readable text and uniform circles (2026-12-11)

- Added microzone-local display controls for larger titles, labels, ticks,
  legends and annotations; wrapped long headings and expanded crowded canvases.
  Shared syn/GUI styles and their independent versions are untouched.
- Feature-space legends are outside the data. Crowded projection-only ROI labels
  use deterministic text offsets and fine leaders; marker coordinates are fixed.
- All spatial ROI circles now have identical area, independent of Vm strength.
  Removed the strength-size legend. Preserved raw coordinates, equal XY scales,
  fills/rings, filled illustrative regions and existing no-edge defaults.
- Added separate CS/Vm coupling, affinity, spatial and event-response panels for
  slide placement, plus individual pooled violin metrics. Preserve original
  aggregations, curves, cluster memberships, p/q values and support warnings.
- Saved a pre-change source snapshot; refreshed saved-fit figures and notebook
  previews without clustering, null resampling or statistical reanalysis.
  Automatic-K fit previews and historical fixed-two behavioral comparisons remain
  separate. Notebook scientific controls and experimental data paths are unchanged.

## Microzone V1.0.17 / explore V1.0.15 — consolidated project layout (2026-12-03)

- Moved all microzone-specific implementations into Analysis/microzone, with
  tools/, scripts/ and tests/ subfolders. Removed loose microzone helper/test
  Python files from Analysis and microzone-only modules from spike_analysis.
  Shared utilities stay in spike_analysis; its former microzone API is a narrow
  lazy compatibility bridge, not a second implementation.
- explore_microzone.ipynb remains the method/recording-bank entry point and now
  includes saved-report links and an optional relocated-test launcher. The compact
  microzone.ipynb retains one recording and all primary visualizations.
- Moved the current dated bank into microzone/outputs; moved earlier exploratory
  and validation folders into outputs/archive. Preserved all 5,524 existing result
  files (2,550,529,967 bytes), verified with SHA256 before and after moving.
  Nothing was deleted. Historical relative HTML/figure links remain intact.
- Added canonical output paths and a cache loader that rebases obsolete output
  metadata in memory only. Legacy pickle class/module names remain readable;
  cache bytes, arrays, tables, raw data paths and experimental folders stay intact.
- Preserved every notebook scientific control, including the user's currently
  selected recording and K search limit. Updated two stale tests that assumed
  an earlier maximum K or an obsolete shared-YAML input key, not the user settings.
- Pre-move source snapshot and file hashes are preserved independently under
  Backup/microzone_versions/layout_20261203_before. Detector GUI/version, syn,
  unrelated analyses and previous independent version snapshots are untouched.

## Explore V1.0.14 — visible movement-response axis ticks

- Enable outward bottom X/left Y major ticks and labels on all nine panels of
  plot_movement_stratified, including the requested October 29 B25 CS/Vm panels.
  This is separate from the earlier spatial-axis fix.
- Redraw the requested recording's saved movement exports from existing CSV
  response tables; preserve previous images and verify numerical input hashes.
  No reclustering, event detection, response calculation or statistical change.
- The single-recording microzone notebook, syn and detector GUI stay unchanged.

## Microzone V1.0.16 / explore V1.0.13 — visible spatial X/Y tick marks

- Explicitly enable outward bottom X/left Y major ticks and numeric labels in
  the shared spatial-node renderer. This overrides Seaborn white-style tick
  suppression without changing shared syn/GUI style or adding top/right ticks.
- Refresh bank spatial PNG/editable-SVG exports and embedded notebook previews
  from completed automatic-K fits. Equal micrometer scaling, coordinates, limits,
  labels, filled regions, transparency and all statistical results are unchanged.
- K selection is unchanged: maximum size-valid activity-affinity silhouette,
  with separate K-reselected bootstrap and independent-session support checks.

## Microzone V1.0.15 / explore V1.0.12 — automatic activity-only K fitting

- Single-recording CS and Vm default to automatic K, maximizing silhouette among
  size-valid spectral partitions (at least two ROIs/group). Search spans
  2…min(12, floor(N/2)), all feasible counts in the current bank. Numeric fixed K
  remains available; no XY coordinates, spatial interpolation or canonical-looking
  result determines K or group membership. Unsupported subdivisions are not
  silently interpreted as biological K=1.
- Retained the seven standard matrix/feature/spatial figures and added figure 02c:
  candidate silhouettes, explicit excluded undersized groups, and K frequencies
  from 500 paired-session/null-refitted bootstrap draws. Automatic activity support
  additionally checks K-reselected validity, ARI and PAC; fixed-K metrics remain
  separately reported. These gates are study-specific, not anatomical definitions.
- Tested all eight puff recordings and a separately labeled no-puff control;
  repeated B-codes never merge experiments. Expanded the initial maximum of six
  through every size-feasible count: winning K did not change. CS winners range
  2–6, Vm winners 2–5. Saved all results, 100 disjoint-session comparisons, QC,
  effective settings and an all-recording HTML gallery. Detection evidence caches
  are reused only after source/QC/mask/null/preprocessing provenance checks.
- B39 (2026-11-04), CS K=2 / Vm K=4, is the highest post-hoc directional spatial
  illustration. No puff CS result met the automatic support gate; this example
  remains explicitly unsupported/exploratory (CS independent-session ARI ≈0.263,
  directional spatial BH q≈0.170). No-puff whole-recording fallback is separate.
- Historical fixed-two behavioral comparisons remain unchanged in explore;
  automatic-K results have their own section, not stale two-group significance.
  QC (CS rate≥0.2 Hz, saved-event mean SNR≥4.5), baseline methods, active Vm band,
  detector, syn notebook, GUI version and raw source files are unchanged.
- Validated the normal one-recording dispatch against completed bank memberships
  and all eight exports; 125 focused tests pass in the scientific fitting runtime.
  Embedded eight verified main figures and the separate bank-audit tables/example
  with explicit cache-display provenance. Independent history is V1.0.15.

## Microzone V1.0.14 / explore V1.0.11 — filled spatial regions, no black ROI borders

- Removed black borders from CS ROI markers; reduced Vm rings/legend rings to
  1.5-pt colored outlines. ROI sizes, numeric labels and original coordinates stay
  unchanged. Connection lines remain disabled by default.
- Added region_fill_gaps=True: nearest-ROI colors now continuously cover a common
  convex sampled-ROI envelope plus a rounded isotropic margin. Different colors
  meet without interior gaps. The outer background remains transparent. This is
  display interpolation, never a clustering/spatial prior or anatomical boundary.
  False restores the previous disconnected local-radius display.
- Updated both notebook settings/markdown, renderer tests and 300-dpi PNG/editable
  SVG exports with small matching export padding. Earlier island-style exports
  remain in spatial_regions_20261125; new previews use spatial_regions_filled_20261125.
- Redrew from saved result tables without rerunning detection, nulls, clustering,
  or significance. Input membership/affinity/coordinate SHA256 hashes are checked
  unchanged and exported in render_provenance.json. Syn/GUI and all scientific
  settings are untouched; notebook versions/history remain independent.

## Microzone V1.0.13 / explore V1.0.10 — local cluster regions and Y-axis rulers

- Removed ROI-connection lines from the default separate/combined raw-XY maps.
  Added translucent local nearest-ROI footprints: CS fill and Vm dashed outlines
  on the overlay, with separately colored CS/Vm panels on identical square axes.
  A shared isotropic radius defaults to median nearest-neighbor ROI spacing.
  Unsampled gaps remain blank; no broad convex hull or spatial prior is imposed.
  Shading is explicitly illustrative, not a measured microzone boundary.
- Added notebook-local show_cs_edges=False, show_regions=True, region_alpha=0.18,
  region_radius_um=None controls, validated opacity/radius, and retained an explicit
  legacy-edge display option. Existing seven standard outputs remain intact.
- Added visible left Y axes with outward major/minor ticks to puff-response
  violins. Top/right/bottom borders remain hidden; correlation ticks are restricted
  to [-1,1]. P/q annotations and saved per-recording statistics are unchanged.
- Added notebook/output guidance: compare median bootstrap ARI up and PAC down in
  figure 02; use matched-cohort disjoint-session recovery for the stronger pooled
  comparison. Silhouette is separation, not stability; fixed/reselected k differ.
  Negative stability scores are no longer clipped below zero in diagnostics.
- Refreshed eight baseline spatial previews and four violin figure sets from saved
  CSV results and original coordinates, without refitting labels or statistics.
  CSV-based rendering avoids binary-cache pandas-version incompatibility.
- Baseline defaults, QC, preprocessing, source data, syn and GUI remain unchanged;
  independent notebook versions/history retained.

## Microzone V1.0.12 / explore V1.0.9 — baseline-spectral defaults

- Per user request, both notebooks now select CS primary_model='baseline_spectral',
  CS method='baseline_only' and Vm method='baseline_only'. Combined spectral stays
  selectable via the documented three settings; explicit choices survive rebuild.
- Updated settings markdown, primary feature-space explanation and mathematical
  estimator to distinguish the baseline default A=R(B) from optional geometric
  baseline/puff fusion. Spectral refers to graph eigenvectors, not a filter band.
  Current puff mask, k=2, frequency preprocessing, QC and input paths are unchanged.
- Held-out behavioral fits follow configured CS/Vm selectors. A method-specific
  behavior output subfolder avoids giving baseline responses a combined directory
  label. The optional matched comparison builds explicitly combined training labels
  rather than treating the selected baseline behavior labels as combined labels.
- Added tests for both notebook defaults, baseline/combined dispatch and rebuild
  behavior. Full default one-recording validation retains all seven standard plots.
  Historical pooled combined caches are not silently presented as baseline runs;
  rerun the explore notebook to refresh its primary baseline bank outputs.
- Independent notebook histories retained; detector GUI/version, syn and shared
  YAML are untouched. One canonical folder remains one experiment regardless of B-code.

## Explore V1.0.8 — 2026-11-25 one folder is one experiment

- Corrected pooled inference per user clarification: different experiment folders
  remain separate even when B-codes match. Canonical paths define experimental
  units; aliases of the same folder are not extra experiments. Legacy B-code
  settings cannot merge folders. Eight puff folders now contribute eight units,
  not six B-code groups. These are experiment counts, not verified mouse counts.
- Recomputed pooled behavioral means/intervals, fixed/reselected-k trial-stability
  summaries, paired sign-flip tests, and all matched/sensitivity BH corrections
  from completed real-data caches. Per-folder clustering, response measurements,
  session bootstrap fits and disjoint-session ARIs are unchanged and asserted.
- Updated exploration settings, explanations, generated CSV/PNG/SVG outputs and
  explicit n_experiments reporting. Archived superseded pooled tables/figures
  recoverably under previous_Bcode_inference. Single-recording notebook remains
  V1.0.11 and untouched; syn and detector GUI/version remain untouched.
- Baseline-only 0–500-ms CV R² contrast: p=0.11719, joint BH q=0.13393;
  matched combined: p=0.03906, q=0.09375. Combined shape contrast q=0.046875,
  but baseline-only shape q=0.075. These exploratory tests still require
  independent/symmetric experiment differences and do not prove CS equivalence.

## Microzone V1.0.11 / explore V1.0.7 — baseline-only spectral and annotated violins

- Added `method='baseline_only'` for CS/Vm and CS `primary_model='baseline_spectral'`.
  Baseline affinity is rank-normalized null-excess coupling only, followed by
  the same spectral QR/k settings as combined; no puff-profile computation.
  Constant baseline evidence remains unassigned. Historical combined, raw masked,
  puff-ignorant and CS baseline-Ward options remain intact; defaults preserved.
- The new null uses only unmasked baseline spikes/samples, preventing puff activity
  from shifting into baseline surrogates. Existing legacy combined behavior is
  preserved; the paired ablation recalibrates a clean baseline null for BOTH
  estimators and separately reports agreement with historical combined labels.
- Added selectable-method markdown immediately below settings in both notebooks.
  Behavioral checks can follow configured estimators, not silently force combined.
  All paths/settings remain notebook-local; QC and Vm preprocessing unchanged.
- Compared all eight recordings with 500 bootstrap / 100 null settings, shared
  cells/folds/baseline evidence, and unchanged held-out response values. Added
  a −100…1500-ms baseline-only exclusion sensitivity for late puff responses.
- Response comparison panels are now violins with paired recording dots, hidden
  outer spines, and paired B-code sign-flip p / BH q brackets (including ns).
  The matched models' correction spans both models and all reported windows/
  metrics; longer-mask sensitivity is labeled separately.
- Normal one-recording baseline dispatch was run at full inference settings and
  retained all seven standard correlation, clustering, embedding and spatial
  figures. Syn and Spike Detector GUI remain untouched. Pilot legacy-null
  results were moved to baseline_only_pilot_legacy_null and are not reported.

## Explore V1.0.6 — 2026-11-25 quantify CS/Vm puff-response separation

- Removed only the followed-by-movement column from puff figures (now 3×2).
  All-puff curves retain those trials; all/no-new-onset panels and underlying
  timing catalogs remain. Movement figures and classifications are unchanged.
- Added exact mathematical documentation of null-excess baseline coupling,
  mean puff-profile Pearson similarity, geometric off-diagonal rank fusion,
  normalized-Laplacian spectral embedding and QR labels with configured k=2.
  These held-out figures use combined spectral, not baseline-Ward labels.
- Added matched CS-rate/CS-group versus Vm/Vm-module response separation:
  waveform correlation, raw within-cell-variance eta² and symmetric disjoint-
  session CV R², with secondary adjustment for the other partition. Main window
  0–500 ms, sensitivity 0–200/0–300 ms; no threshold/window optimization.
- Inference resamples recording/B-code blocks, not individual cells or pairs;
  includes exact paired block sign flips, all-contrast BH q and leave-one-block-
  out checks. Response equivalence and a causal double dissociation are not
  established. Negative CV scores and signal-noise limitations stay visible.
- Added conservative, explicitly study-specific ARI/PAC reporting suggestions,
  not universal published cutoffs or a silent change to existing activity gates.
  Preserved microzone V1.0.10, syn and detector GUI versions.

## Explore V1.0.5 — 2026-11-25 puff responses and every recording day

- Added the puff-aligned counterpart to the 3×3 CS/Vm movement figure: CS rate,
  inverted Vm depolarization and normalized Vm power for all puffs, puffs followed
  by a detected movement onset 0–500 ms later, and puffs without a new onset.
  Missing behavior is unknown, not stationary. Display windows/baseline/strata
  are notebook-local; full-window CS and Vm use the same complete held-out puffs.
- Existing short-window probability/latency tests, fitted labels, QC and Vm
  preprocessing are unchanged. Plot bins are 50 ms without CS smoothing;
  trials/cells are averaged within sessions before session mean/SEM.
- Added an all-day notebook section, PNG/editable SVG exports and HTML/CSV
  gallery for all eight recordings. Each day has separate puff, movement and
  chronological-prefix CS/Vm stability figures; no cross-day neuron alignment.
- Clarified non-monotonic prefix ARI/PAC: each prefix refits its reference group
  labels and adds whole chronological sessions, not independent random trials.
  Increasing trial count is therefore confounded with time/session composition.
- Added deterministic coverage, event-stratum, rate-unit, polarity, holdout and
  session-weighting checks. Microzone V1.0.10, syn and detector GUI remain intact.

## Explore V1.0.4 — 2026-11-25 include puff-associated movement onsets

- Main held-out movement-onset Vm and coupling plots now include puff-associated
  movements. Added unsmoothed 50-ms CS rate/probability PETHs, movement-trial
  responses and an all/puff-associated/puff-free CS+Vm figure. Timing association
  is explicitly not causal attribution. The 0–500-ms association window and
  inclusion switch are notebook-local; classification and Vm preprocessing do
  not change. Frozen training labels and held-out sessions are reused.
- Retained the original strict puff-free Vm onset/coupling tables and unchanged
  puff-excluded state/speed controls. Pooled clean-onset metrics continue to use
  only the strict control; added separately named all-movement CS/Vm metrics.
- Clarified minimum complete-trial counts per disjoint arm and Fisher transforms.
  Per-recording reporting distinguishes pooled tendencies from individual
  exceptions and avoids treating provisional B-code blocks as verified mice.
- Added a reproducible cache-refresh runner and deterministic tests of puff
  inclusion, count-to-rate normalization, edge handling and clean/all separation.
  Microzone notebook V1.0.10, syn notebook and GUI versions remain unchanged.

## V1.0.10 / explore V1.0.3 — 2026-11-25 combined default and pooled validation

- Restored the requested CS default: `cs.primary_model='combined_spectral'`
  uses baseline coupling + puff-profile similarity, geometric rank fusion and
  spectral clustering. `baseline_ward` retains the previous model as an explicit
  option. The selector no longer depends on enabling a sensitivity comparison.
  All primary correlation/ordered matrices, cluster diagnostics and spatial
  maps remain. One-recording inputs and Vm preprocessing are preserved.
- The updated puff bank includes October 29 once: eight recordings, 70 sessions,
  128 qualified ROIs, 605 matched puffs. B10 Sep03 now matches all nine Behavior
  files / 45 puffs, including B10_Tri_puff_6 -> MZ_puff_6. The one remaining
  unmatched session is Aug17 B6 puff_1; dependent analyses do not invent events.
- Store per-session raw coupling/null components. Paired bootstrap resamples
  now refit the null threshold and subsequent rank fusion inside each draw,
  retaining the same full-data estimator and labels.
- Added pooled behavioral divergence: raw RMS group-centroid differences in
  response units plus prediction between disjoint held-out session halves,
  controlling the other partition. Negative crossvalidated R², missing states,
  cell coverage and unsupported full-recording fits remain visible. Arbitrary
  CS/Vm group numbers and neurons are never aligned across recordings.
- Intervals resample recordings within conservative, editable B-code blocks,
  then blocks. B-codes are provisional identifiers, not verified mouse IDs.
  Pointwise exploratory intervals are not a multiple-test significance claim.
  The independently classified no-puff control remains a separate condition.
  Repeated reference tests with the same source/model/split are deduplicated.
- Added trial accumulation at whole-session boundaries, natural session order,
  paired fixed/reselected-k prefix bootstrap ARI/PAC and disjoint-session ARI.
  Null thresholds and groups use only the selected sessions. Constant/invalid
  fits are not counted as stable; very short prefixes remain undefined.
  All-available and complete-case matched-cohort curves are both exported.
- Full inference rerun: CS activity gate passes 3/8, Vm 6/8. At the matched
  >=20-trial-per-arm target, fixed-k independent recovery is about CS ARI .0975
  versus Vm .3657; reselected-k recovery is .1403 versus .4130. Counts are whole
  sessions rather than fabricated exact trial counts; raw contributing counts
  and cohort membership are exported.
- Verification: 133 analysis regression tests pass. Display-validation copies
  reuse freshly completed full-inference fits under a forced Agg backend:
  seven inline PNGs in Microzone and 26 in explore, zero cell errors. SVG text
  remains editable and the primary spatial overlay retains alpha=0 background.


## V1.0.9 / explore V1.0.2 — 2026-11-24 display and behavioral validation

- Fixed missing inline plots: two imported benchmarking modules forced Agg.
  Removed their import-time backend changes and render explicit PNG MIME output
  in both notebooks. All primary correlation, ordered-correlation, clustering,
  feature and raw-coordinate maps are retained. No change to syn or GUI.
- Preserved the user's one-recording selection and scientific settings. Document
  the actual baseline-primary Ward route versus the optional historical combined
  spectral route; do not silently substitute methods based on attractive maps.
- Same October 29 data, same current rate/SNR QC: 22/25 cells, eight sessions.
  Baseline Ward yields 20/2 cells, silhouette .05185, median bootstrap ARI 1,
  PAC 0, spatial p .41292. Combined spectral yields 12/10, silhouette .44594,
  median ARI 1, PAC .03463, spatial p .00020 and ARI 1 against historical labels
  on retained cells. Silhouettes use different feature geometries. Historical
  output and detector NPZs are never overwritten by this comparison.
- Added reusable disjoint-session behavioral exploration to the explore notebook:
  CS probability/conditional first latency/phase; Vm depolarization and power
  proxies, speed, clean and explicitly puff-confounded onset plots; state matrices,
  local onset coupling, module segregation and cross-CS coupling. Fit labels and
  nulls on training sessions only; common full-recording QC is fixed beforehand.
  Baseline and historical combined CS use the same split and Vm preprocessing.
- Puff pre/post 200-ms correlations include trial-mean-removed and stationary-only
  controls. Equal-exposure motor states exclude -100..300 ms around frequent puffs.
  Coverage and movement/puff timing are reported, not fabricated. Conditional cell
  permutations control for the other partition and flag confounded/undefined
  comparisons. Session-bootstrap intervals never treat cell pairs as animals.
- Report within-recording, bank and full-exploration BH corrections separately.
  One split is an exploratory functional check, not a causal double dissociation.
  Band-limited fluorescence proxies are not tonic membrane potential, mV, or PSD.
- The previously supplied B6 no-puff recording is a separate optional locomotion
  control: 8 qualified ROIs, four sessions, no neuron transfer between folders and
  no extra-animal claim. Its held-out motor-state contrast has only one usable
  session, so no reliable confidence interval or double dissociation is asserted.
- Validation: 121 analysis tests pass. Executed display-validation copies reuse
  the completed full-inference data fits and force Agg: seven / 22 actual PNG
  MIME outputs, zero cell errors. Spatial comparison PNG has alpha=0 background;
  its SVG retains 128 editable text nodes. The full exploratory test family has
  192 defined tests; none survive BH correction (minimum q .096).


## V1.0.8 — 2026-11-24 path and completeness preflight

Accept raw Windows-style pasted Volumes paths and normalize them to absolute
macOS mount paths. Detect an already-decoded Python octal/control escape and
require a corrected forward-slash or raw-string literal; do not guess lost text.
Preserved notebook-local settings and folder selections. Both notebooks display
required-statistics and behavior-matching completeness before fitting. The bank
has 62/62 analyzed/raw recordings with required spike statistics, but only 52/62
matched behavioral streams: B6 Aug17 puff_1 is absent and B10 Sep03 has none.
B25's intended folder loads 11 sessions, 17 qualified ROIs and 99 puffs correctly.
Validation: 108 focused tests pass; completeness checks include raw-to-NPZ
coverage, per-cell SNR-array alignment and matched time/velocity/state fields.

## V1.0.7 — 2026-11-24 notebook-local QC and exploration separation

One-recording `microzone.ipynb` retains every matrix and full spatial visualization.
New `explore_microzone.ipynb` owns the seven updated recording folders, all bank
summaries, CS comparison and parameter trials. Their scientific configurations
and paths are notebook-local, not YAML. ROI qualification requires >=0.2-Hz
pooled observed CS rate AND >=4.5 arithmetic mean detector event SNR, using saved
`event_snr_cs` values and the detector's finite-value convention. Do not average
session means or recompute SNR on filtered Vm. The same QC subset is used for Vm.
Missing/misaligned metrics have explicit reasons and do not qualify. Per-session
detector frame averaging and metric policies are exported as provenance.

The updated bank has 62 sessions and 130 source ROIs; 106 pass joint QC. All seven
folders, including ROI coordinates, are accessible. B10 has no matched puff
stream: puff-dependent CS comparisons skip and Vm uses its explicitly configured
whole-recording fallback. Primary fits retain 500 bootstraps; the 49 additional
one-factor sensitivity entries use 100 and are not promoted to production fits.
Historical search grids use distinct QC-specific cache names to avoid stale fits.

Completed verification: 96 focused tests pass; both notebooks execute. All 62
detector exports include SNR metrics, preserving saved 3-/4-frame rolling means.
Both signals use exactly the same qualified cell IDs in all seven recordings.
Primary CS passes the reproducibility gate in B8 Aug17, B10 Sep03 and B25 Oct07,
but no primary CS partition is spatially supported after bank-wide FDR. Vm
passes its gate in B8 Aug17, B6 Aug17, B6 Aug27 and B9 Aug27. These are candidate
activity groups, not confirmed microzones. The B6 Aug27 baseline CS evidence
does not support a valid subdivision and remains unassigned. Six puff-eligible
recordings are compared on a matched set; undefined fits and valid-fit counts
remain visible rather than being silently interpreted as good stability.

Final separation is strict: the single notebook fits the baseline-primary CS
variant only and retains its independent puff functional check. It does not fit
or display the exploratory puff/combined classifications. The bank notebook owns
all method comparisons and sensitivities. The primary-only full-visualization
run is in `microzone_single_QC_validation_20261124_primary_only`; all seven primary
PNG/SVG pairs are present and its matrices match the bank's B39 fit.

This partial history was reconstructed on 2026-11-24. The original changelog
was lost during recovery; these entries are not a complete original archive.

## V1.0.6 — 2026-11-24 recovery

Restored the orchestration-only notebook from `rebuild_microzone_notebook.py`,
replacing the older monolithic notebook recovered from Backup. Its old copy and
generator are retained in `Backup/analysis_recovery_20261124/`.

All scientific options still come from `settings.yaml`. Baseline-primary CS
Ward clustering, independent puff/combined comparators and the existing Vm
pipeline are unchanged. Corrected documentation and labels for diagnostic
graph embeddings. The notebook displays every primary correlation/clustering
matrix, feature-space diagnostics, separate CS/Vm raw-XY maps and the combined
square overlay, followed by the additional CS-method comparison. Missing
coordinates skip only the dependent map display with an explicit reason.

Validation: 84 focused tests pass; a full B39 notebook run completes with eight
successful code cells and seven primary PNG/SVG pairs. CS/Vm clustering matrices
and bootstrap matrices reproduce the November outputs; raw Vm correlations
differ only at approximately 1.4e-14. Membership ARI versus the historical labels
is 1.0 for both signals. Mounted-bank loading/QC covers all nine folders and 76
sessions, retaining 152/163 cells. Recovery artifacts, numerical comparisons,
per-cell QC and an executed validation notebook are stored separately under
`pipeline_recovery_validation_20261124`; historical drive outputs are untouched.

## Reconstructed milestones

- **2026-11-06, shared 1.0.56:** primary figure auto-export and separate comparison
  subfolder, full-height color scales, outside-map legends and editable SVG text.
- **2026-11-06, shared 1.0.55:** baseline-primary / puff-only / combined CS, baseline
  exposure-shift null, independent disjoint-session puff functional check.
- **V1.0.5, 2026-10-30:** cluster-ordered raw coupling matrices without changing
  pair values or original color limits.
- **V1.0.4, 2026-10-09:** acquisition-named coordinate discovery; use the first
  matching complete coordinate export, not an average across sessions.
- **V1.0.3, 2026-09-30:** neuron-affinity and two-dimensional diagnostic graph views.
- **V1.0.2, 2026-09-18:** canonical shared experiment-folder setting. Historical
  filter choices subsequently changed; current YAML is authoritative.

Restoration does not certify candidate activity groups as anatomical microzones.
Use reproducibility, valid-resample counts, independent functional evidence and
post-hoc spatial checks together. Old standalone puff/locomotion notebooks remain
historical recoveries; they are not silently promoted to the latest pipeline.
