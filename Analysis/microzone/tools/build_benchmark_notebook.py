"""Rebuild the benchmark orchestration notebook; calculations live in modules."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path
from pathlib import Path
import nbformat as nbf


def build():
    notebook = nbf.v4.new_notebook()
    notebook.metadata.kernelspec = dict(display_name='Python 3', language='python', name='python3')
    notebook.cells = [
        nbf.v4.new_markdown_cell('''# CS microzone method benchmark — configured recording bank

All experiment paths come from the single `Analysis/settings.yaml` → `data.experiment_folders` list. Benchmark parameters and the **0.1 Hz pooled CS-rate exclusion** are configured under `microzone_benchmark`.
No Vm pipeline or raw data are modified. Sessions within an experiment share PC identities; different experiments never share PC indices.

Historical exports remain untouched. A new run uses only the current canonical folder list.
'''),
        nbf.v4.new_code_cell('''from pathlib import Path
import sys, json
import pandas as pd
from IPython.display import display, Image, Markdown
ANALYSIS_DIR = Path.cwd() if (Path.cwd() / 'settings.yaml').exists() else Path.cwd() / 'Analysis'
if str(ANALYSIS_DIR) not in sys.path: sys.path.insert(0, str(ANALYSIS_DIR))
from spike_analysis.config import load_settings, resolve_named_data_folders
from microzone.tools.benchmark_bank import run_bank
settings = load_settings(ANALYSIS_DIR / 'settings.yaml')
cfg = dict(settings['microzone_benchmark'])
cfg['datasets'] = resolve_named_data_folders(settings)
OUTPUT_FOLDER = ANALYSIS_DIR / cfg['output_folder']
# Set True to rerun the full, potentially lengthy benchmark. False reads completed exports.
RUN_BENCHMARK = False
if RUN_BENCHMARK:
    run_bank(workers=3)
if not (OUTPUT_FOLDER / 'run_manifest.json').exists():
    raise RuntimeError('No completed benchmark. Set RUN_BENCHMARK=True or run python -m microzone.tools.benchmark_bank with PYTHONPATH=Analysis.')
manifest = json.loads((OUTPUT_FOLDER / 'run_manifest.json').read_text())
assert manifest['settings'] == cfg, 'Settings differ from this output bank. Rerun before interpreting.'
print('Outputs:', OUTPUT_FOLDER)
print('Configurations:', manifest['n_configurations'], '| refined:', manifest['n_refined'])
display(pd.read_csv(OUTPUT_FOLDER / 'dataset_inventory.csv'))
'''),
        nbf.v4.new_markdown_cell('''## Evidence and expanded methods

Baseline STTC uses 10/28/50-ms coincidence windows, outside −100 to +500 ms around each puff; this wider mask avoids treating a response tail as baseline. Puff PETHs use complete trials, 50-ms bins, and 0–300 or 0–500 ms response shapes. Locomotion-onset windows overlapping puff windows are excluded from independent locomotion evidence.

The original weighted/rank/geometric/minimum/PCA/SNF/agreement methods are retained. Added controls include raw-positive affinity (preserves effect size instead of forcing uniform ranks), two-component PCA, complete linkage, Ward and repeated-k-means correlation-profile clustering, 100-ms count correlation, and population-residual count correlation. These are adaptations for detected CS events, **not exact calcium-imaging reproductions**.

Ozden et al. used correlation of event sequences, repeated random-initialization meta-k-means and Dunn-index merging; their clusters were not drawn by imposing spatial stripes. The publication-like signature to test is reproducible within-group synchrony and independent spatial organization, not visually pleasing boundaries. [Ozden et al., 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2783593/)
'''),
        nbf.v4.new_code_cell('''qc = pd.read_csv(OUTPUT_FOLDER / 'CS_rate_cell_filter.csv')
display(qc.groupby('dataset')['retained'].agg(['sum','count']))
display(qc[~qc.retained])
reliability = pd.read_csv(OUTPUT_FOLDER / 'evidence_reliability.csv')
display(reliability.query('dt_ms == 10 and response_ms == 500'))
'''),
        nbf.v4.new_markdown_cell('''## Bootstrap audit and limits

Each replicate draws **one common set of sessions** with replacement for every view. Missing views preserve their original session IDs. No-PC/missing-view replicates are not replaced by full-data evidence. At least 95% of replicates must have complete evidence.

The bootstrap recomputes fusion and labels from session matrices, conditional on full-bank rate QC, shift-null preprocessing and reliability weights. It is not a hierarchical trial bootstrap or independent animal replication. Disjoint-session sensitivity checks additionally report label ARI and held-out within-minus-between similarity, but their preprocessing is also conditional.

Screening uses 20 replicates; a diverse shortlist uses 100; three distinct families use 500. These are prefixes of the same fixed bank, preventing additional shift-null randomness from masquerading as convergence. Thresholds are heuristic acceptance gates, not statistical significance: silhouette ≥0.25, ARI ≥0.60, PAC ≤0.50, minimum group size 2, normalized size entropy ≥0.55. A three-cell dataset cannot meet the size rule.

Spatial coordinates are **never used to select a method or candidate**. The three locked families receive post-hoc isotropic XY label-permutation tests, with BH correction across their dataset comparisons. This does not prove anatomical microzones. Leave-one-dataset-out results from a globally screened shortlist are descriptive, not fully nested out-of-sample validation.

- **Bootstrap ARI** compares each session-resampled partition with the full-data partition: 1 is identical, about 0 is chance agreement, and negative values are worse than chance.
- **PAC** is the fraction of PC pairs whose bootstrap co-assignment lies strictly between 0.1 and 0.9; lower means crisper pair membership.
- **Activity gate** is the joint heuristic requirement: silhouette ≥0.25, mean ARI ≥0.60, PAC ≤0.50, minimum cluster size ≥2, normalized size entropy ≥0.55, and ≥95% valid bootstraps.
- **Spatial BH q** is the Benjamini–Hochberg-adjusted label-permutation P value for unusually short within-cluster XY distances. It is post-hoc anatomical support, not part of clustering and not a substitute for activity stability.
'''),
        nbf.v4.new_code_cell('''display(pd.read_csv(OUTPUT_FOLDER / 'top3_distinct_methods.csv'))
final = pd.read_csv(OUTPUT_FOLDER / 'top3_locked_validation.csv')
display(final[['dataset','rank','k','supported','silhouette','bootstrap_ARI','PAC_0.1_0.9',
               'split_half_median_ARI','heldout_positive_gap_fraction','spatial_q_BH']])
display(Image(filename=str(OUTPUT_FOLDER / 'top3_comparison.png')))
if (OUTPUT_FOLDER / 'top3_auto_k_validation.csv').exists():
    display(Markdown('### Cluster-count uncertainty: k reselected in every bootstrap'))
    display(pd.read_csv(OUTPUT_FOLDER / 'top3_auto_k_validation.csv'))
if (OUTPUT_FOLDER / 'combined_vs_sttc_only_summary.csv').exists():
    display(Markdown('### Puff-informed methods versus direct STTC-only clustering'))
    display(pd.read_csv(OUTPUT_FOLDER / 'sttc_only_control_definition.csv'))
    display(pd.read_csv(OUTPUT_FOLDER / 'combined_vs_sttc_only_summary_by_validation.csv'))
    display(pd.read_csv(OUTPUT_FOLDER / 'combined_vs_sttc_only_validation.csv'))
    display(Image(filename=str(OUTPUT_FOLDER / 'combined_vs_sttc_only_comparison.png')))
'''),
        nbf.v4.new_code_cell('''display(pd.read_csv(OUTPUT_FOLDER / 'baseline_screen_ranking.csv').head(10))
display(pd.read_csv(OUTPUT_FOLDER / 'bootstrap_convergence.csv'))
if (OUTPUT_FOLDER / 'publication_metakmeans_controls.csv').exists():
    display(Markdown('### Publication-inspired control: initialization consensus, not session stability'))
    display(pd.read_csv(OUTPUT_FOLDER / 'publication_metakmeans_controls.csv'))
manifest = json.loads((OUTPUT_FOLDER / 'run_manifest.json').read_text())
for dataset in manifest.get('puff_datasets', [])[:2]:
    figure_path = OUTPUT_FOLDER / f'{dataset}_method1.png'
    if figure_path.exists():
        display(Image(filename=str(figure_path)))
'''),
        nbf.v4.new_markdown_cell(r'''## Focused timing-window search

The leading clustering family was held fixed while timing alone was varied across **1,176 configurations**: STTC Δt 5–50 ms, puff-mask endpoints 300/500/800 ms, PETH bins 20/25/50/100 ms, and response starts/stops spanning 0–750 ms. Every candidate uses the same circular-shift realizations and the same complete-trial eligibility, preventing random null differences or unequal event counts from masquerading as timing effects. Functionally identical sampled PETH windows are collapsed when reporting the top three.

Selection remains activity-only. The global candidates are checked with 500 paired-session bootstraps. When multiple recordings are configured, leave-one-dataset-out search selects timing on all other recordings before evaluating the held-out recording. The original 10-ms STTC, −100-to-500-ms mask, 50-ms PETH, 0–300-ms response is revalidated under the identical final procedure.

For PC pair $i,j$, the selected method is

$$B_{ij}=\mathcal R\!\left(\left[\overline{\mathrm{STTC}}^{\Delta t=10\,\mathrm{ms},\;t\notin[-100,300]_{\rm puff}}_{ij}-Q^{\rm shift}_{0.95,ij}\right]_+\right),\qquad
P_{ij}=\mathcal R\!\left(\operatorname{corr}_{b\in[0,300)\,\mathrm{ms}}[\tilde p_i(b),\tilde p_j(b)]\right),$$

$$\boxed{C_{ij}=\sqrt{B_{ij}P_{ij}},\qquad \hat{\mathbf z}=\operatorname{SpectralCluster}(C,k=2).}$$

$\mathcal R$ is the off-diagonal fractional-rank transform, $[x]_+=\max(x,0)$, $Q^{\rm shift}_{0.95}$ is the pair-specific session-shift null95, and $\tilde p_i$ is the 50-ms-bin mean puff PETH after subtracting the −300-to−50-ms baseline.
'''),
        nbf.v4.new_code_cell('''timing_cfg = dict(settings['microzone_timing_search'])
timing_cfg['datasets'] = resolve_named_data_folders(settings)
TIMING_OUTPUT_FOLDER = ANALYSIS_DIR / timing_cfg['output_folder']
timing_manifest = json.loads((TIMING_OUTPUT_FOLDER / 'run_manifest.json').read_text())
assert timing_manifest['settings'] == timing_cfg, 'Timing settings changed; rerun timing_search.'
display(Markdown('### Functionally distinct timing candidates'))
display(pd.read_csv(TIMING_OUTPUT_FOLDER / 'timing_top3.csv'))
display(Markdown('### Locked 500-bootstrap summaries'))
display(pd.read_csv(TIMING_OUTPUT_FOLDER / 'timing_top3_summary.csv'))
display(Markdown('Recommended searched timing after the locked top-three comparison:'))
display(pd.read_csv(TIMING_OUTPUT_FOLDER / 'timing_recommendation.csv'))
display(Markdown('Original timing under the same validation:'))
display(pd.read_csv(TIMING_OUTPUT_FOLDER / 'timing_original_summary.csv'))
display(Image(filename=str(TIMING_OUTPUT_FOLDER / 'timing_top3_comparison.png')))
display(Markdown('### Leave-one-dataset-out timing selection'))
display(pd.read_csv(TIMING_OUTPUT_FOLDER / 'timing_lodo_locked_validation.csv')[
    ['dataset','selected_method_k','supported','silhouette','bootstrap_ARI','PAC_0.1_0.9','spatial_q_BH']])
if (TIMING_OUTPUT_FOLDER / 'individual_recording_method_comparison.csv').exists():
    display(Markdown('### Individual recordings: matched k=2 comparison'))
    display(pd.read_csv(TIMING_OUTPUT_FOLDER / 'individual_recording_method_definitions.csv'))
    individual = pd.read_csv(TIMING_OUTPUT_FOLDER / 'individual_recording_method_comparison.csv')
    display(individual[['dataset','method','silhouette','bootstrap_ARI_mean',
                        'bootstrap_ARI_median','PAC','activity_gate_pass']])
'''),
        nbf.v4.new_markdown_cell('''## Interpretation

Methods are ranked by activity stability and separation; report failures and continuous pairwise evidence rather than forcing a subdivision. Rank normalization can amplify small differences, and PCA can make a visually sharp partition that does not replicate. The independent spatial test and disjoint-session checks should therefore accompany any candidate microband map. Low CS rate is only a requested inclusion heuristic, not proof of poor SNR or incorrect cell identity.

The **whole-recording STTC-only** control never reads puff times: each session's direct positive STTC excess over its session-shift null95 is clustered, and sessions are averaged without cross-session spike pairs. The historical control block uses a −100-to-500-ms puff mask; the focused matched-`k=2` table uses the selected −100-to-300-ms mask. Comparing these with the leading combined method isolates the incremental value of response-aligned puff information.

The best searched combination after 500-bootstrap comparison is **10-ms STTC, a −100-to-300-ms puff mask, 50-ms PETH bins, and a 0–300-ms puff-response window with spectral k=2**. It passes the activity gate in 3/6 recordings versus 2/6 for the otherwise identical −100-to-500-ms mask, with slightly higher median ARI and slightly lower PAC. This supports ending the baseline exclusion at 300 ms; it does not support changing the response window or PETH bin. Leave-one-dataset-out timing selection still generalizes poorly, so this remains an exploratory bank-level default rather than a validated universal biological timescale.
'''),
    ]
    path=ARCHIVE_DIR / 'legacy_notebooks' / 'CS_microzone_method_benchmark.ipynb'
    path.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(notebook,path)
    print(path)


if __name__ == '__main__': build()
