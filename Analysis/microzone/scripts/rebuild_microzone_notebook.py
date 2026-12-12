"""Deterministically rebuild the compact settings-driven microzone notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[2]


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


CELLS = [
    markdown(
        r"""
# CS and Vm microzone analysis — V1.0.6

This notebook is intentionally compact. The experiment folder is read from the
same `data.experiment_folders` list used by `syn.ipynb`. All timing windows, QC gates,
clustering choices, bootstrap settings, colors, and export behavior live in
`Analysis/settings.yaml` under `microzone`. The notebook retains:

1. the selected puff-ignorant or puff-masked CS STTC and Vm correlation matrices;
2. CS/Vm clustering stability, summary table, and cluster-ordered coupling matrices;
3. neuron-by-feature matrices and two-dimensional spectral feature-space views;
4. separate CS, separate Vm, and square combined raw-XY spatial maps;
5. the **additional** baseline / puff-only / combined CS comparison.

With `microzone.cs.parallel.enabled: true`, baseline CS is primary. It uses
session/interval-pooled STTC outside the puff mask, above a baseline-only
session-shift null. Ward linkage fits each neuron's full coupling profile;
cluster count is selected independently from the configured valid candidates.
Puff-only uses baseline-relative, magnitude-preserving PETH features. Combined
concatenates independently normalized baseline and puff blocks with square-root
weights. Neither puff branch selects or relabels the primary baseline groups.
The functional check freezes baseline labels before testing puff responses in
disjoint held-out sessions. Missing puff streams are reported, not invented.

Vm is unchanged: its configured method uses shared spike-masked preprocessing
and Pearson coupling. For `combined`, the affinity is the geometric mean of
rank-normalized baseline and puff-response-shape similarities; spectral
clustering fits that graph. The active frequency band is printed below and on
the matrices; recovery does not replace it with an earlier historical default.

Spatial coordinates never fit either partition. They are used for post-hoc
compactness testing and transparent raw-XY maps with equal micrometer scales.
Candidate groups are not automatically anatomical microzones.

Run with exactly one `data.experiment_folders` entry. The full workflow saves
PNG/editable-SVG outputs in that experiment's `microzone_output`; the CS
comparison is only the `05_CS_method_comparison` add-on. No other dataset-path
list is introduced. Original pre-recovery notebook copies are preserved in
`Backup/analysis_recovery_20261124/`.
"""
    ),
    code(
        """
from pathlib import Path
import importlib
import sys

import matplotlib.pyplot as plt
from IPython.display import display

ANALYSIS_DIR = Path.cwd() / 'Analysis' if (Path.cwd() / 'Analysis').is_dir() else Path.cwd()
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

importlib.invalidate_caches()
for module_name in tuple(sys.modules):
    if any(module_name == package or module_name.startswith(package + '.')
           for package in ('spike_analysis', 'microzone.tools')):
        del sys.modules[module_name]

import spike_analysis
from spike_analysis import (
    apply_plot_style,
    load_settings,
    plot_cluster_diagnostics,
    plot_cluster_feature_space,
    plot_clustering_matrices,
    plot_selected_matrices,
    plot_spatial_clusters,
    plot_spatial_overlay,
    run_microzone_analysis,
    save_microzone_figure,
)

SETTINGS = load_settings(ANALYSIS_DIR / 'settings.yaml')
apply_plot_style(SETTINGS)
RESULT = run_microzone_analysis(SETTINGS)

print(f"Settings: {SETTINGS['_settings_path']}")
print(f"Analysis package: {spike_analysis.__version__} | {Path(spike_analysis.__file__).resolve()}")
print(f"Experiment: {RESULT['root']}")
print(f"Coordinates: {RESULT['dataset'].inventory.get('coordinate_file') or 'not found'}")
print(f"Retained cells: {len(RESULT['dataset'].cell_names)}; excluded below CS-rate QC: {RESULT['dataset'].excluded_cell_names}")
print(f"Figure/table output: {RESULT['output_dir']}")
cs_mode = 'baseline primary + puff/combined add-on' if RESULT.get('cs_parallel') else SETTINGS['microzone']['cs']['method']
print(f"CS method: {cs_mode}; Vm method: {SETTINGS['microzone']['vm']['method']}")
print(f"Automatically exported primary figure types: {len(RESULT.get('figure_paths', {}))}")
print(
    f"Vm preprocessing: {SETTINGS['subthreshold']['highpass_cutoff_hz']:g}-"
    f"{SETTINGS['subthreshold']['lowpass_cutoff_hz']:g} Hz, "
    f"downsampled to <= {SETTINGS['subthreshold']['downsample_target_hz']:g} Hz"
)
"""
    ),
    markdown("## 1. CS STTC and Vm correlation matrices"),
    code(
        """
matrix_figure = plot_selected_matrices(RESULT)
save_microzone_figure(matrix_figure, RESULT, '01_CS_Vm_selected_pair_matrices')
plt.show()
"""
    ),
    markdown("## 2. Clustering results and bootstrap stability"),
    code(
        """
cluster_figure = plot_cluster_diagnostics(RESULT)
save_microzone_figure(cluster_figure, RESULT, '02_CS_Vm_clustering_stability')
plt.show()

display(RESULT['summary'].round(4))
display(RESULT['membership'])
"""
    ),
    markdown("### Clustering affinities (distinct from raw correlations and bootstrap probabilities)"),
    code(
        """
affinity_figure = plot_clustering_matrices(RESULT)
save_microzone_figure(affinity_figure, RESULT, '02a_CS_Vm_clustering_matrices')
plt.show()
"""
    ),
    markdown(
        """
### Coupling matrices organized by the final clusters

The same CS STTC and Vm Pearson values from section 1 are reordered on both
axes by their respective final cluster assignments. Colored headers identify
each cluster and its cell count; dark lines mark cluster boundaries. Values
and color scales are identical to section 1. These are baseline coupling
matrices, which are distinct from the fused affinities and bootstrap
co-assignment matrices.
"""
    ),
    code(
        """
ordered_matrix_figure = plot_selected_matrices(RESULT, cluster_ordered=True)
save_microzone_figure(ordered_matrix_figure, RESULT, '02b_CS_Vm_coupling_matrices_cluster_ordered')
plt.show()
"""
    ),
    markdown(
        r"""
## 3. Neurons and the clustering feature space

Following the structure used in the
[scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html):

1. **Learning problem — unsupervised clustering.** There is no target `y` and no
   anatomical label is supplied. Each retained neuron is one sample.
2. **Input representation.** Primary CS uses each neuron's full baseline
   coupling profile (its diagonal is replaced with its off-diagonal row mean).
   Puff features are `2 * (sqrt(response_rate) - sqrt(baseline_rate))` in Hz-based
   bins. Combined normalizes each feature block and applies the configured
   baseline/puff weights. Full-dimensional mode does not force two components.
3. **Estimators.** Primary parallel CS uses Ward hierarchical clustering;
   its automatic k selection scores the baseline `1 − affinity` distance,
   or feature Euclidean distances for puff/combined. Vm uses the configured
   precomputed-affinity estimator (spectral by default), with its existing
   baseline/puff geometric fusion unchanged.
4. **Display.** The right panels show two non-trivial graph coordinates from
   the displayed affinity. They are **diagnostic affinity embeddings**, not the
   Ward coordinates, a separate fit, or evidence for two biological groups.
5. **Evaluation.** Session bootstrap ARI measures membership reproducibility;
   PAC measures ambiguous pair membership. Parallel CS also reports disjoint
   fixed-k and reselected-k session checks and an independent puff check.
   Spatial evidence is post-hoc; stable activity groups alone do not establish
   anatomical microzones. Read the exported validity/status fields with scores.

The embedding can make overlap visible, but apparent separation in two displayed
coordinates does not override the bootstrap and silhouette diagnostics.
"""
    ),
    code(
        """
feature_figure = plot_cluster_feature_space(RESULT)
save_microzone_figure(feature_figure, RESULT, '03_CS_Vm_neuron_feature_space')
plt.show()

display(RESULT['feature_spaces']['CS'].round(5))
display(RESULT['feature_spaces']['Vm'].round(5))
"""
    ),
    markdown("## 4. CS, Vm, and combined spatial clustering in raw XY coordinates"),
    code(
        """
if RESULT['coordinates'] is None:
    print('Spatial plots skipped: no matching ROI coordinate export was found.')
else:
    spatial_figure = plot_spatial_clusters(RESULT)
    save_microzone_figure(spatial_figure, RESULT, '04_CS_Vm_spatial_clustering_raw_XY', transparent=True)
    plt.show()
    overlay_figure = plot_spatial_overlay(RESULT)
    save_microzone_figure(overlay_figure, RESULT, '04b_CS_Vm_combined_spatial_overlay_raw_XY', transparent=True)
    plt.show()
"""
    ),
    markdown("## 5. Additional CS-method comparison (does not replace sections 1–4)"),
    code(
        """
if RESULT.get('cs_parallel') is None:
    print('Parallel CS comparison disabled in settings.yaml.')
else:
    from microzone.cs_parallel import plot_cs_parallel
    display(RESULT['cs_parallel']['summary'].round(4))
    display(RESULT['cs_parallel']['functional_check'])
    comparison_figure = plot_cs_parallel(RESULT['cs_parallel'])
    plt.show()
    print(f"Additional CS outputs: {RESULT['cs_parallel']['output_dir']}")
"""
    ),
]


# Notebook-owned configuration (generated into the editable notebook).
CELLS[0] = markdown("# Single-recording CS and Vm microzones — V1.0.7\n\nEdit **DATA_FOLDER**, **MICROZONE_SETTINGS**, **VM_PREPROCESSING**, and source-edge exclusions in the next cell. This notebook loads **one experiment only**, pooling its repeated sessions, with all primary correlation/cluster matrices and raw-coordinate spatial maps. Scientific settings and paths are notebook-local; YAML supplies only shared display/utility defaults.\n\nQualified ROIs must pass **both** pooled mean CS rate >=0.2 Hz and arithmetic mean saved CS event SNR >=4.5. SNR uses all finite `event_snr_cs` values, event-weighted across sessions, exactly the detector's mean-of-event-SNR convention. It is not median SNR, an average of session means, or SNR of an averaged waveform. Missing or misaligned detector SNR exports do not qualify. The same qualified ROIs enter CS and Vm fits. Exclusions and per-session coverage are exported.\n\nPrimary CS uses baseline-only 10-ms STTC/Ward profiles; puff-only and combined are additional comparisons. Vm retains the configured estimator and preprocessing. If puff events are absent, an explicitly configured whole-recording Vm fallback is labeled and puff-dependent CS branches skip. XY never forces clusters. Candidate activity groups are not confirmed anatomical microzones.\n\nAll primary PNG/editable-SVG figures go into this experiment's `microzone_output` (transparent equal-scale spatial maps); the CS comparison is only an add-on. Use **explore_microzone.ipynb** for the seven-recording bank, pooled summaries and parameter trials.\n")
CELLS[1] = code("from pathlib import Path\nimport importlib, sys\nimport matplotlib.pyplot as plt\nfrom IPython.display import display\nANALYSIS_DIR = Path.cwd() / 'Analysis' if (Path.cwd() / 'Analysis').is_dir() else Path.cwd()\nif str(ANALYSIS_DIR) not in sys.path: sys.path.insert(0, str(ANALYSIS_DIR))\nimportlib.invalidate_caches()\nfor module_name in tuple(sys.modules):\n    if any(module_name == p or module_name.startswith(p + '.') for p in ('spike_analysis','microzone.tools')):\n        del sys.modules[module_name]\nfrom spike_analysis import (apply_plot_style, plot_selected_matrices, plot_cluster_diagnostics,\n    plot_clustering_matrices, plot_cluster_feature_space, plot_spatial_clusters,\n    plot_spatial_overlay, run_microzone_analysis, save_microzone_figure)\nfrom microzone.notebook_config import notebook_settings\n\n# Edit this one recording and its scientific settings here, not in YAML.\nDATA_FOLDER = '/Volumes/T7 Shield/data/20261104_B39_MZ/MZ'\nSOURCE_EDGE_EXCLUSIONS_MS = [150.0, 50.0]\nMICROZONE_SETTINGS = {'output_folder': 'microzone_output',\n 'exports': {'save_standard_figures_on_run': True,\n             'cs_comparison_subfolder': '05_CS_method_comparison'},\n 'min_cs_rate_hz': 0.2,\n 'cs': {'method': 'puff_masked',\n        'sttc_dt_ms': 10.0,\n        'puff_mask_window_ms': [-100.0, 300.0],\n        'peth_bin_ms': 50.0,\n        'peth_baseline_ms': [-300.0, -50.0],\n        'peth_response_ms': [0.0, 300.0],\n        'parallel': {'enabled': True,\n                     'primary': 'baseline',\n                     'baseline_scope': 'puff_masked',\n                     'eventless_baseline': 'whole_recording',\n                     'algorithm': 'ward',\n                     'clusters': 'auto',\n                     'combined_baseline_weight': 0.75,\n                     'dimensions': 'full',\n                     'disjoint_splits': 100,\n                     'functional_check_permutations': 1000,\n                     'disjoint_ari_min': 0.5,\n                     'heldout_q_max': 0.05,\n                     'minimum_valid_fraction': 0.95,\n                     'export_figures': True}},\n 'vm': {'method': 'combined',\n        'puff_mask_window_ms': [-100.0, 300.0],\n        'peth_step_ms': 10.0,\n        'peth_window_ms': [-300.0, 800.0],\n        'peth_baseline_ms': [-300.0, -50.0],\n        'peth_response_ms': [0.0, 300.0],\n        'eventless_method': 'puff_ignorant'},\n 'clustering': {'algorithm': 'spectral',\n                'cs_clusters': 2,\n                'vm_clusters': 2,\n                'minimum_clusters': 2,\n                'maximum_clusters': 6,\n                'bootstrap_replicates': 500,\n                'shift_null_draws': 100,\n                'seed': 19021,\n                'support_thresholds': {'silhouette_min': 0.25,\n                                       'median_ari_min': 0.6,\n                                       'pac_max': 0.5,\n                                       'minimum_cluster_size': 2}},\n 'spatial': {'padding_fraction': 0.1,\n             'equal_xy_scale': True,\n             'transparent_background': True,\n             'cs_edge_top_fraction': 0.5,\n             'spatial_permutations': 5000,\n             'show_roi_labels': True},\n 'min_cs_snr_mean': 4.5}\nVM_PREPROCESSING = {'highpass_enabled': True,\n 'highpass_cutoff_hz': 0.5,\n 'highpass_order': 2,\n 'spike_mask_ss_ms': [-2.0, 3.0],\n 'spike_mask_cs_ms': [-8.0, 16.0],\n 'interpolation': 'linear',\n 'lowpass_enabled': True,\n 'lowpass_cutoff_hz': 100.0,\n 'lowpass_order': 4,\n 'filter_padding_ms': 1000.0,\n 'downsample_enabled': True,\n 'downsample_target_hz': 500.0,\n 'event_normalization': 'session_median_dff',\n 'whole_recording_metrics': ['pearson', 'spearman'],\n 'null_method': 'circular_shift',\n 'n_null_shuffles': 1000,\n 'minimum_shift_ms': 500.0}\nSETTINGS = notebook_settings(ANALYSIS_DIR, [DATA_FOLDER], MICROZONE_SETTINGS, VM_PREPROCESSING, SOURCE_EDGE_EXCLUSIONS_MS)\napply_plot_style(SETTINGS)\nprint('Single recording:', DATA_FOLDER)\nprint('ROI QC: mean CS rate >= 0.2 Hz and mean detector CS event SNR >= 4.5')\n")
CELLS[2:2] = [markdown("## Load and fit the one selected recording"), code('RESULT = run_microzone_analysis(SETTINGS)\nprint(f"Experiment: {RESULT[\'root\']}")\nprint(f"Output: {RESULT[\'output_dir\']}")\nprint(f"Qualified ROIs: {len(RESULT[\'dataset\'].cell_names)}; excluded: {RESULT[\'dataset\'].excluded_cell_names}")\nprint(f"Coordinates: {RESULT[\'dataset\'].inventory.get(\'coordinate_file\')}")\ndisplay(RESULT[\'dataset\'].roi_qc)\n')]


# Method trials are exclusive to explore_microzone.ipynb.
CELLS = CELLS[:-2]
CELLS[0] = markdown(CELLS[0].source.replace('puff-only and combined are additional comparisons.', 'puff-only/combined classification trials live only in explore_microzone.ipynb.'))
CELLS[1] = code(CELLS[1].source.replace("'enabled': True,", "'enabled': True, 'compare_methods': False,", 1))


# Early path/statistics/behavior preflight; preserve the literal notebook settings.
CELLS[0] = markdown(CELLS[0].source.replace("V1.0.7","V1.0.8"))
CELLS[1] = code(CELLS[1].source.replace("DATA_FOLDER =", "# On macOS use '/Volumes/T7 Shield/data/your_recording'.\n# Backslash-separated paths must be raw strings, e.g. r'Volumes\\T7 Shield\\data\\your_recording'.\n" + "DATA_FOLDER =", 1) + "\nfrom microzone.microzone_audit import audit_recording_bank\nINPUT_AUDIT = audit_recording_bank(SETTINGS['data']['experiment_folders'], base_dir=ANALYSIS_DIR)\ndisplay(INPUT_AUDIT['recordings'])\nprint('Resolved input folders:', SETTINGS['data']['experiment_folders'])\n")


def main() -> None:
    from microzone.microzone_notebook_updates import upgrade_cells
    notebook = nbf.v4.new_notebook()
    notebook['cells'] = [(markdown(s) if k=='markdown' else code(s)) for k,s in
        upgrade_cells([(c.cell_type,c.source) for c in CELLS])]
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
        "spike_analysis": {
            "microzone_version": "1.0.18",
            "settings": "settings.yaml",
            "title": "Compact CS/Vm microzone analysis",
        },
    }
    nbf.write(notebook, ROOT / "microzone.ipynb")
    print(f"Rebuilt {ROOT / 'microzone.ipynb'} with {len(CELLS)} cells")


if __name__ == "__main__":
    main()
