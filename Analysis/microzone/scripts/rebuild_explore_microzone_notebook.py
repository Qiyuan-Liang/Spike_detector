"""Generate the bank-only exploration notebook; scientific settings are emitted as literals."""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path
from pathlib import Path
import nbformat as nbf
CELLS = [('markdown',
  '# Explore CS microzones and Vm clusters — V1.0.0\n'
  '\n'
  'All bank paths, QC, model settings and exploration grids belong to this notebook. Each folder is fitted '
  'independently; pooled results are experiment-level summaries, never one neuron matrix across animals. Primary fits '
  'use 500 bootstraps; one-factor parameter sensitivities below use 100 and are labeled exploratory. Repeated '
  'folders sharing B6 or B25 remain separate experiments. No pooled inferential p-value is claimed. The '
  'single-recording full-visualization workflow stays in microzone.ipynb.\n'
  '\n'
  'ROI QC: mean CS rate >=0.2 Hz AND mean saved detector event SNR >=4.5; missing/misaligned SNR exports fail '
  'explicitly. Data sources stay read-only.'),
 ('code',
  'from pathlib import Path\n'
  'import importlib, sys\n'
  'import matplotlib.pyplot as plt\n'
  'from IPython.display import display\n'
  "ANALYSIS_DIR = Path.cwd() / 'Analysis' if (Path.cwd() / 'Analysis').is_dir() else Path.cwd()\n"
  'if str(ANALYSIS_DIR) not in sys.path: sys.path.insert(0, str(ANALYSIS_DIR))\n'
  'importlib.invalidate_caches()\n'
  'for module_name in tuple(sys.modules):\n'
  "    if any(module_name == p or module_name.startswith(p + '.') for p in ('spike_analysis','microzone.tools')):\n"
  '        del sys.modules[module_name]\n'
  'from spike_analysis import (apply_plot_style, plot_selected_matrices, plot_cluster_diagnostics,\n'
  '    plot_clustering_matrices, plot_cluster_feature_space, plot_spatial_clusters,\n'
  '    plot_spatial_overlay, run_microzone_analysis, save_microzone_figure)\n'
  'from microzone.notebook_config import notebook_settings\n'
  '\n'
  'from microzone.microzone_explore import run_bank, plot_bank, plot_cs_comparison\n'
  "EXPERIMENT_FOLDERS = ['/Volumes/T7 Shield/data/20260817_B8_ASAP7_Beads_puff_microzone',\n"
  " '/Volumes/T7 Shield/data/20260817_B6_MZ',\n"
  " '/Volumes/T7 Shield/data/20260827_B6_benchmark_tri_MZ/Microzone_puff',\n"
  " '/Volumes/T7 Shield/data/20260827_B9_tri_MZ/MZ_puff',\n"
  " '/Volumes/T7 Shield/data/20260903_B10_tri_MZ/MZ',\n"
  " '/Volumes/T7 Shield/data/20261007_B25_3PCs_MZ/MZ',\n"
  " '/Volumes/T7 Shield/data/20261104_B39_MZ/MZ']\n"
  'SOURCE_EDGE_EXCLUSIONS_MS = [150.0, 50.0]\n'
  "MICROZONE_SETTINGS = {'output_folder': 'microzone_output',\n"
  " 'exports': {'save_standard_figures_on_run': True,\n"
  "             'cs_comparison_subfolder': '05_CS_method_comparison'},\n"
  " 'min_cs_rate_hz': 0.2,\n"
  " 'cs': {'method': 'puff_masked',\n"
  "        'sttc_dt_ms': 10.0,\n"
  "        'puff_mask_window_ms': [-100.0, 300.0],\n"
  "        'peth_bin_ms': 50.0,\n"
  "        'peth_baseline_ms': [-300.0, -50.0],\n"
  "        'peth_response_ms': [0.0, 300.0],\n"
  "        'parallel': {'enabled': True,\n"
  "                     'primary': 'baseline',\n"
  "                     'baseline_scope': 'puff_masked',\n"
  "                     'eventless_baseline': 'whole_recording',\n"
  "                     'algorithm': 'ward',\n"
  "                     'clusters': 'auto',\n"
  "                     'combined_baseline_weight': 0.75,\n"
  "                     'dimensions': 'full',\n"
  "                     'disjoint_splits': 100,\n"
  "                     'functional_check_permutations': 1000,\n"
  "                     'disjoint_ari_min': 0.5,\n"
  "                     'heldout_q_max': 0.05,\n"
  "                     'minimum_valid_fraction': 0.95,\n"
  "                     'export_figures': True}},\n"
  " 'vm': {'method': 'combined',\n"
  "        'puff_mask_window_ms': [-100.0, 300.0],\n"
  "        'peth_step_ms': 10.0,\n"
  "        'peth_window_ms': [-300.0, 800.0],\n"
  "        'peth_baseline_ms': [-300.0, -50.0],\n"
  "        'peth_response_ms': [0.0, 300.0],\n"
  "        'eventless_method': 'puff_ignorant'},\n"
  " 'clustering': {'algorithm': 'spectral',\n"
  "                'cs_clusters': 2,\n"
  "                'vm_clusters': 2,\n"
  "                'minimum_clusters': 2,\n"
  "                'maximum_clusters': 6,\n"
  "                'bootstrap_replicates': 500,\n"
  "                'shift_null_draws': 100,\n"
  "                'seed': 19021,\n"
  "                'support_thresholds': {'silhouette_min': 0.25,\n"
  "                                       'median_ari_min': 0.6,\n"
  "                                       'pac_max': 0.5,\n"
  "                                       'minimum_cluster_size': 2}},\n"
  " 'spatial': {'padding_fraction': 0.1,\n"
  "             'equal_xy_scale': True,\n"
  "             'transparent_background': True,\n"
  "             'cs_edge_top_fraction': 0.5,\n"
  "             'spatial_permutations': 5000,\n"
  "             'show_roi_labels': True},\n"
  " 'min_cs_snr_mean': 4.5}\n"
  "VM_PREPROCESSING = {'highpass_enabled': True,\n"
  " 'highpass_cutoff_hz': 0.5,\n"
  " 'highpass_order': 2,\n"
  " 'spike_mask_ss_ms': [-2.0, 3.0],\n"
  " 'spike_mask_cs_ms': [-8.0, 16.0],\n"
  " 'interpolation': 'linear',\n"
  " 'lowpass_enabled': True,\n"
  " 'lowpass_cutoff_hz': 100.0,\n"
  " 'lowpass_order': 4,\n"
  " 'filter_padding_ms': 1000.0,\n"
  " 'downsample_enabled': True,\n"
  " 'downsample_target_hz': 500.0,\n"
  " 'event_normalization': 'session_median_dff',\n"
  " 'whole_recording_metrics': ['pearson', 'spearman'],\n"
  " 'null_method': 'circular_shift',\n"
  " 'n_null_shuffles': 1000,\n"
  " 'minimum_shift_ms': 500.0}\n"
  '# Historical exhaustive search grids retained here, never in settings.yaml.\n'
  "EXPLORATION_SETTINGS = {'microzone_refinement': {'output_folder': "
  "'microzone_refinement_20261105_output_qc_0p2Hz_SNR4p5',\n"
  "                          'source_cache_folder': 'microzone_updated_bank_20261104_output_qc_0p2Hz_SNR4p5',\n"
  "                          'seed': 19021,\n"
  "                          'max_workers': 3,\n"
  "                          'min_cs_rate_hz': 0.2,\n"
  "                          'count_qc_min_events': 50,\n"
  "                          'snr_qc_min_median': 3.5,\n"
  "                          'snr_qc_min_session_fraction': 0.8,\n"
  "                          'qc_profiles': ['rate_only', 'rate_count', 'rate_count_snr'],\n"
  "                          'cs_dt_ms': [10.0, 28.0, 50.0],\n"
  "                          'cs_mask_ms': [-100.0, 300.0],\n"
  "                          'cs_peth_bin_ms': [25.0, 50.0, 100.0],\n"
  "                          'cs_response_stop_ms': [300.0, 500.0],\n"
  "                          'cs_baseline_ms': [-300.0, -50.0],\n"
  "                          'baseline_weights': [0.25, 0.5, 0.75],\n"
  "                          'pca_dimensions': [2, 3, 4, 'variance90', 'full'],\n"
  "                          'algorithms': ['ward', 'kmeans'],\n"
  "                          'baseline_algorithms': ['average', 'spectral', 'ward'],\n"
  "                          'max_clusters': 6,\n"
  "                          'min_cluster_size': 2,\n"
  "                          'shift_null_draws': 100,\n"
  "                          'screen_disjoint_splits': 12,\n"
  "                          'final_disjoint_splits': 100,\n"
  "                          'bootstrap_replicates': 500,\n"
  "                          'heldout_null_permutations': 1000,\n"
  "                          'spatial_permutations': 5000,\n"
  "                          'learning_curve_splits': 30,\n"
  "                          'vm_bands_hz': [[2.0, 20.0], [2.0, 100.0]],\n"
  "                          'support_thresholds': {'bootstrap_ari_min': 0.6,\n"
  "                                                 'pac_max': 0.5,\n"
  "                                                 'disjoint_ari_min': 0.5,\n"
  "                                                 'heldout_q_max': 0.05,\n"
  "                                                 'valid_fraction_min': 0.95},\n"
  "                          'min_cs_snr_mean': 4.5},\n"
  " 'microzone_updated_bank': {'output_folder': 'microzone_updated_bank_20261104_output_qc_0p2Hz_SNR4p5',\n"
  "                            'min_cs_rate_hz': 0.2,\n"
  "                            'seed': 19021,\n"
  "                            'screen_bootstraps': 30,\n"
  "                            'final_bootstraps': 500,\n"
  "                            'shift_null_draws': 100,\n"
  "                            'cs_dt_ms': [5.0, 10.0, 28.0, 50.0],\n"
  "                            'mask_windows_ms': [[-100.0, 300.0], [-100.0, 500.0]],\n"
  "                            'cs_peth_bins_ms': [25.0, 50.0, 100.0],\n"
  "                            'response_windows_ms': [[0.0, 300.0], [0.0, 500.0]],\n"
  "                            'vm_bands_hz': [[0.5, 100.0], [2.0, 20.0], [2.0, 100.0]],\n"
  "                            'metrics': ['pearson', 'spearman'],\n"
  "                            'algorithms': ['spectral',\n"
  "                                           'hierarchical',\n"
  "                                           'complete',\n"
  "                                           'profile_ward',\n"
  "                                           'profile_kmeans'],\n"
  "                            'fusions': ['geometric', 'weighted', 'minimum', 'pca2'],\n"
  "                            'top_methods': 3,\n"
  "                            'baseline_top_methods': 1,\n"
  "                            'spatial_permutations': 5000,\n"
  "                            'min_cs_snr_mean': 4.5},\n"
  " 'microzone_benchmark': {'min_cs_rate_hz': 0.2,\n"
  "                         'sttc_dt_ms': [10.0, 28.0, 50.0],\n"
  "                         'response_stop_ms': [300.0, 500.0],\n"
  "                         'puff_mask_window_ms': [-100.0, 500.0],\n"
  "                         'seed': 19021,\n"
  "                         'screen_bootstraps': 20,\n"
  "                         'refine_bootstraps': 100,\n"
  "                         'final_bootstraps': 500,\n"
  "                         'shift_null_draws': 100,\n"
  "                         'output_folder': 'cs_microzone_benchmark_20260904_output_qc_0p2Hz_SNR4p5',\n"
  "                         'min_cs_snr_mean': 4.5},\n"
  " 'microzone_timing_search': {'min_cs_rate_hz': 0.2,\n"
  "                             'sttc_dt_ms': [5.0, 7.5, 10.0, 15.0, 20.0, 28.0, 40.0, 50.0],\n"
  "                             'mask_stop_ms': [300.0, 500.0, 800.0],\n"
  "                             'peth_bin_ms': [20.0, 25.0, 50.0, 100.0],\n"
  "                             'response_start_ms': [0.0, 25.0, 50.0],\n"
  "                             'response_stop_ms': [150.0, 250.0, 300.0, 400.0, 500.0, 750.0],\n"
  "                             'seed': 19021,\n"
  "                             'screen_bootstraps': 20,\n"
  "                             'refine_bootstraps': 100,\n"
  "                             'final_bootstraps': 500,\n"
  "                             'shift_null_draws': 100,\n"
  "                             'output_folder': 'cs_microzone_timing_search_20260905_output_qc_0p2Hz_SNR4p5',\n"
  "                             'min_cs_snr_mean': 4.5},\n"
  " 'vm_microzone_benchmark': {'min_cs_rate_hz': 0.2,\n"
  "                            'frequency_bands_hz': [[0.5, 100.0]],\n"
  "                            'baseline_metrics': ['pearson', 'spearman'],\n"
  "                            'baseline_transforms': ['null_excess',\n"
  "                                                    'positive_r',\n"
  "                                                    'population_residual'],\n"
  "                            'puff_mask_windows_ms': [[-100.0, 300.0], [-100.0, 500.0]],\n"
  "                            'peth_step_ms': 10.0,\n"
  "                            'peth_window_ms': [-300.0, 800.0],\n"
  "                            'peth_baseline_ms': [-300.0, -50.0],\n"
  "                            'peth_variants': [{'metric': 'pearson', 'response_ms': [0.0, 150.0]},\n"
  "                                              {'metric': 'pearson', 'response_ms': [0.0, 300.0]},\n"
  "                                              {'metric': 'pearson', 'response_ms': [0.0, 500.0]},\n"
  "                                              {'metric': 'spearman', 'response_ms': [0.0, 150.0]},\n"
  "                                              {'metric': 'spearman', 'response_ms': [0.0, 300.0]},\n"
  "                                              {'metric': 'spearman', 'response_ms': [0.0, 500.0]},\n"
  "                                              {'metric': 'cosine', 'response_ms': [0.0, 300.0]}],\n"
  "                            'fusion_variants': [{'fusion': 'weighted', 'weight_scheme': 'equal'},\n"
  "                                                {'fusion': 'weighted',\n"
  "                                                 'weight_scheme': 'baseline70'},\n"
  "                                                {'fusion': 'geometric', 'weight_scheme': 'equal'},\n"
  "                                                {'fusion': 'geometric',\n"
  "                                                 'weight_scheme': 'reliability'},\n"
  "                                                {'fusion': 'minimum', 'weight_scheme': 'equal'},\n"
  "                                                {'fusion': 'pca2', 'weight_scheme': 'equal'}],\n"
  "                            'clustering_algorithms': ['spectral',\n"
  "                                                      'hierarchical',\n"
  "                                                      'complete',\n"
  "                                                      'profile_ward',\n"
  "                                                      'profile_kmeans'],\n"
  "                            'minimum_clusters': 2,\n"
  "                            'maximum_clusters': 6,\n"
  "                            'screen_bootstraps': 20,\n"
  "                            'refine_bootstraps': 100,\n"
  "                            'final_bootstraps': 500,\n"
  "                            'screen_shift_null_draws': 20,\n"
  "                            'final_shift_null_draws': 100,\n"
  "                            'shortlist_size': 12,\n"
  "                            'top_method_count': 3,\n"
  "                            'spatial_permutations': 5000,\n"
  "                            'seed': 19021,\n"
  "                            'output_folder': 'vm_microzone_benchmark_20260912_spearman_output_qc_0p2Hz_SNR4p5',\n"
  "                            'min_cs_snr_mean': 4.5}}\n"
  "PARAMETER_SENSITIVITY = {'enabled': True, 'bootstrap_replicates': 100, 'disjoint_splits': 20, 'baseline_weights': "
  "[0.25, 0.5], 'pca_dimensions': [2, 3, 4]}\n"
  "OUTPUT_DIR = (ARCHIVE_DIR / 'explore_microzone_output')\n"
  'SETTINGS = notebook_settings(ANALYSIS_DIR, EXPERIMENT_FOLDERS, MICROZONE_SETTINGS, VM_PREPROCESSING, '
  'SOURCE_EDGE_EXCLUSIONS_MS, EXPLORATION_SETTINGS)\n'
  'apply_plot_style(SETTINGS)\n'
  "print('Experiments:', len(EXPERIMENT_FOLDERS)); print('Output:', OUTPUT_DIR)"),
 ('markdown',
  '## Run the updated seven-recording bank\n'
  '\n'
  'This is the slow cell. It writes incremental per-recording QC, CS/Vm and parallel-CS results. An explicit labeled '
  'whole-recording Vm fallback is used when puff streams are absent. Nothing fabricates a fixed puff time.'),
 ('code',
  'BANK = run_bank(SETTINGS, EXPERIMENT_FOLDERS, OUTPUT_DIR, sensitivity=PARAMETER_SENSITIVITY)\n'
  "display(BANK['status'])\n"
  "display(BANK['qc'])\n"
  "display(BANK['summary'])"),
 ('markdown', '## Experiment-level QC and CS/Vm comparison'),
 ('code',
  'overview = plot_bank(BANK)\n'
  "for ext in ['png','svg']:\n"
  "    overview.savefig(OUTPUT_DIR / f'bank_QC_CS_Vm_summary.{ext}', dpi=300, bbox_inches='tight')\n"
  'plt.show()\n'
  "display(BANK['summary'][['dataset','signal','k','silhouette','bootstrap_ARI_median','PAC','activity_gate_pass','spatial_BH_q']])"),
 ('markdown',
  '## Baseline, puff-only and combined CS methods\n'
  '\n'
  'Baseline remains primary. These are independently fitted candidate partitions, not ground-truth anatomical zones.'),
 ('code',
  'comparison = plot_cs_comparison(BANK)\n'
  "for ext in ['png','svg']:\n"
  "    comparison.savefig(OUTPUT_DIR / f'CS_three_method_comparison.{ext}', dpi=300, bbox_inches='tight')\n"
  'plt.show()\n'
  "display(BANK['comparison'])"),
 ('markdown',
  '## Parameter sensitivities and historical search trials\n'
  '\n'
  'One-factor comparisons include pooled puff-ignorant baseline, alternative CS feature weights, PCA dimensions 2/3/4, '
  'and k-means. Screening fits are not silently substituted for the primary fit. The full historical '
  'timing/band/algorithm/QC grids above are retained for explicit future trials; running a large old search is '
  'optional and may take hours. Any future search must first apply the same qualified-ROI rule. Rank by '
  'independent-session reproducibility, not apparent spatial banding or silhouette alone.'),
 ('code',
  "display(BANK['search'])\n"
  "if not BANK['search'].empty:\n"
  '    '
  "display(BANK['search'].groupby('candidate')[['silhouette','bootstrap_ARI_median','PAC','split_reselected_ARI']].median())"),
 ('markdown',
  '## Optional full matrices and spatial maps for one selected experiment\n'
  '\n'
  'Choose an experiment from BANK.results for inspection. This does not change fitting or pool cell identities.'),
 ('code',
  "SELECTED_EXPERIMENT = next(iter(BANK['results']), None)\n"
  'if SELECTED_EXPERIMENT is not None:\n'
  "    SELECTED = BANK['results'][SELECTED_EXPERIMENT]\n"
  "    display(SELECTED['membership'])\n"
  '    for create in [plot_selected_matrices, plot_clustering_matrices, plot_cluster_diagnostics]:\n'
  '        create(SELECTED); plt.show()\n'
  "    if SELECTED['coordinates'] is not None:\n"
  '        plot_spatial_overlay(SELECTED); plt.show()')]

CELLS[0] = ("markdown", CELLS[0][1].replace("V1.0.0","V1.0.1"))
CELLS[1] = ("code", CELLS[1][1].replace("EXPERIMENT_FOLDERS =", "# On macOS use '/Volumes/T7 Shield/data/your_recording'.\n# Backslash-separated paths must be raw strings, e.g. r'Volumes\\T7 Shield\\data\\your_recording'.\n" + "EXPERIMENT_FOLDERS =", 1) + "\nfrom microzone.microzone_audit import audit_recording_bank\nINPUT_AUDIT = audit_recording_bank(SETTINGS['data']['experiment_folders'], base_dir=ANALYSIS_DIR)\ndisplay(INPUT_AUDIT['recordings'])\nprint('Resolved input folders:', SETTINGS['data']['experiment_folders'])\n")


def main():
    from microzone.microzone_notebook_updates import upgrade_cells
    nb=nbf.v4.new_notebook(cells=[(nbf.v4.new_markdown_cell(s) if k=="markdown" else nbf.v4.new_code_cell(s)) for k,s in upgrade_cells(CELLS, explore=True)])
    nb.metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                 "spike_analysis":{"explore_version":"1.0.16"}}
    nbf.write(nb,Path(__file__).resolve().parents[2]/"explore_microzone.ipynb")

if __name__=="__main__":main()
