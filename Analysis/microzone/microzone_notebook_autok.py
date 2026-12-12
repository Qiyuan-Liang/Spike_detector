"""Automatic-K notebook controls and explicit all-recording audit section."""
import re

NOTE='''
## Automatic cluster-count fitting

In the single-recording notebook, CS and Vm now default to `cs_clusters='auto'`
and `vm_clusters='auto'`. K maximizes silhouette among partitions with at least
two qualified ROIs per group, over K=2…min(maximum_clusters, floor(N/2)); the
ceiling 12 covers all size-feasible K in this bank. Fixed numeric K remains an
option. No coordinates or canonical-looking map select K.

The new `02c_CS_Vm_automatic_K_selection` plot shows the silhouette curve AND
the K distribution when the search is repeated in each paired-session bootstrap.
Median ARI/PAC at fixed K are separate from K-reselected ARI/PAC. Automatic
activity support additionally requires valid reselected draws ≥95%, median ARI
≥0.6 and PAC ≤0.5, using the existing study-specific thresholds. Failure means
**no supported subdivision**, not a confirmed one-cluster anatomy. K=1 has no
silhouette and is not silently assigned a zero score.

The explore notebook's earlier two-group response comparisons remain explicitly
fixed-K historical controls: their shape statistic is not multi-K capable.
The separate automatic-K audit below reports every experiment without substituting
new labels into those old response/significance tables. Each folder is one experiment.
'''

MAIN_CELLS=[('markdown','''### Automatic K: candidate score and selection stability

Higher silhouette chooses the best size-valid candidate; reproducibility is a
separate check. Repeatedly choosing different K is evidence of uncertainty, even
if a fixed-K partition has high ARI. A displayed candidate is not a validated microzone.
'''),('code','''from spike_analysis import plot_cluster_count_selection
k_figure = plot_cluster_count_selection(RESULT)
save_microzone_figure(k_figure, RESULT, '02c_CS_Vm_automatic_K_selection')
display_figure(k_figure)
''')]

BANK_CELLS=[('markdown','''## Automatic K across the recording bank — activity first, spatial example second

This is a separate all-recording baseline audit, not a replacement of the fixed-two
behavioral comparisons above. The current bank has eight puff experiments and one
separately labeled no-puff control. AUTO_K_OPTIONS and all input folders are owned
by this notebook. Existing clean baseline evidence is reused only after matching
detection provenance, QC, masks, preprocessing, seed and bootstrap/null settings;
otherwise evidence is rebuilt. Whole sessions remain the resampling unit.

K is selected using activity alone. Independent disjoint-session fits repeat the
search. Candidate groups are NOT called supported if these reproducibility checks
fail. Spatial ranking uses raw ROI coordinates, not the filled display polygons:
the descriptive band score is ML coordinate variance explained by groups minus
parasagittal coordinate variance explained. The 45° ML / 135° parasagittal axes
are assumptions, not anatomical registration. Spatial p-values are BH-adjusted
across the eight puff CS comparisons, not used to select K.

The representative is the most band-like spatial example among activity-supported
recordings with median reselected disjoint-session ARI ≥0.6; if none qualifies,
the best-looking candidate is labeled UNSUPPORTED / exploratory. Choosing that
example after inspecting the bank is not independent anatomical confirmation.
No-puff control labels never transfer to puff folders, and its whole-recording
fallback is reported separately. Disconnected graphs can inflate bootstrap stability.
'''),('code','''from microzone.microzone_autok_bank import run_auto_k_bank
AUTO_K_BANK = None
if AUTO_K_OPTIONS['enabled']:
    AUTO_K_BANK = run_auto_k_bank(SETTINGS, EXPERIMENT_FOLDERS,
        OUTPUT_DIR / AUTO_K_OPTIONS['output_subfolder'],
        OUTPUT_DIR / AUTO_K_OPTIONS['cache_subfolder'], AUTO_K_OPTIONS,
        AUTO_K_CONTROL_FOLDERS if AUTO_K_OPTIONS['include_no_puff_control'] else [])
    display(AUTO_K_BANK['status'])
    display(AUTO_K_BANK['summary'])
    print(AUTO_K_BANK.get('selection'))
    print('All-recording report:', AUTO_K_BANK['output_dir'] / 'automatic_K_report.html')
    if AUTO_K_BANK['representative'] is not None:
        from IPython.display import Image
        example = AUTO_K_BANK['output_dir'] / AUTO_K_BANK['representative']
        for stem in ['02c_CS_Vm_automatic_K_selection','04_CS_Vm_spatial_clustering_raw_XY']:
            display(Image(filename=str(example / (stem + '.png'))))
else:
    print('Automatic-K bank audit disabled; earlier fixed-K results unchanged.')
''')]


def update(cells,explore=False):
    pairs=[]
    for kind,source in cells:
        if kind=='markdown' and source.startswith('# '):source=re.sub(r'V1\.0\.\d+','V1.0.14' if explore else 'V1.0.16',source,count=1)
        if kind=='markdown':
            source=source.replace('configured spectral cluster count (currently 2)', 'selected spectral cluster count (automatic in the single-recording notebook)')
            source=source.replace('network. Two groups are currently requested for both signals; this is a setting,\nnot evidence that the recording necessarily contains two anatomical microzones.',
                'network. K is activity-selected in the single-recording notebook, not an anatomical count.')
        if explore and kind=='code' and 'MICROZONE_SETTINGS =' in source and 'AUTO_K_OPTIONS =' not in source:
            source+='''\nAUTO_K_OPTIONS = {'enabled': True, 'workers': 3, 'disjoint_splits': 100,
    'spatial_permutations': 5000, 'representative_disjoint_ARI_min': 0.6,
    'include_no_puff_control': True, 'maximum_clusters': 12,
    'cache_subfolder': 'recording_bank', 'output_subfolder': 'automatic_K_fullrange_20261125'}
AUTO_K_CONTROL_FOLDERS = ['/Volumes/T7 Shield/data/20260827_B6_benchmark_tri_MZ/Microzone_nonpuff']
'''
        pairs.append((kind,source))
    if not any(s.startswith('## Automatic cluster-count fitting') for _,s in pairs):
        index=next(i for i,(_,s) in enumerate(pairs) if s.startswith('## Clustering method choices'))+1
        pairs.insert(index,('markdown',NOTE))
    if not explore and not any(s.startswith('### Automatic K: candidate') for _,s in pairs):
        index=next(i for i,(k,s) in enumerate(pairs) if k=='code' and 'plot_cluster_diagnostics(RESULT)' in s)+1
        pairs[index:index]=MAIN_CELLS
    if explore and not any(s.startswith('## Automatic K across the recording bank') for _,s in pairs):pairs.extend(BANK_CELLS)
    return pairs
