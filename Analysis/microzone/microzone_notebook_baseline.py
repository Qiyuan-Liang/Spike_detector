"""Baseline-only option documentation and matched-comparison notebook panels."""
import re

REGION_NOTE='''
Spatial display: CS and Vm are shown separately on identical raw XY axes, then
overlaid using CS fill and Vm rings/dashed outlines. `spatial.show_cs_edges=False`
removes connecting lines. CS markers have no black borders; Vm rings are thin and
colored. `show_regions=True` paints translucent nearest-ROI colors, with
`region_fill_gaps=True` filling the spaces inside a common envelope around ALL
sampled ROIs. Neighboring cluster colors meet; exterior background stays transparent.
`region_alpha` controls opacity. `region_radius_um=None` uses median nearest-neighbor
spacing as the envelope's shared isotropic outer margin; a positive value sets that
margin in µm. `region_fill_gaps=False` restores isolated local-radius footprints.
The filled space is a visual interpolation, NOT evidence of a continuous anatomical
microzone or a measured boundary. It never enters clustering or stability. Equal
X/Y scales are retained. Colors/labels are arbitrary within each experiment.
'''

STABILITY_NOTE='''
**Which stability plot to compare?** In `02_CS_Vm_clustering_stability`, compare
median session-bootstrap ARI (higher is better) and PAC (lower is better).
Co-assignment heatmaps show whether the same neuron pairs remain grouped across
resamples. Silhouette measures separation, NOT reproducibility. ARI is not a
fraction of correctly classified cells; no single cutoff proves microzones.
For the stronger independent-session check, use the right-hand **Independent
session recovery** panel of `matched_cohort_trial_stability` in the explore
notebook. Compare CS/Vm at the same per-arm trial target, on the same recording
cohort, and inspect fixed versus reselected k separately. A high fixed-k score
alone can hide uncertainty about how many groups exist. Historical combined
exports must not be relabeled as baseline results; rerun the selected workflow.
'''

SETTINGS_NOTE=r'''## Clustering method choices — baseline-only option

**Baseline-only spectral is the default for BOTH CS and Vm.** The settings above use:

```python
MICROZONE_SETTINGS['cs']['primary_model'] = 'baseline_spectral'
MICROZONE_SETTINGS['cs']['method'] = 'baseline_only'
MICROZONE_SETTINGS['vm']['method'] = 'baseline_only'
```

To select combined baseline/puff clustering instead, change the settings ABOVE:

```python
MICROZONE_SETTINGS['cs']['primary_model'] = 'combined_spectral'
MICROZONE_SETTINGS['cs']['method'] = 'combined'
MICROZONE_SETTINGS['vm']['method'] = 'combined'
```

Rerun settings and subsequent analysis cells after switching. `cs.primary_model`
takes precedence over `cs.method`, so change both CS choices together. Baseline-only
keeps puff-response shapes out of group fitting, allowing held-out puff responses
to be used as a functional check. Combined remains a supported alternative.

| Choice | Information used to fit groups |
|---|---|
| Default `baseline_only` / CS `baseline_spectral` | Puff-masked baseline coupling only; rank affinity and spectral QR |
| `combined` / CS `combined_spectral` | Geometric rank fusion of baseline coupling and puff-profile similarity |
| Legacy `puff_masked` with CS `primary_model='configured'` | Baseline only, but raw positive null-excess affinity rather than ranks |
| `puff_ignorant` with CS `primary_model='configured'` | Whole recording including puffs; **not** a puff-free baseline |
| CS `baseline_ward` | Older baseline coupling-profile Ward method; not the matched spectral ablation |

For both CS and Vm, $A^{\mathrm{baseline}}_{ij}=R(B_{ij})$, followed by the
configured spectral cluster count (currently 2). CS coupling is 10-ms STTC; Vm
coupling is Pearson correlation on the unchanged preprocessed trace. The new
baseline-only null shifts only retained baseline spikes/samples: it cannot move
puff-period activity into baseline surrogates. No puff-response profile or ROI
coordinate determines these groups. Puff **times** are used only to exclude data.
“Spectral” refers to eigenvectors of the coupling-network Laplacian, NOT the Vm
filter band. It groups strongly coupled neurons relative to the rest of the
network. Two groups are currently requested for both signals; this is a setting,
not evidence that the recording necessarily contains two anatomical microzones.

`puff_mask_window_ms` controls exclusions. The current −100…300 ms guard removes
early responses but may retain later Vm modulation. The explore notebook also
tests −100…1500 ms. Neither setting proves a fully spontaneous state; running
and other events may remain, and filtering can spread transient effects.
Unknown puff timing is not silently treated as baseline. Explicit no-puff
fallbacks remain available. Rate/SNR QC and Vm preprocessing are unchanged.

When validating puff responses, freeze labels on training sessions, then test
held-out sessions. Baseline-only removes direct puff-profile selection; it does
not by itself prove anatomical microzones or eliminate every state confound.
'''

COMPARISON_CELLS=[('markdown',r'''## Baseline-only versus combined: matched independent puff validation

This add-on keeps the full matrices and spatial figures above. It compares
baseline-only and combined **spectral** estimators, not the older Ward variant.
Both fits use identical QC, cells, baseline samples, baseline-only shift nulls,
rank normalization, cluster count and training sessions. The matched combined
fit adds puff-profile similarity; the baseline-only fit does not.

The historical combined null shifted whole sessions before masking. To avoid
confounding that change with removing puff features, this comparison recalibrates
a clean baseline-only null for BOTH estimators. Tables separately report
historical-versus-matched label agreement. Full fits use 500 paired session
bootstraps / 100 null draws. Held-out outcomes are unchanged, merely regrouped;
no old label-dependent tests are copied after relabeling.

Membership ARI compares methods (1 = same assignment, 0 = chance-like agreement),
not stability within one method. New full baseline figures/matrices are exported
per recording. The longer −100…1500-ms mask is a sensitivity, not an optimized
choice. Violin/dots represent experiments; paired sign-flip tests use independent
experiment folders, not B-codes, neurons or time bins. Brackets show actual p and BH q, with
`ns` when q≥0.05. Correction pools all matched-model/window/metric contrasts;
long-mask sensitivity tests are labeled separately.
'''),('code','''from microzone.microzone_baseline_comparison import (
    model_settings, compare_baseline_models, strict_mask_sensitivity,
)

BASELINE_MODEL_COMPARISON = None
if BASELINE_COMPARISON_OPTIONS['enabled']:
    # Build an explicit combined reference if the selected primary bank is baseline-only.
    COMBINED_REFERENCE_BANK = BANK
    COMBINED_REFERENCE_BEHAVIOR = BEHAVIOR_COMBINED
    if any(r['settings']['microzone']['cs']['method'] != 'combined' or
           r['settings']['microzone']['vm']['method'] != 'combined' for r in BANK['results'].values()):
        COMBINED_REFERENCE_BANK = run_bank(model_settings(SETTINGS,'combined'),EXPERIMENT_FOLDERS,
            OUTPUT_DIR / 'combined_reference_for_ablation',sensitivity={'enabled':False})
        COMBINED_REFERENCE_BEHAVIOR = run_behavioral_bank(COMBINED_REFERENCE_BANK,
            dict(BEHAVIOR_SETTINGS,cs_training_method='historical_combined',vm_training_method='combined'),
            OUTPUT_DIR / 'combined_reference_for_ablation' / 'heldout_behavior')
    BASELINE_MODEL_COMPARISON = compare_baseline_models(COMBINED_REFERENCE_BANK, COMBINED_REFERENCE_BEHAVIOR,
        OUTPUT_DIR / 'baseline_only_comparison',comparison_settings=PUFF_COMPARISON_SETTINGS,
        export_primary=BASELINE_COMPARISON_OPTIONS['export_full_baseline_figures'])
    display(BASELINE_MODEL_COMPARISON['status'])
    display(BASELINE_MODEL_COMPARISON['membership_comparison'])
    for model,comparison in BASELINE_MODEL_COMPARISON['comparisons'].items():
        display(Markdown('### ' + model.replace('_',' ')))
        display(comparison['summary'])
        display(comparison['paired'])
        display_figure(plot_puff_response_comparison(comparison,model_label=model))
    if BASELINE_COMPARISON_OPTIONS['run_long_exclusion_sensitivity']:
        LONG_MASK_COMPARISON = strict_mask_sensitivity(COMBINED_REFERENCE_BANK,COMBINED_REFERENCE_BEHAVIOR,
            OUTPUT_DIR / 'baseline_only_comparison' / 'long_mask_sensitivity',
            mask=BASELINE_COMPARISON_OPTIONS['long_puff_exclusion_ms'],
            comparison_settings=PUFF_COMPARISON_SETTINGS)
        display(LONG_MASK_COMPARISON['status'])
        display(LONG_MASK_COMPARISON['comparison']['paired'])
        display_figure(plot_puff_response_comparison(LONG_MASK_COMPARISON['comparison'],
            model_label='Baseline only; long puff exclusion (sensitivity)'))
else:
    print('Baseline-only comparison disabled; primary outputs remain available.')
''')]


def update(cells,explore=False):
    result=[]
    for kind,source in cells:
        if kind=='markdown' and source.startswith('# '):
            source=re.sub(r'V1\.0\.\d+','V1.0.11' if explore else 'V1.0.14',source,count=1)
        if kind=='code' and 'MICROZONE_SETTINGS =' in source:
            if '# Supported CS primary models:' not in source:
                source=source.replace('MICROZONE_SETTINGS =',
                    '# Supported CS primary models: combined_spectral, baseline_spectral, baseline_ward, configured.\n'
                    '# CS/Vm methods: combined, baseline_only, puff_masked (legacy raw affinity), puff_ignorant.\nMICROZONE_SETTINGS =',1)
            if explore and 'BASELINE_COMPARISON_OPTIONS =' not in source:
                source=source.replace('SETTINGS = notebook_settings',
                    "BASELINE_COMPARISON_OPTIONS = {'enabled': True, 'run_long_exclusion_sensitivity': True,\n"
                    "    'long_puff_exclusion_ms': [-100.0,1500.0], 'export_full_baseline_figures': True}\n"
                    'SETTINGS = notebook_settings',1)
        if explore and kind=='code' and 'BEHAVIOR_SETTINGS =' in source:
            source=source.replace("cs_training_method='historical_combined', vm_training_method='combined'",
                                  "cs_training_method='configured', vm_training_method='configured'")
            source=source.replace('# Primary model alias.','# Selected-settings model alias (legacy variable name).')
            source=source.replace("BEHAVIOR_OUTPUT_DIR = OUTPUT_DIR / 'behavior_combined'",
                "BEHAVIOR_OUTPUT_DIR = OUTPUT_DIR / ('behavior_' + SETTINGS['microzone']['cs']['method'])")
        if explore and kind=='code':
            source=source.replace("'bank_combined':BEHAVIOR_COMBINED", "'bank_selected':BEHAVIOR_COMBINED")
        if explore and kind=='code' and 'PRIMARY_BEHAVIOR = BEHAVIOR_COMBINED' in source:
            if 'PRIMARY_BEHAVIOR_MODEL =' not in source:
                source=source.replace('PRIMARY_BEHAVIOR = BEHAVIOR_COMBINED',
                    'from microzone.microzone_behavior import _training_methods\n'
                    '_cs_model, _vm_model = _training_methods(SETTINGS, BEHAVIOR_SETTINGS)\n'
                    "PRIMARY_BEHAVIOR_MODEL = ('combined_spectral' if (_cs_model,_vm_model)==('historical_combined','combined') else\n"
                    "    'baseline_only' if (_cs_model,_vm_model)==('baseline_only','baseline_only') else _cs_model+' / '+_vm_model)\n"
                    'PRIMARY_BEHAVIOR = BEHAVIOR_COMBINED')
            source=source.replace("'combined_spectral': PRIMARY_BEHAVIOR",'PRIMARY_BEHAVIOR_MODEL: PRIMARY_BEHAVIOR')
            source=source.replace('plot_pooled_divergence(POOLED_BEHAVIOR,quantity=quantity)',
                                  'plot_pooled_divergence(POOLED_BEHAVIOR,quantity=quantity,model=PRIMARY_BEHAVIOR_MODEL)')
        if explore and kind=='markdown' and source.startswith('## Pooled behavioral divergence across all valid recordings'):
            source=source.replace('Use the primary **combined spectral** held-out groups by default.',
                'Use the **selected settings model** held-out groups (baseline-only spectral by default).')
        if explore and kind=='markdown' and source.startswith('## Mathematical estimator'):
            source=source.replace('These event figures use the **combined spectral** CS and Vm labels fitted only',
                                  'These event figures use the **selected** CS and Vm settings, fitted only')
            if 'The new baseline-only option uses' not in source:source+='''\nThe new baseline-only option uses $A_{ij}=R(B_{ij})$ instead of geometric
baseline/puff fusion. The matched-method section below uses baseline-only null
surrogates for BOTH models; the historical combined figures above retain their
original estimator. Comparison figures are violins with paired block-test p/q
annotations, not independent-cell significance tests.\n'''
        if kind=='markdown' and source.startswith(('## 4. CS, Vm','## Optional full matrices')):
            source=source.split('\nSpatial display: CS and Vm')[0]+'\n'+REGION_NOTE
        if kind=='markdown' and source.startswith(('## 2. Clustering results','## Pooled CS/Vm stability')) and '**Which stability plot to compare?**' not in source:
            source+='\n'+STABILITY_NOTE
        result.append((kind,source))
    if not any(s.startswith('## Clustering method choices — baseline-only option') for _,s in result):
        idx=next(i for i,(_,s) in enumerate(result) if 'MICROZONE_SETTINGS =' in s)+1
        result.insert(idx,('markdown',SETTINGS_NOTE))
    if explore and not any(s.startswith('## Baseline-only versus combined: matched independent puff validation') for _,s in result):
        result.extend(COMPARISON_CELLS)
    return result
