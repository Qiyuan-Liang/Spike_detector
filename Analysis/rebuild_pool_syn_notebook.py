"""Generate the reconstructed Pool_syn notebook; scientific methods live in pooled_recovery.py."""
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parent


def markdown(source):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def code(source):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


def build():
    cells = [markdown(r'''
        # Pooled SS/CS synchrony and Vm correlation models

        Rebuilt 2026-11-24 from this project's conversation, surviving shared methods,
        and the original September PNG/SVG/CSV exports. This is a documented
        reconstruction, rather than a byte-for-byte recovery of the lost notebook.

        **Inputs belong to this notebook:** edit `EXPERIMENT_PATHS` below. The input
        list in `settings.yaml` is not used here. Common preprocessing and plotting
        defaults are copied from YAML and overridden explicitly for the historical
        pooled workflow. No settings file is rewritten.

        All figures below are calculated from the current notebook input list.
        Historical reference-image loading is disabled; the preserved recovery
        archive remains on disk. Results go inside the first loaded recording's
        `pooled_syn_exports` directory.
        Repeated sessions retain their own time origins. No spikes, ROI identities,
        or event trials are joined across biological experiments.
    '''), code('''
        from pathlib import Path
        import sys, copy, json, warnings
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display, Markdown

        ANALYSIS_DIR = Path.cwd() / 'Analysis' if (Path.cwd() / 'Analysis/spike_analysis').is_dir() else Path.cwd()
        if str(ANALYSIS_DIR) not in sys.path:
            sys.path.insert(0, str(ANALYSIS_DIR))
        from spike_analysis import load_settings, __version__ as ANALYSIS_VERSION
        from spike_analysis import pooled_recovery as pool

        # One folder is one biological experiment: repeated named ROIs across sessions.
        DATA_ROOT = Path('/Volumes/T7 Shield/data')
        EXPERIMENT_PATHS = [
            DATA_ROOT / '20260611_A64_BestSS_2PCs/PairB_MC',
            DATA_ROOT / '20260820_B8_ASAP7_Beads_GrC_puff_pair/PairB_puff',
            DATA_ROOT / '20260820_B8_ASAP7_Beads_GrC_puff_pair/PairA_puff',
            DATA_ROOT / '20260827_B6_benchmark_tri_MZ/triA_puff',
            DATA_ROOT / '20260827_B6_benchmark_tri_MZ/triB_puff',
            DATA_ROOT / '20260827_B9_tri_MZ/Tri_puff',
            DATA_ROOT / '20260828_B7_pair_dendrite_GrC/PairA',
            DATA_ROOT / '20260828_B7_pair_dendrite_GrC/PairC_30s',
            DATA_ROOT / '20260902_B10_pair/PairB',
            DATA_ROOT / '20260902_B10_pair/PairC',
            DATA_ROOT / '20260903_B10_tri_MZ/3PCs',
            DATA_ROOT / '20260513_A62_bestSS_4PCs/4PCs',
            DATA_ROOT / '20261028_B39/PairA',
            DATA_ROOT / '20260509_A62_5PCs',
            DATA_ROOT / '20261028_B39/PairB',
            DATA_ROOT / '20261029_B25/2PCs',
        ]
        RUN_NAME = 'reconstructed_20261124'
        RECOMPUTE = True  # False skips data loading and all analysis cells.
        SHOW_MATRICES = False  # True displays every experiment matrix; always saved.
        CONFIG = {
            'seed': 731, 'vm_band_hz': [2.0, 100.0],
            'outcome_colors': {'ss': '#D55E00', 'cs': '#009E73', 'vm': '#4C72B0'},
            'plot_format': {  # Compact poster layout; inches for canvas, points for text.
                'summary_width_in': 15.5, 'summary_height_in': 7.9,
                'distance_width_in': 15.5, 'distance_height_in': 4.1,
                'forest_width_in': 5.2, 'forest_height_in': 3.2,
                'title_pt': 13., 'subtitle_pt': 10., 'label_pt': 10.,
                'tick_pt': 9., 'significance_pt': 8.5, 'caption_pt': 8.,
                'export_dpi': 300, 'pad_inches': .035, 'transparent': True,
            },
            'initial_blank_ms': 150.0, 'final_blank_ms': 50.0,
            'ss_sttc_ms': [1.0], 'cs_sttc_ms': [10.0],
            'ss_predictor_ms': 1.0, 'cs_predictor_ms': 10.0,
            'main_analysis_window': 'session',  # One matched observation per ROI pair/source session.
            'model_window_ms': 5000.0, 'model_step_ms': 5000.0,  # Only used if switched to 'fixed'.
            'include_rate_predictors': False, 'perfect_correlation_tolerance': 1e-10,
            'top_ccg_pairs': 6,
            'ss_ccg_bin_ms': 0.9, 'ss_ccg_half_window_ms': 100.0,
            'cs_ccg_bin_ms': 10.0, 'cs_ccg_half_window_ms': 500.0,
            'ccg_smooth_bins': 1.0, 'ccg_null_draws': 500, 'shift_min_ms': 500.0,
            'compute_sttc_null': True, 'sttc_null_draws': 1000,
            'bootstrap_draws': 5000, 'permutation_draws': 5000,
            'transverse_deg': 45.0, 'parasagittal_deg': 135.0,
            'min_cs_events': 5, 'min_cs_sessions': 3, 'min_cs_duration_s': 9.0,
            'min_ss_events': 20, 'min_sessions_per_pair': 3, 'min_session_duration_s': 9.0,
            'min_window_duration_s': 0.0,  # Whole sessions use min_session_duration_s above.
            'min_inference_experiments': 3,  # Minimum for this clustered fit; small-cluster tests remain exploratory.
            'min_ci_experiments': 3,  # Approximate CIs; folder counts reported, no dashed styling.
            'ridge_alphas': [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
            # This misplaced acquisition must not be treated as part of PairB.
            'excluded_session_paths': [str(DATA_ROOT / '20260902_B10_pair/PairB/spike_detection/PairC_puff_3_analyzed.npz')],
        }
        SETTINGS = copy.deepcopy(load_settings(ANALYSIS_DIR / 'settings.yaml'))
        SETTINGS['data']['experiment_folders'] = [str(p) for p in EXPERIMENT_PATHS]
        SETTINGS['significance']['n_null_shuffles'] = CONFIG['sttc_null_draws']
        SETTINGS['synchrony']['ss']['sttc_dt_ms'] = CONFIG['ss_predictor_ms']
        SETTINGS['synchrony']['cs']['sttc_dt_ms'] = CONFIG['cs_predictor_ms']
        SETTINGS['subthreshold']['highpass_cutoff_hz'] = CONFIG['vm_band_hz'][0]
        SETTINGS['subthreshold']['lowpass_cutoff_hz'] = CONFIG['vm_band_hz'][1]
        pool.apply_plot_style(SETTINGS)
        print(f'Reconstructed Pool_syn | shared methods {ANALYSIS_VERSION}')
        print(f'{len(EXPERIMENT_PATHS)} notebook-owned experiment folders; Vm band = {CONFIG["vm_band_hz"]} Hz')
        print('All fitting: matched whole sessions; Vm 2–100 Hz; SS STTC 1 ms, CS STTC 10 ms.')
        print('Source masks and 150/50-ms edge blanks are respected. These may differ from the lost September loader.')
    '''), markdown('''
        ## 1. Load recordings, report failures, and match coordinates

        Exact acquisition coordinate files are preferred. A shared file may be reused
        only after explicit ROI identity matching. Physical X/Y are required per pair;
        a missing Z uses XY distance for that pair. A bad coordinate row does not
        remove other valid ROI pairs. Missing events/coordinates are reported and
        skip only their dependent analyses. No arbitrary STTC cutoff removes a recording.
    '''), code('''
        if RECOMPUTE:
            sessions, loading_report, coordinate_report, EFFECTIVE_SETTINGS = pool.load_bank(EXPERIMENT_PATHS, SETTINGS, CONFIG)
            EXPORT_DIR = Path(sessions[0]['experiment_folder']) / 'pooled_syn_exports' / RUN_NAME
            EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            loading_report.to_csv(EXPORT_DIR / 'loading_report.csv', index=False)
            coordinate_report.to_csv(EXPORT_DIR / 'coordinate_report.csv', index=False)
            display(loading_report.groupby(['experiment', 'status']).size().rename('sessions').reset_index())
            display(loading_report[loading_report.status != 'loaded'])
            display(coordinate_report)
            print('REGENERATED PNG/SVG/CSV output:', EXPORT_DIR)
            (EXPORT_DIR / 'run_config.json').write_text(json.dumps({
                'reconstruction_date': '2026-11-24', 'shared_methods_version': ANALYSIS_VERSION,
                'notebook_input_paths': list(map(str, EXPERIMENT_PATHS)), 'config': CONFIG,
                'effective_settings': EFFECTIVE_SETTINGS,
                'note': 'Matched whole-session SS/CS/Vm fitting; Vm 2–100 Hz; no paired-rate models; approximate clustered t tests and BH-FDR, with small-cluster interpretation cautions.'
            }, indent=2, default=str))
    '''), markdown('''
        ## 2. Matched whole-session model observations

        Session-level STTCs are averaged per biological pair for the historical
        distributions. Vm Pearson correlations are Fisher-z averaged. Every main
        fitting model uses one observation per biological pair and **source session**.
        Vm, SS STTC and CS STTC use the same complete session interval after the
        existing edge blanks and saved masks. No paired-rate factors are calculated.
        No observation joins spikes or signals across session boundaries.
        `pooled_model_pair_windows.csv` records start/end, source duration, window
        counts and Vm correlation; its legacy filename now contains one whole-session
        row per pair/session, marked `analysis_window=whole_session`. The explicit
        `pooled_model_pair_observations.csv` contains the same rows. Distance fitting
        summarizes eligible session estimates per biological pair.
        SS outcomes use a 1-ms STTC coincidence half-window and CS a 10-ms half-window;
        these are independent of the 0.9-ms CCG histogram bin.
    '''), code('''
        if RECOMPUTE:
            pair_sessions, model_pair_windows, pair_summary = pool.pair_tables(sessions, CONFIG)
            for name, table in [('pooled_pair_sessions', pair_sessions), ('pooled_model_pair_windows', model_pair_windows), ('pooled_spatial_unique_pair_summary', pair_summary)]:
                table.to_csv(EXPORT_DIR / f'{name}.csv', index=False)
            model_pair_windows.to_csv(EXPORT_DIR / 'pooled_model_pair_observations.csv', index=False)
            print(f'{len(sessions)} sessions, {len(pair_summary)} biological ROI pairs, {len(model_pair_windows)} whole-session pair observations, {pair_summary.experiment.nunique()} experiments')
            display(pair_summary)
    '''), markdown('''
        ## 3. Pooled air-puff responses — three separate plots

        Automatic Behavior-CSV onset matching is required. Only complete peri-puff
        windows enter a curve. First average trials within each experiment/cell,
        then display the equal-cell population mean ± SEM. Vm is baseline-subtracted,
        polarity-aligned, and divided by native baseline SD. This display SEM
        describes the included cell means; it is not an independent-experiment CI.
    '''), code('''
        if RECOMPUTE:
            puff_figures, puff_report, puff_curves = pool.puff_responses(sessions, EFFECTIVE_SETTINGS, CONFIG, EXPORT_DIR)
            puff_report.to_csv(EXPORT_DIR / 'pooled_puff_loading_report.csv', index=False)
            puff_curves.to_csv(EXPORT_DIR / 'pooled_puff_response_curves.csv', index=False)
            display(puff_report.groupby('experiment')[['n_detected','n_complete']].sum())
            plt.show()
    '''), markdown('''
        ## 4. Whole-session synchrony, CCG peak scores, matrices and top-six pairs

        CCGs sum within-session event-time lag histograms, divide by reference spike
        count, then apply the configured smoothing. The peak z-score compares the
        observed largest CCG value over the full plotted lag range to 500 maxima
        from independent within-session target circular shifts (minimum shift 500 ms).
        Thus lag searching is included in the null. This score is separate from a
        scalar STTC z-score. SS and CS have separate dual-axis violin/dot figures.

        Optional STTC significance uses the shared session-preserving jitter method
        and BH-FDR across pairs of each spike type. Its pooled-component STTC test
        is explicitly different from the displayed mean-session STTC. Full matrices
        are saved in `matrices/`; set `SHOW_MATRICES=True` to display them all.
        Null calculations print progress and may take several minutes.
        SS and CS each show their six highest-STTC pairs in a 2 × 3 CCG layout;
        ranking is descriptive and the titles identify the parent recording folder.
    '''), code('''
        if RECOMPUTE:
            synchrony_summary, ccg_curves = pool.ccg_and_pair_nulls(sessions, pair_summary, CONFIG, EFFECTIVE_SETTINGS)
            synchrony_summary.to_csv(EXPORT_DIR / 'pooled_pair_synchrony_and_peak_nulls.csv', index=False)
            curve_rows = []
            for (pair_id, kind), (lags, values) in ccg_curves.items():
                curve_rows.extend({'pair_id': pair_id, 'spike_type': kind, 'lag_ms': lag, 'coincidence_probability': value} for lag, value in zip(lags, values))
            pd.DataFrame(curve_rows).to_csv(EXPORT_DIR / 'pooled_ccg_curves.csv', index=False)
            pool.plot_distributions(synchrony_summary, CONFIG, EXPORT_DIR)
            pool.plot_top_ccgs(synchrony_summary, ccg_curves, CONFIG, EXPORT_DIR)
            plt.show()
            matrix_figures = pool.plot_matrices(pair_summary, synchrony_summary, EXPORT_DIR, CONFIG)
            if SHOW_MATRICES:
                plt.show()
            else:
                for figure in matrix_figures:
                    plt.close(figure)
    '''), markdown('''
        ## 5. Coupling versus 3D/XY physical distance

        One summary per biological ROI pair avoids replicating fixed anatomical
        distances across sessions. Coupling is the mean of eligible **whole-session** estimates
        (Fisher-z mean for Vm); event/session qualification matches the main models.
        Spearman ρ is accompanied by a 95% percentile
        bootstrap interval obtained by resampling complete experiments. The
        permutation test exchanges whole distance blocks among experiments of
        equal pair count. Blocks unique in size have limited permutation support.
        The straight line is descriptive OLS; there is no shaded confidence band.
        BH-FDR adjusts the three distance tests. Small-folder results are exploratory;
        the former ten-folder suppression rule is removed. With fewer than three
        folders, this implementation cannot estimate clustered uncertainty.
    '''), code('''
        if RECOMPUTE:
            distance_model_pairs = pool.model_distance_summary(model_pair_windows, CONFIG)
            distance_pair_audit = pool.distance_pair_eligibility_audit(model_pair_windows, pair_summary, CONFIG)
            distance_pair_audit.to_csv(EXPORT_DIR / 'pooled_distance_pair_eligibility_audit.csv', index=False)
            distance_model_pairs.to_csv(EXPORT_DIR / 'pooled_spatial_session_pair_summary.csv', index=False)
            distance_summary = pool.distance_statistics(distance_model_pairs, CONFIG)
            distance_summary.to_csv(EXPORT_DIR / 'pooled_distance_association_summary.csv', index=False)
            display(distance_summary)
            display(distance_pair_audit.groupby(['included_cs_distance','reason']).size().rename('pairs').reset_index())
            pool.plot_distance(distance_model_pairs, distance_summary, CONFIG, EXPORT_DIR)
            plt.show()
            print(pool.rho_caption(distance_summary))
    '''), markdown(r'''
        ## 6. Spatial-axis definition and SS/CS association models

        For an ROI displacement $(\Delta x,\Delta y)$, define
        $d_T=|\Delta x\cos45^\circ+\Delta y\sin45^\circ|$ and
        $d_P=|\Delta x\cos135^\circ+\Delta y\sin135^\circ|$.
        These are image-FOV projections, not independent anatomical registration.

        Each row is a **separate single-predictor linear regression**:
        $z(Y_{epu}-\bar Y_{ep})=\beta z(X_{epu}-\bar X_{ep})+\epsilon_{epu}$.
        Here $e$ is experiment, $p$ biological ROI pair, and $u$ a complete source
        session for **both** SS and CS. $z$ standardizes the complete-case fitting data.
        Distance slopes use pair means instead:
        $z(\bar Y_{ep})=\beta_a z(d_{ep,a})+\epsilon_{ep}$, one axis at a time.
        Centering standardizes both variables; no intercept remains in the fitted
        transformed model. There are no Vm+CS/distance combination fits.

        All fitting uses **whole sessions and 2–100 Hz Vm**. Both A62 folders,
        including the restored five-PC recording, are in the explicit input bank.
        Event-count requirements now apply per session, not per 5-s interval.
        Settings are not adjusted to obtain significance.

        Large dot = standardized slope; bar = experiment-clustered 95% t CI;
        pale dots = leave-one-experiment-out influence refits. Stars/q use BH-FDR
        over the four slopes in each forest, while the displayed CIs are unadjusted.
        Refit standard deviations are fixed to the all-data fit, so influence dots
        use comparable units rather than being separately rescaled after deletion.
        All confidence bars use the **same solid style**. They are approximate
        experiment-clustered 95% t intervals for the standardized slope, not a
        spread of observed STTC/Vm values or of the pale dots. The ten-folder
        reporting cutoff is removed: approximate clustered-t p-values are computed
        whenever this fit is estimable (at least three folders), and all finite
        p-values in the four-test family receive BH-FDR correction. This is not
        a claim that three or six folders guarantee accurate inference; small-
        cluster p/q values and CIs remain exploratory. No folder-count codes
        replace significance labels. If adjustment is unavailable but a valid
        unadjusted p exists, it is explicitly labelled `p` rather than `q`.
        Large dot = fit using all eligible observations. Each pale dot = the
        coefficient after leaving out one complete recording folder, with fixed
        all-data scaling. These influence refits share most of their data and
        are not independent pairs, sessions, windows, or bootstrap/posterior draws.
        A violin of the pale dots would not represent a sampling distribution;
        the coefficient/CI forest remains the main display.
        Color identifies the **outcome**: orange shades for SS, green shades for
        CS, and blue shades for Vm. Predictors vary in lightness within that palette;
        significance annotations remain black. Prediction plots use the
        corresponding outcome palette as well.
        Only SS STTC at 1 ms and CS STTC at 10 ms are fitted/shown.
        SS predictors are Vm Pearson r and CS STTC (10 ms); CS predictors are Vm r
        and SS STTC (1 ms), plus transverse and parasagittal distance in each.
        Both paired-rate analyses and their predictor rows are removed. STTC and
        Vm values are matched by experiment/pair/session and session start/end.
        Each session-wide predictor and outcome occurs once per biological pair.
        Both variables are centered on the same complete eligible sessions before
        standardization. Eligibility requires ≥9-s **source sessions**,
        ≥20 SS / ≥5 CS events per ROI **within that session** as
        applicable, and ≥3 qualifying distinct source sessions per pair.
        Missing predictors affect only their own row. Distance slopes average
        target-eligible session outcomes per biological pair. Source identity and pair
        exclusion reasons are exported for audit. Each synchrony forest now has
        four BH-FDR tests, so q-values can change when the hypothesis family changes.
        Associations do not establish causation or generalization. The number of
        tests has changed with the requested scope; new q-values should not be
        interpreted as an independent confirmation of previously explored windows.
    '''), code('''
        if RECOMPUTE:
            pool.plot_axes(CONFIG, EXPORT_DIR)
            plt.show()
            model_outputs = {}
            for kind in ('ss', 'cs'):
                effects, refits, coverage = pool.association_models(
                    pair_sessions, model_pair_windows, pair_summary, kind, CONFIG)
                model_outputs[kind] = (effects, refits, coverage)
                effects.to_csv(EXPORT_DIR / f'multiscale_{kind}_model_effects.csv', index=False)
                refits.to_csv(EXPORT_DIR / f'multiscale_{kind}_loeo_refits.csv', index=False)
                if not coverage.empty:
                    coverage.to_csv(EXPORT_DIR / 'multiscale_cs_model_coverage.csv', index=False)
                display(effects)
                pool.plot_associations(effects, refits, coverage, kind, CONFIG, EXPORT_DIR)
                plt.show()
    '''), markdown(r'''
        ## 7. Factors associated with Vm correlation

        The outcome is Fisher-z transformed whole-session, spike-masked Vm Pearson r (2–100 Hz).
        Four factors are fitted separately: SS STTC (1 ms), CS STTC (10 ms), transverse distance and
        parasagittal distance. Physiological predictors use matched-session within-pair
        changes. STTC predictors retain their
        STTC scale before standardization. Distances use one mean Fisher-z Vm outcome
        per biological pair and one median axis separation. The same session/count
        criteria as the timing section apply as appropriate for each predictor.

        $z[Z(r^{Vm}_{eps})-\overline{Z(r^{Vm})}_{ep}]
        =\beta z[X_{eps}-\bar X_{ep}]+\epsilon_{eps}$.
        Each row is a separate association, not a combined model. Intervals are
        experiment-clustered 95% t CIs; pale dots omit one experiment; BH-FDR covers
        four Vm slopes. Reversing the outcome does not establish causation.

        A pale dot is a refitted slope after omitting the folder in its `omitted`
        column, not a raw session or biological-pair observation. The influence
        table below joins each refit to the all-data slope and ranks their changes.
        Every refit retains the all-data standard deviations. The earlier
        16-folder run's far-left refit omitted `20260509_A62_5PCs`; that folder is
        included in the current bank. This table reports the current bank and
        band, rather than interpreting a refit dot as a raw-data outlier.
    '''), code('''
        if RECOMPUTE:
            vm_effects, vm_refits = pool.vm_association_models(model_pair_windows, None, CONFIG)
            vm_effects.to_csv(EXPORT_DIR / 'pooled_vm_correlation_model_effects.csv', index=False)
            vm_refits.to_csv(EXPORT_DIR / 'pooled_vm_correlation_loeo_refits.csv', index=False)
            display(vm_effects)
            pool.plot_vm_associations(vm_effects, vm_refits, CONFIG, EXPORT_DIR)
            plt.show()
            vm_influence = vm_refits.merge(
                vm_effects[['outcome', 'model', 'estimate']].rename(columns={'estimate': 'all_data_estimate'}),
                on=['outcome', 'model'], validate='many_to_one')
            vm_influence['change_from_all_data'] = vm_influence.estimate-vm_influence.all_data_estimate
            vm_influence['absolute_change'] = vm_influence.change_from_all_data.abs()
            vm_influence = vm_influence.sort_values('absolute_change', ascending=False)
            vm_influence.to_csv(EXPORT_DIR / 'pooled_vm_correlation_influence_audit.csv', index=False)
            display(vm_influence.head(6))
    '''), markdown(r'''
        ## 8. Prediction in held-out experiments

        Each ridge model uses one predictor only: Vm, spike coupling, transverse
        distance, or parasagittal distance. Outer folds hold out an entire experiment;
        inner group folds choose the ridge penalty using training experiments only.
        Median imputation and scaling are fitted inside those folds. All four models
        within a timing outcome use identical coordinate-covered observations.
        Both SS and CS outcomes and Vm predictors use matched whole sessions.
        One row represents one biological pair/source session.
        All sessions from a held-out experiment are excluded from training. Per-ROI event/session
        eligibility is the same as in the association section; missing features
        are imputed inside training folds. Session identities are exported.

        $\hat\beta=\arg\min_{\beta_0,\beta}\sum_{u\in\mathrm{train}}
        (y_u-\beta_0-x_u\beta)^2+\lambda\beta^2$.

        $R^2_{\rm OOF}=1-\frac{\sum_u(y_u-\hat y_u^{(-e)})^2}
        {\sum_u(y_u-\bar y_{\mathrm{train}(-e)})^2}$.

        Positive scores beat each training-fold mean; negative scores perform worse.
        Significance uses experiment sums of squared-error improvement with one-sided
        sign flips and BH-FDR over the four models for each selected synchrony outcome. The axis
        contrast uses paired experiment errors and a two-sided test for the selected
        whole-session outcome. Fewer than four folders suppress nested prediction; otherwise
        significance is reported consistently with explicit small-sample caution.
        A significant within-pair association does not guarantee prediction
        of an unfamiliar experiment's absolute synchrony. No spline/combination model
        is included. This is exploratory with a small number of independent experiments.
    '''), code('''
        if RECOMPUTE:
            prediction_outputs = {}
            for kind in ('ss', 'cs'):
                scores, predicted = pool.ridge_prediction(model_pair_windows, pair_sessions, kind, CONFIG)
                prediction_outputs[kind] = (scores, predicted)
                scores.to_csv(EXPORT_DIR / f'multiscale_{kind}_ridge_model_comparison.csv', index=False)
                predicted.to_csv(EXPORT_DIR / f'multiscale_{kind}_oof_predictions.csv', index=False)
                display(scores)
                pool.plot_prediction(scores, predicted, kind, CONFIG, EXPORT_DIR)
                plt.show()
    '''), markdown('''
        ## 9. Export completeness and interpretation

        The original images/CSVs remain the record of the September run. This
        reconstruction uses the surviving modern source-mask-aware loader and
        uses the restored 2–100 Hz primary Vm band. Its coordinate matching,
        folds, seeds and complete-case selection are fully recorded, but the lost
        implementation cannot be certified identical. Numerical differences must
        be reported, not hidden by editing the restored estimates.

        Read the current coefficients and their intervals before interpreting the
        original chat's findings. For SS, a positive Vm slope describes periods
        within a pair when Vm coupling and SS synchrony rise together. A negative
        distance slope describes less synchrony in more widely separated pairs.
        Significant transverse and nonsignificant parasagittal slopes alone do not
        demonstrate a significant difference between the two axes. The predictive
        axis contrast is reported separately. No paired-rate analysis is performed.
        The compact six-panel poster summary uses Vm/CS/SS columns, distance above
        association forests. Panel sizes and text sizes are editable in
        `CONFIG['plot_format']`. Exports have transparent backgrounds and tight
        margins; complete model and dot definitions accompany them in caption files.
    '''), code('''
        if RECOMPUTE:
            pool.plot_association_summary(distance_model_pairs, distance_summary,
                                          vm_effects, vm_refits, model_outputs, CONFIG, EXPORT_DIR)
            plt.show()
            expected_stems = [
                'pooled_air_puff_cs_response', 'pooled_air_puff_vm_response', 'pooled_air_puff_ss_response',
                'pooled_ss_sttc_ccg_peak_z_distribution', 'pooled_cs_sttc_ccg_peak_z_distribution',
                'pooled_vm_cs_ss_vs_physical_distance', 'pooled_spatial_axis_definition',
                'multiscale_ss_model_effects', 'multiscale_cs_model_effects',
                'pooled_vm_correlation_model_effects', 'pooled_top6_ss_ccg', 'pooled_top6_cs_ccg',
                'multiscale_ss_grouped_prediction', 'multiscale_ss_all_ridge_models',
                'multiscale_cs_grouped_prediction', 'multiscale_cs_all_ridge_models',
                'pooled_association_summary',
            ]
            completeness = pd.DataFrame([{'plot': stem, 'png': (EXPORT_DIR/f'{stem}.png').exists(), 'svg': (EXPORT_DIR/f'{stem}.svg').exists()} for stem in expected_stems])
            completeness.to_csv(EXPORT_DIR / 'recovery_plot_completeness.csv', index=False)
            display(completeness)
            print('Recomputed figures:', EXPORT_DIR)
            for kind, (effects, _, _) in model_outputs.items():
                display(Markdown(f'**Current {kind.upper()} associations passing BH-FDR q<0.05:**'))
                display(effects.loc[effects.q < .05, ['outcome', 'model', 'estimate', 'ci_low', 'ci_high', 'q', 'n_pairs', 'n_experiments']])
            display(Markdown('**Vm-correlation associations passing 4-test BH-FDR q<0.05:**'))
            display(vm_effects.loc[vm_effects.q < .05, ['model', 'estimate', 'ci_low', 'ci_high', 'q', 'n_pairs', 'n_experiments']])
            print('STTC coincidence half-windows and CCG histogram bins are different settings.')
    ''')]
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name':'Python (ASAP7)', 'language':'python', 'name':'python3'},
        'language_info': {'name':'python', 'version':'3.11'},
    })
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            compile(cell.source, '<Pool_syn cell>', 'exec')
    nbf.validate(notebook)
    return notebook


if __name__ == '__main__':
    destination = ROOT / 'Pool_syn.ipynb'
    if destination.exists():
        raise SystemExit(f'Refusing to replace existing {destination}; preserve edits explicitly before rebuilding.')
    nbf.write(build(), destination)
    print(f'Created {destination}')
