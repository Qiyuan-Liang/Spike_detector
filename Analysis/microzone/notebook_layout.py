"""Keep notebook rebuilds and exploration maintenance in the consolidated layout."""
import re

MAINTENANCE=[('markdown','''## Project organization, saved reports and tests

All microzone Python code now lives under `Analysis/microzone/`:
the package contains reusable algorithms, `tools/` contains historical benchmark
helpers, `scripts/` contains recovery/refresh utilities, and `tests/` contains
automated checks. This notebook is the entry point for method experiments and
bank summaries; `microzone.ipynb` remains the one-recording visualization entry point.

Outputs belong to `microzone/outputs/`. The preserved current bank is
`microzone/outputs/microzone_pooled_20261124_output/`; older tests and exploratory
runs are retained in `microzone/outputs/archive/`, not deleted. Historical figures
retain their original methods and settings; moving them does not recalculate fits.

The optional cell below runs only the automated tests and lists saved reports.
It does not detect spikes, fit clusters, change settings or rerun the bank.
'''),('code','''from microzone.paths import PACKAGE_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR
from IPython.display import FileLink, display

RUN_MICROZONE_TESTS = False  # Set True to run the relocated test suite.
if RUN_MICROZONE_TESTS:
    import os, subprocess, sys
    test_env = dict(os.environ)
    test_env['PYTHONPATH'] = str(ANALYSIS_DIR) + os.pathsep + test_env.get('PYTHONPATH', '')
    test_env['PYTHONDONTWRITEBYTECODE'] = '1'
    subprocess.run([sys.executable, '-m', 'pytest', '-q', str(PACKAGE_DIR / 'tests')],
                   cwd=ANALYSIS_DIR.parent, env=test_env, check=True)

print('Microzone code/tests/helpers:', PACKAGE_DIR)
print('Current bank outputs:', ACTIVE_OUTPUT_DIR)
print('Preserved historical outputs:', ARCHIVE_DIR)
for report in [ACTIVE_OUTPUT_DIR / 'automatic_K_fullrange_20261125/automatic_K_report.html',
               ACTIVE_OUTPUT_DIR / 'per_experiment_day/index.html']:
    if report.is_file():
        display(FileLink(str(report)))
''')]

SLIDE_NOTE='''## PowerPoint-readable plotting

`MICROZONE_PLOT_FORMAT` controls display only: larger titles, labels, ticks and
annotations. All ROI circles have identical area; circle size no longer encodes
Vm strength. Coordinates, cluster membership, matrices and statistics are unchanged.
Crowded labels in diagnostic feature projections use small text offsets and fine
leaders; neuron markers and raw-XY spatial positions are never moved.
Use the separately exported CS/Vm panels instead of shrinking a dense multi-panel
figure into a narrow slide column. PNGs use 300 dpi; SVG text remains editable.
Historical figure refreshes reuse their original fits, not current edited K settings.
'''

SLIDE_EXPORT=[('markdown','''## Separate panels for slides — no additional fitting

Export the already computed matrices and equal-size spatial maps as separate
PNG/SVG panels. These exports do not rerun detection, nulls, clustering or tests.
'''),('code','''from microzone.slide_panels import export_slide_panels
EXPORT_SLIDE_PANELS = True
if EXPORT_SLIDE_PANELS:
    SLIDE_PANEL_PATHS = export_slide_panels(RESULT)
    print('Separate slide panels:', RESULT['output_dir'] / 'slide_panels')
''')]


def update(cells,explore=False):
    result=[]
    for kind,source in cells:
        if kind=='markdown' and source.startswith('## PowerPoint-readable plotting'):
            source=SLIDE_NOTE
        if kind=='markdown' and source.startswith('# '):
            source=re.sub(r'V1\.0\.\d+','V1.0.16' if explore else 'V1.0.18',source,count=1)
        source=source.replace("OUTPUT_DIR = ANALYSIS_DIR / 'microzone_pooled_20261124_output'",'OUTPUT_DIR = ACTIVE_OUTPUT_DIR')
        source=source.replace('from spike_analysis import (apply_plot_style, plot_selected_matrices,',
            'from spike_analysis import apply_plot_style\nfrom microzone import (plot_selected_matrices,')
        source=source.replace('from spike_analysis import plot_cluster_count_selection',
            'from microzone import plot_cluster_count_selection')
        if kind=='code' and 'from microzone.notebook_config import notebook_settings' in source:
            if 'from microzone.paths import PACKAGE_DIR, ACTIVE_OUTPUT_DIR, load_cache' not in source:
                source=source.replace('from microzone.notebook_config import notebook_settings',
                    'from microzone.notebook_config import notebook_settings\nfrom microzone.paths import PACKAGE_DIR, ACTIVE_OUTPUT_DIR, load_cache')
            source=source.replace("('spike_analysis','microzone.tools')","('spike_analysis','microzone','microzone_tools')")
            if 'MICROZONE_PLOT_FORMAT =' not in source:
                source+='''\n# Display only: independent of data, QC, filtering and clustering settings.
from microzone.slide_style import configure_plot_format
MICROZONE_PLOT_FORMAT = {'title_pt': 20, 'panel_title_pt': 18, 'label_pt': 16,
    'tick_pt': 13, 'annotation_pt': 13, 'legend_pt': 13, 'legend_title_pt': 15,
    'roi_pt': 11, 'matrix_tick_pt': 11, 'matrix_value_pt': 10,
    'caption_pt': 11, 'node_area_pt2': 260, 'dpi': 300}
configure_plot_format(MICROZONE_PLOT_FORMAT)
'''
        result.append((kind,source))
    if explore and not any(source.startswith('## Project organization, saved reports and tests') for _,source in result):
        result.extend(MAINTENANCE)
    if not any(source.startswith('## PowerPoint-readable plotting') for _,source in result):
        result.insert(2,('markdown',SLIDE_NOTE))
    if not any(source.startswith('## Separate panels for slides') for _,source in result):
        export=list(SLIDE_EXPORT)
        if explore:
            export[1]=('code', '''from microzone.slide_panels import export_slide_panels
EXPORT_SLIDE_PANELS = True
if EXPORT_SLIDE_PANELS:
    for name, fitted in BANK['results'].items():
        export_slide_panels(fitted)
    print('Separate slide panels exported within each fitted recording folder.')
''')
        result.extend(export)
    return result
