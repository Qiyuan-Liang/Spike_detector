# Microzone analysis

## Slide-readable figures (V1.0.18 / explore V1.0.16)

Both notebooks own a display-only `MICROZONE_PLOT_FORMAT` dictionary. Titles are
20 pt, panel headings 18 pt, axis labels 16 pt, and annotations/legends 13 pt.
All spatial ROI markers have the same 260-pt² area; marker size does not represent
Vm strength. Raw coordinates, equal XY scaling and scientific results are unchanged.
Separate CS/Vm matrix and spatial panels are exported to `slide_panels/` so they
can be placed on slides without shrinking a full audit grid. Export PNG at 300 dpi
and editable-text SVG. The shared syn/GUI styles are not changed.

`python -m microzone.scripts.refresh_presentation` rebuilds presentation figures
from preserved fitted caches and response tables only, checks input hashes, and
updates notebook previews. Its gallery is `outputs/presentation_20261211/index.html`.
Historical automatic-K maps and fixed-two behavioral comparisons retain separate
provenance and are never silently refitted with current edited K controls.

The two user-facing notebooks stay in `Analysis/`:

- `microzone.ipynb`: one recording, with the complete CS/Vm matrix, diagnostic
  and spatial visualizations.
- `explore_microzone.ipynb`: recording-bank experiments, method comparisons,
  behavioral checks, saved-report links and optional automated tests. Scientific
  inputs and settings remain in these notebooks, not a separate YAML bank.

All microzone-specific Python and generated results are contained here:

```text
microzone/
  *.py                    reusable microzone algorithms and notebook utilities
  tools/                  historical benchmark/search implementations
  scripts/                recovery, figure-refresh and notebook-building helpers
  tests/                  automated scientific/plotting/organization tests
  outputs/
    microzone_pooled_20261124_output/   preserved current bank and reports
    archive/                          earlier exploratory/validation runs
  MICROZONE_CHANGELOG.md
  layout_migration_20261203.json
```

The cleanup does not delete or refit results. All 5,524 moved output files were
SHA256-checked byte-for-byte. The pre-move source snapshot is in
`Backup/microzone_versions/layout_20261203_before/`. Detector and independent
microzone version histories remain outside this output archive and are unchanged.
External recording folders and their own `microzone_output` directories are not moved.

Canonical imports use `microzone`, for example:

```python
from microzone import run_microzone_analysis, plot_spatial_overlay
from microzone.notebook_config import notebook_settings
from microzone.paths import ACTIVE_OUTPUT_DIR, load_cache
```

For historical caches use `load_cache(path)`: it recognizes former module names
and relocates output metadata **in memory**, without changing arrays, tables,
source-recording paths or cache files. The narrow compatibility bridge also
supports former `spike_analysis.microzone*`, `spike_analysis.cs_parallel`,
`spike_analysis.mz_refinement`, `spike_analysis.notebook_config` imports and old
`microzone_tools` pickle references after importing this package or spike_analysis.
Shared filtering/loading/plot utilities remain in `spike_analysis`; syn need not
load the microzone fitting engine merely to import those shared utilities.

Run tests using the optional cell at the end of `explore_microzone.ipynb`, or:

```sh
PYTHONPATH=Analysis python -m pytest -q Analysis/microzone/tests
```

Older helper scripts are retained for reproducibility, not separate settings
sources. Invoke them as modules, e.g. `PYTHONPATH=Analysis python -m
microzone.scripts.run_microzone_auto_k`. Historical YAML-driven benchmark helpers
under `tools/` are not the current entry point; use the notebook-owned grids.
