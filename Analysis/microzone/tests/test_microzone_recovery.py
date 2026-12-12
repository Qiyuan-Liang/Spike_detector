"""Ensure the recovered notebook delegates to the surviving scientific workflow."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_recovered_notebook_uses_shared_workflow_and_retains_primary_and_addon_plots():
    nb = json.loads((ROOT / "microzone.ipynb").read_text())
    assert nb["metadata"]["spike_analysis"]["microzone_version"] == "1.0.18"
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    assert code.count("RESULT = run_microzone_analysis(SETTINGS)") == 1
    for name in ("plot_selected_matrices", "plot_clustering_matrices", "plot_cluster_diagnostics",
                 "plot_cluster_feature_space", "plot_spatial_clusters", "plot_spatial_overlay"):
        assert name in code
    assert "cluster_ordered=True" in code
    assert "RESULT['coordinates'] is None" in code
    assert "MICROZONE_SETTINGS" in code
    assert "def run_microzone_analysis" not in code
    assert "/Volumes/" in code
    assert 'plot_cs_parallel' not in code
    assert any('baseline-only option' in ''.join(c['source']) for c in nb['cells'] if c['cell_type']=='markdown')


def test_recovered_documentation_describes_both_estimators_and_independent_puff_check():
    nb = json.loads((ROOT / "microzone.ipynb").read_text())
    text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    for phrase in ("Ward", "spectral", "diagnostic affinity embeddings", "explore_microzone.ipynb"):
        assert phrase in text
    assert "For either signal, the combined matrix" not in text
