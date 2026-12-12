"""Run matched baseline-only/combined groups and a long-mask sensitivity.

Completed 500-bootstrap/100-null full-recording evidence is reused only when
detection-file provenance still matches. No detector exports are modified.
"""

from microzone.paths import ANALYSIS_DIR, ACTIVE_OUTPUT_DIR, ARCHIVE_DIR, relocate_output_path

from microzone.paths import load_cache
from pathlib import Path
import pickle
from microzone.microzone_baseline_comparison import compare_baseline_models,strict_mask_sensitivity

ROOT=ACTIVE_OUTPUT_DIR


def main():
    bank=load_cache((ROOT/'bank_cache.pkl').open('rb'))
    behavior=load_cache((ROOT/'behavior_combined_cache.pkl').open('rb'))
    for report in behavior['reports'].values():
        for source in report['manifest']['source_NPZ']:
            stat=Path(source['path']).stat()
            if stat.st_size!=source['size'] or stat.st_mtime_ns!=source['mtime_ns']:
                raise RuntimeError('Detection export changed; rebuild primary bank before comparison: '+source['path'])
    output=ROOT/'baseline_only_comparison'
    comparison=compare_baseline_models(bank,behavior,output)
    print(comparison['membership_comparison'].round(3).to_string(index=False),flush=True)
    strict=strict_mask_sensitivity(bank,behavior,output/'long_mask_sensitivity')
    print('Long mask:',strict['status'].to_string(index=False),flush=True)


if __name__=='__main__':main()
