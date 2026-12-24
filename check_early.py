"""Fail on absent outputs, incomplete groups, or changed stable values in a full early replay."""
import json
from pathlib import Path
import sys

def check(r):
    failures=[]
    if r['remaining_groups']:
        failures.append(str(r['remaining_groups']))
    v=r['verification']
    if v['deterministic_total_in_manifest']!=v['deterministic_exact_match'] or v['deterministic_mismatch']:
        failures.append('deterministic outputs')
    for row in v['timing_bearing_details']:
        if not row.get('stable_check',{}).get('stable_exact_match'):
            failures.append(row['path'])
    for row in v['audit_expected_csv_details']:
        if not row.get('lf_normalized_exact_match'):
            failures.append(row['generated'])
    if len(v['timing_bearing_details'])!=9 or len(v['audit_expected_csv_details'])!=2 or v['deterministic_total_in_manifest']!=17:
        failures.append('incomplete comparison set')
    if failures:
        raise ValueError(failures)
    print('Early replay verified: 17 deterministic files, 9 stable comparisons, 2 audit tables.')

if __name__=='__main__':
    check(json.loads(Path(sys.argv[1]).read_text(encoding='utf8')))
