"""Verify one independent full middle-stage regeneration against an intact extraction."""
import json
from pathlib import Path
import subprocess
import sys

def check(data):
    counts=data['counts']
    if (counts['total_declared']!=42 or counts['present']!=42 or counts['missing']
            or counts['total_failures'] or not data['all_negative_network_tests_blocked']
            or counts['deterministic_exact']+counts['timing_stripped_exact']+counts['timing_schema_ok']!=42):
        raise ValueError(counts)
    print('All 42 outputs verified',counts)

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    run=Path(sys.argv[1]).resolve()
    if not (run/'r28_stage_state.json').is_file():
        raise ValueError('Expected a regenerated r28-run-* directory')
    out=run/'independent_checks'
    subprocess.run([sys.executable,'-X','utf8',str(here/'verify_r28_audit.py'),
                    '--run-dir',str(run),'--ref-root',str(here),
                    '--manifest',str(here/'r12_r15_manifest.json'),
                    '--checksums',str(here/'checksums.json'),'--out-dir',str(out)],
                   cwd=here,check=True)
    check(json.loads((out/'r28_deep_audit.json').read_text(encoding='utf8')))
