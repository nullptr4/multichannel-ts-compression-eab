"""Replay layout experiments in a new directory using only inputs in the manifest."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys
import tempfile

def inputs(manifest):
    for group in ('raw_inputs', 'frozen_settings', 'source_files_already_in_checkpoint'):
        yield from manifest[group]
    for group in ('core_deterministic', 'optional_with_timing'):
        yield from manifest['extra_relative_paths_to_package'][group]

def main():
    base = Path(__file__).resolve().parent
    manifest = json.loads((base/'layout_manifest.json').read_text(encoding='utf-8-sig'))
    dest = Path(tempfile.mkdtemp(prefix='layout-', dir=base))
    print('Fresh output directory', dest, flush=True)
    for entry in inputs(manifest):
        name = entry['path']
        output = (dest/name).resolve()
        if dest not in output.parents:
            raise ValueError(name)
        data = (base/name).read_bytes()
        if sha256(data).hexdigest().lower() != entry['sha256'].lower():
            raise ValueError('Input mismatch '+name)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
    cmd = [sys.executable, '-X', 'utf8', str(base/'regenerate_layout.py'),
           '--root', str(dest), '--checksums', str(base/'checksums.json'),
           '--ref-root', str(base), '--report-json', str(dest/'report.json')]
    if sys.argv[1:] == ['--with-timing']:
        cmd.append('--with-timing')
    elif sys.argv[1:]:
        raise SystemExit('Usage: python fresh_layout.py [--with-timing]')
    subprocess.run(cmd, cwd=dest, check=True)

if __name__ == '__main__':
    main()
