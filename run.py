"""Run in a fresh extraction of the offline artifact, without network access."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json,sys,subprocess,io
root=Path(__file__).resolve().parent
if sys.version_info[:2]!=(3,14) or not __debug__:
    raise SystemExit('Use CPython 3.14 with assertions enabled')
for path,digest in json.loads((root/'checksums.json').read_text()).items():
    if sha256((root/path).read_bytes()).hexdigest()!=digest:
        raise ValueError(path)
def run(path):
    print('Running',path,flush=True)
    subprocess.run([sys.executable,'-X','utf8',path],cwd=root,check=True)
data=root/'real/data'
with ZipFile(data/'uci_har_download.zip') as z:
    raw=z.read('UCI HAR Dataset.zip')
assert sha256(raw).hexdigest()==json.loads((data/'download_record.json').read_text())['inner_zips'][0]['sha256']
with ZipFile(io.BytesIO(raw)) as z:
    for name in z.namelist():
        if name.startswith('UCI HAR Dataset/') and name.endswith('.txt'):
            z.extract(name,data/'uci_har_extracted')
for script in ['real/scripts/prepare_uci_har.py','audit/check.py','audit/replay.py','audit/ecg.py','audit/ecg_control.py','audit/r02_pairs.py','audit/r03_pairs.py','audit/r07_check.py','audit/r08_raw.py','audit/factorial.py','audit/factorial_subjects.py','audit/parquet_reads.py','audit/layout_pages.py','audit/stripes.py','audit/placement.py','audit/backend_check.py','audit/flac_blocks.py','audit/household.py','audit/power_base.py','audit/menu_bound.py','audit/menu_time.py','audit/ranges.py','audit/headers.py','audit/compact.py','audit/objectives.py','audit/positive.py','audit/noise_sweep.py','audit/gait.py','audit/holdout.py','audit/intervals.py','audit/joint.py','audit/packed.py','audit/packed_streams.py','audit/path_effects.py','real/r25/scripts/verify_r25.py','audit/single.py','audit/registration.py','audit/cross_parent.py','audit/portfolio.py','audit/windows.py']:
    run(script)
for name in ['ecg.csv','ecg_control.csv']:
    assert (root/'audit'/name).read_bytes().replace(b'\r\n',b'\n')==(root/'expected'/name).read_bytes().replace(b'\r\n',b'\n')
if '--sprintz' in sys.argv:
    scripts = root/'real/r14/scripts'
    subprocess.run(['pwsh','-NoProfile','-File',str(scripts/'build_sprintz.ps1')],cwd=root,check=True)
    run('real/r14/scripts/stage1_collect_and_run_sprintz.py')
    assert (root/'real/r14/results/per_block_master.csv').read_text() == (root/'expected/per_block_master.csv').read_text()
    run('real/r14/scripts/stage2_menu_oracle_analysis.py')
print('Offline replay passed')








