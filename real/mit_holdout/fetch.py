from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
from time import sleep
base=Path(__file__).resolve().parent
source=base.parent/'r02/data/mitdb'
hashes={line.split()[1]:line.split()[0] for line in (source/'SHA256SUMS.txt').read_text().splitlines() if line.strip()}
ids=sorted(set((source/'RECORDS').read_text().split())-set('100 101 102 200 203 205 202'.split()))
assert len(ids)==41
def get(name):
    for folder in (base,source):
        if (folder/name).is_file():
            b=(folder/name).read_bytes()
            if sha256(b).hexdigest()==hashes[name]:
                if folder!=base: (base/name).write_bytes(b)
                return True
    for i in range(3):
        try:
            with urlopen('https://physionet.org/files/mitdb/1.0.0/'+name,timeout=45) as f:
                b=f.read()
            assert sha256(b).hexdigest()==hashes[name]
            (base/name).write_bytes(b)
            print(name,len(b),flush=True)
            return True
        except Exception as ex:
            print(name,repr(ex),flush=True)
            sleep(2**i)
    return False
with ThreadPoolExecutor(max_workers=2) as pool:
    ok=list(pool.map(get,[f'{rec}.{ext}' for rec in ids for ext in ('dat','hea')]))
assert len(ok)==82 and all(ok)
(base/'READY').write_text('\n'.join(ids)+'\n')
