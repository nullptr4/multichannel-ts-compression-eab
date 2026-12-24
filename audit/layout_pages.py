"""Trace actual byte requests and model aligned page touches, no claims about device I/O."""
from pathlib import Path
import sys,io,csv,zipfile
import numpy as np
real=Path(__file__).resolve().parents[1]/'real'
d=real/'r10'
sys.path.insert(0,str(d/'scripts'))
from r10_container import R10Reader
class Source(io.BytesIO):
    def __init__(self,blob):
        super().__init__(blob)
        self.spans=[]
    def read(self,n=-1):
        start=self.tell()
        b=super().read(n)
        if b: self.spans.append((start,start+len(b)))
        return b
    def readinto(self,b):
        start=self.tell()
        n=super().readinto(b)
        if n:self.spans.append((start,start+n))
        return n
def pages(spans,size):
    return len({p for a,b in spans for p in range(a//size,(b-1)//size+1)})
expected={(r['layout'],r['projection']):int(r['total_logical_bytes']) for r in csv.DictReader((d/'results/trace_summary.csv').open()) if r['access_mode']=='cold_full'}
out=[]
with zipfile.ZipFile(real/'r08/data/uci_287_raw.zip') as z:
    for sid in range(1,16):
        filename,=[n for n in z.namelist() if Path(n).name==f'{sid}.csv']
        with z.open(filename) as f:
            x=np.loadtxt(f,delimiter=',',usecols=(1,2,3),dtype=np.int16).T
        x=x[:,:x.shape[1]//4096*4096]
        for layout in sorted((d/'files').iterdir()):
            if not layout.is_dir(): continue
            b=(layout/f'subj_{sid:02}.r10p').read_bytes()
            for j,p in enumerate('xyz*'):
                src=Source(b)
                reader=R10Reader(src)
                cols=[j] if j<3 else [0,1,2]
                got=reader.read(cols=cols)
                assert got.dtype==x.dtype and np.array_equal(got,x[cols])
                out.append([layout.name,sid,p,len(b),sum(t-s for s,t in src.spans),len(src.spans),*[pages(src.spans,k) for k in (512,4096,16384,65536)]])
            y=reader.read(cols=[2,0],row_range=(4050,4150))
            assert np.array_equal(y,x[[2,0],4050:4150])
assert len(out)==360
with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['layout','subject','projection','size','requested','calls','p512','p4096','p16384','p65536'])
    w.writerows(out)
tot={}
for key,ref in expected.items():
    t=np.array([a[4:] for a in out if (a[0],a[2])==key]).sum(axis=0)
    assert t[0]==ref,(key,t,ref)
    tot[key]=t
for layout in sorted({k[0] for k in tot}):
    full=tot[layout,'*']
    single=np.mean([tot[layout,c] for c in 'xyz'],axis=0)
    print(layout,full,np.round(single,2),np.round(100*(1-single/full),2))
    if layout.startswith('B_'):
        print('crossover %',np.round(100*(full-tot['A_shared_joint','*'])/np.where(full!=single,full-single,np.nan),3))
