"""Audit file selection and reconstruct raw forces before verifying menu files."""
from pathlib import Path
from decimal import Decimal, InvalidOperation
from collections import defaultdict
from hashlib import sha256
import csv, struct, sys
import numpy as np
from compact import decode

base=Path(__file__).resolve().parents[1]/'real/r20'
raw=base/'data/raw'

def chunks(lines,scale):
    previous=None
    buffer=[]
    for i,line in enumerate(lines):
        fields=line.split()
        try:
            t,l,r=(Decimal(fields[k]) for k in (0,17,18))
            if len(fields)!=19 or not all(z.is_finite() for z in (t,l,r)):
                raise ValueError()
        except (InvalidOperation,ValueError,IndexError):
            previous=None
            buffer=[]
            continue
        if previous is None or not Decimal('.009')<=t-previous<=Decimal('.011'):
            buffer=[]
        previous=t
        pair=(l*100/scale,r*100/scale)
        assert all(v*scale==src*100 for v,src in zip(pair,(l,r)))
        assert all(v==int(v) and -32768<=v<=32767 for v in pair)
        buffer.append(tuple(map(int,pair)))
        if len(buffer)==4096:
            yield i-4095,np.array(buffer,dtype='<i2').T.copy()
            buffer=[]

def rebuild():
    data=np.load(base/'data/blocks_int16.npz')
    scale=int(data['quantum_num'])
    assert scale==11 and int(data['quantum_den'])==100
    with (base/'data/blocks_index.csv').open(encoding='utf-8-sig') as f:
        idx=list(csv.DictReader(f))
    expected={ (r['subject_id'],int(r['start_row_0based'])):i for i,r in enumerate(idx) }
    assert len(expected)==len(idx)==len(data['X'])
    files=sorted(p for p in raw.glob('*_01.txt') if p.name[:2] in ('Ga','Ju','Si'))
    assert files
    seen=set()
    official={line.split()[1]:line.split()[0] for line in (raw/'SHA256SUMS.txt').read_text().splitlines() if line.strip()}
    assert {p.name for p in files}=={k for k in official if k.endswith('_01.txt') and k[:2] in ('Ga','Ju','Si')}
    hashes=set()
    for p in files:
        h=sha256(p.read_bytes()).hexdigest()
        assert h==official[p.name]
        if h in hashes:
            continue
        hashes.add(h)
        sid=p.stem[:-3]
        for start,x in chunks(p.read_text(encoding='utf-8-sig').splitlines(),scale):
            i=expected[sid,start]
            assert i not in seen and sha256(x.tobytes()).hexdigest()==idx[i]['block_sha256']
            assert np.array_equal(x,data['X'][i])
            seen.add(i)
    assert len(seen)==len(idx)
    assert len(hashes)==len(files)-1
    print('files,retained_ids,blocks,quantum_hundredths,distinct_blocks')
    print(len(files),len(set(data['subject_id'])),len(seen),scale,len(set(r['block_sha256'] for r in idx)),sep=',')
    return data['X'],data['subject_id']

def estimate(a,b,ids):
    sums=defaultdict(lambda:np.zeros(2,dtype=np.int64))
    for u,v,s in zip(a,b,ids,strict=True):
        sums[s]+=[u+8,u-v]
    arr=np.stack([sums[k] for k in sorted(sums)])
    n=len(arr)
    sample=np.random.default_rng(20261224).integers(n,size=(20000,n))
    cost,gain=arr[sample].sum(axis=1).T
    lo,hi=np.percentile(100*gain/(158+cost),[2.5,97.5])
    length=158+int(arr[:,0].sum())
    saved=int(arr[:,1].sum())
    return n,length,saved,100*saved/length,lo,hi,int((arr[:,1]>0).sum())

def verify():
    x,ids=rebuild()
    if '--raw' in sys.argv:
        return
    print('target,source,n,file_A,saved,pct,lo,hi,ids_winning')
    with (base/'results/r20_t4096_per_block.csv').open(encoding='utf-8-sig') as f:
        bills=list(csv.DictReader(f))
    assert len(bills)==len(x)
    assert [sum(int(r[k]) for r in bills) for k in ('huff_bin_4096_post_bytes','huff_bin_32_post_bytes','huff_exp_32_post_bytes')]==[2448839,2448541,2448500]
    for mode in ('','ca2_'):
        lens=[]
        for menu in 'ab':
            data=(base/'files'/f'gait_all_T4096_f1_s1_{mode}strategy_{menu}.r18c').read_bytes()
            off=struct.unpack_from(f'<{len(x)+1}Q',data,150)
            assert off[0]==158+8*len(x) and off[-1]==len(data)
            for i,(l,h) in enumerate(zip(off,off[1:])):
                y=decode(data[l:h],data[96:138],data[138:150])
                assert y.dtype==x.dtype and np.array_equal(y,x[i])
                assert h-l==int(bills[i][f'f1_s1_{mode}{menu}_bytes'])
            lens.append(np.diff(np.array(off,dtype=np.int64)))
        a,b=lens
        assert np.all(a>=b)
        for src in ('','Ga','Ju','Si'):
            mask=np.array([s.startswith(src) for s in ids])
            if mask.any():
                print(mode or 'width',src or 'all',*estimate(a[mask],b[mask],ids[mask]),sep=',')

if __name__=='__main__':
    verify()
