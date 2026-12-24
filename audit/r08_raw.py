"""Raw-archive R08 verification, including a conservative row-index sensitivity analysis."""
from pathlib import Path
import hashlib,sys,csv,zipfile,json
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'real/r02/scripts'))
import task3_eval_mitbih as c
r=root/'real/r08'
archive=r/'data/uci_287_raw.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed'
assert hashlib.sha256((root/'coordination/R08.md').read_bytes()).hexdigest()=='5a5d247e8f0e9426b65c76923db4e03ad2cd675792d1f84a05ce6d13906a0138'
rows=list(csv.DictReader((r/'results/per_block_metrics.csv').open()))
reference={(int(t['subject']),int(t['start_row'])):t for t in rows}
assert len(reference)==len(rows)
blocks=[]
with zipfile.ZipFile(archive) as z:
    for subj in range(1,16):
        name,=[p for p in z.namelist() if Path(p).name==f'{subj}.csv']
        with z.open(name) as f:
            a=np.loadtxt(f,delimiter=',')
        assert np.array_equal(a[:,0],np.array([float(format(i,'.5g')) for i in range(len(a))]))
        assert np.array_equal(a[:,1:4].astype('int16'),a[:,1:4])
        for st in range(0,len(a)-4095,4096):
            x=np.ascontiguousarray(a[st:st+4096,1:4].T,dtype=np.int16)
            ref=reference.pop((subj,st))
            sizes=[]
            for group,lo,hi in [('binary',0,1),('long',20,67)]:
                for prefix,method in [('S',c.INT_M_SHARED_VAR),('J',c.INT_M_INDEP_JOINT)]:
                    blob,_=c.encode_int_block_fb(x,method,c.ENT_BITLEN_HUFF,'d1_d2',lag_min=lo,lag_max=hi,seg_len=32,dp_c=6.,dp_j=15.)
                    y=c.decode_int_block(blob)
                    assert y.dtype==x.dtype and y.shape==x.shape and y.tobytes()==x.tobytes()
                    assert len(blob)==int(ref[f'{prefix}_{group}_total_bytes'])
                    sizes.append(len(blob))
            blocks.append((subj,st,min(sizes[:2]),min(sizes)))
assert not reference
out={}
for arm,keep in [('all',blocks),('exact_index_prefix',[b for b in blocks if b[1]+4096<=100000])]:
    v=np.array([np.array([b[2:] for b in keep if b[0]==i]).sum(0) for i in range(1,16)])
    denom,best=v.sum(0)
    draws=v[np.random.default_rng(287).integers(15,size=(20000,15))].sum(1)
    ci=np.percentile(100*(1-draws[:,1]/draws[:,0]),[2.5,97.5])
    out[arm]=dict(blocks=len(keep),binary=int(denom),union=int(best),gain_pct=100*(1-best/denom),ci=ci.tolist())
assert abs(out['all']['gain_pct']-json.loads((r/'results/summary_metrics.json').read_text(encoding='utf8'))['primary_result']['overall_saving_pct'])<1e-6
print(json.dumps(out,indent=2))
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))

