from pathlib import Path
import csv,json,numpy as np
root=Path(__file__).resolve().parents[1]/'real/r02/results'
rows=list(csv.DictReader((root/'task2_per_subject_dev.csv').open()))
bench=json.loads((root/'task2_separation_results.json').read_text())['cpu_benchmarks']
for scope in ['ALL','WALKING','PERIODIC']:
    sub=[r for r in rows if r['scope']==scope]
    assert len(sub)==len(set(r['subject'] for r in sub))==21
    indices=np.random.default_rng(1224).integers(0,21,(20000,21))
    def size(name):
        a=np.array([int(r[name+'_bytes']) for r in sub])
        if scope=='ALL' and name in bench: assert a.sum()==bench[name]['total_bytes']
        return a
    for name,ref in [('M4_S8_fbAdj_bl_huff','adj_bl_huff'),('M4_S8_fbAdj_bl_huff','M3j_S8_fbAdj_bl_huff'),('M4_S8_fbAdj_bs_zstd','raw_bs_zstd')]:
        x,y=size(name),size(ref)
        pct=lambda u,v:100*(1-u.sum(axis=-1)/v.sum(axis=-1))
        print(scope,name,'vs',ref,'wins',int((x<y).sum()),'saving %',round(pct(x,y),4),'subject bootstrap 95%',np.round(np.quantile(pct(x[indices],y[indices]),[.025,.975]),4))
for k,b in bench.items():
    print(k,b['total_bytes'],b['encode_sec_median'],b['decode_readback_sec_median'])
