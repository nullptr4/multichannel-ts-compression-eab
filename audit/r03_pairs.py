"""Independent paired analysis of the permutation controls. Subjects are the resampling unit."""
from pathlib import Path
import csv,json
import numpy as np
d=Path(__file__).resolve().parents[1]/'real/r03/results'
seg=json.loads((d/'permutation_schedule.json').read_text())['segments']
assert len(seg)==91
for s in seg.values():
    assert len(s['latin_blocks'])==2
    for block in s['latin_blocks']:
        assert len(set(map(tuple,block)))==6
        for perm in block:
            assert sorted(perm)==list(range(s['M_cycles']))
rows=list(csv.DictReader((d/'stage2_core_per_subject_per_seed.csv').open()))
subjects=sorted({int(r['subject']) for r in rows})
assert len(subjects)==21
values=[]
for i in subjects:
    rr=[r for r in rows if int(r['subject'])==i]
    assert sorted(int(r['seed_idx']) for r in rr)==list(range(12))
    n=sum(6*s['T'] for s in seg.values() if s['subject']==i)
    assert all(int(r['n_vals'])==n for r in rr)
    def bits(method,arm): return 8*sum(int(r[f'{method}_{arm}_bytes']) for r in rr)
    a,b=[bits('M4',arm)-bits('M3j',arm) for arm in ('common','indep')]
    values.append([12*n,a,b,b-a,bits('M1','indep')-bits('M1','common')])
v=np.array(values)
def rates(z):
    t=z.sum(axis=-2)
    return t[...,1:]/t[...,0:1]
print('common gap, separate gap, change, adjacent change (bits/value)')
print(rates(v))
print('positive changes',sum(v[:,3]>0),'of',len(v))
sample=np.random.default_rng(124).integers(0,len(v),(20000,len(v)))
print('subject bootstrap 95%',np.quantile(rates(v[sample]),[.025,.975],axis=0))
for f in sorted(d.glob('stage3*per_subject.csv')):
    z=list(csv.DictReader(f.open()))
    print(f.name,np.mean([float(r['delta_gap_indep_minus_common_bpv']) for r in z]))
