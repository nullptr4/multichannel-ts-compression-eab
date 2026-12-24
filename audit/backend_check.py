"""Validate the backend comparison from accounting components, including fallbacks."""
from pathlib import Path
import csv,collections
base=Path(__file__).resolve().parents[1]
d=base/'real/r12/results'
def read(p):
    return list(csv.DictReader(p.open()))
def key(r):
    return r['dataset'],int(r['subject']),int(r['block'])
gold={(*key(r),int(r['interval'])):r for r in read(base/'audit/factorial.csv')}
totals=collections.defaultdict(int)
seen=set()
for r in read(d/'rice_per_block.csv'):
    cell=(*key(r),int(r['interval']))
    choice=r['cand_set']
    assert (cell,choice) not in seen
    seen.add((cell,choice))
    assert int(gold[cell][choice])==int(r['r02_post_fb_bytes'])
    for prefix in ['rice_r02path_warm_', 'rice_r02path_nowarm_']:
        def v(name):return int(r[prefix+name])
        c=int(r['C'])
        bits=sum(v('pre_fb_'+k+'_bits') for k in ['unary','rem','pad'])
        assert 0<=v('pre_fb_pad_bits')<8 and bits==8*v('pre_fb_bs_bytes')
        assert v('pre_fb_k_bytes')==8*c
        assert v('pre_fb_side_bytes')==int(r['r02_pre_fb_side_bytes'])
        header=18+2+(2*c if prefix=='rice_r02path_warm_' else 0)
        pre=header+8*c+bits//8+v('pre_fb_side_bytes')
        assert pre==v('pre_fb_bytes')
        n=1+min(pre,v('d1_bytes'),v('d2_bytes'))
        assert n==v('post_fb_bytes')
        totals[cell[0],prefix,choice,cell[-1]]+=n
assert len(seen)==3348
for ds in ['ECG','chest']:
    for p in ['rice_r02path_warm_', 'rice_r02path_nowarm_']:
        a=[[totals[ds,p,k,i] for k in ['binary','expanded']] for i in [4096,128,32]]
        print(ds,p,a,'interaction',a[2][0]-a[2][1]-a[0][0]+a[0][1])
    for encoder in ['sf_default_L5','sf_max_L8']:
        for scope in ['subject','block']:
            rows=[r for r in read(d/f'flac_per_{scope}.csv') if r['dataset']==ds and r['encoder']==encoder]
            assert len(rows)=={'ECG':{'subject':3,'block':96},'chest':{'subject':15,'block':462}}[ds][scope]
            for r in rows:
                assert int(r['total_bytes'])==int(r['header_bytes'])+int(r['frame_bytes'])
            print(ds,encoder,scope,sum(int(r['total_bytes']) for r in rows))
