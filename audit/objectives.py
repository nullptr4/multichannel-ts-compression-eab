"""Separate fallback, coding objective and alternate encodings."""
from menu_bound import rows,key
from collections import defaultdict

f={key(r):int(r['total_bytes']) for r in rows('r12/results/flac_per_block.csv') if r['encoder']=='sf_max_L8'}
work=defaultdict(dict)
for r in rows('r12/results/rice_per_block.csv'):
    work[key(r)][int(r['interval']),r['cand_set']]=r
assert len(work)==len(f)==558
print('ds,method,pre4096,pre32,post4096,post32,optional,with_flac,wins,local_menu_bytes')
for ds in ['ECG','chest']:
    for method in ['r02','rice_r02path_warm','rice_ca1_local','rice_ca2_partk_cd']:
        delta=[0]*4
        optional=external=wins=total=0
        for k,rec in work.items():
            if k[0]!=ds: continue
            for i,(stage,t) in enumerate([('pre',4096),('pre',32),('post',4096),('post',32)]):
                x,y=[rec[t,c] for c in ('binary','expanded')]
                col=f'{method}_{stage}_fb_bytes'
                delta[i]+=int(x[col])-int(y[col])
            a,b=[min(int(r[col]),int(r['r02_post_fb_bytes'])) for r in (x,y)]
            optional+=max(0,a-b)
            gain=max(0,min(a,f[k])-b)
            total+=1+min(a,f[k])
            external+=gain
            wins+=gain>0
        print(ds,method,*delta,optional,external,wins,total,sep=',')
