"""Reconcile serialized repacks and calculate exact random-alignment page costs."""
from pathlib import Path
import csv,hashlib,collections,random
root=Path(__file__).resolve().parents[1]/'real'
def rows(name):
    return csv.DictReader((root/'r11/results'/name).open())
def uniform(spans,p):
    a=sorted((s,e) for s,e in spans if e>s)
    gaps=[s-y for (_,y),(s,_) in zip(a,a[1:])]
    assert min(gaps,default=0)>=0
    return (p-1+sum(e-s for s,e in a)+sum(min(g,p-1) for g in gaps))/p
def exact(spans,p,shift=0):
    return len({k for a,b in spans if a<b for k in range((a+shift)//p,(b-1+shift)//p+1)})
rng=random.Random(287)
for _ in range(500):
    p=rng.randrange(1,64)
    points=sorted(rng.sample(range(512),rng.randrange(1,12)*2))
    spans=list(zip(points[::2],points[1::2]))
    assert uniform(spans,p)==sum(exact(spans,p,i) for i in range(p))/p
files={}
for r in rows('repack_per_subject.csv'):
    for tag,folder,suffix in [('v1','r10','r10p'),('v2','r11','r11p')]:
        sid=int(r['subject'])
        layout=r[tag+'_layout']
        b=(root/folder/'files'/layout/f'subj_{sid:02}.{suffix}').read_bytes()
        assert hashlib.sha256(b).hexdigest()==r[tag+'_file_sha256']
        files[layout,sid]=b
sections=collections.defaultdict(list)
for r in rows('slice_hash_per_block.csv'):
    for tag in ('v1','v2'):
        key=r[tag+'_layout'],int(r['subject'])
        s,e=int(r[tag+'_start']),int(r[tag+'_end'])
        assert hashlib.sha256(files[key][s:e]).hexdigest()==r['sha256']
        sections[key].append((int(r['block_idx']),r['stream'],s,e))
assert sum(map(len,sections.values()))==12012
tot=collections.defaultdict(lambda:[0,0,0])
for name,mode in [('trace_per_subject.csv','cold_full'),('trace_per_block.csv','cold_block')]:
    for r in rows(name):
        if not r['layout'].startswith('B_shared') or r['access_mode']!=mode or r['projection'] not in ('x','y','z','*'): continue
        pieces=sections[r['layout'],int(r['subject'])]
        q=r['projection']
        ranges=[(0,min(s for _,_,s,_ in pieces))]
        ranges.extend((s,e) for i,t,s,e in pieces if (mode=='cold_full' or i==int(r['block_idx'])) and (q=='*' or t in ('shared_path',f"col{'xyz'.index(q)}_res")))
        assert sum(b-a for a,b in ranges)==int(r['requested_bytes'])
        for p in (512,4096,16384,65536):
            n=exact(ranges,p)
            assert n==int(r[f'p{p}'])
            acc=tot[r['layout'],mode,'all' if q=='*' else 'one',p]
            acc[0]+=1
            acc[1]+=n
            acc[2]+=uniform(ranges,p)
assert len(tot)==32
with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['layout','range','cols','page','checks','aligned','uniform'])
    for key,(n,a,u) in sorted(tot.items()):
        factor=(15 if key[1]=='cold_full' else 1)/n
        assert n==(15 if key[1]=='cold_full' else 462)*(3 if key[2]=='one' else 1)
        w.writerow([*key,n,a*factor,u*factor])
        if key[-1]==4096:print(*key,n,round(a*factor,3),round(u*factor,3))
print('6006 matching slices, 500 exhaustive small tests,',sum(v[0] for v in tot.values()),'page counts verified')
