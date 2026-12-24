"""Range reads across consecutive chest blocks, with an independent overlap-count check."""
import csv,struct
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import numpy as np
root=Path(__file__).resolve().parents[1]/'real'

def inputs():
    groups=defaultdict(list)
    with (root/'r22/results/r22_chest_per_block_all10.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['seg_len']=='32':
                g=groups[int(r['unit_id'])]
                assert int(r['start_sample'])==4096*len(g)
                g.append(int(r['block_global_idx']))
    assert len(groups)==15 and sorted(sum(groups.values(),[]))==list(range(462))
    assert all(np.all(np.diff(v)==1) for v in groups.values())
    with (root/'r16/results/per_subblock_audit.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['dataset']=='chest':
                assert groups[int(r['subject'])][int(r['parent_block'])]==int(r['parent_idx'])
    return groups

def regions(cost):
    for t,(a,b) in cost.items():
        lo,hi=Fraction(0),Fraction(1)
        for u,(c,d) in cost.items():
            slope=(b-a)-(d-c)
            if slope>0: hi=min(hi,(c-a)/slope)
            elif slope<0: lo=max(lo,(c-a)/slope)
            elif a>c: hi=-1
        if lo<hi: yield t,round(float(lo),7),round(float(hi),7)

def main():
    groups=inputs()
    print('strategy,T,rows,starts,cross_parent,aligned_bytes,uniform_bytes,uniform_4KiB_pages,uniform_16KiB_pages')
    for mode in ['a','b']:
        cost={}
        for t in [4096,2048,1024,512]:
            blob=(root/f'r16/files/chest_T{t}_strategy_{mode}.r16c').read_bytes()
            n=462*(4096//t)
            off=np.frombuffer(blob,dtype='<i8',count=n+1,offset=64)
            assert off[0]==72+8*n and off[-1]==len(blob) and np.all(np.diff(off)>0)
            for q in [32,4096]:
                total=ways=cross=aligned=n_aligned=0
                pages={4096:0,16384:0}
                for blocks in groups.values():
                    N=len(blocks)*4096
                    first=blocks[0]*4096//t
                    x=off[first:first+N//t+1]
                    starts=np.arange(N-q+1,dtype=np.int64)
                    begin=x[starts//t]
                    end=x[(starts+q-1)//t+1]
                    sizes=end-begin
                    z=np.arange(0,N,t)
                    weights=np.minimum(z+t,N-q+1)-np.maximum(0,z-q+1)
                    assert np.dot(weights,np.diff(x))==sizes.sum()
                    total+=int(sizes.sum())
                    ways+=len(starts)
                    split=starts//4096!=(starts+q-1)//4096
                    cross+=int(split.sum())
                    aligned+=int(sizes[~split].sum())
                    n_aligned+=int((~split).sum())
                    for page in pages:
                        pages[page]+=int(((end-1)//page-begin//page+1).sum())
                assert ways==462*4096-15*(q-1) and cross==447*(q-1)
                cost[t,q]=Fraction(aligned,n_aligned),Fraction(total,ways)
                print(mode,t,q,ways,cross,round(aligned/n_aligned,3),round(total/ways,3),
                      *(round(x/ways,5) for x in pages.values()),sep=',')
        print('# mixture of aligned and uniform 4096-row reads',mode,list(regions({t:v for (t,q),v in cost.items() if q==4096})))
        print('# uniform long and short reads',mode,list(regions({t:(cost[t,4096][1],v[1]) for (t,q),v in cost.items() if q==32})))
if __name__=='__main__':
    main()
