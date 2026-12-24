"""Counterfactual stripe layouts. All lengths from B. No new stream encoding."""
from pathlib import Path
import csv,numpy as np
root=Path(__file__).resolve().parents[1]
blocks=list(csv.DictReader((root/'real/r10/results/per_block_bytes.csv').open()))
trace=list(csv.DictReader((root/'audit/layout_pages.csv').open()))
def covered(spans,page):
    return len({k for a,b in spans if b>a for k in range(a//page,1+(b-1)//page)})
results=[]
for sid in range(1,16):
    rows=sorted([r for r in blocks if r['layout']=='B_shared_split' and int(r['subject'])==sid],key=lambda r:int(r['block_idx']))
    n=len(rows)
    assert list(range(n))==[int(r['block_idx']) for r in rows]
    prefix=int(rows[0]['block_offset'])
    origin=[r for r in trace if r['layout']=='B_shared_split' and int(r['subject'])==sid]
    for width in [1,2,4,8,16,32,64]:
        offset=prefix
        ranges={}
        for start in range(0,n,width):
            for col,field in enumerate(['path_bytes']+[f'col{i}_res_bytes' for i in range(3)]):
                for idx in range(start,min(n,start+width)):
                    end=offset+int(rows[idx][field])
                    ranges[idx,col]=(offset,end)
                    offset=end
        assert offset==int(origin[0]['size'])
        for page in [512,4096,16384,65536]:
            def query(indices,cols):
                return covered([(0,prefix)]+[ranges[i,j] for i in indices for j in [0,*cols]],page)
            projected=[query(range(n),[j]) for j in (1,2,3)]
            if width==1:
                assert projected==[int(next(t for t in origin if t['projection']==k)[f'p{page}']) for k in 'xyz']
            results.append([sid,width,page,n,query(range(n),[1,2,3]),sum(projected)/3,
                            sum(query([i],[1,2,3]) for i in range(n)),
                            sum(query([i],[j]) for i in range(n) for j in (1,2,3))/3])
with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['subject','stripe','page','blocks','full','avg_col','sum_oneblock','sum_oneblock_avg_col'])
    w.writerows(results)
a=np.array(results)
for page in [4096,16384]:
    print('page stripe full one_col one_block one_block_col')
    for width in [1,2,4,8,16,32,64]:
        r=a[(a[:,1]==width)&(a[:,2]==page)].sum(axis=0)
        print(page,width,int(r[4]),round(r[5],2),round(r[6]/r[3],3),round(r[7]/r[3],3))
