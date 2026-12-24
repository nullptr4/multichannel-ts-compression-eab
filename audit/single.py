"""Reprice every constant predictor via histograms and Huffman merge costs.
Reuse R26 input loaders only. No path search, residual encoder, or decoder calls.
"""
import csv, sys, hashlib, os
os.environ["NUMBA_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np
from numba import njit

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'real/r26/scripts'))
import run_r26_exhaustive as src

# Number of bits after signed 16-bit wrap and ZigZag mapping.
width=np.array([(2*v if v<32768 else 2*(65536-v)-1).bit_length()
                for v in range(65536)],dtype=np.uint8)

@njit
def price(x, lag):
    n,t=x.shape
    counts=np.zeros(17,np.int64)
    for c in range(n):
        for j in range(t):
            y=0
            if j:
                if lag==0 and j>1:
                    y=2*int(x[c,j-1])-int(x[c,j-2])
                elif lag>0 and j>=lag:
                    y=int(x[c,j-lag])
                else:
                    y=int(x[c,j-1])
            counts[width[(int(x[c,j])-y)&65535]]+=1
    payload=0
    for i in range(2,17):
        payload+=(i-1)*counts[i]
    active=counts[counts>0]
    k=len(active)
    bits=0
    for left in range(k,1,-1):
        for end in (left-1,left-2):
            m=np.argmin(active[:end+1])
            active[end],active[m]=active[m],active[end]
        active[left-2]+=active[left-1]
        bits+=active[left-2]
    table=2 if k==1 else min(1+n*t,2+2*k+(bits+7)//8)
    return 4+table+(payload+7)//8

@njit
def sweep(x,lo,hi):
    return np.array([price(x,lag) for lag in range(lo,hi+1)])

def check(ds,load,n,lo,hi):
    entries=load()[0]
    with (root/f'real/r26/results/r26_{ds}_per_block.csv').open(encoding='utf-8-sig',newline='') as f:
        data={int(r['block_global_idx']):r for r in csv.DictReader(f)}
    assert len(entries)==len(data)==n
    gaps=[]
    for i,item in enumerate(entries):
        r=data[i]
        x=item['x']
        assert hashlib.sha256(x.tobytes()).hexdigest()==r['raw_sha256'] and int(r['bit_exact_ok'])==1
        d1,d2=price(x,1),price(x,0)
        assert (d1,d2)==(int(r['local_d1_res_bytes']),int(r['local_d2_res_bytes']))
        best=min(d1,d2)
        costs=sweep(x,lo,hi)
        assert costs.min()==int(r['exact_best_long_res_bytes'])
        assert costs[int(r['exact_best_long_lag'])-lo]==costs.min()
        assert (costs<best).sum()==int(r['n_long_cands_beating_local_res'])
        assert (costs==best).sum()==int(r['n_long_cands_tying_local_res'])
        assert int(r['opt_zero_id_total_bytes'])==19+min(best,costs.min())
        gaps.append(costs.min()-best)
    print(ds,n,n*(hi-lo+1),min(gaps),sum(g<0 for g in gaps),sum(max(0,-g) for g in gaps),flush=True)

if __name__=='__main__':
    print('dataset blocks long_candidates min_gap winning_blocks optional_bytes')
    check('ecg3',src.load_ecg3_orig,96,140,460)
    check('chest',src.load_chest_uci287,462,20,67)
    check('ecg41',src.load_ecg41_holdout,1312,140,460)

