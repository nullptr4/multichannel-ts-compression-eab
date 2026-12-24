"""Recompute menu lengths and wall-time statistics directly from trials."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv
import sys

base = Path(__file__).resolve().parents[1] / 'real/r15'
sys.path.insert(0, str(base/'scripts'))
import r15_codecs as c

def rows(name):
    with (base/'results'/name).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def key(r):
    return r['dataset'], int(r['subject']), int(r['block'])

def main():
    bills = {key(r):r for r in rows('per_block_billing.csv')}
    assert len(bills)==558
    checks = set()
    for item in c.load_r12_workload():
        k = key(item)
        assert k not in checks
        checks.add(k)
        bill = bills[k]
        x,sr,lags = (item[i] for i in ('x','sr','cand_exp'))
        a = c.encode_strategy_a(x,sr)
        b = c.encode_strategy_b(x,sr,lags)
        pool = c.encode_block_full_audit(x,sr,lags)
        options = []
        for tag,name,col in [(c.MODE_FLAC_L8,'flac','flac_l8'),(c.MODE_RICE_BIN,'rice_bin','rice_bin'),
                              (c.MODE_HUFF_BIN,'huff_bin','huff_bin'),(c.MODE_RICE_EXP,'rice_exp','rice_exp'),
                              (c.MODE_HUFF_EXP,'huff_exp','huff_exp')]:
            stream=bytes([tag])+pool['blob_'+name]
            assert len(stream)==1+int(bill[col+'_bytes'])
            decoded=c.decode_strategy_block(stream)
            assert decoded.shape==x.shape and decoded.dtype==x.dtype and decoded.tobytes()==x.tobytes()
            options.append(stream)
        assert a==min(options[:3],key=len) and b==min(options,key=len)
        assert (len(a),len(b))==(int(bill['strategy_a_bytes']),int(bill['strategy_b_bytes']))
    assert checks==set(bills)
    times=defaultdict(dict)
    for r in rows('per_block_timing_rounds.csv'):
        ds,s,i=key(r)
        trial=times[ds,r['op'],int(r['round'])]
        assert (ds,s,i) in bills and (s,i) not in trial and int(r['wall_ns'])>0
        trial[s,i]=int(r['wall_ns'])
    ops=['FLAC_enc','A_enc','B_enc','B_dedup_enc','FLAC_dec','A_dec','B_dec']
    assert len(times)==2*5*len(ops)
    print('dataset,operation,median_ms,min_ms,max_ms')
    for ds,n in [('ECG',96),('chest',462)]:
        for op in ops:
            trials=[times[ds,op,j] for j in range(5)]
            assert all(len(t)==n for t in trials)
            ms=[sum(t.values())/1e6 for t in trials]
            print(ds,op,median(ms),min(ms),max(ms),sep=',')
if __name__=='__main__':
    main()
