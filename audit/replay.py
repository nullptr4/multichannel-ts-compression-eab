from pathlib import Path
import sys,json,numpy as np
r=Path(__file__).resolve().parents[1]/'real'
sys.path.insert(0,str(r/'scripts'))
import slc_codecs as c
a=np.load(r/'data/uci_har_dedup_segments.npz')
m=json.loads((r/'data/data_manifest.json').read_text())['test_segments_meta']
for backend in (0,1):
    j=json.loads((r/f"results/test_f32_6ch_xor_{c.ENTROPY_NAMES[backend]}.json").read_text())['aggregates']
    for method,name in [(0,'M0_raw'),(1,'M1_adj_xor'),(4,'M3_indep_var_S8'),(5,'M4_shared_var_S8')]:
        totals=[0,0]
        for s in m:
            x=a[f"test_seg_{s['seg_id']:04}_f32"][:6]
            blob,_=c.encode_block(x,method,backend,seg_len=8,dp_penalty_change=6.,dp_penalty_jump=15.)
            y=c.decode_block(blob)
            assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
            totals[0]+=len(blob)
            if s['activity']==1: totals[1]+=len(blob)
        print(backend,name,totals)
        assert totals==[j[k]['methods'][name]['total_bytes'] for k in ('ALL','WALKING')]
print('2056 independently replayed blocks, all bytes match')
