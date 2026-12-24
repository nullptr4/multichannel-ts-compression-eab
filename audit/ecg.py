from pathlib import Path
import numpy as np,sys,json,csv,hashlib
d=Path(__file__).resolve().parents[1]/'real/r02'
sys.path.insert(0,str(d/'scripts'))
import task3_eval_mitbih as c
p=d/'data/mitdb'
sha={name:h for h,name in (line.split() for line in (p/'SHA256SUMS.txt').read_text().splitlines() if line.strip())}
config=json.loads((d/'results/task3_mitbih_results.json').read_text())['frozen_dev_config']
rows=[]
for row in csv.DictReader((d/'results/task3_mitbih_per_subject.csv').open()):
    rec=row['subject']
    for ext in ('.dat','.hea'):
        f=p/(rec+ext)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==sha[f.name]
    total=np.zeros(5,dtype=int)
    for b in c.load_blocks_from_records([{'record':rec}],4096,32):
        x=b['x']
        blobs=[c.encode_int_block(x,i,c.ENT_BITLEN_HUFF)[0] for i in (c.INT_M_DELTA1,c.INT_M_DELTA2)]
        both=bytes([225+int(len(blobs[1])<len(blobs[0]))])+min(blobs,key=len)
        blobs.append(both)
        for i in (c.INT_M_INDEP_JOINT,c.INT_M_SHARED_VAR):
            blobs.append(c.encode_int_block_fb(x,i,c.ENT_BITLEN_HUFF,'d1_d2',include_delta2_in_cand=True,**config)[0])
        for blob in blobs:
            y=c.decode_int_block(blob)
            assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
        total+=list(map(len,blobs))
    assert list(total[[0,1,3,4]])==[int(row[k+'_bl_huff_bytes']) for k in ['delta1','delta2','M3j_indep_fb','M4_shared_fb']]
    print(rec,total)
    rows.append([row['split'],rec,*total])
with open(Path(__file__).with_suffix('.csv'),'w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['split','record','d1','d2','best_delta_per_block','joint','shared'])
    w.writerows(rows)
a=np.array([r[2:] for r in rows if r[0]=='test_heldout']).sum(0)
print('test',a,'saving shared vs adaptive delta and joint',100*(1-a[-1]/a[2:4]))
