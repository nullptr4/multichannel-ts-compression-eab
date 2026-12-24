"""Post-hoc decision interval x candidate set audit. Hold the storage block fixed."""
import sys, csv, zipfile, numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
real=root/'real'
sys.path.insert(0,str(real/'r02/scripts'))
import task3_eval_mitbih as c
def inputs():
    for b in c.load_blocks_from_records([{'record':str(i)} for i in [200,203,205]],4096,32):
        yield 'ECG',int(b['subject']),b['block_idx'],b['x'],140,460
    with zipfile.ZipFile(real/'r08/data/uci_287_raw.zip') as z:
        for sid in range(1,16):
            p,=[n for n in z.namelist() if Path(n).name==f'{sid}.csv']
            with z.open(p) as f:
                x=np.loadtxt(f,dtype=np.int16,delimiter=',',usecols=(1,2,3)).T
            for j in range(x.shape[1]//4096):
                yield 'chest',sid,j,np.ascontiguousarray(x[:,4096*j:4096*(j+1)]),20,67
gold={}
for row in csv.DictReader((root/'audit/ecg_control.csv').open()):
    if row['mode']=='shared' and row['set']!='short':
        gold['ECG',int(row['record']),int(row['block']),row['set']]=int(row['size'])
for row in csv.DictReader((real/'r08/results/per_block_metrics.csv').open()):
    for label,key in [('binary','S_binary_total_bytes'),('full','S_long_total_bytes')]:
        gold['chest',int(row['subject']),int(row['block_idx']),label]=int(row[key])
rows=[]
for ds,sid,b,x,lo,hi in inputs():
    for length in [4096,128,32]:
        sizes=[]
        for name,l,h in [('binary',0,1),('full',lo,hi)]:
            stream,_=c.encode_int_block_fb(x,c.INT_M_SHARED_VAR,c.ENT_BITLEN_HUFF,'d1_d2',seg_len=length,lag_min=l,lag_max=h)
            y=c.decode_int_block(stream)
            assert y.shape==x.shape and y.dtype==x.dtype and y.tobytes()==x.tobytes()
            if length==32: assert len(stream)==gold[ds,sid,b,name]
            sizes.append(len(stream))
        rows.append([ds,sid,b,length,*sizes])
with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['dataset','subject','block','interval','binary','expanded'])
    w.writerows(rows)
for ds in ['ECG','chest']:
    for n in [4096,128,32]:
        a=np.array([r[4:] for r in rows if r[0]==ds and r[3]==n])
        print(ds,n,len(a),a.sum(0),a.min(1).sum(),'expanded wins',sum(a[:,1]<a[:,0]))
