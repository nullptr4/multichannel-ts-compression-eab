"""Compare equal-granularity predictor sets with identical serialization and fallback."""
from pathlib import Path
import csv,sys,struct,numpy as np
r=Path(__file__).resolve().parents[1]/'real'
sys.path.insert(0,str(r/'r02/scripts'))
import task3_eval_mitbih as c
items=[]
for b in c.load_blocks_from_records([{'record':str(i)} for i in (100,101,102,200,203,205)],4096,32):
    x=b['x']
    table=[c.encode_int_block(x,i,c.ENT_BITLEN_HUFF)[0] for i in (c.INT_M_DELTA1,c.INT_M_DELTA2)]
    base=1+min(map(len,table))
    for mode,i in [('shared',c.INT_M_SHARED_VAR),('joint',c.INT_M_INDEP_JOINT)]:
        for name,lo,hi in [('binary',0,1),('short',2,9),('full',140,460)]:
            blob,_=c.encode_int_block_fb(x,i,c.ENT_BITLEN_HUFF,'d1_d2',lag_min=lo,lag_max=hi)
            y=c.decode_int_block(blob)
            assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()
            side=struct.unpack('<4sBBHIHI',blob[1:19])[-1]
            nlong=0
            if blob[0]==224:
                a=c.decode_paths_u16_smart(blob[19:19+side],1 if mode=='shared' else 2,128,joint=mode=='joint')
                assert ((a<=1)|((a>=lo)&(a<=hi))).all()
                nlong=int((a>1).sum())
            items.append([b['subject'],b['block_idx'],mode,name,base,len(blob),side,nlong])
with open(Path(__file__).with_suffix('.csv'),'w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['record','block','mode','set','base','size','side','used_lags_gt1'])
    w.writerows(items)
for split in '12':
    for mode in ['shared','joint']:
        for name in ('binary','short','full'):
            a=np.array([z[4:] for z in items if z[0][0]==split and z[2:4]==[mode,name]])
            print(split,mode,name,a.sum(0),'blocks using lag>1',sum(a[:,3]>0))
for split in '12':
    pool={}
    for rec,idx,mode,name,base,size,side,nlong in items:
        if rec[0]==split and name!='short':
            pool.setdefault((rec,idx),{}).setdefault(name,[]).append(size)
    assert len(pool)==96
    simple=sum(min(b['binary']) for b in pool.values())
    full=sum(min(b['binary']+b['full']) for b in pool.values())
    print('binary vs union',split,simple,full,'saving %',100*(simple-full)/simple)
