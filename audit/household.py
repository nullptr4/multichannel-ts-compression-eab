"""Rebuild UCI 235 from raw text. Compare matched-width lags on a common history."""
from pathlib import Path
import numpy as np,hashlib,sys,csv,struct,zipfile,datetime
root=Path(__file__).resolve().parents[1]
real=root/'real'
folder=real/'r13'
sys.path.insert(0,str(real/'r02/scripts'))
import task3_eval_mitbih as c
path=folder/'data/uci_235_raw.zip'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff'
assert hashlib.sha256((root/'coordination/R13.md').read_bytes()).hexdigest()=='1f21065e932198898fd9c10c3b5901645f41559e4c8dc5eac074a2ebc6093408'
def rawblocks():
    with zipfile.ZipFile(path) as z, z.open('household_power_consumption.txt') as f:
        assert f.readline().strip().split(b';')[-3:]==[b'Sub_metering_1',b'Sub_metering_2',b'Sub_metering_3']
        rows=[];prev=-2; dates={}
        for i,line in enumerate(f,2):
            day,time,*fields=line.rstrip().split(b';')
            if day not in dates:
                dates[day]=datetime.date(*map(int,day.split(b'/')[::-1])).toordinal()*1440
            tick=dates[day]+int(time[:2])*60+int(time[3:5])
            assert time[6:]==b'00'
            if tick!=prev+1:rows.clear()
            prev=tick
            if any(x in (b'',b'?') for x in fields[-3:]):
                rows.clear()
                continue
            rows.append(tuple(map(float,fields[-3:])))
            if len(rows)==4096:
                a=np.array(rows)
                x=np.ascontiguousarray(a.T,dtype=np.int16)
                assert np.array_equal(a,x.T)
                yield i-4095,x
                rows.clear()
def expanded(x,center,cut):
    lags=np.array([0,1,*range(center-24,center+25)],np.int32)
    cost=c._int_segment_costs(x,lags,32).sum(axis=1)
    cost[:cut//32,2:]=10**9
    choices=c._viterbi_lag_path(cost,lags,6.,15.)
    assert (choices[:cut//32]<2).all()
    side=c.encode_paths_u16_smart(choices[None,:])
    res=c._apply_int_lag_predictor(x,np.tile(choices,(3,1)),32)
    body=c.encode_int_residuals(res,c.ENT_BITLEN_HUFF)
    header=struct.pack('<4sBBHIHI',c.MAGIC_INT,c.INT_M_SHARED_VAR,c.ENT_BITLEN_HUFF,3,4096,32,len(side))
    return bytes([224])+header+side+body
def main():
    ref=list(csv.DictReader((folder/'results/factorial_per_block_wide.csv').open()))
    output=[]
    for i,(line,x) in enumerate(rawblocks()):
        t=ref[i]
        assert int(t['start_line'])==line and int(t['end_line'])==line+4095
        fallback=min([bytes([225+k])+c.encode_int_block(x,mid,c.ENT_BITLEN_HUFF)[0] for k,mid in enumerate((c.INT_M_DELTA1,c.INT_M_DELTA2))],key=len)
        assert len(fallback)==int(t['bin_32_post_bytes'])
        for h,cut in [(24,0),(18,1824),(21,1824),(24,1824),(27,1824),(30,1824)]:
            blob=expanded(x,h*60,cut)
            arr=c.decode_int_block(blob)
            assert arr.tobytes()==x.tobytes() and arr.shape==x.shape
            size=min(len(blob),len(fallback))
            if cut==0:
                assert len(blob)-1==int(t['exp_32_pre_bytes']) and size==int(t['exp_32_post_bytes'])
            output.append([i,line,h,cut,len(fallback),len(blob),size,len(fallback)-size])
    assert len(output)==6*len(ref)
    with Path(__file__).with_suffix('.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('block,line,center_h,skip,base,expanded,post,gain'.split(','))
        w.writerows(output)
    for arm in output[:6]:
        gains=np.array([r[-1] for r in output if r[2:4]==arm[2:4]])
        print(arm[2:4],len(gains),'savings',gains.sum(),'wins',sum(gains>0),'max',gains.max())
if __name__=='__main__':main()
