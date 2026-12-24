"""Re-encode independent FLAC streams and compare against archived lengths."""
import csv,io,sys
from pathlib import Path
import numpy as np,soundfile as sf
d=Path(__file__).resolve().parents[1]/'real/r12'
sys.path.insert(0,str(d/'scripts'))
from run_part2_rice_factorial import load_inputs
rows=list(csv.DictReader((d/'results/flac_per_block.csv').open()))
ref={(r['dataset'],int(r['subject']),int(r['block'])):int(r['total_bytes']) for r in rows if r['encoder']=='sf_max_L8'}
count=0
for ds,sid,idx,x,lo,hi in load_inputs():
    sr=360 if ds=='ECG' else 52
    b=io.BytesIO()
    sf.write(b,x.T,sr,format='FLAC',subtype='PCM_16',compression_level=1.)
    assert len(b.getvalue())==ref.pop((ds,int(sid),idx))
    b.seek(0)
    y,rate=sf.read(b,dtype='int16',always_2d=True)
    assert rate==sr and x.shape==y.T.shape and x.tobytes()==y.T.tobytes()
    count+=1
assert not ref and count==558
print('FLAC matched for',count,'blocks')
