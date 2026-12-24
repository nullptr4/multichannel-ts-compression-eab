"""Independent exhaustive dev-only XOR bit-length diagnostic, NOT encoded file sizes."""
from pathlib import Path
import numpy as np, json, csv
root=Path(__file__).resolve().parents[1]
base=root/'real/data'
s=np.load(base/'uci_har_dedup_segments.npz')
meta=json.loads((base/'data_manifest.json').read_text())['dev_segments_meta']
L,B=128,32
width=(L-1).bit_length()
out=[]
for m in meta:
    a=s[f"dev_seg_{m['seg_id']:04}_f32"][:6].view('u4')
    t=np.arange(a.shape[1])
    idx=t[None,:]-np.arange(1,L+1)[:,None]
    pred=a[:,np.where(idx<0,t-1,idx)]
    pred[:,:,0]=0
    x=pred^a[:,None,:]
    c=np.frexp(x.astype('float64'))[1].reshape(6,L,-1,B).sum(axis=3)
    shared=c.sum(axis=0).min(axis=0)
    indep=c.min(axis=1).sum(axis=0)
    assert np.all(shared>=indep)
    k=len(shared)
    out.append([m['subject'],m['activity'],a.size,c[:,0].sum(),shared.sum(),indep.sum(),shared.sum()+width*k,indep.sum()+6*width*k])
with open(root/'audit/lag_costs.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('subject,activity,values,adj,shared,independent,shared_fixed_path,independent_fixed_path'.split(','))
    w.writerows(out)
a=np.array(out)
for label,rows in [('all',a),('walking',a[a[:,1]==1]),('rest',a[a[:,1]!=1])]:
    n,adj,sh,ind,sp,ip=rows[:,2:].sum(axis=0)
    print(label,n,'values; bits/value adj,shared,independent,shared+path,independent+path',np.round(np.array([adj,sh,ind,sp,ip])/n,5),'shared vs adj saving %',round(100*(adj-sp)/adj,4))
