from pathlib import Path
import csv,numpy as np
rows=list(csv.DictReader(Path(__file__).with_name('factorial.csv').open()))
for ds in ['ECG','chest']:
    ids=sorted(set(r['subject'] for r in rows if r['dataset']==ds),key=int)
    totals=[]
    for sid in ids:
        size=lambda interval,k:sum(int(r[k]) for r in rows if r['dataset']==ds and r['subject']==sid and int(r['interval'])==interval)
        totals.append([size(4096,'binary'),size(4096,'expanded'),size(32,'binary'),size(32,'expanded')])
    t=np.array(totals)
    print(ds,'subject ids',ids)
    delta=(t[:,2]-t[:,3])-(t[:,0]-t[:,1])
    print('interaction in bytes',delta,'sum',sum(delta),'wins',sum(delta>0),'losses',sum(delta<0))
    if ds=='chest':
        resampled=t[np.random.default_rng(287).integers(len(ids),size=(20000,len(ids)))].sum(1)
        a,b,c,d=resampled.T
        print('interaction percentage of initial bytes',np.percentile(100*((c-d)-(a-b))/a,[2.5,97.5]))
        print('leave-one-out range of share',np.min((sum(delta)-delta)/((t[:,0]-t[:,3]).sum()-(t[:,0]-t[:,3]))),np.max((sum(delta)-delta)/((t[:,0]-t[:,3]).sum()-(t[:,0]-t[:,3]))))

