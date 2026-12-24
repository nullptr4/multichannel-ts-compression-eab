"""Physical-menu transfer and storage/read tradeoffs. Prices exclude CPU and cached directories on reads."""
from cross_parent import inputs,root,np,Fraction
from itertools import product

def directory(t,f,s,m):
    r=18 if s else 16+f
    k=462*(4096//t)
    hd=(108+42*f) if s else (122 if f else 64)
    name=('flac_l8','strategy_a','strategy_b')[m]
    variant=f'f{f}_s1_' if s else ''
    blob=(root/f'r{r}/files/chest_T{t}_{variant}{name}.r{r}c').read_bytes()
    off=np.frombuffer(blob,dtype='<i8',offset=hd,count=k+1)
    assert off[0]==hd+8*(k+1) and off[-1]==len(blob) and np.all(np.diff(off)>0)
    return off,hd+8

def envelope(lines):
    for key,(a,b) in lines.items():
        lo,hi=Fraction(0),None
        for k,(c,d) in lines.items():
            if b>d:
                limit=Fraction(c-a,b-d)
                hi=min(hi,limit) if hi is not None else limit
            elif b<d: lo=max(lo,Fraction(c-a,b-d))
            elif a>c: hi=Fraction(-1)
        if hi is None or lo<hi:
            yield key,round(float(lo),4),None if hi is None else round(float(hi),4)

def main():
    groups=inputs()
    ts=[4096,2048,1024,512]
    costs={}
    sizes={}
    for t,f,s,m in product(ts,range(2),range(2),range(3)):
        if s and not m: continue
        offsets,head=directory(t,f,s,m)
        payload=np.diff(offsets)
        sizes[t,f,s,m]=[]
        reads=[0,0]
        for blocks in groups.values():
            N=4096*len(blocks)
            start=blocks[0]*4096//t
            v=payload[start:start+N//t]
            sizes[t,f,s,m].append(head+8*len(v)+int(v.sum()))
            z=np.arange(0,N,t)
            for j,q in enumerate((32,4096)):
                w=np.minimum(z+t,N-q+1)-np.maximum(0,z-q+1)
                reads[j]+=int(v@w)
        assert sum(sizes[t,f,s,m])==offsets[-1]+14*head
        costs[t,f,s,m]=(int(offsets[-1]),Fraction(reads[0],1891887),Fraction(reads[1],1830927))
    assert len(costs)==40
    print('T,F,S,chosen_F_L_E,strict_misses,regret_bytes,savings_over_flac')
    for t,f,s in product(ts,range(2),range(2)):
        v=np.array([sizes[t,f,0,0],sizes[t,f,s,1],sizes[t,f,s,2]])
        train=v.sum(1)[:,None]-v
        choice=train.argmin(0)
        test=v[choice,np.arange(15)]
        regret=test-v.min(0)
        if (t,f,s)==(512,1,1):
            assert (choice==2).all() and not regret.any() and (v[0]-test).sum()==14664
        if (t,f,s)==(2048,1,1):
            assert (regret>0).sum()==8 and regret.sum()==459 and (v[0]-test).sum()==-35
        print(t,f,s,'/'.join(map(str,np.bincount(choice,minlength=3))),int((regret>0).sum()),regret.sum(),(v[0]-test).sum(),sep=',')
    for f,s in product(range(2),range(2)):
        for j in [1,2]:
            lines={(t,m):(a,costs[t,h,w,m][j]) for (t,h,w,m),(a,b,c) in costs.items() if h==f and (w==s or m==0)}
            assert len(lines)==12
            if j==2 and (f,s)!=(0,1):
                thresholds={(0,0):[11,29,74],(1,0):[5,22,84],(1,1):[5,21,67]}[f,s]
                for q in range(101):
                    pos=sum(q>=x for x in thresholds)
                    m=0 if (f,s)==(1,0) and pos else 2
                    assert min(lines,key=lambda k: lines[k][0]+q*lines[k][1])==(ts[pos],m)
            print('#',f,s,[0,32,4096][j],list(envelope(lines)))
    for k,v in costs.items():
        if k[1:]==(1,1,2):
            print('# full compact',k[0],v[0],float(v[1]),float(v[2]))
if __name__=='__main__':
    main()
