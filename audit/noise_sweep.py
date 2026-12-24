"""Post hoc common-noise sensitivity. Same draws across amplitudes, no new subjects."""
from headers import c,np
from compression import zstd

def main():
    inputs=[r for r in c.load_r12_workload() if r['dataset']=='chest' and r['block']==0]
    assert len(inputs)==15
    print('seed,amplitude,local,expanded,with_zstd_local,with_zstd_expanded,gain_pct,zstd_gain_pct,wins')
    for seed in range(10):
        for s in (0,.01,.025,.05,.1,.25,1,4):
            sums=np.full(4,278,dtype=np.int64)
            wins=0
            for row in inputs:
                m=row['x'][:,:48]
                eps=np.random.default_rng([20261225,seed,int(row['subject'])]).standard_normal((3,4096))
                x=m[:,np.arange(4096)%48]+np.rint(eps*(s*m.std(axis=1)[:,None]))
                assert x.min()>=-32768 and x.max()<=32767
                x=np.ascontiguousarray(x,dtype=np.int16)
                audit=c.encode_block_full_audit(x,52,row['cand_exp'])
                lengths=[]
                for mode,name in [(3,'flac'),(1,'huff_bin'),(2,'rice_bin'),(4,'huff_exp'),(5,'rice_exp')]:
                    blob=audit['blob_'+name]
                    assert c.decode_strategy_block(bytes([mode])+blob).tobytes()==x.tobytes()
                    lengths.append(len(blob)-(86 if mode==3 else 17)+1)
                a,b=min(lengths[:3]),min(lengths)
                d=np.diff(x,axis=1,prepend=np.zeros_like(x[:,:1]))
                z=min(len(zstd.compress(y.tobytes(),level=3))+1 for y in (x,x.T,d,d.T))
                sums+=[a,b,min(a,z),min(b,z)]
                wins+=int(b<min(a,z))
            a,b,za,zb=sums
            print(seed,s,a,b,za,zb,round(100*(a-b)/a,5),round(100*(za-zb)/za,5),wins,sep=',')
if __name__=='__main__':
    main()
