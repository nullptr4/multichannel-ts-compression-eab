"""Reconstruct legacy payloads from compact selectors without R18 code."""
from headers import c,rows,real,struct,defaultdict,np

def decode(blob,common,cfg):
    if blob[0]==3:
        return c.decode_flac_l8_block(common+blob[1:])
    magic,ch,t,seg=struct.unpack('<4sHIH',cfg)
    mode,fb=divmod(blob[0],4)
    assert mode in (1,2,4,5) and fb<3
    ent=c.r02.ENT_BITLEN_HUFF if mode in (1,4) else c.rc.ENT_RICE_256
    method=[c.r02.INT_M_SHARED_VAR,c.r02.INT_M_DELTA1,c.r02.INT_M_DELTA2][fb]
    size=int.from_bytes(blob[1:3],'little')
    prefix=struct.pack('<BB4sBBHIHI',mode,224+fb,magic,method,ent,ch,t,seg,size)
    return c.decode_strategy_block(prefix+blob[3:])

def main():
    x=defaultdict(list)
    for r in c.load_r12_workload():
        x[r['dataset']].append(r['x'])
    vals=defaultdict(dict)
    for r in rows('r16','per_subblock_audit'):
        ds,t,p,j=r['dataset'],int(r['sub_T']),int(r['parent_idx']),int(r['sub_idx'])
        a,b,d,e,f=[int(r[k+'_bytes']) for k in ['huff_bin','rice_bin','huff_exp','rice_exp','flac_frame']]
        vals[ds,t][p*(4096//t)+j]=min(a,b),min(a,b,d,e),f
    dirs={}
    print('dataset,T,flac_shared,gain,net_over_flac,winning_units')
    for (ds,t),v in sorted(vals.items()):
        for shared in (0,1):
            files=[]
            for m,name in enumerate(['strategy_a','strategy_b'],1):
                path=real/'r18/files'/f'{ds.lower()}_T{t}_f{shared}_s1_{name}.r18c'
                data=path.read_bytes()
                magic,ver,idx,fmode,compact,ch,sr,parent,width,n,k,h,g,s,q,d,z,end=struct.unpack_from('<8s12I5Q',data)
                assert (magic,ver,idx,fmode,compact,parent,width,n,k,h,g,s,q,d,z,end)==(b'R18SYM01',1,m,shared,1,4096,t,len(x[ds]),len(v),42*shared,12,96,96+h,108+h,116+h+8*k,len(data))
                off=struct.unpack_from(f'<{k+1}Q',data,d)
                assert (off[0],off[-1])==(z,end)
                dirs[ds,t,f'F{shared}_S1',name]=off
                for i,(lo,hi) in enumerate(zip(off,off[1:])):
                    a,b,f=v[i]
                    assert hi-lo==1+min((a if m==1 else b)-17,f+86*(1-shared))
                    y=decode(data[lo:hi],data[s:q],data[q:d])
                    p,j=divmod(i,4096//t)
                    target=x[ds][p][:,j*t:(j+1)*t]
                    assert y.dtype==target.dtype and np.array_equal(y,target)
                files.append(len(data))
            effect=[max(0,min(a,f+17+86*(1-shared))-b) for a,b,f in v.values()]
            assert sum(effect)==files[0]-files[1]
            r=16+shared
            single=(real/f'r{r}/files'/f'{ds.lower()}_T{t}_flac_l8.r{r}c').stat().st_size
            print(ds,t,shared,sum(effect),single-files[1],sum(u>0 for u in effect),sep=',')
    assert len(dirs)==32 and sum(len(o)-1 for o in dirs.values())==33480
    workload={(r['dataset'],int(r['query_id'])):tuple(int(r[k]) for k in ['parent_idx','q_start','q_len']) for r in rows('r16','queries_workload')}
    seen=set()
    for r in rows('r18','r18_query_execution_log'):
        key=r['dataset'],int(r['sub_T']),r['cell_id'],r['strategy']
        t=key[1]
        query=int(r['query_id'])
        p,u,l=workload[key[0],query]
        off=dirs[key]
        a,b=off[(4096*p+u)//t],off[(4096*p+u+l-1)//t+1]
        assert (a,b,b-a,1)==tuple(int(r[k]) for k in ['r18_file_byte_start','r18_file_byte_end','r18_read_payload_bytes','bit_exact_ok'])
        seen.add((key,query))
    assert len(seen)==26784

if __name__=='__main__':
    main()
