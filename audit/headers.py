"""Verify frame preservation, menu choice, query offsets and header sensitivity."""
import csv, struct, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
real=Path(__file__).resolve().parents[1]/'real'
sys.path.insert(0,str(real/'r15/scripts'))
import r15_codecs as c

def rows(folder,stem):
    with (real/folder/'results'/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as fp:
        yield from csv.DictReader(fp)

def main():
    x=defaultdict(list)
    for row in c.load_r12_workload():
        x[row['dataset']].append(row['x'])
    sizes=defaultdict(dict)
    for r in rows('r16','per_subblock_audit'):
        ds,t,p,j=r['dataset'],int(r['sub_T']),int(r['parent_idx']),int(r['sub_idx'])
        a,b,d,e,f=map(int,[r[k+'_bytes'] for k in ['huff_bin','rice_bin','huff_exp','rice_exp','flac_frame']])
        sizes[ds,t][p*(4096//t)+j]=min(a,b),min(d,e),f
    modes=['flac_l8','strategy_a','strategy_b']
    dirs={}
    for (ds,t),vals in sorted(sizes.items()):
        stem=f'{ds.lower()}_T{t}_'
        orig=(real/'r16/files'/(stem+'flac_l8.r16c')).read_bytes()
        old=struct.unpack_from(f'<{len(vals)+1}Q',orig,64)
        for m,name in enumerate(modes):
            data=(real/'r17/files'/(stem+name+'.r17c')).read_bytes()
            magic,v,mid,ch,sr,nt,width,n,k,h,flags,start,d,z,end=struct.unpack_from('<8s10I4Q',data)
            assert (magic,v,mid,nt,width,n,k,h,flags,start,d,z,end)==(b'R17SHF01',1,m,4096,t,len(x[ds]),len(vals),42,0,80,122,130+8*k,len(data))
            header=data[start:d]
            assert header[:4]==b'fLaC' and header[-16:]==bytes(16)
            off=struct.unpack_from(f'<{k+1}Q',data,d)
            assert off[0]==z and off[-1]==end
            dirs[ds,t,name]=off
            for i,(lo,hi) in enumerate(zip(off,off[1:])):
                a,b,f=vals[i]
                assert hi-lo==(f,1+min(a,f),1+min(a,b,f))[m]
                block=data[lo:hi]
                if m==0 or block[0]==3:
                    frame=block[int(m!=0):]
                    assert frame==orig[old[i]+86:old[i+1]]
                    y=c.decode_flac_l8_block(header+frame)
                else:
                    y=c.decode_strategy_block(block)
                p,j=divmod(i,4096//t)
                target=x[ds][p][:,j*t:(j+1)*t]
                assert y.dtype==target.dtype and np.array_equal(y,target)
    assert len(dirs)==24 and sum(len(v)-1 for v in dirs.values())==25110
    queries={(r['dataset'],int(r['query_id'])):tuple(int(r[k]) for k in ['parent_idx','q_start','q_len']) for r in rows('r16','queries_workload')}
    seen=set()
    for r in rows('r17','r17_query_execution_log'):
        ds,t,m,q=r['dataset'],int(r['sub_T']),r['strategy'],int(r['query_id'])
        p,u,l=queries[ds,q]
        off=dirs[ds,t,m]
        a,b=off[(4096*p+u)//t],off[(4096*p+u+l-1)//t+1]
        assert (a,b,b-a,1)==tuple(int(r[k]) for k in ['r17_file_byte_start','r17_file_byte_end','r17_read_payload_bytes','bit_exact_ok'])
        seen.add((ds,t,m,q))
    assert len(seen)==20088
    curve={(r['dataset'],int(r['sub_T']),int(r['delta_bytes'])):int(r['optional_saved_bytes']) for r in rows('r17','r17_overhead_curve_0_to_86')}
    assert len(curve)==696
    print('dataset,T,h0,h4,h16,h17,h86,h103,first_net_win_h,net_vs_flac_h0,peak_slope,peak_step_from')
    for (ds,t),vals in sorted(sizes.items()):
        a,b,f=np.array(list(vals.values())).T
        g=[]; net=[]; slope=[]
        for h in range(104):
            g.append(int(np.maximum(0,np.minimum(a,f+h)-b).sum()))
            net.append(int((np.maximum(0,f+h-np.minimum(a,b))-1).sum()))
            slope.append(int(((b<=f+h)&(f+h<a)).sum()))
            if h<=86:
                assert g[h]==curve[ds,t,h]
        assert np.array_equal(np.diff(g),slope[:-1])
        assert net[0]==dirs[ds,t,'flac_l8'][-1]-dirs[ds,t,'strategy_b'][-1]
        print(ds,t,*(g[i] for i in (0,4,16,17,86,103)),next((i for i,v in enumerate(net) if v>0),None),net[0],max(slope),slope.index(max(slope)),sep=',')

if __name__=='__main__':
    main()
