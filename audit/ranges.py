"""Parse physical directories independently and integrate all legal range starts."""
from pathlib import Path
import csv, struct, sys, statistics
from collections import defaultdict
import numpy as np
from fractions import Fraction
base=Path(__file__).resolve().parents[1]/'real'
sys.path.insert(0,str(base/'r15/scripts'))
import r15_codecs as codec
r16=base/'r16'

def rows(name):
    with (r16/'results'/(name+'.csv')).open(newline='',encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)

def main():
    modes=['flac_l8','strategy_a','strategy_b']
    source=defaultdict(list)
    for item in codec.load_r12_workload():
        source[item['dataset']].append(item)
    sizes={}
    for r in rows('per_subblock_audit'):
        ds,t,p,j=r['dataset'],int(r['sub_T']),int(r['parent_idx']),int(r['sub_idx'])
        f,a,b,d,e=[int(r[k+'_bytes']) for k in ['flac_l8','huff_bin','rice_bin','huff_exp','rice_exp']]
        assert int(r['flac_header_bytes'])==86
        assert int(r['gain_no_flac'])==max(0,min(a,b)-min(d,e))
        assert int(r['gain_flac_hdr_disc'])==max(0,min(a,b,f-86)-min(d,e))
        sizes[ds,t,p,j]=(f,1+min(a,b,f),1+min(a,b,d,e,f))
    assert len(sizes)==8370
    files={}
    for r in rows('part1_files_manifest'):
        data=(r16/'files'/r['filename']).read_bytes()
        magic,v,m,c,sr,parent,t,n,k,h,z,total=struct.unpack_from('<8s8I3Q',data)
        ds=r['dataset']
        assert (magic,v,parent,n,k,h,z,total)==(b'R16BLK01',1,4096,len(source[ds]),n*(4096//t),64,72+8*k,len(data))
        assert modes[m]==r['strategy'] and int(r['sub_T'])==t
        off=struct.unpack_from('<%dQ'%(k+1),data,h)
        assert off[0]==z and off[-1]==total
        for i,(lo,hi) in enumerate(zip(off,off[1:])):
            p,j=divmod(i,4096//t)
            assert hi-lo==sizes[ds,t,p,j][m]
            decode=codec.decode_strategy_block if m else codec.decode_flac_l8_block
            actual=decode(data[lo:hi])
            expect=source[ds][p]['x'][:,j*t:(j+1)*t]
            assert actual.dtype==expect.dtype and np.array_equal(actual,expect)
        files[ds,t,modes[m]]=off
    assert len(files)==24
    workload={(r['dataset'],int(r['query_id'])):tuple(int(r[k]) for k in ['parent_idx','q_start','q_len']) for r in rows('queries_workload')}
    assert len(workload)==1674
    seen=set()
    sample=defaultdict(list)
    for r in rows('query_execution_log'):
        ds,t,m,i=r['dataset'],int(r['sub_T']),r['strategy'],int(r['query_id'])
        assert (ds,t,m,i) not in seen
        seen.add((ds,t,m,i))
        p,u,q=workload[ds,i]
        assert 0<=u<=4096-q
        off=files[ds,t,m]
        l=off[(p*4096+u)//t]
        h=off[(p*4096+u+q-1)//t+1]
        assert (l,h,h-l,1)==tuple(int(r[k]) for k in ['file_byte_start','file_byte_end','read_payload_bytes','bit_exact_ok'])
        sample[ds,t,m,q].append(h-l)
    assert len(seen)==20088
    trial=defaultdict(list)
    for r in rows('query_timing_rounds'):
        trial[r['dataset'],int(r['sub_T']),r['strategy'],int(r['q_len'])].append(float(r['warm_total_ms']))
    lines=defaultdict(dict)
    print('dataset,T,mode,q,file_bytes,logged_mean,uniform_mean,warm_ms')
    for (ds,t,m,q),reads in sorted(sample.items()):
        n=len(source[ds])
        assert len(reads)==n and len(trial[ds,t,m,q])==5
        off=files[ds,t,m]
        # Starts s with s+q>j*t and s<(j+1)*t, clipped to [0,4096-q].
        weighted=sum((b-a)*(min((j+1)*t,4097-q)-max(0,j*t-q+1))
            for i,(a,b) in enumerate(zip(off,off[1:])) for j in [i%(4096//t)])
        lines[ds,m,t][q]=Fraction(weighted,n*(4097-q))
        print(ds,t,m,q,off[-1],round(sum(reads)/n,3),round(weighted/(n*(4097-q)),3),statistics.median(trial[ds,t,m,q]),sep=',')

    with Path(__file__).with_name('mix.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['dataset','mode','T','min_short_fraction','max_short_fraction'])
        for (ds,m,t),cost in sorted(lines.items()):
            lo,hi=Fraction(0),Fraction(1)
            for alt in [512,1024,2048,4096]:
                other=lines[ds,m,alt]
                d=cost[4096]-other[4096]
                slope=cost[32]-other[32]-d
                if slope>0: hi=min(hi,-d/slope)
                elif slope<0: lo=max(lo,-d/slope)
                elif d>0: hi=-1
            if lo<hi:
                w.writerow([ds,m,t,float(lo),float(hi)])

if __name__=='__main__':
    main()
