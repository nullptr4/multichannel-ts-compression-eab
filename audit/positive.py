"""Regenerate synthetic inputs, decode physical files and allow Zstd in both menus."""
from hashlib import sha256
from compression import zstd
from compact import decode
from headers import c,real,rows,struct,np

def main():
    seed=20261224
    ts=np.arange(4096)
    templates={int(r['subject']):r['x'][:,:48] for r in c.load_r12_workload() if r['dataset']=='chest' and r['block']==0}
    assert len(templates)==15
    obs={(r['group'],float(r['noise_scale']),int(r['subject'])):r for r in rows('r19','r19_per_block_results')}
    assert len(obs)==225
    streams={}
    for r in rows('r19','r19_r18_files_manifest'):
        raw=(real/'r19/files'/r['filename']).read_bytes()
        assert sha256(raw).hexdigest()==r['file_sha256']
        off=struct.unpack_from('<16Q',raw,150)
        assert off[0]==278 and off[-1]==len(raw)
        streams[r['group'],float(r['noise_scale']),r['strategy']]=(raw,off)
    assert len(streams)==30
    print('group,scale,A,B,gain_pct,Z_A,Z_B,Z_gain_pct,win_count,Z_win_count')
    for group in ['periodic_replay','fixed_indep_phase','random_cycle_shift']:
        for idx,s in enumerate([0,.05,.25,1,4]):
            out=[]
            for sid in range(1,16):
                m=templates[sid]
                phase=0
                if group=='fixed_indep_phase':
                    phase=np.random.default_rng(seed+200000+sid).integers(48,size=(3,1))
                if group=='random_cycle_shift':
                    phase=np.random.default_rng(seed+100000+sid).integers(48,size=86)[ts//48]
                noise=np.random.default_rng(seed+100*sid+idx).standard_normal((3,4096))
                x=m[np.arange(3)[:,None],(ts+phase)%48]+np.rint(noise*(m.std(axis=1)[:,None]*s))
                assert x.min()>=-32768 and x.max()<=32767
                x=x.astype('<i2')
                r=obs[group,s,sid]
                assert sha256(x.tobytes()).hexdigest()==r['input_sha256']
                lens=[]
                for name in ['strategy_a','strategy_b']:
                    data,off=streams[group,s,name]
                    blob=data[off[sid-1]:off[sid]]
                    assert decode(blob,data[96:138],data[138:150]).tobytes()==x.tobytes()
                    lens.append(len(blob))
                a,b=lens
                f,h,j,d,e=[int(r[k+'_bytes']) for k in ['flac_raw_frame','huff_bin','rice_bin','huff_exp','rice_exp']]
                assert a==1+min(f,h-17,j-17) and b==min(a,d-16,e-16)
                z=[]
                for label,arr in [('raw',x),('d1',np.diff(x,axis=1,prepend=np.zeros_like(x[:,:1])))]:
                    for order,y in [('ct',arr),('tc',arr.T)]:
                        enc=zstd.compress(y.tobytes(),level=3)
                        assert len(enc)==int(r[f'{label}_zstd3_{order}_bytes']) and zstd.decompress(enc)==y.tobytes()
                        z.append(len(enc)+1)
                out.append([a,b,min(a,*z),min(b,*z)])
            a,b,za,zb=np.sum(out,axis=0)+278
            print(group,s,a,b,round(100*(a-b)/a,4),za,zb,round(100*(za-zb)/za,4),
                  sum(u>v for u,v,_,_ in out),sum(u>v for _,_,u,v in out),sep=',')
if __name__=='__main__':
    main()
