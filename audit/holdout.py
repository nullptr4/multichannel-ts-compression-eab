"""Unpack format 212 independently and check every held-out ECG file and byte count."""
from compact import decode
from headers import c,rows,real,struct,np
from hashlib import sha256
import csv

def signals():
    root=real/'r02/data/mitdb'
    held=real/'mit_holdout'
    ids=sorted(set((root/'RECORDS').read_text().split())-set('100 101 102 200 203 205 202'.split()))
    assert ids==(held/'READY').read_text().split() and len(ids)==41
    hashes={s.split()[1]:s.split()[0] for s in (root/'SHA256SUMS.txt').read_text().splitlines() if s.strip()}
    for rec in ids:
        for ext in ('hea','dat'):
            name=rec+'.'+ext
            raw=(held/name).read_bytes()
            assert sha256(raw).hexdigest()==hashes[name]
            if ext=='hea':
                h=raw.decode('ascii').splitlines()
        assert h[0].split()[:4]==[rec,'2','360','650000']
        assert all(line.split()[1]=='212' for line in h[1:3])
        a,b,d=np.frombuffer(raw,dtype=np.uint8).reshape(-1,3).T.astype(np.int16)
        x=np.stack((a+256*(b%16),d+256*(b//16)))
        x[x>=2048]-=4096
        assert x.shape==(2,650000)
        for j,line in enumerate(h[1:3]):
            assert x[j,0]==int(line.split()[5])
            assert (int(x[j].sum())-int(line.split()[6]))%65536==0
        for j in range(32):
            pos=j*((650000-4096)//31)
            yield rec,j,pos,x[:,pos:pos+4096].copy()

def main():
    blocks=list(signals())
    bills=list(rows('r21','r21_primary_per_block'))
    alt=list(rows('r21','r21_ca2_per_block'))
    n=len(blocks)
    assert n==len(bills)==len(alt)==1312
    assert len({sha256(x.tobytes()).digest() for _,_,_,x in blocks})==n
    for (rec,j,pos,x),r,t in zip(blocks,bills,alt):
        assert r['record']==t['record']==rec and int(r['record_block_idx'])==int(t['record_block_idx'])==j and int(r['start_sample'])==pos
    files=real/'r21/files'
    baseline=(files/'mit41_T4096_f1_flac_l8.r17c').read_bytes()
    off=struct.unpack_from(f'<{n+1}Q',baseline,122)
    assert off[-1]==len(baseline) and off[0]==130+8*n
    for i,(lo,hi) in enumerate(zip(off,off[1:])):
        y=c.decode_flac_l8_block(baseline[80:122]+baseline[lo:hi])
        assert y.tobytes()==blocks[i][3].tobytes()
    for mode in ('','ca2_'):
        lens=[]
        for menu in 'ab':
            raw=(files/f'mit41_T4096_f1_s1_{mode}strategy_{menu}.r18c').read_bytes()
            offsets=struct.unpack_from(f'<{n+1}Q',raw,150)
            assert offsets[0]==158+8*n and offsets[-1]==len(raw)
            for i,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
                y=decode(raw[lo:hi],raw[96:138],raw[138:150])
                assert y.dtype==np.int16 and y.tobytes()==blocks[i][3].tobytes()
                r=bills[i]
                candidates=[int(r['flac_frame_bytes'])]
                for path in (['bin'] if menu=='a' else ['bin','exp']):
                    candidates.append(int(r[f'huff_{path}_32_post_bytes'])-17)
                    candidates.append(int((alt[i] if mode else r)[f'rice_{path}_32_{mode}post_bytes'])-17)
                assert hi-lo==1+min(candidates)
            lens.append(np.diff(np.array(offsets,dtype=np.int64)))
        a,b=lens
        assert (a>=b).all()
        costs=a.reshape(41,32).sum(axis=1)+8*32
        gains=(a-b).reshape(41,32).sum(axis=1)
        idx=np.random.default_rng(20261224).integers(41,size=(20000,41))
        ci=np.percentile(100*gains[idx].sum(axis=1)/(158+costs[idx].sum(axis=1)),[2.5,97.5])
        print(mode or 'width',costs.sum()+158,gains.sum(),100*gains.sum()/(158+costs.sum()),*ci,(a>b).sum(),(gains>0).sum())
    a,b,d=[np.array([int(r[col+'_post_bytes']) for r in bills]).reshape(41,32).sum(axis=1) for col in ('huff_bin_4096','huff_bin_32','huff_exp_32')]
    ix=a>d
    print('Huffman',a.sum(),b.sum(),d.sum(),'valid',ix.sum(),'above90',np.sum((a[ix]-b[ix])>.9*(a[ix]-d[ix])), 'no reduction', [blocks[j*32][0] for j in np.where(~ix)[0]])
if __name__=='__main__':
    main()
