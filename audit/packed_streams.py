"""Cross-check actual R25 streams against the independent R22 path length model."""
from headers import rows

def main():
    for name,ds,n,width in [('ecg41_per_block_all10','ecg',1312,9),
                            ('chest_per_block_all10','chest',462,6),
                            ('ecg3_orig_s32_per_block',None,96,9)]:
        def key(r):
            return tuple(int(r[k]) for k in ('unit_id','unit_block_idx','seg_len'))
        orig={key(r):r for r in rows('r22','r22_'+ds+'_per_block_all10')} if ds else {}
        seen=set()
        raw={}
        a=e=optional=0
        for r in rows('r25','r25_'+name):
            k=key(r)
            assert k not in seen and r['bit_exact_ok']=='1'
            seen.add(k)
            assert raw.setdefault(k[:2],r['raw_sha256'])==r['raw_sha256']
            b=orig[k] if ds else r
            fixed=min(int(b['huff_d1_bytes']),int(b['huff_d2_bytes']))+1
            sizes=[]
            for p in ['bin','exp']:
                long=int(b['exp_n_seg_long'] if ds else r['exp_n_long']) if p=='exp' else 0
                w=width if long else 1
                pack=1+(4096//k[2]*w+7)//8
                legacy=int(b[p+'_pre_side_bytes'] if ds else r[p+'_old_side_bytes'])
                residual=int(b[p+'_pre_res_bytes'] if ds else r[p+'_res_bytes'])
                assert int(r[p+'_pack_cand_bytes'])==pack
                assert int(r[p+'_new_pre_side_bytes'])==min(pack,legacy)
                assert int(r[p+'_new_post_total_bytes'])==min(fixed,19+residual+min(pack,legacy))
                assert int(r[p+'_old_post_total_bytes'])==min(fixed,19+residual+legacy)
                sizes.append(int(r[p+'_new_post_total_bytes']))
            if b['same_path_bin_exp']=='1':
                assert r['bin_new_post_sha256']==r['exp_new_post_sha256']
            if k[2]==32:
                a+=sizes[0]
                e+=sizes[1]
                optional+=max(0,sizes[0]-sizes[1])
        assert len(raw)==n and len(seen)==n*(10 if ds else 1)
        assert (a,e,optional)=={'ecg':(5537105,5540823,0),'chest':(3796397,3788948,8552),
                                None:(406049,406315,0)}[ds]
        print(name,len(seen),a,e,optional)

if __name__=='__main__':
    main()
