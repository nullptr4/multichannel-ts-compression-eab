"""Cross-check equal-cardinality lag windows and decompose savings on matched blocks."""
from headers import rows,real,np
from collections import defaultdict

def main():
    paths=np.load(real/'r30/results/r30_stage1_paths.npz')
    local={int(x['block_global_idx']):x for x in rows('r30','r30_stage1_local_per_block')}
    assert len(local)==462
    def table(name):
        result={}
        for r in rows('r30','r30_'+name+'_per_block'):
            key=r['regime'],r['window'],int(r['block_global_idx'])
            assert key not in result and r['bit_exact_ok']=='1'
            result[key]=r
        assert len(result)==2772
        return result
    h=table('stage1_huff')
    f=table('stage2_huff_flac')
    m=table('stage3_rice_flac')
    total=defaultdict(lambda:np.zeros((15,8),dtype=np.int64))
    for key,r in h.items():
        regime,w,i=key
        x=paths[regime+'__'+w][i]
        lo,hi=int(r['lag_min']),int(r['lag_max'])
        assert hi-lo==47 and lo in (20,68,116)
        assert len(x)==128 and ((x==0)|(x==1)|((x>=lo)&(x<=hi))).all()
        assert int((x>1).sum())==int(r['n_seg_long_pre'])
        if regime=='fair_skip192': assert (x[:6]<2).all()
        a=local[i]
        assert a['raw_sha256']==r['raw_sha256'] and a['subject']==r['subject']
        fixed=min(int(a['huff_d1_bytes']),int(a['huff_d2_bytes']))
        u,v=int(a['bin_pre_res_bytes']),int(r['exp_pre_res_bytes'])
        b,c=int(a['bin_pre_side_bytes']),int(r['exp_pre_side_bytes'])
        A=1+min(fixed,18+b+u)
        E=1+min(fixed,18+c+v)
        assert (A,E)==(int(r['bin_post_total_bytes']),int(r['exp_post_total_bytes']))
        z=m[key]
        F=int(z['flac_l8_bytes'])
        assert F==int(f[key]['flac_l8_bytes'])
        hf=max(0,min(A,F)-E)
        assert hf==int(f[key]['opt_saved_with_flac_bytes'])
        L=min(A,int(z['rice_bin_bytes']))
        B=min(E,int(z['rice_exp_bytes']))
        assert 1+min(L,F)==int(z['strategy_a_bytes'])
        assert 1+min(L,B,F)==int(z['strategy_b_bytes'])
        total[regime,w][int(r['subject'])-1]+=[u-v,c-b,u-v+b-c,A-E,hf,max(0,L-B),max(0,min(L,F)-B),int(r['n_seg_long_post'])]
    print('regime window residual_saving side_cost pre post huff_flac_opt mixed_opt mixed_flac_opt long_after')
    for k,v in sorted(total.items()):
        print(*k,*v.sum(0))
    fair=[v for k,v in sorted(total.items()) if k[0]=='fair_skip192']
    for v in fair[1:]:
        print('participants with larger first-window gain',*(fair[0]>v).sum(0))
    assert [int(v[:,3].sum()) for v in fair]==[7589,4137,3133]
    assert [int(v[:,6].sum()) for v in fair]==[448,226,69]
if __name__=='__main__':
    main()
