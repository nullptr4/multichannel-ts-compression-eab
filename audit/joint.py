"""Rebuild the two-stage interval choice from block prices using training folds only."""
from headers import rows, np

def main():
    grid = [2**i for i in range(12,2,-1)]
    cells = {}
    for r in rows('r23','r23_chest_per_block_all10'):
        b,t = int(r['block_global_idx']),int(r['seg_len'])
        assert (b,t) not in cells and int(r['bit_exact_ok'])==1
        assert int(r['flac_86b_bytes'])-86==int(r['flac_frame_bytes'])
        for obj in ['huff','rw','rc']:
            codec = 'huff' if obj=='huff' else 'rice'
            for side in ['bin','exp']:
                k=obj+'_'+side
                assert int(r[k+'_post_total'])==1+min(int(r[k+'_pre_total']),min(int(r[codec+'_d1_bytes']),int(r[codec+'_d2_bytes'])))
        cells[b,t]=r
    assert len(cells)==4620
    def read(col):
        return np.array([[int(cells[b,t][col]) for b in range(462)] for t in grid])
    ids=read('subject')
    assert (ids==ids[0]).all() and len(set(ids[0]))==15
    folds=list(rows('r23','r23_loo_folds'))
    read_cache={p+'_'+side+'_post_total':read(p+'_'+side+'_post_total')
                for p in ['huff','rw','rc'] for side in ['bin','exp']}
    seen=set()
    for s in rows('r23','r23_loo_summary'):
        key=lambda r: tuple(r[i] for i in ['objective','regime','menu'])
        assert key(s) not in seen
        seen.add(key(s))
        prefix={'width':'rw','ca2':'rc'}[s['objective']]
        compact=s['regime'].startswith('F1')
        f=read('flac_86b_bytes')-86*compact if s['menu']=='with_flac' else 10**6
        def price(side):
            return 1+np.minimum(f,np.minimum(*[read(p+'_'+side+'_post_total') for p in ['huff',prefix]])-17*compact)
        a,e=price('bin'),price('exp')
        held=set()
        total=matched=0
        for r in folds:
            if key(r)!=key(s): continue
            who=int(r['heldout_subject'])
            assert who not in held
            held.add(who)
            test=ids[0]==who
            i=a[:,~test].sum(1).argmin()
            both=np.minimum(e,a[i])
            j=both[:,~test].sum(1).argmin()
            assert (grid[i],grid[j])==(int(r['train_S_A_star']),int(r['train_S_E_star']))
            for x,col in [(a[i],'heldout_A_bytes'),(both[j],'heldout_B_bytes')]:
                assert x[test].sum()==int(r[col])
            if s['menu']=='with_flac':
                def plain(side):
                    return np.minimum(*[read_cache[p+'_'+side+'_post_total'] for p in ['huff',prefix]])
                matched+=np.maximum(0,plain('bin')[i,test]-plain('exp')[j,test]).sum()
            total+=(a[i]-both[j])[test].sum()
        assert held==set(ids[0]) and total==int(s['gain_bytes'])
        print(*key(s),total,matched)
    assert len(seen)==8 and len(folds)==120
if __name__=='__main__':
    main()



