"""Predict packed-path costs from R22 only and bound any side-code improvement."""
from headers import rows, np
from collections import Counter

def main():
    print('dataset,interval,local,expanded,replacement,optional,free_exp_optional,free_both_optional,distinct_ceiling,local_intervals,expanded_intervals')
    for ds,n,m,width in [('ecg',1312,41,9),('chest',462,15,6)]:
        grid=[2**i for i in range(12,2,-1)]
        cells={}
        for r in rows('r22','r22_'+ds+'_per_block_all10'):
            b,t,k=[int(r[x]) for x in ('block_global_idx','seg_len','K')]
            assert (b,t) not in cells and t*k==4096
            fallback=min(int(r['huff_d1_bytes']),int(r['huff_d2_bytes']))+1
            costs=[]
            for p in ['bin','exp']:
                w=width if p=='exp' and int(r['exp_n_seg_long']) else 1
                side=min(1+(w*k+7)//8,int(r[p+'_pre_side_bytes']))
                base=19+int(r[p+'_pre_res_bytes'])
                costs.extend([min(base+side,fallback),min(base,fallback)])
            same=int(r['same_path_bin_exp'])
            assert same in [0,1]
            if same:
                assert costs[:2]==costs[2:]
            cells[b,t]=(int(r['unit_id']),*costs,same)
        assert len(cells)==n*10
        ids,a,a0,e,e0,same=np.array([[cells[b,t] for b in range(n)] for t in grid]).transpose(2,0,1)
        assert (ids==ids[0]).all() and len(set(ids[0]))==m
        different=np.where(same,10**9,e0)
        def report(t,x,y,v,z,ceiling,ix='',iy=''):
            opt=lambda d:np.maximum(d,0).sum()
            assert np.all(y>=z) and np.all(x>=v)
            print(ds,t,x.sum(),y.sum(),(x-y).sum(),opt(x-y),opt(x-z),opt(v-z),ceiling,ix,iy,sep=',')
        for i,t in enumerate(grid):
            report(t,a[i],e[i],a0[i],e0[i],np.maximum(a[i]-different[i],0).sum())
        ix,iy=[],[]
        for who in ids[0]:
            train=ids[0]!=who
            ix.append(a[:,train].sum(1).argmin())
            iy.append(e[:,train].sum(1).argmin())
        def dist(choices):
            return '|'.join(f'{grid[i]}x{c}' for i,c in sorted(Counter(choices).items()))
        j=np.arange(n)
        report('loo',a[ix,j],e[iy,j],a0[ix,j],e0[iy,j],'NA',dist(ix),dist(iy))
        check=(a.min(0).sum(),np.maximum(a.min(0)-e.min(0),0).sum(),
               np.maximum(a.min(0)-different.min(0),0).sum())
        assert check=={'ecg':(5530052,0,21335),'chest':(3795454,13496,60822)}[ds]
        report('all',a.min(0),e.min(0),a0.min(0),e0.min(0),np.maximum(a.min(0)-different.min(0),0).sum())
if __name__=='__main__':
    main()
