"""Recompute decision interval comparisons independently of the sweep optimizer."""
from headers import rows,np
from collections import defaultdict,Counter

def main():
    periods=[2**i for i in range(3,13)]
    print('dataset,stage,interval,local,expanded,delta,optional')
    for ds,n,m in [('ECG',1312,41),('chest',462,15)]:
        data=defaultdict(dict)
        for r in rows('r22','r22_'+ds.lower()+'_per_block_all10'):
            key=(int(r['unit_id']),int(r['unit_block_idx']))
            t=int(r['seg_len'])
            assert t not in data[key] and r['bit_exact_ok']=='1'
            for k in ('bin','exp'):
                a=int(r[k+'_pre_total_bytes'])
                b=int(r[k+'_post_total_bytes'])
                assert a==18+int(r[k+'_pre_side_bytes'])+int(r[k+'_pre_res_bytes'])
                assert b==19+int(r[k+'_post_side_bytes'])+int(r[k+'_post_res_bytes'])
                assert b==1+min(a,int(r['huff_d1_bytes']),int(r['huff_d2_bytes']))
            data[key][t]=r
        assert len(data)==n and all(sorted(v)==periods for v in data.values())
        keys=sorted(data)
        ids=np.array([k[0] for k in keys])
        assert len(set(ids))==m
        for stage in ['pre','post']:
            folds={int(r['heldout_unit']):r for r in rows('r22','r22_loo_folds') if r['dataset']==ds and r['billing']==stage}
            assert set(folds)==set(ids)
            a,b=[np.array([[int(data[k][t][method+'_'+stage+'_total_bytes']) for t in periods] for k in keys]) for method in ('bin','exp')]
            for j,t in enumerate(periods):
                u,v=a[:,j],b[:,j]
                print(ds,stage,t,u.sum(),v.sum(),(u-v).sum(),np.maximum(u-v,0).sum(),sep=',')
            local=expanded=opt=0
            for sid in sorted(folds):
                test=ids==sid
                def select(cost):
                    return min(range(10),key=lambda j:(cost[~test,j].sum(),-periods[j]))
                ja,jb=select(a),select(b)
                fold=folds[sid]
                assert [int(fold['train_selected_'+k+'_S']) for k in ['bin','exp']]==[periods[ja],periods[jb]]
                u,v=a[test,ja],b[test,jb]
                assert [int(fold['heldout_'+k+'_bytes']) for k in ['bin','exp']]==[u.sum(),v.sum()]
                local+=u.sum()
                expanded+=v.sum()
                opt+=np.maximum(u-v,0).sum()
            print(ds,stage,'LOO',local,expanded,local-expanded,opt,sep=',')
            x,y=a.min(axis=1),b.min(axis=1)
            gain=np.maximum(x-y,0).sum()
            print(ds,stage,'best-per-block',x.sum(),y.sum(),(x-y).sum(),gain,sep=',')
            ref,=[r for r in rows('r22','r22_oracle10_summary') if r['dataset']==ds and r['billing']==stage]
            assert gain==int(ref['union_vs_bin10_saved_bytes'])
if __name__=='__main__':
    main()
