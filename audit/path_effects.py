"""Decompose the measured fallback and path-code savings, in bytes."""
from pathlib import Path
from collections import defaultdict
import csv
import json

root = Path(__file__).resolve().parents[1] / 'real'
dev = json.loads((root / 'r02/results/task3_mitbih_results.json').read_bytes())
def config(r):
    return r['seg_len'], r['dp_c'], r['dp_j']
cells = dev['dev_tuning']
assert len(cells) == 6 and {config(r) for r in cells} == {
    (s,c,j) for s in (32,64,128) for c,j in ((6,15),(10,25))}
assert config(min(cells, key=lambda r:r['total_bytes'])) == config(dev['frozen_dev_config']) == (32,6,15)

for ds,n in [('ecg41',1312),('chest',462)]:
    blocks = defaultdict(dict)
    fb = defaultdict(list)
    before = defaultdict(int)
    changes = defaultdict(lambda:[0,0,0])
    symmetric = defaultdict(list)
    with (root / f'r25/results/r25_{ds}_per_block_all10.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            b,t = int(r['block_global_idx']),int(r['seg_len'])
            assert t not in blocks[b] and int(r['bit_exact_ok'])==1
            a,e = [int(r[p+'_new_post_total_bytes']) for p in ('bin','exp')]
            free = int(r['exp_new_pre_total_bytes'])-int(r['exp_new_pre_side_bytes'])
            # Pre-fallback lengths omit the one-byte selector charged at deployment.
            assert free==18+int(r['exp_res_bytes'])
            free+=1
            fixed = 1+min(int(r['huff_d1_bytes']),int(r['huff_d2_bytes']))
            symmetric[b].append(tuple(min(fixed,19+int(r[p+'_res_bytes'])) for p in ('bin','exp')))
            blocks[b][t] = a,e,None if int(r['same_path_bin_exp']) else free
            pre = int(r['bin_old_pre_total_bytes'])-int(r['exp_old_pre_total_bytes'])
            post = int(r['bin_old_post_total_bytes'])-int(r['exp_old_post_total_bytes'])
            changes[t][0]+=post
            changes[t][1]+=post-pre
            if int(r['bin_old_fb_code']) and int(r['exp_old_fb_code']):
                assert post==0
                changes[t][2]-=pre
            if t==32:
                pair = tuple(int(r[p+'_old_fb_code'])!=0 for p in ('bin','exp'))
                before[pair]+=int(r['bin_old_pre_total_bytes'])-int(r['exp_old_pre_total_bytes'])
                fb[pair].append(int(r['bin_old_post_total_bytes'])-int(r['exp_old_post_total_bytes']))
    assert len(blocks)==n
    stats = {key:(len(v),sum(v)) for key,v in fb.items()}
    counts = [0]*5
    for grid in blocks.values():
        assert set(grid)=={2**i for i in range(3,13)}
        a,e,free = zip(*grid.values())
        local = min(a)
        ceiling = min((v for v in free if v is not None),default=local)
        gain = max(0,local-min(e))
        assert gain<=max(0,local-ceiling)
        delta = [all(v is None for v in free),ceiling<local,gain>0,max(0,local-ceiling),gain]
        counts = [x+y for x,y in zip(counts,delta)]
    gains = []
    for group in symmetric.values():
        local,expanded = zip(*group)
        gains.append(max(0,min(local)-min(expanded)))
    both_free = sum(g>0 for g in gains),sum(gains)
    print(ds,stats,dict(before),counts,both_free)
    assert both_free=={'ecg41':(394,4715),'chest':(433,51585)}[ds]
    if ds=='ecg41':
        assert stats=={(False,False):(1216,-1023),(True,True):(96,0)}
        assert before=={(False,False):-1023,(True,True):-26}
        assert counts==[905,407,0,21335,0]
    else:
        assert stats=={(True,True):(302,0),(True,False):(64,7335),
                       (False,False):(86,742),(False,True):(10,-174)}
        assert before=={(True,True):-7657,(True,False):8506,(False,False):742,(False,True):-331}
        assert counts==[25,437,117,60822,13496]

        wins = {t:(inc,erased) for t,(net,inc,erased) in changes.items() if net>0}
        print('Interval, net increase and losses erased on double fallback',wins)
        assert set(wins)=={2**i for i in range(3,11)}
        assert all(erased>inc>0 for inc,erased in wins.values())
