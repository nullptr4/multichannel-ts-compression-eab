"""Validate R07 stage totals and isolate the payoff of better residual pricing."""
from pathlib import Path
import csv
d=Path(__file__).resolve().parents[1]/'real/r07/results'
def read(name):
    return list(csv.DictReader((d/name).open()))
blocks=read('stage1_per_block.csv')
summary=read('stage1_methods_summary.csv')
for m in summary:
    z=[r for r in blocks if r['method']==m['method']]
    assert len(z)==len({(r['subject'],r['block_idx']) for r in z})==96
    for r in z:
        assert int(r['total_bytes'])==sum(int(r[k+'_bytes']) for k in ('header','selector','path','residual'))
    assert sum(int(r['total_bytes']) for r in z)==int(m['total_bytes'])
print('stage1',len(summary),'methods',len(blocks),'rows reconcile')
for r in read('stage2_loro_symbol_luts.csv'):
    assert set(r['train_records'].split('+'))=={'100','101','102'}-{r['held_out_record']}
z={}
for r in read('stage2_cost_comparison.csv'):
    n=int(r['total_bytes'])
    assert n==sum(int(r[k+'_bytes']) for k in ('header','path','residual'))
    assert n==sum(int(r['subj_'+k+'_bytes']) for k in ['100','101','102'])
    z.setdefault(r['config'],{})[r['cost_mode']]=n
print('stage2',len(z),'configurations; change in bytes after leave-one-record-out Huffman pricing')
for k,v in z.items():
    if 's32_' in k or 'full_lag' in k:
        print(k,v['orig'],v['loro_huff'],v['loro_huff']-v['orig'])
