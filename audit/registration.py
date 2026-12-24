"""Check numerical claims of the registration abstract against block tables and actual files."""
from collections import defaultdict
import csv
from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
def read(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def main():
    primary=[r for r in read('audit/factorial.csv') if r['dataset']=='ECG']
    def size(t,which):
        sample=[r for r in primary if int(r['interval'])==t]
        assert len({(r['subject'],r['block']) for r in sample})==len(sample)==96
        return sum(int(r[which]) for r in sample)
    base,both,local=size(4096,'binary'),size(32,'expanded'),size(32,'binary')
    assert round(100*(base-both)/base,2)==2.27 and both-local==21
    print('Pilot',base,both,local)
    hold=list(read('real/r22/results/r22_ecg_per_block_all10.csv'))
    def total(t,p):
        cell=[r for r in hold if int(r['seg_len'])==t]
        assert len({(r['unit_id'],r['unit_block_idx']) for r in cell})==len(cell)==1312
        assert len(set(r['unit_id'] for r in cell))==41
        return sum(int(r[p+'_post_total_bytes']) for r in cell)
    diffs=[total(4096,'bin')-total(32,p) for p in ['bin','exp']]
    assert diffs==[147461,146438]
    print('Holdout',diffs)
    for ds,n,u,saving in [('ecg41',1312,41,0),('chest',462,15,13496)]:
        grid=defaultdict(dict)
        for r in read('real/r25/results/r25_'+ds+'_per_block_all10.csv'):
            k=(r['unit_id'],r['unit_block_idx'])
            t=int(r['seg_len'])
            assert t not in grid[k] and int(r['bit_exact_ok'])
            grid[k][t]=tuple(int(r[p+'_new_post_total_bytes']) for p in ['bin','exp'])
        assert len(grid)==n and len({k[0] for k in grid})==u
        assert all(sorted(c)==[2**i for i in range(3,13)] for c in grid.values())
        gains=[max(0,min(a for a,b in c.values())-min(b for a,b in c.values())) for c in grid.values()]
        assert sum(gains)==saving
        print('Packed',ds,n,u,sum(gains))
    for i,expected in [(16,6090),(17,813),(18,2913)]:
        prefix='chest_T512_'+('f1_s1_' if i==18 else '')
        a,b=[(root/f'real/r{i}/files/{prefix}strategy_{s}.r{i}c').stat().st_size for s in 'ab']
        assert a-b==expected
        print('Headers',i,a,b,a-b)
    if (root/'paper/CMT.md').exists():
        doc=(root/'paper/CMT.md').read_text(encoding='utf8')
        abstract=doc.split('## Abstract\n')[1].strip()
        assert re.findall(r'\d[\d,]*(?:\.\d+)?%?',abstract)==['32','2.27%','21','41','147,461','146,438','1,312','13,496','15','512','6,090','813','2,913']
        print('CMT abstract numerals checked')
if __name__=='__main__':
    main()
