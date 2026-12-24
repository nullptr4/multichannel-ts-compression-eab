"""Count requested byte ranges at the PyArrow file interface, not disk traffic."""
from pathlib import Path
import io,zipfile,csv
import pyarrow as pa, pyarrow.parquet as pq
import numpy as np
root=Path(__file__).resolve().parents[1]
class Trace(io.BytesIO):
    def __init__(self,data):
        super().__init__(data)
        self.ranges=[]
    def read(self,n=-1):
        p=self.tell()
        b=super().read(n)
        self.ranges.append((p,p+len(b)))
        return b
    def readinto(self,b):
        p=self.tell()
        n=super().readinto(b)
        self.ranges.append((p,p+n))
        return n
def extent(ranges):
    last=total=0
    for a,b in sorted(ranges):
        total+=max(0,b-max(last,a))
        last=max(last,b)
    return total
names=[f'{x}_acceleration' for x in 'xyz']
schema=pa.schema([pa.field(x,pa.int16(),nullable=False) for x in names])
rows=[]
with zipfile.ZipFile(root/'real/r08/data/uci_287_raw.zip') as z:
    for i in range(1,16):
        name,=[n for n in z.namelist() if Path(n).name==f'{i}.csv']
        with z.open(name) as f:
            x=np.loadtxt(f,delimiter=',',usecols=(1,2,3),dtype=np.int16)
        x=x[:len(x)//4096*4096]
        table=pa.Table.from_arrays([pa.array(a) for a in x.T],schema=schema)
        dest=pa.BufferOutputStream()
        pq.write_table(table,dest,row_group_size=4096,use_dictionary=False,column_encoding='DELTA_BINARY_PACKED',compression='ZSTD',compression_level=3)
        blob=dest.getvalue().to_pybytes()
        for j,cols in enumerate([[n] for n in names]+[names]):
            f=Trace(blob)
            pf=pq.ParquetFile(f,pre_buffer=False)
            opening=list(f.ranges)
            assert len(opening)>0
            f.ranges.clear()
            actual=pf.read(columns=cols,use_threads=False)
            assert actual.equals(table.select(cols))
            chunks=sum(pf.metadata.row_group(k).column(names.index(n)).total_compressed_size for k in range(pf.num_row_groups) for n in cols)
            req=opening+f.ranges
            rows.append([i,'xyz*'[j],len(blob),chunks,sum(b-a for a,b in opening),sum(b-a for a,b in f.ranges),sum(b-a for a,b in req),extent(req)])
with Path(__file__).with_suffix('.csv').open('w',newline='') as out:
    w=csv.writer(out)
    w.writerow('subject,projection,file,chunk_bytes,open_bytes,read_after_open,requested,unique'.split(','))
    w.writerows(rows)
for p in 'xyz*':
    a=np.array([r[2:] for r in rows if r[1]==p]).sum(axis=0)
    print(p,a)
    assert a[0]==4680708
by_id={int(t['subject']):t for t in csv.DictReader((root/'real/r09/results/uci287_per_subject_bytes.csv').open()) if t['config']=='dbp_zstd3'}
assert len(by_id)==15
for subj,proj,size,chunk,opening,read,req,unique in rows:
    ref=by_id[subj]
    assert int(ref['total_file_bytes'])==size
    assert chunk==int(ref['col_sum_compressed_bytes' if proj=='*' else proj+'_compressed_bytes'])
    assert read==chunk and unique<=min(req,size)
print('All 60 reads agree with per-file column chunk metadata after opening.')
