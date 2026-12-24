from household import folder,rawblocks,c
import csv,numpy as np
def read(name):
    return list(csv.DictReader((folder/'results'/name).open()))
base=read('baselines_per_block.csv')
emp=read('factorial_per_block_wide.csv')
rice=read('rice256_per_block_wide.csv')
assert len(base)==len(emp)==len(rice)==462
sizes=[]
for i,(line,x) in enumerate(rawblocks()):
    blob,_=c.encode_int_block(x,c.INT_M_RAW,c.ENT_ZSTD)
    assert c.decode_int_block(blob).tobytes()==x.tobytes()
    assert len(blob)==int(base[i]['raw_zstd3_bytes'])
    assert int(emp[i]['start_line'])==line
    assert emp[i]['start_time']==rice[i]['start_time']==base[i]['start_time']
    sizes.append([len(blob),int(emp[i]['bin_32_post_bytes']),int(emp[i]['exp_32_post_bytes'])])
s=np.array(sizes)
assert len(s)==462
print('raw zstd, binary, expanded',s.sum(0))
print('expanded beats raw',sum(s[:,2]<s[:,0]),'best vs best with expanded',s[:,:2].min(1).sum(),s.min(1).sum())
for data in [emp,rice]:
    for phase in ['pre','post']:
        print(phase,[sum(int(r[f'bin_{k}_{phase}_bytes'])-int(r[f'exp_{k}_{phase}_bytes']) for r in data) for k in (4096,128,32)])
