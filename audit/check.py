"""Verify raw UCI windows against both saved representations. No codec tuning on test."""
from pathlib import Path
import json, hashlib
import numpy as np
base=Path(__file__).resolve().parents[1]/'real/data'
manifest=json.loads((base/'data_manifest.json').read_text())
for filename,key in [('uci_har_download.zip','outer_zip_sha256'),('uci_har_dedup_segments.npz','prepared_npz_sha256')]:
    assert hashlib.sha256((base/filename).read_bytes()).hexdigest()==manifest[key]
segments=np.load(base/manifest['prepared_npz_path'])
ids=set()
for split,tag in [('train','dev'),('test','test')]:
    folder=base/'uci_har_extracted/UCI HAR Dataset'/split
    subj,act=[np.loadtxt(folder/f'{k}_{split}.txt',dtype=int) for k in ('subject','y')]
    assert not ids.intersection(subj)
    ids.update(subj)
    raw=np.stack([np.loadtxt(folder/f'Inertial Signals/{c}_{split}.txt') for c in manifest['channels_9']],axis=1)
    duplicate=(raw[:-1,:,64:].view('u8')==raw[1:,:,:64].view('u8')).all(axis=(1,2))
    assert np.all(subj[:-1][duplicate]==subj[1:][duplicate])
    groups=np.split(np.arange(len(subj)),np.flatnonzero(~duplicate)+1)
    meta=manifest[f'{tag}_segments_meta']
    assert len(groups)==len(meta)
    count=0
    for g,m in zip(groups,meta):
        assert np.all(subj[g]==m['subject']) and np.all(act[g]==m['activity'])
        arr=np.concatenate([raw[g[0],:,:64],raw[g,:,64:].transpose(1,0,2).reshape(9,-1)],axis=1)
        assert arr.shape[1]==m['length']
        count+=arr.shape[1]
        for bits in (32,64):
            data=segments[f"{tag}_seg_{m['seg_id']:04}_f{bits}"]
            assert data.shape==arr.shape and arr.astype(f'float{bits}').tobytes()==data.tobytes()
    print(tag,len(set(subj)),'subjects',len(groups),'segments',count,'timestamps',duplicate.sum()*64,'overlap samples removed')
print('hashes, subject separation, source reconstruction, float32/64 byte checks passed')
