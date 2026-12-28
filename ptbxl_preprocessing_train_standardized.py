"""B5-B: fit per-lead statistics on training only; transform train and val."""
from pathlib import Path
import json, shutil
import h5py
import numpy as np
from tqdm import tqdm

SOURCE = Path('processed/amplitude_preserving')
OUT = Path('processed/train_standardized')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if any((OUT / f'ptbxl_{p}.h5').exists() for p in ('train','val')):
        raise FileExistsError('B5-B output already exists; move it before regenerating.')
    total = np.zeros(12, dtype=np.float64)
    squares = total.copy()
    count = 0
    with h5py.File(SOURCE/'ptbxl_train.h5','r') as f:
        d = f['signals']
        for i in tqdm(range(0,len(d),32), desc='Fit training statistics'):
            x = d[i:i+32].astype(np.float64)
            assert np.isfinite(x).all()
            total += x.sum(axis=(0,1))
            squares += np.square(x).sum(axis=(0,1))
            count += x.shape[0]*x.shape[1]
    mean = total/count
    std = np.sqrt(np.maximum(squares/count-mean**2,0))
    assert np.isfinite(std).all() and (std>1e-8).all()
    print('Training mean:',mean,'\nTraining std:',std)
    metadata = {}
    for part, expected in [('train',17084),('val',2146)]:
        target = OUT/f'ptbxl_{part}.h5'
        tmp = target.with_suffix('.tmp')
        with h5py.File(SOURCE/target.name,'r') as src, h5py.File(tmp,'w') as dst:
            d = src['signals']; assert d.shape == (expected,5000,12)
            for k,v in src.attrs.items(): dst.attrs[k]=v
            dst.attrs['normalization']='training-derived per-lead standardization'
            dst.attrs['training_mean']=mean; dst.attrs['training_std']=std
            for k in src:
                if k!='signals': src.copy(k,dst)
            out = dst.create_dataset('signals',shape=d.shape,dtype='float32',chunks=(1,5000,12),compression='gzip',compression_opts=1)
            for i in tqdm(range(0,len(d),32),desc=part):
                x=((d[i:i+32]-mean)/std).astype(np.float32)
                assert np.isfinite(x).all()
                out[i:i+len(x)]=x
            for k in ('ids','patient_ids','labels','strat_fold'):
                assert np.array_equal(src[k][:],dst[k][:])
            metadata[part]=(set(dst['ids'][:]),set(dst['patient_ids'][:]))
        tmp.replace(target)
        shutil.copyfile(SOURCE/f'{part}_manifest.csv',OUT/f'{part}_manifest.csv')
    for a,b in zip(metadata['train'],metadata['val']): assert not a&b
    for name in ('split_summary.csv','skipped_records.csv'): shutil.copyfile(SOURCE/name,OUT/name)
    (OUT/'training_statistics.json').write_text(json.dumps({'mean':mean.tolist(),'std':std.tolist(),'samples_per_lead':count,'fit_partition':'train'},indent=2))
    print('Completed B5-B. IDs, labels and folds unchanged; zero overlap. Test signals not opened.')

if __name__=='__main__': main()
