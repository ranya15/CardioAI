"""E10: prepare fold 10 only, using frozen training statistics."""
import ast
import os
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import wfdb
from scipy.signal import butter, filtfilt, iirnotch, resample_poly
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm import tqdm

DATA = Path(os.environ.get('PTBXL_ROOT', 'data/ptb-xl-1.0.3'))
OUT = Path('processed/train_standardized')
REFERENCE = Path('processed/patient_disjoint')
CLASSES = ['CD', 'HYP', 'MI', 'NORM', 'STTC']

def preprocess(x, fs):
    # Same nominal filter settings as original, no random augmentation.
    b, a = butter(4, [0.5, 45], btype='bandpass', fs=fs)
    x = filtfilt(b, a, x, axis=0)
    b, a = iirnotch(50, 30, fs=fs)
    x = filtfilt(b, a, x, axis=0)
    if fs != 500:
        x = resample_poly(x, 500, fs, axis=0)
    # Fixed scaling: retain physical mV amplitudes (scale = 1 mV).
    x = x / 1.0
    if len(x) < 5000:
        x = np.pad(x, ((0, 5000-len(x)), (0,0)))
    elif len(x) > 5000:
        start = (len(x)-5000)//2
        x = x[start:start+5000]
    if x.shape != (5000,12) or not np.isfinite(x).all() or np.all(np.abs(np.diff(x, axis=0)) < 1e-6) or np.any((x >= 32767) | (x <= -32768)):
        raise ValueError('Signal failed quality checks')
    return x.astype('float32')

def main():
    target = OUT / 'ptbxl_test.h5'
    manifest = OUT / 'test_manifest.csv'
    if target.exists() or manifest.exists():
        raise FileExistsError('Test output already exists; refusing to overwrite.')
    ref = pd.read_csv(REFERENCE / 'test_manifest.csv')
    assert len(ref) == 2158 and ref.patient_id.nunique() == 1877
    assert ref.ecg_id.is_unique and (ref.strat_fold == 10).all()
    cols = ['ecg_id', 'patient_id', 'strat_fold'] + CLASSES
    meta = pd.read_csv(DATA / 'ptbxl_database.csv')
    scp = pd.read_csv(DATA / 'scp_statements.csv', index_col=0)
    mapping = scp.loc[scp.diagnostic == 1, 'diagnostic_class'].dropna().to_dict()
    meta = meta.dropna(subset=['age','sex']).copy()
    meta['classes'] = meta.scp_codes.map(lambda s: sorted({mapping[k] for k in ast.literal_eval(s) if k in mapping and mapping[k] in CLASSES}))
    meta = meta[meta.classes.map(bool) & (meta.strat_fold == 10)].copy()
    assert meta.ecg_id.is_unique
    assert set(meta.ecg_id) == set(ref.ecg_id)
    rows = meta.set_index('ecg_id', drop=False).loc[ref.ecg_id].reset_index(drop=True)
    mlb = MultiLabelBinarizer(classes=CLASSES).fit([CLASSES])
    labels = mlb.transform(rows.classes)
    actual = rows[['ecg_id','patient_id','strat_fold']].copy()
    actual[CLASSES] = labels
    pd.testing.assert_frame_equal(actual[cols], ref[cols], check_dtype=False)
    stats = []
    for part, n in [('train',17084),('val',2146)]:
        with h5py.File(OUT / f'ptbxl_{part}.h5','r') as f:
            assert f['signals'].shape == (n,5000,12)
            assert list(f.attrs['class_names'].astype(str)) == CLASSES
            assert f.attrs['normalization'] == 'training-derived per-lead standardization'
            assert not set(f['ids'][:]) & set(ref.ecg_id)
            assert not set(f['patient_ids'][:]) & set(ref.patient_id)
            assert np.isin(f['strat_fold'][:], range(1,9) if part=='train' else [9]).all()
            stats.append((f.attrs['training_mean'],f.attrs['training_std']))
        print(f'{part}/test ECG and patient overlap: 0')
    mean,std = stats[0]
    assert np.array_equal(mean,stats[1][0]) and np.array_equal(std,stats[1][1])
    assert mean.shape == std.shape == (12,) and np.isfinite(mean).all() and np.isfinite(std).all() and (std>1e-8).all()
    import json
    saved = json.loads((OUT/'training_statistics.json').read_text())
    assert saved['fit_partition']=='train' and saved['samples_per_lead']==17084*5000
    assert np.array_equal(mean,saved['mean']) and np.array_equal(std,saved['std'])
    tmp = target.with_suffix('.tmp')
    try:
        with h5py.File(tmp,'w') as f:
            f.attrs['class_names'] = np.array(CLASSES,dtype=h5py.string_dtype())
            f.attrs['partition']='test'
            f.attrs['normalization']='training-derived per-lead standardization'
            f.attrs['training_mean']=mean
            f.attrs['training_std']=std
            for k,col in [('ids','ecg_id'),('patient_ids','patient_id'),('strat_fold','strat_fold')]:
                f.create_dataset(k,data=actual[col].to_numpy(dtype=np.int64))
            f.create_dataset('labels',data=labels.astype(np.int8))
            d=f.create_dataset('signals',shape=(len(rows),5000,12),dtype='float32',chunks=(1,5000,12),compression='gzip',compression_opts=1)
            for i,row in enumerate(tqdm(rows.itertuples(index=False),total=len(rows),desc='Fold 10')):
                x,fields=wfdb.rdsamp(str(DATA/row.filename_hr))
                if fields.get('units') != ['mV']*12:
                    raise ValueError(f'Unexpected units for ECG {row.ecg_id}')
                x=((preprocess(x,int(fields['fs']))-mean)/std).astype(np.float32)
                assert np.isfinite(x).all(), row.ecg_id
                d[i]=x
        actual[cols].to_csv(manifest,index=False)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
        raise
    print('Completed:',target)
    print('2158 ECGs; 1877 patients; zero overlap; no skipped records.')
    print('Training statistics reused. No model inference or test metrics computed.')

if __name__=='__main__': main()
