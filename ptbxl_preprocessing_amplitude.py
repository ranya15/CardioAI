"""Patient-disjoint PTB-XL preprocessing. Run from project root."""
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
OUT = Path('./processed/amplitude_preserving')
REFERENCE = Path('./processed/patient_disjoint')
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ['CD', 'HYP', 'MI', 'NORM', 'STTC']
meta = pd.read_csv(DATA / 'ptbxl_database.csv')
scp = pd.read_csv(DATA / 'scp_statements.csv', index_col=0)
mapping = scp.loc[scp.diagnostic == 1, 'diagnostic_class'].dropna().to_dict()
# Retain the original script's age/sex eligibility filter for comparability.
meta = meta.dropna(subset=['age', 'sex']).copy()
meta['classes'] = meta.scp_codes.map(lambda s: sorted({mapping[k] for k in ast.literal_eval(s) if k in mapping and mapping[k] in CLASSES}))
meta = meta[meta.classes.map(bool)].copy()
assert meta.patient_id.notna().all()
assert meta.ecg_id.is_unique
assert meta.strat_fold.isin(range(1, 11)).all()
parts = {'train': meta[meta.strat_fold.between(1,8)], 'val': meta[meta.strat_fold == 9]}

def verify(parts):
    for i, (a, x) in enumerate(parts.items()):
        assert len(x), f'Empty partition: {a}'
        for b, y in list(parts.items())[i+1:]:
            for col in ['patient_id', 'ecg_id']:
                overlap = set(x[col]) & set(y[col])
                assert not overlap, f'{a}/{b}: {col} overlap {len(overlap)}'
                print(f'{a}/{b} {col} overlap: {len(overlap)}')
verify(parts)
mlb = MultiLabelBinarizer(classes=CLASSES).fit([CLASSES])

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

summary, skipped, retained = [], [], {}
for name, rows in parts.items():
    reference = pd.read_csv(REFERENCE / f'{name}_manifest.csv')
    rows = rows.set_index('ecg_id', drop=False).loc[reference.ecg_id].reset_index(drop=True)
    path = OUT / f'ptbxl_{name}.h5'
    temp = path.with_suffix('.tmp')
    kept = []
    with h5py.File(temp, 'w') as f:
        f.attrs['class_names'] = np.array(CLASSES, dtype=h5py.string_dtype())
        f.attrs['partition'] = name
        ds = {'signals': f.create_dataset('signals', (0,5000,12), maxshape=(None,5000,12), dtype='float32', chunks=(1,5000,12), compression='gzip', compression_opts=1),
              'labels': f.create_dataset('labels', (0,5), maxshape=(None,5), dtype='int8'),
              **{k: f.create_dataset(k, (0,), maxshape=(None,), dtype='int64') for k in ['ids','patient_ids','strat_fold']}}
        for row in tqdm(rows.itertuples(index=False), total=len(rows), desc=name):
            try:
                x, fields = wfdb.rdsamp(str(DATA / row.filename_hr))
                if fields.get('units') != ['mV'] * 12:
                    raise ValueError(f"Unexpected signal units: {fields.get('units')}")
                x = preprocess(x, int(fields['fs']))
                y = mlb.transform([row.classes])[0]
            except Exception as e:
                skipped.append({'partition':name,'ecg_id':row.ecg_id,'reason':str(e)})
                continue
            n = len(kept)
            for key, value in [('signals',x),('labels',y),('ids',row.ecg_id),('patient_ids',row.patient_id),('strat_fold',row.strat_fold)]:
                ds[key].resize(n+1, axis=0)
                ds[key][n] = value
            kept.append({'ecg_id':row.ecg_id,'patient_id':row.patient_id,'strat_fold':row.strat_fold, **dict(zip(CLASSES,y))})
        if not kept:
            raise RuntimeError(f'No usable records in {name}; check dataset path and skipped records.')
    actual = pd.DataFrame(kept)
    cols = ['ecg_id', 'patient_id', 'strat_fold'] + CLASSES
    pd.testing.assert_frame_equal(actual[cols].reset_index(drop=True), reference[cols].reset_index(drop=True), check_dtype=False)
    temp.replace(path)
    retained[name] = pd.DataFrame(kept)
    retained[name].to_csv(OUT / f'{name}_manifest.csv', index=False)
    summary.append({'partition':name,'eligible_records':len(rows),'records':len(kept),'patients':retained[name].patient_id.nunique(),'skipped':len(rows)-len(kept), **{c:int(retained[name][c].sum()) for c in CLASSES}})
verify(retained)
pd.DataFrame(skipped, columns=['partition','ecg_id','reason']).to_csv(OUT/'skipped_records.csv', index=False)
report = pd.DataFrame(summary)
report.to_csv(OUT/'split_summary.csv', index=False)
print(report.to_string(index=False))
print('Completed amplitude-preserving preprocessing:', OUT)
print('Training and validation manifests match original. Test signals not opened.')
