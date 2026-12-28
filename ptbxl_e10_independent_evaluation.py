"""Frozen fold-10 evaluation. First run --check-only, then --evaluate. No training."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
from ptbxl_b7_trial import ECGDataset, ECG_CNN_GRU_Attn, CLASSES, ROOT
from ptbxl_b7_threshold_optimization import evaluate

OUT=Path('results/e10_independent_test')
WFILE=Path('results/e8b_ensemble_validation/seed_42/budget_100/weights.json')
SELECTED={'reference':('llm',1),'llm':('llm',20),'random':('random',5),'bayesian':('bayesian',11)}
MATCHED={'llm':9,'random':5,'bayesian':9}
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def trial(m,i): return Path(f'results/b7_{m}/seed_42/trial_{i:03d}')
def make_model(h):
    return ECG_CNN_GRU_Attn(cnn_channels=(h['channels'],2*h['channels']),gru_hidden=h['gru_hidden'],gru_layers=h['gru_layers'],dropout=h['dropout'],attn_dim=h['attn_dim'],reduction=h['reduction'])
def plan():
    allw=json.loads(WFILE.read_text()); ens={k:v for k,v in allw.items() if k.endswith('_class_auc')}
    assert len(ens)==18
    models={}; singles={}
    def add(m,i,seed=42,name=None):
        key=f'{m}_{i:03d}_seed{seed}'
        src=trial(m,i); folder=src if seed==42 else Path(f'results/e9_reproducibility/{name}/seed_43')
        hp=json.loads((src/'proposal.json').read_text())['config']; r=json.loads((folder/'result.json').read_text())
        p=folder/'best_model.pth'; model=make_model(hp)
        assert sum(x.numel() for x in model.parameters())==r['parameters']
        model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
        models[key]=dict(path=str(p),sha256=digest(p),hp=hp,parameters=r['parameters'],validation_auroc=r['macro_auroc'])
        return key
    for name,(m,i) in SELECTED.items():
        for seed in (42,43): singles[f'{name}_seed{seed}']=add(m,i,seed,name)
    for m,i in MATCHED.items(): singles[f'matched10_{m}']=add(m,i)
    for k,v in ens.items():
        m=v['optimizer']; w=np.asarray(v['weights']); assert v['classes']==CLASSES and v['seed']==42 and v['budget_per_search']==100
        assert w.shape==(len(v['members']),5) and np.isfinite(w).all() and (w>=0).all() and np.allclose(w.sum(0),1)
        assert set(v['thresholds'])=={'fixed','micro_f1','macro_f1','accuracy'}
        for t in v['thresholds'].values(): assert np.asarray(t).shape==(5,) and np.isfinite(t).all() and np.all((np.asarray(t)>=0)&(np.asarray(t)<=1))
        assert np.array_equal(v['thresholds']['fixed'],np.full(5,.5))
        v['model_keys']=[add(m,i) if f'{m}_{i:03d}_seed42' not in models else f'{m}_{i:03d}_seed42' for i in v['members']]
        assert sum(models[j]['parameters'] for j in v['model_keys'])==v['parameters']
        if v['scenario']=='matched10': assert max(v['members'])<=10
    return dict(models=models,singles=singles,ensembles=ens,weights_sha256=digest(WFILE),primary_metric='macro_auroc',single_threshold=.5,ensemble_primary_threshold='macro_f1',bootstrap_reps=1000,bootstrap_seed=2026)
def main():
    ap=argparse.ArgumentParser(); g=ap.add_mutually_exclusive_group(required=True); g.add_argument('--check-only',action='store_true'); g.add_argument('--evaluate',action='store_true'); a=ap.parse_args()
    torch.set_num_threads(2); p=plan(); OUT.mkdir(parents=True,exist_ok=True); manifest=OUT/'frozen_plan.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=p: raise ValueError('Frozen plan mismatch; do not change protocol after test access')
    elif a.evaluate: raise ValueError('Run --check-only first')
    else: manifest.write_text(json.dumps(p,indent=2))
    print('Verified',len(p['models']),'checkpoints;',len(p['singles']),'single-model entries;',len(p['ensembles']),'ensembles.')
    if a.check_only: print('Frozen plan saved. Test file not opened.'); return
    if (OUT/'test_metrics.csv').exists(): raise ValueError('Evaluation already completed; use saved results')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device)
    with h5py.File(ROOT/'ptbxl_test.h5','r') as f:
        ids=f['ids'][:]; patients=f['patient_ids'][:]; y=f['labels'][:].astype(bool)
        assert len(ids)==len(np.unique(ids))==2158 and len(np.unique(patients))==1877 and y.shape==(2158,5)
        assert np.isin(f['labels'][:],[0,1]).all() and np.all(f['strat_fold'][:]==10)
        mean=f.attrs['training_mean']; std=f.attrs['training_std']
    for part,n,folds in [('train',17084,range(1,9)),('val',2146,[9])]:
        with h5py.File(ROOT/f'ptbxl_{part}.h5','r') as f:
            assert len(f['ids'])==n and np.isin(f['strat_fold'][:],folds).all()
            assert not np.intersect1d(ids,f['ids'][:]).size and not np.intersect1d(patients,f['patient_ids'][:]).size
            assert np.array_equal(mean,f.attrs['training_mean']) and np.array_equal(std,f.attrs['training_std'])
    ds=ECGDataset('test',augment=False); loader=DataLoader(ds,batch_size=16,shuffle=False,num_workers=0,pin_memory=device.type=='cuda')
    probs={}
    for key,v in p['models'].items():
        model=make_model(v['hp']); model.load_state_dict(torch.load(v['path'],map_location='cpu',weights_only=True)); model.to(device).eval(); batches=[]
        with torch.inference_mode():
            for x,_ in loader: batches.append(torch.sigmoid(model(x.to(device))[0]).cpu().numpy())
        q=np.concatenate(batches); assert q.shape==y.shape and np.isfinite(q).all() and ((q>=0)&(q<=1)).all(); probs[key]=q
        print('Inference complete:',key,flush=True); del model
    if ds.file is not None: ds.file.close()
    rows=[]; classes=[]; predictions={}; primary={}
    def record(key,q,params,thresholds,primary_mode):
        predictions[key]=q; primary[key]=np.asarray(thresholds[primary_mode]);
        for mode,t in thresholds.items():
            t=np.asarray(t); rows.append(dict(model=key,strategy=mode,parameters=params,**dict(zip(CLASSES,t)),**evaluate(y,q,t)))
            pr,re,f1,support=precision_recall_fscore_support(y,q>t,average=None,zero_division=0)
            for j,c in enumerate(CLASSES): classes.append(dict(model=key,strategy=mode,diagnosis=c,precision=pr[j],recall=re[j],f1=f1[j],support=support[j],auroc=roc_auc_score(y[:,j],q[:,j]),ap=average_precision_score(y[:,j],q[:,j])))
    for key,m in p['singles'].items(): record(key,probs[m],p['models'][m]['parameters'],{'fixed':[.5]*5},'fixed')
    for key,v in p['ensembles'].items():
        q=np.einsum('mnc,mc->nc',np.stack([probs[m] for m in v['model_keys']]).astype(float),np.asarray(v['weights']))
        record(key,q,v['parameters'],v['thresholds'],'macro_f1')
    pd.DataFrame(rows).to_csv(OUT/'test_metrics.csv',index=False); pd.DataFrame(classes).to_csv(OUT/'per_class_metrics.csv',index=False)
    np.savez_compressed(OUT/'test_predictions.npz',ids=ids,patient_ids=patients,labels=y,classes=CLASSES,**predictions)
    # Paired patient bootstrap for primary AUROC; same sampled patients for every model.
    unique,inv=np.unique(patients,return_inverse=True); rng=np.random.default_rng(p['bootstrap_seed']); groups=[np.flatnonzero(inv==j) for j in range(len(unique))]; keys=list(predictions); boot=[]
    for b in range(p['bootstrap_reps']):
        ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]); yy=y[ix]
        if not ((yy.sum(0)>0)&(yy.sum(0)<len(yy))).all(): continue
        boot.append([roc_auc_score(yy,predictions[k][ix],average='macro') for k in keys])
        if (b+1)%100==0: print('Bootstrap',b+1,flush=True)
    z=np.asarray(boot); assert len(z)>950
    ci=[]
    for j,k in enumerate(keys):
        lo,hi=np.percentile(z[:,j],[2.5,97.5]); ci.append(dict(model=k,macro_auroc=roc_auc_score(y,predictions[k],average='macro'),lower95=lo,upper95=hi,replicates=len(z)))
    pd.DataFrame(ci).to_csv(OUT/'auroc_confidence_intervals.csv',index=False)
    diffs=[]
    for scenario in ('matched10','extended'):
        for cap in ('2M','5M','unrestricted'):
            l=f'{scenario}_llm_{cap}_class_auc'
            for m in ('random','bayesian'):
                r=f'{scenario}_{m}_{cap}_class_auc'; d=z[:,keys.index(l)]-z[:,keys.index(r)]; lo,hi=np.percentile(d,[2.5,97.5]); diffs.append(dict(model=l,comparator=r,difference=roc_auc_score(y,predictions[l])-roc_auc_score(y,predictions[r]),lower95=lo,upper95=hi))
    pd.DataFrame(diffs).to_csv(OUT/'paired_auroc_differences.csv',index=False)
    print('Completed. Saved:',OUT)
if __name__=='__main__': main()
