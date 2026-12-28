"""E7-C/D: validation-only convex weight search, fixed E7-B subsets."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from ptbxl_b7_threshold_optimization import CLASSES, optimize, evaluate

GROUPS={'E7-B1':[20,16,3], 'E7-B2':[20,16,9,3,11], 'E7-B3':[20,16,9,3,11,14]}
PARAMS={20:771422,16:607785,3:412137,9:2260601,11:412137,14:771422}
METHODS=['equal','global_auc','class_auc','class_ap','class_combined']

def combine(p,w):
    return np.einsum('mnc,mc->nc',p,w)

def score(y,q,method):
    if method=='class_ap': return average_precision_score(y,q)
    auc=roc_auc_score(y,q,average='macro')
    return (auc+average_precision_score(y,q))/2 if method=='class_combined' else auc

def search(p,y,method,budget):
    m,n,c=p.shape
    w=np.full((m,c),1/m)
    rng=np.random.default_rng(42)
    if method=='equal': return w
    if method=='global_auc':
        best=score(y,combine(p,w),method)
        for v in rng.dirichlet(np.ones(m),size=budget):
            candidate=np.repeat(v[:,None],c,axis=1)
            s=score(y,combine(p,candidate),method)
            if s>best: best,w=s,candidate
    else:
        for j in range(c):
            best=score(y[:,j],p[:,:,j].T@w[:,j],method)
            for v in rng.dirichlet(np.ones(m),size=budget):
                s=score(y[:,j],p[:,:,j].T@v,method)
                if s>best: best,w[:,j]=s,v
    return w

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--budget',type=int,default=100); a=ap.parse_args()
    if a.budget<1: ap.error('budget must be positive')
    root=Path('results/b7_validation_metrics/seed_42')
    out=Path('results/e7cd_weighted_validation/seed_42')/f'budget_{a.budget}'
    probs={}; ref=None; rows=[]; configs={}
    for i in PARAMS:
        with np.load(root/f'trial_{i:03d}_predictions.npz',allow_pickle=False) as z:
            y,p,ids,classes=z['labels'],z['probabilities'],z['ids'],z['classes'].tolist()
        if classes!=CLASSES or y.shape!=p.shape or y.shape!=(2146,5) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or ids.shape!=(2146,) or len(np.unique(ids))!=2146: raise ValueError(f'Invalid predictions: {i}')
        if ref is None: ref=(ids.copy(),y.copy())
        elif not np.array_equal(ids,ref[0]) or not np.array_equal(y,ref[1]): raise ValueError(f'Alignment mismatch: {i}')
        if any(np.array_equal(p,q) for q in probs.values()): raise ValueError(f'Duplicate predictions: {i}')
        probs[i]=p.astype(float)
    ids,y=ref; y=y.astype(bool)
    if not ((y.sum(0)>0)&(y.sum(0)<len(y))).all(): raise ValueError('Missing class variation')
    out.mkdir(parents=True,exist_ok=True)
    for group,members in GROUPS.items():
        p=np.stack([probs[i] for i in members])
        for method in METHODS:
            w=search(p,y,method,a.budget)
            if not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(0),1): raise ValueError('Invalid weights')
            q=combine(p,w); key=f'{group}_{method}'
            configs[key]=dict(members=members,classes=CLASSES,weights=w.tolist(),seed=42,budget_per_search=a.budget,method=method,thresholds={})
            np.savez_compressed(out/f'{key}_predictions.npz',ids=ids,labels=y,probabilities=q,classes=CLASSES,members=members,weights=w)
            for mode in ['fixed','micro_f1','macro_f1','accuracy']:
                t=np.full(5,.5) if mode=='fixed' else optimize(y,q,mode)
                configs[key]['thresholds'][mode]=t.tolist()
                rows.append(dict(group=group,method=method,strategy=mode,members='+'.join(map(str,members)),parameters=sum(PARAMS[i] for i in members),**dict(zip(CLASSES,t)),**evaluate(y,q,t)))
            print(f'{key}: AUROC={rows[-1]["macro_auroc"]:.6f} AP={rows[-1]["macro_ap"]:.6f}',flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'weighted_metrics.csv',index=False)
    (out/'weights.json').write_text(json.dumps(configs,indent=2))
    print(df[['group','method','strategy','exact_accuracy','label_accuracy','micro_f1','macro_f1','macro_auroc','macro_ap']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('Saved:',out,'| Exploratory validation only; test set not opened.')
if __name__=='__main__': main()
