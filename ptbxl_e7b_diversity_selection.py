"""Validation-only greedy ensemble selection; equal weights, matched search rules."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from ptbxl_e7a_equal_ensemble import PARAMS
from ptbxl_b7_threshold_optimization import CLASSES, optimize, evaluate

CAPS={'E7-B1':2000000,'E7-B2':5000000,'E7-B3':sum(PARAMS.values())}

def main():
    root=Path('results/b7_validation_metrics/seed_42')
    out=Path('results/e7b_diversity_validation/seed_42')
    probs={}; ref=None
    for i in PARAMS:
        with np.load(root/f'trial_{i:03d}_predictions.npz',allow_pickle=False) as z:
            y,p,ids,classes=z['labels'],z['probabilities'],z['ids'],z['classes'].tolist()
        if classes!=CLASSES or y.shape!=(2146,5) or p.shape!=y.shape or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or ids.shape!=(2146,) or len(np.unique(ids))!=2146: raise ValueError(f'Invalid trial {i}')
        if ref is None: ref=(ids.copy(),y.copy())
        elif not np.array_equal(ids,ref[0]) or not np.array_equal(y,ref[1]): raise ValueError(f'Alignment mismatch {i}')
        probs[i]=p.astype(float)
    ids,y=ref; y=y.astype(bool)
    if not ((y.sum(0)>0)&(y.sum(0)<len(y))).all(): raise ValueError('Missing class variation')
    keys=list(PARAMS)
    for a,i in enumerate(keys):
        for j in keys[a+1:]:
            if np.array_equal(probs[i],probs[j]): raise ValueError(f'Duplicate predictions {i},{j}')
    # Mean class-wise correlation of probability residuals; lower means more diversity.
    residual=np.stack([probs[i]-y for i in keys]); corr=np.mean([np.corrcoef(residual[:,:,c]) for c in range(5)],axis=0)
    if not np.isfinite(corr).all(): raise ValueError('Undefined residual correlation')
    idx={i:k for k,i in enumerate(keys)}
    auc=lambda p: float(roc_auc_score(y,p,average='macro'))
    single={i:auc(probs[i]) for i in keys}
    rows=[]; trace=[]; configs={}
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(corr,index=keys,columns=keys).to_csv(out/'residual_correlations.csv')
    for group,cap in CAPS.items():
        for method in ['auc_only','diversity']:
            members=[max((i for i in keys if PARAMS[i]<=cap),key=lambda i:(single[i],-i))]
            total=probs[members[0]].copy(); best_auc=auc(total)
            while True:
                candidates=[]
                for i in keys:
                    if i in members or sum(PARAMS[j] for j in members)+PARAMS[i]>cap: continue
                    score=auc((total+probs[i])/(len(members)+1))
                    diversity=1-float(np.mean([corr[idx[i],idx[j]] for j in members]))
                    # Fixed small diversity bonus, only among AUROC-improving candidates.
                    objective=score+(0.002*diversity if method=='diversity' else 0)
                    candidates.append((objective,score,diversity,i))
                    trace.append(dict(group=group,method=method,step=len(members),members='+'.join(map(str,members)),candidate=i,macro_auroc=score,diversity=diversity,objective=objective))
                improving=[v for v in candidates if v[1]>best_auc+1e-8]
                if not improving: break
                _,best_auc,_,i=max(improving,key=lambda v:(v[0],v[1],-v[3])); members.append(i); total+=probs[i]
            q=total/len(members); name=f'{group}_{method}'; params=sum(PARAMS[i] for i in members)
            w=np.full((len(members),5),1/len(members))
            configs[name]=dict(members=members,classes=CLASSES,weights=w.tolist(),parameters=params,cap=cap,diversity_bonus=0.002 if method=='diversity' else 0,thresholds={})
            np.savez_compressed(out/f'{name}_predictions.npz',ids=ids,labels=y,probabilities=q,classes=CLASSES,members=members,weights=w)
            for mode in ['fixed','micro_f1','macro_f1','accuracy']:
                t=np.full(5,.5) if mode=='fixed' else optimize(y,q,mode)
                configs[name]['thresholds'][mode]=t.tolist()
                rows.append(dict(group=group,method=method,members='+'.join(map(str,members)),parameters=params,strategy=mode,**dict(zip(CLASSES,t)),**evaluate(y,q,t)))
            print(name,members,params,f'AUROC={best_auc:.6f}',flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'ensemble_metrics.csv',index=False)
    pd.DataFrame(trace).to_csv(out/'search_trace.csv',index=False)
    (out/'weights.json').write_text(json.dumps(configs,indent=2))
    print(df[['group','method','members','parameters','strategy','exact_accuracy','label_accuracy','micro_f1','macro_f1','macro_auroc','macro_ap']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('Saved:',out,'| Exploratory validation only; test set not opened.')
if __name__=='__main__': main()
