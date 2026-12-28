"""Matched and extended validation-only ensemble comparisons. No ECG files opened."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from ptbxl_b7_threshold_optimization import CLASSES,optimize,evaluate
from ptbxl_e7cd_weighted_ensemble import METHODS,search,combine
ROOTS={'llm':'b7_validation_metrics','random':'e8a_random_validation','bayesian':'e8a_bayesian_validation'}
COUNTS={'llm':20,'random':13,'bayesian':12}
# Previously verified identical LLM checkpoints; retain earliest trial.
DUP={7:3,10:9,19:14}
def load(method):
    root=Path('results')/ROOTS[method]/'seed_42'
    df=pd.read_csv(root/'metrics.csv').set_index('trial',verify_integrity=True)
    expected=[i for i in range(1,COUNTS[method]+1) if method!='llm' or i not in DUP]
    if not set(expected)<=set(df.index): raise ValueError(f'Missing metrics: {method}')
    probs={}; params={}; ref=None
    for i in expected:
        with np.load(root/f'trial_{i:03d}_predictions.npz',allow_pickle=False) as z:
            y,p,ids,classes=z['labels'],z['probabilities'],z['ids'],z['classes'].tolist()
        if classes!=CLASSES or y.shape!=(2146,5) or p.shape!=y.shape or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or ids.shape!=(2146,) or len(np.unique(ids))!=2146: raise ValueError(f'Invalid predictions {method}/{i}')
        if ref is None: ref=(ids.copy(),y.copy())
        elif not np.array_equal(ids,ref[0]) or not np.array_equal(y,ref[1]): raise ValueError('Alignment mismatch')
        if abs(roc_auc_score(y,p,average='macro')-df.loc[i,'macro_auroc'])>1e-5: raise ValueError(f'Metric mismatch {method}/{i}')
        duplicate=next((j for j,q in probs.items() if np.array_equal(p,q)),None)
        if duplicate is not None:
            print(f'{method}: duplicate {i} = {duplicate}; retaining earlier trial'); continue
        probs[i]=p.astype(float); params[i]=int(df.loc[i,'parameters'])
        if params[i]<=0: raise ValueError('Invalid parameter count')
    return ref,probs,params

def greedy(y,probs,params,cap):
    auc=lambda p:float(roc_auc_score(y,p,average='macro'))
    keys=sorted(probs); members=[max((i for i in keys if params[i]<=cap),key=lambda i:(auc(probs[i]),-i))]
    total=probs[members[0]].copy(); best=auc(total); trace=[]
    while True:
        candidates=[]
        for i in keys:
            if i in members or sum(params[j] for j in members)+params[i]>cap: continue
            s=auc((total+probs[i])/(len(members)+1)); candidates.append((s,i))
            trace.append(dict(members='+'.join(map(str,members)),candidate=i,macro_auroc=s))
        improving=[v for v in candidates if v[0]>best+1e-8]
        if not improving: break
        best,i=max(improving,key=lambda v:(v[0],-v[1])); members.append(i); total+=probs[i]
    return members,trace

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--budget',type=int,default=100); ap.add_argument('--check-only',action='store_true'); a=ap.parse_args()
    if a.budget<1: ap.error('Positive budget required')
    data={m:load(m) for m in ROOTS}; ids,y=data['llm'][0]; y=y.astype(bool)
    for m,(ref,p,params) in data.items():
        if not np.array_equal(ids,ref[0]) or not np.array_equal(y,ref[1]): raise ValueError('Cross-method alignment mismatch')
        print(m,'verified unique candidates:',list(p),flush=True)
    if not ((y.sum(0)>0)&(y.sum(0)<len(y))).all(): raise ValueError('Missing class variation')
    if a.check_only: return
    out=Path('results/e8b_ensemble_validation/seed_42')/f'budget_{a.budget}'; out.mkdir(parents=True,exist_ok=True)
    rows=[]; configs={}; traces=[]
    for scenario in ['matched10','extended']:
        for method,(_,allp,allparams) in data.items():
            p={i:q for i,q in allp.items() if scenario=='extended' or i<=10}; params={i:allparams[i] for i in p}
            for group,cap in [('2M',2000000),('5M',5000000),('unrestricted',sum(params.values()))]:
                members,trace=greedy(y,p,params,cap); stack=np.stack([p[i] for i in members]); count=sum(params[i] for i in members)
                traces.extend(dict(scenario=scenario,optimizer=method,group=group,**r) for r in trace)
                for weighting in METHODS:
                    w=search(stack,y,weighting,a.budget)
                    if not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(0),1): raise ValueError('Invalid weights')
                    q=combine(stack,w); key=f'{scenario}_{method}_{group}_{weighting}'
                    config=dict(scenario=scenario,optimizer=method,group=group,members=members,parameters=count,classes=CLASSES,weights=w.tolist(),budget_per_search=a.budget,seed=42,thresholds={}); configs[key]=config
                    np.savez_compressed(out/f'{key}_predictions.npz',ids=ids,labels=y,probabilities=q,classes=CLASSES,members=members,weights=w)
                    for mode in ['fixed','micro_f1','macro_f1','accuracy']:
                        t=np.full(5,.5) if mode=='fixed' else optimize(y,q,mode); config['thresholds'][mode]=t.tolist()
                        rows.append(dict(scenario=scenario,optimizer=method,group=group,weighting=weighting,strategy=mode,members='+'.join(map(str,members)),parameters=count,**dict(zip(CLASSES,t)),**evaluate(y,q,t)))
                    print(key,members,f'AUROC={rows[-1]["macro_auroc"]:.6f}',flush=True)
                pd.DataFrame(rows).to_csv(out/'ensemble_metrics.csv',index=False); (out/'weights.json').write_text(json.dumps(configs,indent=2)); pd.DataFrame(traces).to_csv(out/'search_trace.csv',index=False)
    df=pd.DataFrame(rows); fixed=df[df.strategy=='fixed']; print(fixed.loc[fixed.groupby(['scenario','optimizer','group']).macro_auroc.idxmax(),['scenario','optimizer','group','weighting','members','parameters','macro_auroc','macro_ap']].to_string(index=False)); print('Saved:',out,'| Validation predictions only; test set not opened.')
if __name__=='__main__': main()
