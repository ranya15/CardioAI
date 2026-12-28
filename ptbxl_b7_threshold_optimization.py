"""Exploratory fold-9 threshold selection from saved B7 probabilities only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

CLASSES = ['CD','HYP','MI','NORM','STTC']
GRID = np.arange(5, 96, 5) / 100

def counts(y,p,t):
    pred=p>t
    return np.array([(y & pred).sum(axis=0), (~y & pred).sum(axis=0), (y & ~pred).sum(axis=0)],dtype=float)

def objective(c,mode,n):
    tp,fp,fn=c
    if mode=='accuracy': return 1-(fp+fn).sum()/(n*5)
    if mode=='micro_f1': return 2*tp.sum()/max(1,2*tp.sum()+fp.sum()+fn.sum())
    return np.mean(2*tp/np.maximum(1,2*tp+fp+fn))

def optimize(y,p,mode):
    # Coordinate ascent, fixed grid, retain current threshold on ties.
    cache=np.stack([counts(y,p,t) for t in GRID])
    idx=np.full(5,9,dtype=int)
    for _ in range(30):
        old=idx.copy()
        for j in range(5):
            c=cache[idx,:,np.arange(5)].T.copy()
            best=objective(c,mode,len(y)); chosen=idx[j]
            for k in range(len(GRID)):
                c[:,j]=cache[k,:,j]
                score=objective(c,mode,len(y))
                if score>best+1e-12: best,chosen=score,k
            idx[j]=chosen
        if np.array_equal(old,idx): break
    return GRID[idx]

def evaluate(y,p,t):
    pred=p>t
    tp,fp,fn=counts(y,p,t)
    return dict(exact_accuracy=accuracy_score(y,pred),label_accuracy=np.mean(y==pred),
        **{a+'_f1':f1_score(y,pred,average=a,zero_division=0) for a in ['micro','macro','weighted','samples']},
        macro_auroc=roc_auc_score(y,p,average='macro'),macro_ap=average_precision_score(y,p,average='macro'),
        **{'recall_'+c:r for c,r in zip(CLASSES,tp/np.maximum(1,tp+fn))})

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--trials',nargs='+',type=int,default=[9]); a=parser.parse_args()
    root=Path('results/b7_validation_metrics/seed_42'); out=Path('results/b7_threshold_validation/seed_42'); out.mkdir(parents=True,exist_ok=True)
    rows=[]; reference=None
    for i in a.trials:
        with np.load(root/f'trial_{i:03d}_predictions.npz',allow_pickle=False) as z:
            y=z['labels']; p=z['probabilities']; ids=z['ids']; classes=z['classes'].tolist()
        assert classes==CLASSES and y.shape==p.shape==(2146,5) and np.isin(y,[0,1]).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        assert len(np.unique(ids))==2146
        if reference is None: reference=(ids.copy(),y.copy())
        else: assert np.array_equal(ids,reference[0]) and np.array_equal(y,reference[1])
        y=y.astype(bool)
        for mode in ['fixed','micro_f1','macro_f1','accuracy']:
            t=np.full(5,.5) if mode=='fixed' else optimize(y,p,mode)
            rows.append(dict(trial=i,strategy=mode,**dict(zip(CLASSES,t)),**evaluate(y,p,t)))
    df=pd.DataFrame(rows); dest=out/('trials_'+'_'.join(map(str,a.trials))+'.csv'); df.to_csv(dest,index=False)
    print(df[['trial','strategy',*CLASSES,'exact_accuracy','label_accuracy','micro_f1','macro_f1','macro_auroc']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('\nSaved:',dest,'| Exploratory validation estimates; test set not opened.')
    print('Per-class recall and other metrics are included in the CSV.')

if __name__=='__main__': main()
