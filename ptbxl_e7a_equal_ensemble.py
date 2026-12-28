"""Exploratory equal-weight ensembles of saved fold-9 probabilities."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ptbxl_b7_threshold_optimization import CLASSES, optimize, evaluate

PARAMS={1: 712833, 2: 2260601, 3: 412137, 4: 2260601, 5: 712833, 6: 3557881, 8: 1957261, 9: 2260601, 11: 412137, 12: 579177, 13: 712833, 14: 771422, 15: 905006, 16: 607785, 17: 608558, 18: 905006, 20: 771422}
GROUPS={"E7-A1":[1,2,3,4,5,6,8,9],"E7-A2":[14,20],"E7-A3":[9,14,20],"E7-A4":[1,9,13,14,20],"E7-A5":[3,12,13,14,20],"E7-A6":[1,3,9,12,13,14,20],"E7-A7":list(PARAMS)}

def main():
    root=Path('results/b7_validation_metrics/seed_42')
    out=Path('results/e7a_equal_ensemble_validation/seed_42')
    probs={}; ref=None
    for i in PARAMS:
        with np.load(root/f'trial_{i:03d}_predictions.npz',allow_pickle=False) as z:
            y=z['labels']; p=z['probabilities']; ids=z['ids']; classes=z['classes'].tolist()
        if classes!=CLASSES or y.shape!=p.shape or y.shape!=(2146,5) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or ids.shape!=(2146,) or len(np.unique(ids))!=2146:
            raise ValueError(f'Invalid predictions for trial {i}')
        if ref is None: ref=(ids.copy(),y.copy())
        elif not np.array_equal(ids,ref[0]) or not np.array_equal(y,ref[1]): raise ValueError(f'ECG order or labels differ for trial {i}')
        probs[i]=p.astype(np.float64)
    ids,y=ref; y=y.astype(bool); rows=[]; configs={}
    if any(len(np.unique(y[:,j]))!=2 for j in range(5)): raise ValueError("Missing class variation")
    for i in PARAMS:
        for j in PARAMS:
            if i<j and np.array_equal(probs[i],probs[j]): raise ValueError(f"Unexpected duplicate predictions: {i}, {j}")
    out.mkdir(parents=True,exist_ok=True)
    for name, members in GROUPS.items():
        configs[name]={"members":members,"classes":CLASSES,"weights":np.full((len(members),5),1/len(members)).tolist(),"thresholds":{}}
        p=np.mean([probs[i] for i in members],axis=0)
        np.savez_compressed(out/f'{name}_predictions.npz',ids=ids,labels=y,probabilities=p,classes=CLASSES,members=members)
        for mode in ['fixed','micro_f1','macro_f1','accuracy']:
            t=np.full(5,.5) if mode=='fixed' else optimize(y,p,mode)
            configs[name]["thresholds"][mode]=t.tolist()
            rows.append(dict(ensemble=name,parameters=sum(PARAMS[i] for i in members),members='+'.join(map(str,members)),strategy=mode,**dict(zip(CLASSES,t)),**evaluate(y,p,t)))
    df=pd.DataFrame(rows); dest=out/'ensemble_metrics.csv'; df.to_csv(dest,index=False)
    (out/'weights.json').write_text(json.dumps(configs,indent=2))
    print(df[['ensemble','parameters','members','strategy','exact_accuracy','label_accuracy','micro_f1','macro_f1','macro_auroc','macro_ap']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('Saved:',dest,'| Exploratory validation estimates; test set not opened.')
    print('Excluded verified duplicates: 7, 10, 19. Threshold-tuned results are exploratory.')

if __name__=='__main__': main()
