"""Retrain frozen configurations; no test access or HPO."""
import argparse, csv, json, subprocess, sys
from pathlib import Path

SELECTED = [('reference','llm',1,712833),('llm','llm',20,771422),('random','random',5,356673),('bayesian','bayesian',11,985785)]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    from ptbxl_b7_llm_optimization import validate
    worker=Path(__file__).resolve().with_name('ptbxl_b7_trial.py')
    if not worker.is_file(): raise FileNotFoundError(worker)
    root=Path('results/e9_reproducibility')
    plan=[]; rows=[]
    for name,method,trial,params in SELECTED:
        source=Path(f'results/b7_{method}/seed_42/trial_{trial:03d}')
        hp=validate(json.loads((source/'proposal.json').read_text())['config'])
        result=json.loads((source/'result.json').read_text())
        if result['parameters']!=params or not (source/'best_model.pth').is_file(): raise ValueError(f'Invalid source: {source}')
        print(name,trial,params,hp,flush=True)
        rows.append(dict(model=name,seed=42,**result))
        plan.append(dict(model=name,source=str(source),hp=hp,parameters=params))
    if a.check_only:
        print('Verified four frozen configurations; four additional runs planned (seed 43 only).'); return
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required to match original training device')
    root.mkdir(parents=True,exist_ok=True)
    manifest=dict(epochs=50,seeds=[43],models=plan)
    path=root/'plan.json'
    if path.exists():
        existing=json.loads(path.read_text())
        if not a.resume: raise ValueError('Existing plan; use --resume')
        if existing!=manifest:
            legacy=dict(manifest,seeds=[43,44])
            if existing!=legacy: raise ValueError('Frozen plan mismatch')
            backup=root/'plan_original_three_seeds.json'
            if backup.exists() and json.loads(backup.read_text())!=existing:
                raise ValueError('Original plan backup mismatch')
            if not backup.exists(): backup.write_text(json.dumps(existing,indent=2))
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(manifest,indent=2)); tmp.replace(path)
            print('Migrated original plan: seed 44 removed; checkpoints preserved.',flush=True)
    else: path.write_text(json.dumps(manifest,indent=2))
    def save_summary():
        p=root/'results.csv'; tmp=p.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        tmp.replace(p)
    save_summary()
    for seed in (43,):
        for item in plan:
            name=item['model']; out=root/name/f'seed_{seed}'
            result=out/'result.json'; latest=out/'latest_checkpoint.pth'
            cmd=[sys.executable,str(worker),'--config',json.dumps(item['hp']),'--out',str(out),'--seed',str(seed),'--epochs','50']
            if not result.exists():
                if latest.exists():
                    if not a.resume: raise ValueError(f'Use --resume for {out}')
                    cmd.append('--resume')
                print(f'Training {name}, seed {seed}',flush=True)
                subprocess.run(cmd,check=True)
            else: print(f'Skipping completed {name}, seed {seed}',flush=True)
            r=json.loads(result.read_text())
            if r['parameters']!=item['parameters'] or not (out/'best_model.pth').is_file(): raise ValueError(f'Invalid result: {out}')
            rows.append(dict(model=name,seed=seed,**r)); save_summary()
    import statistics
    for item in plan:
        rr=[r for r in rows if r['model']==item['model']]
        v=[r['macro_auroc'] for r in rr]
        print(item['model'],f'Validation AUROC: {statistics.mean(v):.6f} +/- {statistics.stdev(v):.6f}')
    print('Saved:',root/'results.csv','| Test set not opened.')
if __name__=='__main__': main()
