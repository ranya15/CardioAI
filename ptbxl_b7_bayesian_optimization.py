"""Validation-only TPE search, with deterministic replay and checkpoint resume."""
import argparse, json, math, time, subprocess, sys
from pathlib import Path
import optuna
from ptbxl_b7_random_optimization import SPACE, BASE, save

STARTUP=5

def propose(seed,i,history):
    # Rebuild from completed observations; per-trial seed makes resume reproducible.
    sampler=optuna.samplers.TPESampler(seed=seed+i*10,n_startup_trials=STARTUP)
    study=optuna.create_study(direction='maximize',sampler=sampler)
    distributions={k:optuna.distributions.CategoricalDistribution(v) for k,v in SPACE.items()}
    for h in history:
        study.add_trial(optuna.trial.create_trial(params=h['config'],distributions=distributions,value=h['macro_auroc']))
    if i==0: return BASE.copy()
    seen=[h['config'] for h in history]
    for _ in range(1000):
        t=study.ask(); c={k:t.suggest_categorical(k,v) for k,v in SPACE.items()}
        if c not in seen: return c
        study.tell(t,state=optuna.trial.TrialState.PRUNED)
    raise RuntimeError('Unique TPE proposal not found; no random fallback')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trials',type=int,default=20); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=50); p.add_argument('--resume',action='store_true'); p.add_argument('--check-search',action='store_true'); a=p.parse_args()
    if not 1<=a.trials<=math.prod(map(len,SPACE.values())) or a.epochs<1: p.error('Invalid budget')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if a.check_search:
        history=[]
        for i in range(a.trials):
            c=propose(a.seed,i,history); assert c not in [h['config'] for h in history]; assert all(c[k] in v for k,v in SPACE.items())
            score=.90+.001*(i%7) # synthetic only
            history.append(dict(config=c,macro_auroc=score)); print(i+1,json.dumps(c))
        print('Synthetic proposal check passed; no training or data access. Actual TPE proposals depend on real scores.'); return
    worker=Path(__file__).with_name('ptbxl_b7_trial.py')
    if not worker.is_file(): raise FileNotFoundError(worker)
    out=Path('results/b7_bayesian')/f'seed_{a.seed}'; state=out/'state.json'; settings=dict(method='TPE',trials=a.trials,seed=a.seed,epochs=a.epochs,space=SPACE,startup_trials=STARTUP,optuna_version=optuna.__version__)
    if a.resume:
        s=json.loads(state.read_text()); assert s['settings']==settings,'Resume settings mismatch'
        for i,h in enumerate(s['history']): assert h['trial']==i+1 and h['config']==propose(a.seed,i,s['history'][:i]),'Invalid history'
        if s['pending'] is not None: assert s['pending']['config']==propose(a.seed,len(s['history']),s['history']),'Invalid pending proposal'
    else:
        out.mkdir(parents=True,exist_ok=False); s=dict(settings=settings,history=[],pending=None); save(state,s)
    while len(s['history'])<a.trials:
        i=len(s['history']); folder=out/f'trial_{i+1:03d}'
        if s['pending'] is None:
            start=time.monotonic(); c=propose(a.seed,i,s['history']); s['pending']=dict(config=c,search_seconds=time.monotonic()-start); save(state,s)
        pending=s['pending']; c=pending['config']; folder.mkdir(exist_ok=True); save(folder/'proposal.json',pending)
        result=folder/'result.json'
        if not result.exists():
            cmd=[sys.executable,str(worker),'--config',json.dumps(c),'--out',str(folder),'--seed',str(a.seed),'--epochs',str(a.epochs)]
            if (folder/'latest_checkpoint.pth').exists(): cmd.append('--resume')
            subprocess.run(cmd,check=True)
        metrics=json.loads(result.read_text()); assert math.isfinite(metrics['macro_auroc'])
        s['history'].append(dict(trial=i+1,config=c,search_seconds=pending['search_seconds'],**metrics)); s['pending']=None; save(state,s)
        print('Completed trial',i+1,metrics,flush=True)
    best=max(s['history'],key=lambda h:h['macro_auroc']); save(out/'best_trial.json',best); print('Best trial:',best,'; test set not opened by controller')
if __name__=='__main__': main()
