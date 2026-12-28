"""Matched validation-only random search; uses the unchanged B7 worker."""
import argparse, json, random, subprocess, sys, time, os, math
from pathlib import Path
SPACE = dict(lr=[.0001,.0003,.0005,.001,.002,.003], weight_decay=[.000001,.00001,.0001,.001], dropout=[.1,.2,.3,.4,.5], channels=[32,48,64,96], gru_hidden=[64,96,128,192,256], gru_layers=[1,2,3], attn_dim=[32,64,128], reduction=[4,8,16,32], batch_size=[16,32])
BASE=dict(lr=.001,weight_decay=.00001,dropout=.3,channels=64,gru_hidden=128,gru_layers=2,attn_dim=64,reduction=16,batch_size=16)
def save(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf8'); os.replace(tmp,path)
def propose(seed,i,seen):
    if i==0: return BASE.copy()
    rng=random.Random(seed+i*10)
    while True:
        c={k:rng.choice(v) for k,v in SPACE.items()}
        if c not in seen: return c

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trials',type=int,default=20); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=50); p.add_argument('--resume',action='store_true'); p.add_argument('--check-search',action='store_true'); a=p.parse_args()
    if not 1<=a.trials<=math.prod(map(len,SPACE.values())) or a.epochs<1: p.error('Invalid budget')
    if a.check_search:
        seen=[]
        for i in range(a.trials):
            c=propose(a.seed,i,seen); seen.append(c); print(i+1,json.dumps(c))
        return
    worker=Path(__file__).with_name('ptbxl_b7_trial.py')
    if not worker.is_file(): raise FileNotFoundError(worker)
    out=Path('results/b7_random')/f'seed_{a.seed}'; state=out/'state.json'; settings=dict(method='random',trials=a.trials,seed=a.seed,epochs=a.epochs,space=SPACE)
    if a.resume:
        s=json.loads(state.read_text()); assert s['settings']==settings,'Resume settings mismatch'
        seen=[]
        for i,h in enumerate(s['history']):
            assert h['trial']==i+1 and h['config']==propose(a.seed,i,seen),'Invalid history'; seen.append(h['config'])
        if s['pending'] is not None: assert s['pending']['config']==propose(a.seed,len(seen),seen),'Invalid pending proposal'
    else:
        out.mkdir(parents=True,exist_ok=False); s=dict(settings=settings,history=[],pending=None); save(state,s)
    while len(s['history'])<a.trials:
        i=len(s['history']); folder=out/f'trial_{i+1:03d}'
        if s['pending'] is None:
            start=time.monotonic(); c=propose(a.seed,i,[h['config'] for h in s['history']]); s['pending']=dict(config=c,search_seconds=time.monotonic()-start); save(state,s)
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
