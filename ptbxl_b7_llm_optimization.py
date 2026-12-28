"""Validation-only HPO. Local Ollama; no ECG data sent to LLM."""
import argparse, json, math, random, time, urllib.request, subprocess, sys, os
from pathlib import Path
SPACE = dict(lr=[.0001,.0003,.0005,.001,.002,.003], weight_decay=[.000001,.00001,.0001,.001], dropout=[.1,.2,.3,.4,.5], channels=[32,48,64,96], gru_hidden=[64,96,128,192,256], gru_layers=[1,2,3], attn_dim=[32,64,128], reduction=[4,8,16,32], batch_size=[16,32])
BASE=dict(lr=.001,weight_decay=.00001,dropout=.3,channels=64,gru_hidden=128,gru_layers=2,attn_dim=64,reduction=16,batch_size=16)
def validate(c):
    if not isinstance(c,dict) or set(c)!=set(SPACE) or any(type(c[k]) not in (int,float) or c[k] not in v for k,v in SPACE.items()): raise ValueError('Configuration outside search space')
    return {k: type(BASE[k])(c[k]) for k in SPACE}
VERSION = '2.0'
def request(model, history, seed, audit=None):
    seen = [validate(h['config']) for h in history]
    compact = [{k:h[k] for k in ('trial','config','macro_auroc','macro_ap','macro_f1','sample_f1','train_loss','training_seconds','parameters') if k in h} for h in history]
    prompt = ('Optimize a five-label ECG classifier for validation macro AUROC. '
              'Return exactly one JSON configuration from the discrete search space. '
              'Never repeat an evaluated configuration. Explore underused values and promising neighborhoods. '
              'Consider validation metrics and runtime. No extra keys.\n' +
              json.dumps(dict(space=SPACE, reference=BASE, history=compact, forbidden=seen), separators=(',',':')))
    schema=dict(type='object',properties={k:dict(type='integer' if isinstance(BASE[k],int) else 'number',enum=v) for k,v in SPACE.items()},required=list(SPACE),additionalProperties=False)
    start=time.monotonic(); attempts=[]; feedback=''
    for attempt in range(20):
        body=dict(model=model,prompt=prompt+feedback,stream=False,format=schema,options=dict(temperature=.7,seed=seed+attempt))
        with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11434/api/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=600) as r: raw=json.load(r)
        try:
            c=validate(json.loads(raw['response']))
            reason='duplicate' if c in seen else 'accepted'
        except (ValueError,KeyError,TypeError):
            c=None; reason='invalid'
        record=dict(version=VERSION,request=body,response=raw,status=reason,config=c)
        attempts.append(record)
        if audit is not None:
            with audit.open('a',encoding='utf8') as f:
                f.write(json.dumps(record)+'\n'); f.flush(); os.fsync(f.fileno())
        if reason=='accepted': return c,dict(attempts=attempts),time.monotonic()-start
        feedback='\nRejected proposal: '+str(raw.get('response',''))[:2000]+'. Reason: '+reason+'. Return a different valid configuration not in forbidden. Change at least one hyperparameter from the rejected proposal.'
        print(f'Rejected LLM proposal {attempt+1}/20: {reason}',flush=True)
    raise RuntimeError('No unique valid LLM configuration after 20 attempts; no random fallback.')

def save(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf8'); os.replace(tmp,path)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='llama3'); p.add_argument('--trials',type=int,default=20); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=50); p.add_argument('--check-llm',action='store_true'); p.add_argument('--smoke-test',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    if a.check_llm:
        c,raw,seconds=request(a.model,[],a.seed); print(json.dumps(c,indent=2)); print('Ollama configuration check passed; seconds:',seconds); return
    worker=Path(__file__).with_name('ptbxl_b7_trial.py')
    if a.smoke_test:
        subprocess.run([sys.executable,str(worker),'--smoke-test'],check=True); return
    if a.trials<1 or a.epochs<1: p.error('Positive budget required')
    out=Path('results/b7_llm')/f'seed_{a.seed}'; state=out/'state.json'; settings=dict(model=a.model,trials=a.trials,seed=a.seed,epochs=a.epochs)
    if a.resume:
        s=json.loads(state.read_text()); assert s['settings']==settings,'Resume settings mismatch'
        assert [h['trial'] for h in s['history']]==list(range(1,len(s['history'])+1)), 'Invalid trial history'
        configs=[validate(h['config']) for h in s['history']]
        assert len({tuple(c.items()) for c in configs})==len(configs), 'Duplicate saved configurations'
        print(f'Resuming with controller {VERSION}: {len(configs)} completed trials',flush=True)
    else:
        out.mkdir(parents=True,exist_ok=False); s=dict(settings=settings,history=[],pending=None); save(state,s)
    while len(s['history'])<a.trials:
        i=len(s['history']); folder=out/f'trial_{i+1:03d}'
        if s['pending'] is None:
            if i==0: c=BASE.copy(); raw=[]; overhead=0
            else:
                c,response,overhead=request(a.model,s['history'],a.seed+i*10,audit=out/f'proposal_attempts_{i+1:03d}.jsonl')
                raw=[response]
            s['pending']=dict(config=c,llm_responses=raw,llm_seconds=overhead,controller_version=VERSION); save(state,s)
        pending=s['pending']; c=pending['config']; folder.mkdir(exist_ok=True); save(folder/'proposal.json',pending)
        result=folder/'result.json'
        if not result.exists():
            cmd=[sys.executable,str(worker),'--config',json.dumps(c),'--out',str(folder),'--seed',str(a.seed),'--epochs',str(a.epochs)]
            if (folder/'latest_checkpoint.pth').exists(): cmd.append('--resume')
            subprocess.run(cmd,check=True)
        metrics=json.loads(result.read_text()); s['history'].append(dict(trial=i+1,config=c,llm_seconds=pending['llm_seconds'],**metrics)); s['pending']=None; save(state,s)
        print('Completed trial',i+1,metrics,flush=True)
    best=max(s['history'],key=lambda h:h['macro_auroc']); save(out/'best_trial.json',best); print('Best trial:',best,'; test set not opened')
if __name__=='__main__': main()
