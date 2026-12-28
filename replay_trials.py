"""Retrain the recorded configurations without querying the LLM or resampling HPO."""
import argparse, json, subprocess, sys
from pathlib import Path
from ptbxl_b7_llm_optimization import validate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=['llm','random','bayesian'],required=True); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    root=Path(__file__).resolve().parent
    state=json.loads((root/'reported_results'/f'{a.method}_history.json').read_text())
    out=Path('results')/f'b7_{a.method}'/'seed_42'
    if out.exists() and not a.resume: raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    completed=[]
    for h in state['history']:
        c=validate(h['config']); folder=out/f"trial_{h['trial']:03d}"; folder.mkdir(exist_ok=True)
        proposal=folder/'proposal.json'; result=folder/'result.json'
        if proposal.exists() and json.loads(proposal.read_text())['config']!=c: raise ValueError('Configuration mismatch')
        proposal.write_text(json.dumps({'config':c,'source':'recorded trial history'},indent=2))
        if not result.exists():
            cmd=[sys.executable,str(root/'ptbxl_b7_trial.py'),'--config',json.dumps(c),'--out',str(folder),'--seed','42','--epochs','50']
            if (folder/'latest_checkpoint.pth').exists(): cmd.append('--resume')
            subprocess.run(cmd,check=True)
        r=json.loads(result.read_text()); assert r['parameters']==h['parameters']
        completed.append(dict(trial=h['trial'],config=c,**r))
        (out/'state.json').write_text(json.dumps(dict(settings=state['settings'],history=completed,pending=None),indent=2))
if __name__=='__main__': main()
