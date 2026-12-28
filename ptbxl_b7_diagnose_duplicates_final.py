import json
from pathlib import Path
import torch

def main():
    torch.set_num_threads(1)
    root=Path('results/b7_llm/seed_42')
    state=json.loads((root/'state.json').read_text())
    rows={h['trial']:h for h in state['history']}
    for a,b in [(3,7),(9,10),(14,19)]:
        print(f'\n=== Trials {a} and {b} ===')
        weights=[]; histories=[]
        for i in (a,b):
            folder=root/f'trial_{i:03d}'
            proposal=json.loads((folder/'proposal.json').read_text())['config']
            # Load only trusted, locally generated checkpoints.
            ck=torch.load(folder/'latest_checkpoint.pth',map_location='cpu',weights_only=False)
            hp=ck['config']['hp']
            print(f'Trial {i}: proposal/state/checkpoint match: {proposal==rows[i]["config"]==hp}')
            print('Configured weight decay:',hp['weight_decay'],'Optimizer weight decay:',[g['weight_decay'] for g in ck['optimizer']['param_groups']])
            print('FP32 decay multiplier:',torch.tensor(1-hp['lr']*hp['weight_decay'],dtype=torch.float32).item())
            histories.append((folder/'history.csv').read_text())
            w=torch.load(folder/'best_model.pth',map_location='cpu',weights_only=True)
            print('Best file matches checkpoint:',w.keys()==ck['best_weights'].keys() and all(torch.equal(w[k],ck['best_weights'][k]) for k in w))
            weights.append(w)
            del ck
        print('CSV histories identical:',histories[0]==histories[1])
        x,y=weights
        if x.keys()!=y.keys() or any(x[k].shape!=y[k].shape for k in x):
            print('Model structures differ'); continue
        different=[k for k in x if not torch.equal(x[k],y[k])]
        print('Different tensors:',len(different),'of',len(x))
        print('Maximum absolute difference:',max((float((x[k].double()-y[k].double()).abs().max()) for k in different),default=0.0))
        print('Exact tensor equality:',not different)
    print('\nRead-only diagnostic complete. No ECG data accessed; no files modified.')
if __name__=='__main__': main()
