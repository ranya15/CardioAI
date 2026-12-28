"""E8-A: evaluate completed conventional optimizer checkpoints on fold 9 only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, hamming_loss, f1_score,
                             roc_auc_score, average_precision_score)
from tqdm import tqdm
from ptbxl_b7_trial import ECGDataset, ECG_CNN_GRU_Attn, CLASSES


def metrics(y, prob):
    pred = prob > 0.5  # Same decision rule as training worker.
    return dict(exact_match_accuracy=accuracy_score(y, pred),
                label_wise_accuracy=float(np.mean(y == pred)),
                hamming_loss=hamming_loss(y, pred),
                **{f'{a}_f1': f1_score(y, pred, average=a, zero_division=0)
                   for a in ('macro', 'micro', 'weighted', 'samples')},
                macro_auroc=roc_auc_score(y, prob, average='macro'),
                micro_auroc=roc_auc_score(y, prob, average='micro'),
                macro_ap=average_precision_score(y, prob, average='macro'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=['random','bayesian'], required=True)
    p.add_argument('--trials', nargs='+', type=int, default=None)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    root = Path(f'results/b7_{args.method}/seed_42')
    out = Path(f'results/e8a_{args.method}_validation/seed_42')
    state = json.loads((root/'state.json').read_text())
    assert state['settings']['method'] == ('random' if args.method == 'random' else 'TPE')
    assert state['settings']['seed'] == 42
    completed = {h['trial']: h for h in state['history']}
    args.trials = sorted(completed) if args.trials is None else args.trials
    if len(set(args.trials)) != len(args.trials):
        raise ValueError('Duplicate trial IDs')
    for i in args.trials:
        if i not in completed: raise ValueError(f'Trial {i} not completed in state.json')
        folder = root / f'trial_{i:03d}'
        for name in ('proposal.json','result.json','best_model.pth'):
            if not (folder/name).is_file(): raise FileNotFoundError(folder/name)
        assert json.loads((folder/'proposal.json').read_text())['config'] == completed[i]['config']
        ref = json.loads((folder/'result.json').read_text())
        assert all(completed[i][k] == v for k,v in ref.items())
    print('Verified completed trials:', args.trials)
    if args.check_only: return
    if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu')
    device = torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    val = ECGDataset('val', augment=False)
    with h5py.File(val.path, 'r') as f:
        assert set(f['strat_fold'][:]) == {9}
        assert len(val) == 2146
        ids = f['ids'][:]
    rows = []
    print('Device:', device, '| Validation ECGs:', len(val), '| Threshold: > 0.5', flush=True)
    for i in args.trials:
        folder = root / f'trial_{i:03d}'
        if not (folder/'result.json').is_file():
            raise RuntimeError(f'Trial {i} is not complete; refusing to evaluate.')
        hp = json.loads((folder/'proposal.json').read_text())['config']
        ref = json.loads((folder/'result.json').read_text())
        model = ECG_CNN_GRU_Attn(cnn_channels=(hp['channels'], 2*hp['channels']),
            gru_hidden=hp['gru_hidden'], gru_layers=hp['gru_layers'],
            dropout=hp['dropout'], attn_dim=hp['attn_dim'], reduction=hp['reduction'])
        model.load_state_dict(torch.load(folder/'best_model.pth', map_location='cpu', weights_only=True), strict=True)
        assert sum(p.numel() for p in model.parameters()) == ref['parameters']
        model.to(device).eval()
        ys, ps = [], []
        with torch.inference_mode():
            for x, y in tqdm(DataLoader(val, batch_size=hp['batch_size'], shuffle=False, num_workers=0), desc=f'Trial {i:03d}'):
                logits, _ = model(x.to(device))
                ys.append(y.numpy()); ps.append(logits.sigmoid().cpu().numpy())
        y, prob = np.concatenate(ys), np.concatenate(ps)
        assert np.isfinite(prob).all() and y.shape == prob.shape == (2146, 5)
        m = metrics(y, prob)
        row = dict(trial=i, parameters=ref['parameters'], best_epoch=ref['best_epoch'], **m,
                   auroc_delta_vs_training=m['macro_auroc']-ref['macro_auroc'],
                   exact_match_delta_vs_training=m['exact_match_accuracy']-ref['accuracy'])
        rows.append(row)
        np.savez_compressed(out/f'trial_{i:03d}_predictions.npz', ids=ids, labels=y, probabilities=prob, classes=CLASSES)
        pd.DataFrame(rows).to_csv(out/'metrics.csv.tmp', index=False)
        (out/'metrics.csv.tmp').replace(out/'metrics.csv')
        print(f"Trial {i:03d}: exact match={m['exact_match_accuracy']:.4%} | label-wise={m['label_wise_accuracy']:.4%} | macro AUROC={m['macro_auroc']:.4%}", flush=True)
        if abs(row['auroc_delta_vs_training']) > .001 or abs(row['exact_match_delta_vs_training']) > .002:
            print('WARNING: Evaluation metrics differ from saved GPU metrics; investigate before reporting.', flush=True)
    print(pd.DataFrame(rows).to_string(index=False))
    print('Saved:', out/'metrics.csv', '| Test set not opened.')

if __name__ == '__main__':
    main()
