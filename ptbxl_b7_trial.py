"""Patient-disjoint baseline; validation only until protocol is finalized."""
import argparse, random, csv, os, json, time
from ptbxl_b7_llm_optimization import BASE, validate
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
from tqdm import tqdm

ROOT = Path('processed/train_standardized')
CLASSES = ['CD','HYP','MI','NORM','STTC']

def augment_physical(x, mean, std):
    # x is standardized; reconstruct physical mV before augmentation.
    x = x * std + mean
    if random.random() < 0.30:
        x = x * random.uniform(0.95, 1.05)
    if random.random() < 0.30:
        shift = random.randint(-50, 50)
        if shift > 0:
            x = torch.cat((x[:1].expand(shift, -1), x[:-shift]), dim=0)
        elif shift < 0:
            k = -shift
            x = torch.cat((x[k:], x[-1:].expand(k, -1)), dim=0)
    if random.random() < 0.20:
        t = torch.arange(x.shape[0], dtype=x.dtype) / 500.0
        wave = torch.sin(2 * np.pi * random.uniform(0.05, 0.30) * t + random.uniform(0, 2*np.pi))
        x = x + random.uniform(0.005, 0.025) * wave[:, None]
    if random.random() < 0.30:
        x = x + random.uniform(0.005, 0.015) * torch.randn_like(x)
    return (x - mean) / std


class ECGDataset(Dataset):
    def __init__(self, name, augment=False):
        self.path = ROOT / f'ptbxl_{name}.h5'
        self.augment = augment
        self.file = None
        with h5py.File(self.path, 'r') as f:
            self.labels = f['labels'][:]
            self.mean = torch.tensor(f.attrs['training_mean'], dtype=torch.float32)
            self.std = torch.tensor(f.attrs['training_std'], dtype=torch.float32)
            assert torch.isfinite(self.mean).all() and torch.isfinite(self.std).all() and (self.std > 0).all()
            assert list(f.attrs['class_names']) == CLASSES
            assert f['signals'].shape == (len(self.labels),5000,12)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        if self.file is None:
            self.file = h5py.File(self.path, 'r')
        x = torch.from_numpy(self.file['signals'][i])
        if self.augment:
            x = augment_physical(x, self.mean, self.std)
        return x, torch.tensor(self.labels[i], dtype=torch.float32)

class ClassSpecificAttention(nn.Module):
    def __init__(self, hidden_dim, attn_dim, n_classes):
        super().__init__()
        self.W = nn.Linear(hidden_dim, attn_dim)
        self.v = nn.Linear(attn_dim, n_classes, bias=False)

    def forward(self, H):
        # Shared projection, distinct scoring vector for each class.
        scores = self.v(torch.tanh(self.W(H)))  # B,T,C
        weights = torch.softmax(scores, dim=1).transpose(1, 2)  # B,C,T
        context = torch.bmm(weights, H)  # B,C,H
        return context, weights


class ClassSpecificClassifier(nn.Module):
    def __init__(self, hidden_dim, n_classes, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.empty(n_classes, hidden_dim))
        self.bias = nn.Parameter(torch.empty(n_classes))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        bound = hidden_dim**-0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, context):
        return (self.dropout(context) * self.weight).sum(dim=-1) + self.bias

class MultiScaleStem(nn.Module):
    def __init__(self, n_leads=12, channels=64):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(n_leads, 24, k, stride=2, padding=k//2, bias=False),
                          nn.BatchNorm1d(24), nn.ReLU()) for k in (7, 15, 31)])
        self.fuse = nn.Sequential(nn.Conv1d(72, channels, 1, bias=False),
                                  nn.BatchNorm1d(channels), nn.ReLU())
    def forward(self, x):
        return self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(cin, cout, 5, stride=stride, padding=2, bias=False),
            nn.BatchNorm1d(cout), nn.ReLU(),
            nn.Conv1d(cout, cout, 5, padding=2, bias=False), nn.BatchNorm1d(cout))
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout))
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.body(x) + self.skip(x))


class SEChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.gate = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(),
                                  nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x):
        weights = self.gate(x.mean(dim=-1)).unsqueeze(-1)
        return x * weights


class ECG_CNN_GRU_Attn(nn.Module):
    def __init__(self, n_leads=12, n_classes=5, cnn_channels=(64,128), gru_hidden=128, gru_layers=2, dropout=0.3, attn_dim=64, reduction=16):
        super().__init__()
        ch1, ch2 = cnn_channels
        self.cnn = nn.Sequential(
            MultiScaleStem(n_leads, ch1),
            ResidualBlock(ch1, ch1, stride=2),
            SEChannelAttention(ch1, reduction),
            nn.Dropout(dropout),
            ResidualBlock(ch1, ch2, stride=2),
            SEChannelAttention(ch2, reduction),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(input_size=ch2, hidden_size=gru_hidden, num_layers=gru_layers,
                          batch_first=True, bidirectional=True, dropout=dropout if gru_layers>1 else 0.0)
        self.attn = ClassSpecificAttention(hidden_dim=gru_hidden*2, attn_dim=attn_dim, n_classes=n_classes)
        self.fc = ClassSpecificClassifier(gru_hidden*2, n_classes, dropout)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        rnn_out, _ = self.gru(x)
        context, weights = self.attn(rnn_out)
        out = self.fc(context)
        return out, weights


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        torch.save(obj, f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def write_history(out, history):
    tmp = out/'history.csv.tmp'
    with tmp.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch','train_loss','val_accuracy','val_sample_f1','val_macro_f1','val_macro_auroc','val_macro_auprc'])
        w.writerows(history)
    os.replace(tmp, out/'history.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument("--config", default=json.dumps(BASE))
    parser.add_argument("--out", default="results/b7_smoke")
    args = parser.parse_args()
    hp=validate(json.loads(args.config)); args.batch_size=hp["batch_size"]
    started=time.monotonic(); elapsed=0.0
    if args.resume and args.smoke_test: parser.error('--resume cannot be combined with --smoke-test')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda'
    train = ECGDataset('train', True)
    val = ECGDataset('val')
    with h5py.File(train.path,'r') as a, h5py.File(val.path,'r') as b:
        for k in ('ids','patient_ids'):
            assert not set(a[k][:]) & set(b[k][:]), k
        assert set(a['strat_fold'][:]) <= set(range(1,9))
        assert set(b['strat_fold'][:]) == {9}
    loaders = [DataLoader(d,batch_size=args.batch_size,shuffle=(i==0),num_workers=0,pin_memory=amp) for i,d in enumerate((train,val))]
    model = ECG_CNN_GRU_Attn(cnn_channels=(hp["channels"],2*hp["channels"]), gru_hidden=hp["gru_hidden"], gru_layers=hp["gru_layers"], dropout=hp["dropout"], attn_dim=hp["attn_dim"], reduction=hp["reduction"]).to(device)
    print('Device:',device,'Train:',len(train),'Validation:',len(val),'Parameters:',sum(p.numel() for p in model.parameters()))
    criterion = nn.BCEWithLogitsLoss()
    print("Experiment B6-C: multi-scale residual CNN with SE and class-specific temporal attention; macro AUROC selection; ECG-specific augmentation, training-derived standardization, standard BCE")
    optimizer = torch.optim.AdamW(model.parameters(),lr=hp["lr"],weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=0.5,patience=3)
    scaler = torch.amp.GradScaler('cuda',enabled=amp)
    out = Path(args.out)
    best = -1.; stale = 0; history = []; start = 1; best_weights = None
    latest = out/'latest_checkpoint.pth'
    config = dict(hp=hp, epochs=args.epochs, seed=args.seed, batch_size=args.batch_size, device=device.type, loss="unweighted_bce", augmentation="physical_v1", objective="macro_auroc", architecture="b6c_class_specific_attention_v1")
    if not args.smoke_test:
        if args.resume:
            # Load only trusted checkpoints produced by this script.
            ck = torch.load(latest, map_location='cpu', weights_only=False)
            if ck['config'] != config:
                raise ValueError('Resume requires the original seed, batch size and device type')
            model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
            scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
            best, stale, history = ck['best'], ck['stale'], ck['history']
            elapsed=ck.get('elapsed',0.0); best_weights = ck['best_weights']; start = ck['epoch'] + 1
            random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng'])
            torch.set_rng_state(ck['torch_rng'])
            if amp: torch.cuda.set_rng_state_all(ck['cuda_rng'])
            write_history(out, history)
            if best_weights is not None: atomic_save(best_weights, out/'best_model.pth')
            print(f'Resuming from epoch {start}; best validation AUROC={best:.4f}')
        else:
            out.mkdir(parents=True, exist_ok=True)
            if latest.exists(): raise FileExistsError(latest)
    def save_progress(epoch):
        atomic_save(dict(epoch=epoch, elapsed=elapsed+time.monotonic()-started, config=config, model=model.state_dict(),
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(), best=best, stale=stale, history=history,
            best_weights=best_weights, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if amp else None), latest)
    if not args.smoke_test and not args.resume: save_progress(0)
    for epoch in range(start, (1 if args.smoke_test else args.epochs)+1):
        if stale >= 8: break
        model.train(); total=0.; n=0
        for i,(x,y) in enumerate(tqdm(loaders[0],desc=f'Epoch {epoch}')):
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):
                logits,_=model(x); loss=criterion(logits,y)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(optimizer); scaler.update()
            total+=loss.item()*len(x); n+=len(x)
            if args.smoke_test and i==2: break
        model.eval(); targets=[]; preds=[]; probabilities=[]
        with torch.no_grad():
            for i,(x,y) in enumerate(loaders[1]):
                logits,_=model(x.to(device))
                prob = logits.sigmoid().cpu().numpy()
                probabilities.append(prob)
                preds.append(prob > 0.5); targets.append(y.numpy())
                if args.smoke_test and i==1: break
        y=np.concatenate(targets); pred=np.concatenate(preds)
        acc=accuracy_score(y,pred); f1=f1_score(y,pred,average='samples',zero_division=0)
        macro=f1_score(y,pred,average='macro',zero_division=0)
        print(f'Epoch {epoch}: loss={total/n:.4f} val_accuracy={acc:.4f} val_sample_f1={f1:.4f} val_macro_f1={macro:.4f}')
        if args.smoke_test:
            print('Smoke test passed; no checkpoint saved; test set not opened.'); return
        prob = np.concatenate(probabilities)
        if not np.isfinite(prob).all(): raise RuntimeError("Nonfinite validation probabilities")
        auc = roc_auc_score(y, prob, average="macro")
        ap = average_precision_score(y, prob, average="macro")
        print(f"Validation macro AUROC={auc:.6f} macro AUPRC={ap:.6f}", flush=True)
        history.append([epoch,total/n,acc,f1,macro,auc,ap])
        scheduler.step(auc)
        improved = auc > best+1e-5
        if improved:
            best=auc; stale=0
            best_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
        save_progress(epoch)
        if improved: atomic_save(best_weights, out/'best_model.pth')
        write_history(out, history)
        print(f'Checkpoint saved after epoch {epoch}', flush=True)
        if stale>=8: break
    row=max(history,key=lambda r:r[5])
    # Match the actual saved checkpoint (improvement tolerance 1e-5).
    row=next(r for r in history if r[5]==best)
    result=dict(best_epoch=row[0],train_loss=row[1],accuracy=row[2],sample_f1=row[3],macro_f1=row[4],macro_auroc=row[5],macro_ap=row[6],epochs_run=len(history),parameters=sum(p.numel() for p in model.parameters()),training_seconds=elapsed+time.monotonic()-started)
    tmp=out/'result.tmp'; tmp.write_text(json.dumps(result,indent=2)); os.replace(tmp,out/'result.json')
    print('Best validation macro AUROC:',best,'; test set not opened.')

if __name__ == '__main__':
    main()
