"""Milestone 4b: BiLSTM on ordered [10,7] sequences. Train Actors 01-04, validate Actor 05. Actor 06 is never loaded."""
import sys, random, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import f1_score, confusion_matrix
root = sys.argv[1]
torch.set_num_threads(4)
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
SEEDS, EPOCHS, BATCH, LR, HID = [0, 1, 2], 50, 16, 1e-3, 16

sm = pd.read_csv(f"{root}/split_manifest.csv"); X = np.load(f"{root}/X_all.npy").astype("float32")
tr, va = sm[sm.split == "train"].reset_index(drop=True), sm[sm.split == "val"].reset_index(drop=True)   # no test rows
Xtr, ytr = torch.tensor(X[tr.row]), torch.tensor(tr.y.to_numpy())
Xva, yva = torch.tensor(X[va.row]), torch.tensor(va.y.to_numpy())
print("train", tuple(Xtr.shape), "val", tuple(Xva.shape), "| actors train", sorted(tr.actor.unique().tolist()), "val", sorted(va.actor.unique().tolist()))

class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(7, HID, num_layers=1, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * HID, 8)
    def forward(self, x):
        _, (h, _) = self.lstm(x)                  # h: [2, B, HID] = final hidden of forward, backward
        return self.out(torch.cat([h[0], h[1]], dim=1))   # concat -> [B, 32] -> 8 logits

def run(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)       # seeds the shuffling too
    net = BiLSTM(); opt = torch.optim.Adam(net.parameters(), lr=LR); lossf = nn.CrossEntropyLoss()
    best = dict(loss=1e9); hist = []
    for ep in range(1, EPOCHS + 1):
        net.train(); perm = torch.randperm(len(Xtr), generator=g); tl = 0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]; opt.zero_grad()
            l = lossf(net(Xtr[b]), ytr[b]); l.backward(); opt.step(); tl += l.item() * len(b)
        net.eval()
        with torch.no_grad(): vl = lossf(net(Xva), yva).item(); vacc = (net(Xva).argmax(1) == yva).float().mean().item()
        hist.append((ep, tl / len(Xtr), vl, vacc))
        if vl < best["loss"]: best = dict(loss=vl, epoch=ep, state={k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best["state"]); net.eval()          # lowest-validation-loss checkpoint
    with torch.no_grad(): p = torch.softmax(net(Xva), 1).numpy()
    return p, best["epoch"], best["loss"], hist

res = {}
for s in SEEDS:
    p, ep, vl, hist = run(s); pred = p.argmax(1); y = yva.numpy()
    acc = float((pred == y).mean()); f1 = float(f1_score(y, pred, average="macro", labels=range(8)))
    res[s] = dict(p=p, pred=pred, acc=acc, f1=f1, ep=ep, vl=vl, hist=hist)
    print(f"seed {s}: best epoch {ep:2d} | val loss {vl:.4f} | correct {int((pred==y).sum())}/60 | acc {acc:.3f} | macro-F1 {f1:.3f} | "
          f"final-epoch train loss {hist[-1][1]:.3f}")

accs = np.array([res[s]["acc"] for s in SEEDS]); f1s = np.array([res[s]["f1"] for s in SEEDS])
print(f"\nBiLSTM val acc : mean {accs.mean():.3f} | range {accs.min():.3f}-{accs.max():.3f}")
print(f"BiLSTM val F1  : mean {f1s.mean():.3f} | range {f1s.min():.3f}-{f1s.max():.3f}")

# per-video predictions keyed by filename (+ baseline for comparison)
base = pd.read_csv(f"{root}/baseline_val_predictions.csv").set_index("filename")
out = pd.DataFrame({"filename": va.filename, "true_label": [CLASSES[i] for i in va.y]})
out["baseline_pred"] = base.loc[out.filename, "pred_label"].to_numpy()
for s in SEEDS: out[f"bilstm_s{s}_pred"] = [CLASSES[i] for i in res[s]["pred"]]
for j, c in enumerate(CLASSES): out[f"bilstm_s0_p_{c}"] = res[0]["p"][:, j].round(4)
out.to_csv(f"{root}/bilstm_val_predictions.csv", index=False)
pd.DataFrame([dict(seed=s, epoch=h[0], train_loss=h[1], val_loss=h[2], val_acc=h[3]) for s in SEEDS for h in res[s]["hist"]]).to_csv(
    f"{root}/bilstm_training_curves.csv", index=False)

# seed 0 (chosen in advance): confusion matrix + clip-by-clip vs baseline
y = yva.numpy(); p0 = res[0]["pred"]
print("\nSEED 0 confusion matrix (rows = true, cols = predicted):")
print(pd.DataFrame(confusion_matrix(y, p0, labels=range(8)), index=[f"T:{c}" for c in CLASSES], columns=[c[:5] for c in CLASSES]).to_string())
bp = np.array([CLASSES.index(c) for c in out.baseline_pred]); bc, lc = bp == y, p0 == y
print(f"\nbaseline correct {bc.sum()}/60 | BiLSTM seed0 correct {lc.sum()}/60")
print(f"both right {(bc&lc).sum()} | baseline-only right {(bc&~lc).sum()} | BiLSTM-only right {(~bc&lc).sum()} | both wrong {(~bc&~lc).sum()}")
print("per-class correct (baseline -> BiLSTM s0):", {c: f"{int(bc[y==i].sum())}->{int(lc[y==i].sum())}" for i, c in enumerate(CLASSES)})
ch = out[(bc != lc)][["filename", "true_label", "baseline_pred", "bilstm_s0_pred"]]
print("\nclips where correctness changed (seed 0):\n" + ch.to_string(index=False))
print("\nseed-to-seed agreement on predicted labels:", {f"{a}v{b}": int((res[a]["pred"] == res[b]["pred"]).sum()) for a, b in [(0, 1), (0, 2), (1, 2)]})
