"""Mean-feature MLP control for one fold: 7 -> 16 -> ReLU -> 8, trained like the BiLSTMs (steps 7/8/11)."""
import sys, os, random, numpy as np, pandas as pd, torch, torch.nn as nn, joblib
root, fold = sys.argv[1], int(sys.argv[2]); torch.set_num_threads(2)
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
SEEDS, EPOCHS, BATCH, LR, HID = [0, 1, 2], 50, 16, 1e-3, 16
out = f"{root}/cv_mlp/fold{fold}"; os.makedirs(f"{out}/checkpoints", exist_ok=True)
sm = pd.read_csv(f"{root}/split_manifest.csv"); Xall = np.load(f"{root}/X_all.npy")                    # float64 as saved
F = pd.read_csv(f"{root}/cv_folds.csv"); sm["role"] = sm.actor.map(F[F.fold == fold].set_index("actor").role)
tr, va, te = [sm[sm.role == r].reset_index(drop=True) for r in ["train", "val", "test"]]
assert len(tr) == 240 and len(va) == 60 and len(te) == 60
M = {k: Xall[d.row].astype("float32").mean(1) for k, d in zip(["tr", "va", "te"], (tr, va, te))}       # [n,7] mean over time axis
ytr, yva = torch.tensor(tr.y.to_numpy()), torch.tensor(va.y.to_numpy())
print(f"fold {fold}: train {sorted(tr.actor.unique().tolist())} val {sorted(va.actor.unique().tolist())} test {sorted(te.actor.unique().tolist())} | input shapes", {k: v.shape for k, v in M.items()}, flush=True)

# ---- input check: same mean features as the existing logistic-regression baseline for this fold ----
bp = f"{root}/baseline_logreg.joblib" if fold == 6 else f"{root}/cv/fold{fold}/baseline_logreg.joblib"
clf = joblib.load(bp)["model"]; old = pd.read_csv(f"{root}/final_test_predictions_long.csv" if fold == 6 else f"{root}/cv/fold{fold}/predictions_long.csv")
old = old[old.model == "baseline"].set_index("filename").loc[te.filename]
pr = clf.predict_proba(M["te"]); pc = [f"p_{c}" for c in CLASSES]
print("input check vs saved baseline: max |float32 mean - float64 mean| =", f"{np.abs(M['te'] - Xall[te.row].mean(1)).max():.1e}",
      "| baseline refit-free label agreement", int((np.array(CLASSES)[pr.argmax(1)] == old.pred_label.to_numpy()).sum()), "/60",
      "| max |prob diff| vs saved baseline CSV", f"{np.abs(pr - old[pc].to_numpy()).max():.1e}", "(CSV rounded to 5 decimals)", flush=True)

class MLP(nn.Module):
    def __init__(self): super().__init__(); self.net = nn.Sequential(nn.Linear(7, HID), nn.ReLU(), nn.Linear(HID, 8))
    def forward(self, x): return self.net(x)

Xtr, Xva, Xte = [torch.tensor(M[k]) for k in ["tr", "va", "te"]]
rows, meta = [], []
for s in SEEDS:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); g = torch.Generator().manual_seed(s)
    net = MLP(); opt = torch.optim.Adam(net.parameters(), lr=LR); lossf = nn.CrossEntropyLoss(); best = dict(loss=1e9)
    for ep in range(1, EPOCHS + 1):
        net.train(); perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]; opt.zero_grad(); lossf(net(Xtr[b]), ytr[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = lossf(net(Xva), yva).item()
        if vl < best["loss"]: best = dict(loss=vl, epoch=ep, state={k: v.clone() for k, v in net.state_dict().items()})
    torch.save(dict(state=best["state"], epoch=best["epoch"], val_loss=best["loss"], seed=s, fold=fold), f"{out}/checkpoints/mlp_seed{s}.pt")
    c = torch.load(f"{out}/checkpoints/mlp_seed{s}.pt"); net = MLP(); net.load_state_dict(c["state"]); net.eval()   # reload, then predict test
    with torch.no_grad(): p = torch.softmax(net(Xte), 1).numpy()
    d = pd.DataFrame({"fold": fold, "actor": te.actor, "row": te.row, "filename": te.filename, "model": "mlp_mean", "seed": s,
                      "true_label": [CLASSES[i] for i in te.y], "pred_label": [CLASSES[i] for i in p.argmax(1)]})
    for j, cn in enumerate(CLASSES): d[f"p_{cn}"] = p[:, j].round(5)
    rows.append(d); meta.append(dict(fold=fold, seed=s, best_epoch=c["epoch"], val_loss=c["val_loss"]))
    print(f"mlp seed {s}: best epoch {c['epoch']} val loss {c['val_loss']:.4f}", flush=True)
pd.concat(rows).to_csv(f"{out}/predictions_long.csv", index=False); pd.DataFrame(meta).to_csv(f"{out}/fit_meta.csv", index=False)
print("done fold", fold, flush=True)
