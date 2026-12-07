"""One cross-validation fold: fresh baseline + 3 ordered + 3 shuffled BiLSTMs. Train on fold's train actors,
select checkpoints by the fold's validation actor, predict the fold's test actor. Settings identical to steps 6-9."""
import sys, os, random, numpy as np, pandas as pd, torch, torch.nn as nn, joblib
from sklearn.linear_model import LogisticRegression
root, fold = sys.argv[1], int(sys.argv[2]); torch.set_num_threads(4)
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
SEEDS, EPOCHS, BATCH, LR, HID, PERM_SEED = [0, 1, 2], 50, 16, 1e-3, 16, 12345
out = f"{root}/cv/fold{fold}"; os.makedirs(f"{out}/checkpoints", exist_ok=True)

sm = pd.read_csv(f"{root}/split_manifest.csv"); Xall = np.load(f"{root}/X_all.npy").astype("float32")
F = pd.read_csv(f"{root}/cv_folds.csv"); role = F[F.fold == fold].set_index("actor").role
sm["role"] = sm.actor.map(role)
tr, va, te = [sm[sm.role == r].reset_index(drop=True) for r in ["train", "val", "test"]]
print(f"fold {fold}: train actors {sorted(tr.actor.unique())} ({len(tr)}) | val {sorted(va.actor.unique())} ({len(va)}) | test {sorted(te.actor.unique())} ({len(te)})", flush=True)
assert len(tr) == 240 and len(va) == 60 and len(te) == 60 and not (set(tr.actor) & set(va.actor) | set(tr.actor) & set(te.actor) | set(va.actor) & set(te.actor))

def perms(rows): return np.stack([np.random.default_rng([PERM_SEED, int(r)]).permutation(10) for r in rows])   # existing rule
def shuf(d): X = Xall[d.row]; return np.take_along_axis(X, perms(d.row)[:, :, None], axis=1)
sets = {"ordered": [Xall[d.row] for d in (tr, va, te)], "shuffled": [shuf(d) for d in (tr, va, te)]}
for i, d in enumerate((tr, va, te)):                                             # shuffle integrity: same frames, same column means
    assert np.abs(sets["ordered"][i].mean(1) - sets["shuffled"][i].mean(1)).max() < 1e-5
ytr, yva = torch.tensor(tr.y.to_numpy()), torch.tensor(va.y.to_numpy())

class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__(); self.lstm = nn.LSTM(7, HID, num_layers=1, batch_first=True, bidirectional=True); self.out = nn.Linear(2 * HID, 8)
    def forward(self, x):
        _, (h, _) = self.lstm(x); return self.out(torch.cat([h[0], h[1]], dim=1))

def train(seed, Xtr, Xva, tag):                                                   # same loop as step7/8
    Xtr, Xva = torch.tensor(Xtr), torch.tensor(Xva)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = BiLSTM(); opt = torch.optim.Adam(net.parameters(), lr=LR); lossf = nn.CrossEntropyLoss(); best = dict(loss=1e9)
    for ep in range(1, EPOCHS + 1):
        net.train(); perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]; opt.zero_grad(); lossf(net(Xtr[b]), ytr[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = lossf(net(Xva), yva).item()
        if vl < best["loss"]: best = dict(loss=vl, epoch=ep, state={k: v.clone() for k, v in net.state_dict().items()})
    torch.save(dict(state=best["state"], epoch=best["epoch"], val_loss=best["loss"], seed=seed, tag=tag, fold=fold), f"{out}/checkpoints/bilstm_{tag}_seed{seed}.pt")

def predict(seed, Xte, tag):                                                      # reload saved checkpoint, then predict test
    c = torch.load(f"{out}/checkpoints/bilstm_{tag}_seed{seed}.pt"); net = BiLSTM(); net.load_state_dict(c["state"]); net.eval()
    with torch.no_grad(): return torch.softmax(net(torch.tensor(Xte)), 1).numpy(), c["epoch"], c["val_loss"]

rows, meta = [], []
def add(model, seed, p):
    d = pd.DataFrame({"fold": fold, "actor": te.actor, "row": te.row, "filename": te.filename, "model": model, "seed": seed,
                      "true_label": [CLASSES[i] for i in te.y], "pred_label": [CLASSES[i] for i in p.argmax(1)]})
    for j, c in enumerate(CLASSES): d[f"p_{c}"] = p[:, j].round(5)
    rows.append(d)

clf = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=100, class_weight=None)    # fresh baseline; validation actor unused
clf.fit(sets["ordered"][0].mean(1), tr.y.to_numpy()); joblib.dump(dict(model=clf, classes=CLASSES), f"{out}/baseline_logreg.joblib")
add("baseline", np.nan, clf.predict_proba(sets["ordered"][2].mean(1)))
meta.append(dict(fold=fold, model="baseline", seed=np.nan, best_epoch=np.nan, val_loss=np.nan, n_iter=int(clf.n_iter_[0]), converged=bool(clf.n_iter_[0] < 100)))
print("baseline: n_iter", int(clf.n_iter_[0]), "converged", bool(clf.n_iter_[0] < 100), flush=True)
for tag in ["ordered", "shuffled"]:
    for s in SEEDS:
        train(s, sets[tag][0], sets[tag][1], tag); p, ep, vl = predict(s, sets[tag][2], tag); add(tag, s, p)
        meta.append(dict(fold=fold, model=tag, seed=s, best_epoch=ep, val_loss=vl, n_iter=np.nan, converged=np.nan))
        print(f"{tag} seed {s}: best epoch {ep} val loss {vl:.4f}", flush=True)
pd.concat(rows).to_csv(f"{out}/predictions_long.csv", index=False); pd.DataFrame(meta).to_csv(f"{out}/fit_meta.csv", index=False)
print("done fold", fold, flush=True)
