"""Extended-budget mean-feature MLP (300 epochs) for one fold. Same everything as step13 except the epoch limit.
Two checkpoints per run: min val loss within epochs 1-50 and within 1-300."""
import sys, os, random, numpy as np, pandas as pd, torch, torch.nn as nn
root, fold = sys.argv[1], int(sys.argv[2]); torch.set_num_threads(2)
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
SEEDS, EPOCHS, SHORT, BATCH, LR, HID = [0, 1, 2], 300, 50, 16, 1e-3, 16
out = f"{root}/cv_mlp_ext300/fold{fold}"; os.makedirs(f"{out}/checkpoints", exist_ok=True)
sm = pd.read_csv(f"{root}/split_manifest.csv"); Xall = np.load(f"{root}/X_all.npy")
F = pd.read_csv(f"{root}/cv_folds.csv"); sm["role"] = sm.actor.map(F[F.fold == fold].set_index("actor").role)
tr, va, te = [sm[sm.role == r].reset_index(drop=True) for r in ["train", "val", "test"]]
assert len(tr) == 240 and len(va) == 60 and len(te) == 60
Xtr, Xva, Xte = [torch.tensor(Xall[d.row].astype("float32").mean(1)) for d in (tr, va, te)]     # identical to step13
ytr, yva = torch.tensor(tr.y.to_numpy()), torch.tensor(va.y.to_numpy())

class MLP(nn.Module):
    def __init__(self): super().__init__(); self.net = nn.Sequential(nn.Linear(7, HID), nn.ReLU(), nn.Linear(HID, 8))
    def forward(self, x): return self.net(x)

orig = pd.read_csv(f"{root}/cv_mlp/fold{fold}/predictions_long.csv"); ometa = pd.read_csv(f"{root}/cv_mlp/fold{fold}/fit_meta.csv")
pc = [f"p_{c}" for c in CLASSES]; rows, meta, curves = [], [], []
for s in SEEDS:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); g = torch.Generator().manual_seed(s)
    net = MLP(); opt = torch.optim.Adam(net.parameters(), lr=LR); lossf = nn.CrossEntropyLoss()
    best = {"w50": dict(loss=1e9), "w300": dict(loss=1e9)}
    for ep in range(1, EPOCHS + 1):
        net.train(); perm = torch.randperm(len(Xtr), generator=g); tl = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]; opt.zero_grad(); l = lossf(net(Xtr[b]), ytr[b]); l.backward(); opt.step(); tl += l.item() * len(b)
        net.eval()
        with torch.no_grad(): vl = lossf(net(Xva), yva).item()
        curves.append(dict(fold=fold, seed=s, epoch=ep, train_loss=tl / len(Xtr), val_loss=vl))
        st = {k: v.clone() for k, v in net.state_dict().items()}
        if ep <= SHORT and vl < best["w50"]["loss"]: best["w50"] = dict(loss=vl, epoch=ep, state=st)
        if vl < best["w300"]["loss"]: best["w300"] = dict(loss=vl, epoch=ep, state=st)
    for w in ["w50", "w300"]:
        torch.save(dict(state=best[w]["state"], epoch=best[w]["epoch"], val_loss=best[w]["loss"], seed=s, fold=fold, window=w), f"{out}/checkpoints/mlp_ext_seed{s}_{w}.pt")
        c = torch.load(f"{out}/checkpoints/mlp_ext_seed{s}_{w}.pt"); m = MLP(); m.load_state_dict(c["state"]); m.eval()
        with torch.no_grad(): p = torch.softmax(m(Xte), 1).numpy()
        d = pd.DataFrame({"fold": fold, "actor": te.actor, "row": te.row, "filename": te.filename, "model": f"mlp_mean_{w}", "seed": s,
                          "true_label": [CLASSES[i] for i in te.y], "pred_label": [CLASSES[i] for i in p.argmax(1)]})
        for j, cn in enumerate(CLASSES): d[f"p_{cn}"] = p[:, j].round(5)
        rows.append(d)
    # window-50 reproduction check against the ORIGINAL 50-epoch run
    o = orig[orig.seed == s].set_index("filename").loc[te.filename]; n50 = rows[-2].set_index("filename").loc[te.filename]
    oe = int(ometa[ometa.seed == s].best_epoch.iloc[0]); ol = float(ometa[ometa.seed == s].val_loss.iloc[0])
    meta.append(dict(fold=fold, seed=s, epoch_w50=best["w50"]["epoch"], val_loss_w50=best["w50"]["loss"], epoch_w300=best["w300"]["epoch"], val_loss_w300=best["w300"]["loss"],
                     orig_epoch=oe, orig_val_loss=ol, w50_epoch_matches=best["w50"]["epoch"] == oe, w50_val_loss_absdiff=abs(best["w50"]["loss"] - ol),
                     w50_label_agree=int((n50.pred_label.to_numpy() == o.pred_label.to_numpy()).sum()), w50_max_prob_diff=float(np.abs(n50[pc].to_numpy() - o[pc].to_numpy()).max())))
    print(f"fold {fold} seed {s}: w50 epoch {best['w50']['epoch']} (orig {oe}) val {best['w50']['loss']:.4f} (orig {ol:.4f}) | w300 epoch {best['w300']['epoch']} val {best['w300']['loss']:.4f}", flush=True)
pd.concat(rows).to_csv(f"{out}/predictions_long.csv", index=False); pd.DataFrame(meta).to_csv(f"{out}/fit_meta.csv", index=False); pd.DataFrame(curves).to_csv(f"{out}/curves.csv", index=False)
print("done fold", fold, flush=True)
