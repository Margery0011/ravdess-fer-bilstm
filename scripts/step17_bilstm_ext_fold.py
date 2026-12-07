"""Extended-budget (300-epoch) BiLSTMs for one fold: ordered + shuffled x seeds 0/1/2. Same model/optimizer/loop as steps 7/8/11.
Selects min-val-loss checkpoints within epochs 1-50 and 1-300; verifies window 1-50 against the ORIGINAL checkpoints."""
import sys, os, random, numpy as np, pandas as pd, torch, torch.nn as nn
root, fold = sys.argv[1], int(sys.argv[2]); torch.set_num_threads(4)
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
SEEDS, EPOCHS, SHORT, BATCH, LR, HID, PERM_SEED = [0, 1, 2], 300, 50, 16, 1e-3, 16, 12345
out = f"{root}/cv_bilstm_ext300/fold{fold}"; os.makedirs(f"{out}/checkpoints", exist_ok=True)
sm = pd.read_csv(f"{root}/split_manifest.csv"); Xall = np.load(f"{root}/X_all.npy").astype("float32")
F = pd.read_csv(f"{root}/cv_folds.csv"); sm["role"] = sm.actor.map(F[F.fold == fold].set_index("actor").role)
tr, va, te = [sm[sm.role == r].reset_index(drop=True) for r in ["train", "val", "test"]]
assert len(tr) == 240 and len(va) == 60 and len(te) == 60
def perms(rows): return np.stack([np.random.default_rng([PERM_SEED, int(r)]).permutation(10) for r in rows])
def shuf(d): return np.take_along_axis(Xall[d.row], perms(d.row)[:, :, None], axis=1)
sets = {"ordered": [Xall[d.row] for d in (tr, va, te)], "shuffled": [shuf(d) for d in (tr, va, te)]}
ytr, yva = torch.tensor(tr.y.to_numpy()), torch.tensor(va.y.to_numpy())
orig_ck = (lambda tag, s: f"{root}/cv/fold{fold}/checkpoints/bilstm_{tag}_seed{s}.pt") if fold != 6 else (lambda tag, s: f"{root}/checkpoints/bilstm_{tag}_seed{s}.pt")
O = pd.read_csv(f"{root}/cv_oof_test_predictions_long.csv"); O = O[(O.fold == fold)]
pc = [f"p_{c}" for c in CLASSES]

class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__(); self.lstm = nn.LSTM(7, HID, num_layers=1, batch_first=True, bidirectional=True); self.out = nn.Linear(2 * HID, 8)
    def forward(self, x):
        _, (h, _) = self.lstm(x); return self.out(torch.cat([h[0], h[1]], dim=1))

rows, meta, curves = [], [], []
for tag in ["ordered", "shuffled"]:
    Xtr, Xva, Xte = [torch.tensor(a) for a in sets[tag]]
    for s in SEEDS:
        random.seed(s); np.random.seed(s); torch.manual_seed(s); g = torch.Generator().manual_seed(s)
        net = BiLSTM(); opt = torch.optim.Adam(net.parameters(), lr=LR); lossf = nn.CrossEntropyLoss(); best = {"w50": dict(loss=1e9), "w300": dict(loss=1e9)}
        for ep in range(1, EPOCHS + 1):
            net.train(); perm = torch.randperm(len(Xtr), generator=g); tl = 0.0
            for i in range(0, len(perm), BATCH):
                b = perm[i:i + BATCH]; opt.zero_grad(); l = lossf(net(Xtr[b]), ytr[b]); l.backward(); opt.step(); tl += l.item() * len(b)
            net.eval()
            with torch.no_grad(): vl = lossf(net(Xva), yva).item()
            curves.append(dict(fold=fold, variant=tag, seed=s, epoch=ep, train_loss=tl / len(Xtr), val_loss=vl))
            st = {k: v.clone() for k, v in net.state_dict().items()}
            if ep <= SHORT and vl < best["w50"]["loss"]: best["w50"] = dict(loss=vl, epoch=ep, state=st)
            if vl < best["w300"]["loss"]: best["w300"] = dict(loss=vl, epoch=ep, state=st)
        preds = {}
        for w in ["w50", "w300"]:
            torch.save(dict(state=best[w]["state"], epoch=best[w]["epoch"], val_loss=best[w]["loss"], seed=s, fold=fold, variant=tag, window=w), f"{out}/checkpoints/bilstm_{tag}_seed{s}_{w}.pt")
            c = torch.load(f"{out}/checkpoints/bilstm_{tag}_seed{s}_{w}.pt"); m = BiLSTM(); m.load_state_dict(c["state"]); m.eval()
            with torch.no_grad(): p = torch.softmax(m(Xte), 1).numpy()
            preds[w] = p
            d = pd.DataFrame({"fold": fold, "actor": te.actor, "row": te.row, "filename": te.filename, "model": f"bilstm_{tag}_{w}", "seed": s,
                              "true_label": [CLASSES[i] for i in te.y], "pred_label": [CLASSES[i] for i in p.argmax(1)]})
            for j, cn in enumerate(CLASSES): d[f"p_{cn}"] = p[:, j]                              # full precision, no rounding
            rows.append(d)
        # window-50 reproduction vs ORIGINAL checkpoint (weights, epoch, val loss) and original predictions
        oc = torch.load(orig_ck(tag, s)); wdiff = max(float((best["w50"]["state"][k] - oc["state"][k]).abs().max()) for k in oc["state"])
        o = O[(O.model == tag) & (O.seed == s)].set_index("filename").loc[te.filename]
        meta.append(dict(fold=fold, variant=tag, seed=s, epoch_w50=best["w50"]["epoch"], val_loss_w50=best["w50"]["loss"], epoch_w300=best["w300"]["epoch"], val_loss_w300=best["w300"]["loss"],
                         orig_epoch=int(oc["epoch"]), orig_val_loss=float(oc["val_loss"]), epoch_matches=best["w50"]["epoch"] == int(oc["epoch"]), val_loss_absdiff=abs(best["w50"]["loss"] - float(oc["val_loss"])),
                         weight_maxabsdiff=wdiff, label_agree=int((np.array(CLASSES)[preds["w50"].argmax(1)] == o.pred_label.to_numpy()).sum()),
                         max_prob_diff_vs_orig_csv=float(np.abs(preds["w50"] - o[pc].to_numpy()).max())))
        print(f"fold {fold} {tag} seed {s}: w50 epoch {best['w50']['epoch']} (orig {int(oc['epoch'])}) | w300 epoch {best['w300']['epoch']} val {best['w300']['loss']:.4f} | weight diff {wdiff:.1e}", flush=True)
pd.concat(rows).to_csv(f"{out}/predictions_long.csv", index=False); pd.DataFrame(meta).to_csv(f"{out}/fit_meta.csv", index=False); pd.DataFrame(curves).to_csv(f"{out}/curves.csv", index=False)
print("done fold", fold, flush=True)
