"""Milestone 4c: (1) rerun ordered BiLSTM seeds 0-2 saving best-val-loss checkpoints, reload and compare with the original CSV;
(2) frame-order control: same model/seeds/rule on per-video shuffled frames. Only Actors 01-05 are loaded."""
import sys, random, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import f1_score
root = sys.argv[1]; ck = f"{root}/checkpoints"
torch.set_num_threads(4)
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
SEEDS, EPOCHS, BATCH, LR, HID, PERM_SEED = [0, 1, 2], 50, 16, 1e-3, 16, 12345

sm = pd.read_csv(f"{root}/split_manifest.csv"); Xall = np.load(f"{root}/X_all.npy").astype("float32")
tr, va = sm[sm.split == "train"].reset_index(drop=True), sm[sm.split == "val"].reset_index(drop=True)
assert set(tr.actor) | set(va.actor) == {1, 2, 3, 4, 5}                       # Actor 06 is never indexed
Xtr_o, Xva_o = Xall[tr.row], Xall[va.row]; ytr, yva = torch.tensor(tr.y.to_numpy()), torch.tensor(va.y.to_numpy())
y = yva.numpy(); FEAR = CLASSES.index("fearful")

class BiLSTM(nn.Module):                                   # identical to step7_bilstm.py
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(7, HID, num_layers=1, batch_first=True, bidirectional=True); self.out = nn.Linear(2 * HID, 8)
    def forward(self, x):
        _, (h, _) = self.lstm(x); return self.out(torch.cat([h[0], h[1]], dim=1))

def train(seed, Xtr, Xva, tag):                            # identical loop to step7_bilstm.py, plus checkpoint saving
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
    torch.save(dict(state=best["state"], epoch=best["epoch"], val_loss=best["loss"], seed=seed, tag=tag), f"{ck}/bilstm_{tag}_seed{seed}.pt")

def reload_predict(seed, Xva, tag):
    c = torch.load(f"{ck}/bilstm_{tag}_seed{seed}.pt"); net = BiLSTM(); net.load_state_dict(c["state"]); net.eval()
    with torch.no_grad(): p = torch.softmax(net(torch.tensor(Xva)), 1).numpy()
    return p, c["epoch"], c["val_loss"]

def metrics(p): pr = p.argmax(1); return int((pr == y).sum()), float((pr == y).mean()), float(f1_score(y, pr, average="macro", labels=range(8))), int(((pr == y) & (y == FEAR)).sum())

# ---------- Part 1: ordered rerun, reload, compare with ORIGINAL results ----------
orig = pd.read_csv(f"{root}/bilstm_val_predictions_original.csv").set_index("filename")
curves = pd.read_csv(f"{root}/bilstm_training_curves_original.csv")
print("== PART 1: ordered BiLSTM, rerun with original settings, checkpoints reloaded ==")
ordered = {}
for s in SEEDS:
    train(s, Xtr_o, Xva_o, "ordered"); p, ep, vl = reload_predict(s, Xva_o, "ordered"); ordered[s] = p
    pred = [CLASSES[i] for i in p.argmax(1)]; agree = int((np.array(pred) == orig.loc[va.filename, f"bilstm_s{s}_pred"].to_numpy()).sum())
    oc = curves[curves.seed == s]; oep = int(oc.loc[oc.val_loss.idxmin(), "epoch"])
    n, a, f, fr = metrics(p)
    line = f"seed {s}: best epoch {ep} (original {oep}) | val loss {vl:.4f} (original {oc.val_loss.min():.4f}) | label agreement with original CSV {agree}/60 | correct {n}/60 acc {a:.3f} F1 {f:.3f}"
    if s == 0:
        pc = [f"bilstm_s0_p_{c}" for c in CLASSES]; line += f" | max|prob diff| vs CSV {np.abs(p - orig.loc[va.filename, pc].to_numpy()).max():.5f}"
    print(line)
    if ep != oep or agree != 60 or abs(vl - oc.val_loss.min()) > 1e-5: print("   *** DISCREPANCY vs original run ***")

# ---------- Part 2: per-video frame permutations ----------
def perms(rows): return np.stack([np.random.default_rng([PERM_SEED, int(r)]).permutation(10) for r in rows])   # keyed by array row => reproducible
Ptr, Pva = perms(tr.row), perms(va.row)
Xtr_s = np.take_along_axis(Xtr_o, Ptr[:, :, None], axis=1); Xva_s = np.take_along_axis(Xva_o, Pva[:, :, None], axis=1)  # whole frames move together
print("\n== PART 2: frame-order control (Actors 01-05, fixed permutation per video) ==")
assert (Ptr == perms(tr.row)).all()                                                                    # reproducible
for nm, Xo, Xs, P in [("train", Xtr_o, Xtr_s, Ptr), ("val", Xva_o, Xva_s, Pva)]:
    same_frames = all(sorted(map(tuple, Xo[i].tolist())) == sorted(map(tuple, Xs[i].tolist())) for i in range(len(Xo)))
    print(f"{nm}: {len(Xo)} videos | same 10 frames (rows of 7 intact) per video: {same_frames} | "
          f"max |mean diff| {np.abs(Xo.mean(1) - Xs.mean(1)).max():.2e} | valid permutations: {all(sorted(p) == list(range(10)) for p in P)} | "
          f"identity perms: {int((P == np.arange(10)).all(1).sum())} | mean frames moved: {(P != np.arange(10)).sum(1).mean():.1f}/10")
shuf = {}
for s in SEEDS:
    train(s, Xtr_s, Xva_s, "shuffled"); shuf[s], ep, vl = reload_predict(s, Xva_s, "shuffled")
    print(f"seed {s} shuffled: best epoch {ep} | val loss {vl:.4f}")

# ---------- report ----------
print("\n== ORDERED vs SHUFFLED, Actor 05 validation ==")
rows = []
for s in SEEDS:
    no, ao, fo, fro = metrics(ordered[s]); ns, as_, fs, frs = metrics(shuf[s])
    rows.append(dict(seed=s, ord_correct=no, ord_acc=round(ao, 3), ord_F1=round(fo, 3), shuf_correct=ns, shuf_acc=round(as_, 3), shuf_F1=round(fs, 3),
                     ord_fearful=f"{fro}/8", shuf_fearful=f"{frs}/8"))
df = pd.DataFrame(rows); print(df.to_string(index=False))
for k in ["ord_acc", "ord_F1", "shuf_acc", "shuf_F1"]: print(f"{k}: mean {df[k].mean():.3f} range {df[k].min():.3f}-{df[k].max():.3f}")
print("baseline (time-avg logistic regression): 28/60 acc 0.467 F1 0.383 | fearful 1/8")
out = pd.DataFrame({"filename": va.filename, "true_label": [CLASSES[i] for i in va.y]})
for s in SEEDS:
    out[f"ordered_s{s}_pred"] = [CLASSES[i] for i in ordered[s].argmax(1)]; out[f"shuffled_s{s}_pred"] = [CLASSES[i] for i in shuf[s].argmax(1)]
out.to_csv(f"{root}/bilstm_ordered_vs_shuffled_val_predictions.csv", index=False)
np.save(f"{root}/frame_permutations_train.npy", Ptr); np.save(f"{root}/frame_permutations_val.npy", Pva)
print("\nfearful clips (8) per model, correct = fearful predicted:")
fm = out[out.true_label == "fearful"]
print(fm.assign(**{c: fm[c].eq("fearful").map({True: "Y", False: "."}) for c in out.columns[2:]})[["filename", *out.columns[2:]]].to_string(index=False))
print("\nfearful clips predicted as (shuffled s0..s2):", {s: fm[f"shuffled_s{s}_pred"].value_counts().to_dict() for s in SEEDS})
