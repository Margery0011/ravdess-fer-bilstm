"""Final held-out evaluation on Actor 06. Frozen models only: baseline joblib + 6 BiLSTM checkpoints. No refit, no selection."""
import sys, numpy as np, pandas as pd, torch, torch.nn as nn, joblib
from sklearn.metrics import f1_score, confusion_matrix
root = sys.argv[1]; torch.set_num_threads(4)
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]; FEAR = CLASSES.index("fearful")
SEEDS, HID, PERM_SEED = [0, 1, 2], 16, 12345

sm = pd.read_csv(f"{root}/split_manifest.csv"); Xall = np.load(f"{root}/X_all.npy").astype("float32")
te = sm[sm.split == "test"].reset_index(drop=True)
assert len(te) == 60 and te.filename.is_unique and set(te.actor) == {6} and (np.sort(te.row) == np.arange(300, 360)).all()
print("test clips:", len(te), "| actor", sorted(te.actor.unique().tolist()), "| manifest rows", int(te.row.min()), "-", int(te.row.max()))
y = te.y.to_numpy(); X_o = Xall[te.row]                                           # original 60 sequences [60,10,7]
assert not np.isnan(X_o).any()

def perms(rows): return np.stack([np.random.default_rng([PERM_SEED, int(r)]).permutation(10) for r in rows])   # exact existing rule
# rule check: regenerate the permutations saved for train/val and confirm they match bit-for-bit
tr = sm[sm.split == "train"]; va = sm[sm.split == "val"]
assert (perms(tr.row) == np.load(f"{root}/frame_permutations_train.npy")).all() and (perms(va.row) == np.load(f"{root}/frame_permutations_val.npy")).all()
print("permutation rule reproduces the saved train/val permutations exactly: True")
P = perms(te.row); X_s = np.take_along_axis(X_o, P[:, :, None], axis=1)            # whole frames move together
np.save(f"{root}/frame_permutations_test.npy", P); pd.DataFrame(P, index=te.row, columns=[f"pos{i}" for i in range(10)]).rename_axis("row").to_csv(f"{root}/frame_permutations_test.csv")
print("test permutations: valid", all(sorted(p) == list(range(10)) for p in P), "| identity", int((P == np.arange(10)).all(1).sum()),
      "| same frames per video", all(sorted(map(tuple, X_o[i].tolist())) == sorted(map(tuple, X_s[i].tolist())) for i in range(60)),
      "| max |mean diff|", f"{np.abs(X_o.mean(1) - X_s.mean(1)).max():.1e}", "| saved; same permutations used for all 3 seeds")

class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__(); self.lstm = nn.LSTM(7, HID, num_layers=1, batch_first=True, bidirectional=True); self.out = nn.Linear(2 * HID, 8)
    def forward(self, x):
        _, (h, _) = self.lstm(x); return self.out(torch.cat([h[0], h[1]], dim=1))

probs = {}
b = joblib.load(f"{root}/baseline_logreg.joblib"); assert b["classes"] == CLASSES and b["model"].classes_.tolist() == list(range(8))
probs[("baseline", "-")] = b["model"].predict_proba(X_o.mean(axis=1))              # 10-frame mean
ckinfo = {}
for tag, Xin in [("ordered", X_o), ("shuffled", X_s)]:
    for s in SEEDS:
        c = torch.load(f"{root}/checkpoints/bilstm_{tag}_seed{s}.pt"); net = BiLSTM(); net.load_state_dict(c["state"]); net.eval()
        with torch.no_grad(): probs[(tag, s)] = torch.softmax(net(torch.tensor(Xin)), 1).numpy()
        ckinfo[(tag, s)] = c["epoch"]
print("checkpoint best epochs (as saved):", {f"{t}_s{s}": e for (t, s), e in ckinfo.items()})

# long per-video file keyed by filename, + same-clips confirmation
rows = []
for (m, s), p in probs.items():
    d = pd.DataFrame({"filename": te.filename, "model": m, "seed": s, "true_label": [CLASSES[i] for i in y], "pred_label": [CLASSES[i] for i in p.argmax(1)]})
    for j, c in enumerate(CLASSES): d[f"p_{c}"] = p[:, j].round(5)
    rows.append(d)
L = pd.concat(rows, ignore_index=True); L.to_csv(f"{root}/final_test_predictions_long.csv", index=False)
W = te[["filename"]].assign(true_label=[CLASSES[i] for i in y], baseline_pred=L[L.model == "baseline"].pred_label.to_numpy())
for t in ["ordered", "shuffled"]:
    for s in SEEDS: W[f"{t}_s{s}_pred"] = L[(L.model == t) & (L.seed == s)].pred_label.to_numpy()
W.to_csv(f"{root}/final_test_predictions_wide.csv", index=False)
sets = {k: L[(L.model == k[0]) & (L.seed == k[1])].filename.tolist() for k in probs}
print(f"\nsame clips: {len(probs)} models x 60 rows = {len(L)} rows | each model's filename list identical & in the same order: "
      f"{all(v == te.filename.tolist() for v in sets.values())} | unique clips {L.filename.nunique()} | all Actor 06: {all(f.endswith('-06.mp4') for f in L.filename.unique())}")

def mt(p):
    pr = p.argmax(1); return int((pr == y).sum()), float(f1_score(y, pr, average="macro", labels=range(8))), pr
R = {k: mt(p) for k, p in probs.items()}
print("\n== ACTOR 06 (held-out test) ==")
print(f"{'model':<14}{'correct':>9}{'acc':>8}{'macroF1':>9}{'fearful/8':>11}")
for (m, s), (n, f, pr) in R.items():
    print(f"{(m if s=='-' else f'{m} s{s}'):<14}{f'{n}/60':>9}{n/60:>8.3f}{f:>9.3f}{int(((pr==y)&(y==FEAR)).sum()):>9}/8")
for t in ["ordered", "shuffled"]:
    a = np.array([R[(t, s)][0] / 60 for s in SEEDS]); f = np.array([R[(t, s)][1] for s in SEEDS])
    print(f"{t:<9} mean acc {a.mean():.3f} (range {a.min():.3f}-{a.max():.3f}) | mean macro-F1 {f.mean():.3f} (range {f.min():.3f}-{f.max():.3f})")

fm = y == FEAR
print("\n== ORDERED minus SHUFFLED, correct predictions (matched seeds) ==")
D = []
for s in SEEDS:
    co, cs = R[("ordered", s)][2] == y, R[("shuffled", s)][2] == y
    D.append((int(co.sum() - cs.sum()), int(co[fm].sum() - cs[fm].sum()), int(co[~fm].sum() - cs[~fm].sum())))
    print(f"seed {s}: all 60: {D[-1][0]:+d} ({co.sum()} vs {cs.sum()}) | fearful 8: {D[-1][1]:+d} ({co[fm].sum()} vs {cs[fm].sum()}) | other 52: {D[-1][2]:+d} ({co[~fm].sum()} vs {cs[~fm].sum()})")
D = np.array(D); print(f"mean (range): all 60: {D[:,0].mean():+.2f} ({D[:,0].min():+d} to {D[:,0].max():+d}) | fearful: {D[:,1].mean():+.2f} ({D[:,1].min():+d} to {D[:,1].max():+d}) | other 52: {D[:,2].mean():+.2f} ({D[:,2].min():+d} to {D[:,2].max():+d})")

for name, key in [("BASELINE", ("baseline", "-")), ("ORDERED BiLSTM seed 0", ("ordered", 0)), ("SHUFFLED BiLSTM seed 0", ("shuffled", 0))]:
    print(f"\nconfusion matrix, {name} (rows = true, cols = predicted):")
    print(pd.DataFrame(confusion_matrix(y, R[key][2], labels=range(8)), index=[f"T:{c}" for c in CLASSES], columns=[c[:5] for c in CLASSES]).to_string())
