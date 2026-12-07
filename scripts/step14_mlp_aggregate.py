"""Side-by-side per-actor comparison: LR (mean features), MLP (mean features), shuffled BiLSTM, ordered BiLSTM."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score
root = sys.argv[1]; CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
sm = pd.read_csv(f"{root}/split_manifest.csv").set_index("filename")
P = pd.concat([pd.read_csv(f"{root}/cv_mlp/fold{f}/predictions_long.csv") for f in range(1, 7)], ignore_index=True)
P.to_csv(f"{root}/cv_mlp_oof_test_predictions_long.csv", index=False)
print("== integrity ==")
print("rows", len(P), "(expect 360 x 3 = 1080) | unique clips", P.filename.nunique(), "| each clip has 3 predictions (seeds 0,1,2):",
      bool((P.groupby("filename").seed.apply(lambda s: sorted(s) == [0, 1, 2])).all()),
      "| fold == actor:", bool((P.fold == P.actor).all()), "| labels match manifest:", bool((P.true_label.to_numpy() == sm.loc[P.filename, "emotion"].to_numpy()).all()))
meta = pd.concat([pd.read_csv(f"{root}/cv_mlp/fold{f}/fit_meta.csv") for f in range(1, 7)])
print("MLP best epochs (fold, seed): ", {(int(r.fold), int(r.seed)): int(r.best_epoch) for r in meta.itertuples()})
print(f"MLP checkpoints chosen at the 50-epoch limit: {int((meta.best_epoch == 50).sum())}/18 | val loss range {meta.val_loss.min():.3f}-{meta.val_loss.max():.3f} (uniform-guess loss = ln 8 = {np.log(8):.3f})")
R = pd.read_csv(f"{root}/cv_metrics_by_actor_model_seed.csv")
mr = []
for (a, s), d in P.groupby(["actor", "seed"]):
    ok = d.pred_label == d.true_label
    mr.append(dict(actor=a, model="mlp_mean", seed=s, f1=f1_score(d.true_label, d.pred_label, average="macro", labels=CLASSES), acc=ok.mean(), correct=int(ok.sum()),
                   fear=int(ok[d.true_label == "fearful"].sum()), n_fear=8))
R = pd.concat([R, pd.DataFrame(mr)], ignore_index=True); R.to_csv(f"{root}/cv_metrics_with_mlp.csv", index=False)
MODELS = [("LR (mean)", "baseline"), ("MLP (mean)", "mlp_mean"), ("shuffled BiLSTM", "shuffled"), ("ordered BiLSTM", "ordered")]
def per_actor(metric):
    T = pd.DataFrame({lab: [R[(R.actor == a) & (R.model == m)][metric].mean() for a in range(1, 7)] for lab, m in MODELS}, index=range(1, 7)); T.index.name = "actor"
    return T
def contrast(metric, name, a, b):                                   # mean over seeds of paired (a - b), unrounded
    d = []
    for ac in range(1, 7):
        ra = R[(R.actor == ac) & (R.model == a)].sort_values("seed")[metric].to_numpy(); rb = R[(R.actor == ac) & (R.model == b)].sort_values("seed")[metric].to_numpy()
        d.append((ra - rb).mean())                                   # baseline has one row: broadcasts over seeds
    d = np.array(d); return name, d
for metric, title in [("f1", "PRIMARY: macro-F1"), ("acc", "SECONDARY: accuracy")]:
    T = per_actor(metric); print(f"\n== {title} by test actor (mean over 3 seeds for MLP/BiLSTMs; LR has one fit) ==")
    print(T.round(3).to_string()); print("mean over actors:", T.mean().round(3).to_dict())
    print("seed range of mean-over-actors (min-max across seeds 0/1/2):", {lab: f"{min(R[R.model==m].groupby('seed')[metric].mean() if m!='baseline' else [T[lab].mean()]):.3f}-{max(R[R.model==m].groupby('seed')[metric].mean() if m!='baseline' else [T[lab].mean()]):.3f}" for lab, m in MODELS})
    print("paired contrasts across the six actors (positive favors the first model):")
    for nm, a, b in [("MLP - LR", "mlp_mean", "baseline"), ("ordered BiLSTM - MLP", "ordered", "mlp_mean"), ("shuffled BiLSTM - MLP", "shuffled", "mlp_mean"),
                     ("ordered - shuffled (existing)", "ordered", "shuffled"), ("ordered BiLSTM - LR (existing)", "ordered", "baseline")]:
        _, d = contrast(metric, nm, a, b)
        print(f"  {nm:<32} per-actor {[round(float(x), 3) for x in d]} | mean {d.mean():+.4f} | range {d.min():+.4f} to {d.max():+.4f} | pos {(d>1e-12).sum()} zero {(np.abs(d)<=1e-12).sum()} neg {(d<-1e-12).sum()}")
