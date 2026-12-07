"""Report extended-budget (300-epoch) mean-feature MLP vs original MLP, LR, shuffled BiLSTM."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score
root = sys.argv[1]; CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
sm = pd.read_csv(f"{root}/split_manifest.csv").set_index("filename")
P = pd.concat([pd.read_csv(f"{root}/cv_mlp_ext300/fold{f}/predictions_long.csv") for f in range(1, 7)], ignore_index=True)
P.to_csv(f"{root}/cv_mlp_ext300_oof_test_predictions_long.csv", index=False)
M = pd.concat([pd.read_csv(f"{root}/cv_mlp_ext300/fold{f}/fit_meta.csv") for f in range(1, 7)], ignore_index=True)
M.to_csv(f"{root}/cv_mlp_ext300_selected_epochs.csv", index=False)
C = pd.concat([pd.read_csv(f"{root}/cv_mlp_ext300/fold{f}/curves.csv") for f in range(1, 7)], ignore_index=True); C.to_csv(f"{root}/cv_mlp_ext300_curves.csv", index=False)

print("== integrity ==")
print("predictions:", len(P), "(expect 360 clips x 3 seeds x 2 windows = 2160) | unique clips", P.filename.nunique(), "| curves rows", len(C), "(expect 6 folds x 3 seeds x 300 = 5400)",
      "| labels match manifest:", bool((P.true_label.to_numpy() == sm.loc[P.filename, "emotion"].to_numpy()).all()), "| fold == actor:", bool((P.fold == P.actor).all()))
print("\n== window 1-50 reproduces the ORIGINAL 50-epoch MLP? ==")
print("selected epoch identical:", int(M.w50_epoch_matches.sum()), "/ 18 | max |val-loss diff|:", f"{M.w50_val_loss_absdiff.max():.1e}",
      "| test label agreement:", int(M.w50_label_agree.sum()), "/", 18 * 60, "| max |prob diff|:", f"{M.w50_max_prob_diff.max():.1e}")
print("\n== selected epochs ==")
print(M[["fold", "seed", "epoch_w50", "val_loss_w50", "epoch_w300", "val_loss_w300"]].round(4).to_string(index=False))
print(f"runs selecting epoch 300: {int((M.epoch_w300 == 300).sum())}/18 | within 10 epochs of the limit (>=290): {int((M.epoch_w300 >= 290).sum())}/18 | "
      f"selected epoch median {int(M.epoch_w300.median())}, range {int(M.epoch_w300.min())}-{int(M.epoch_w300.max())}")
print(f"val loss: window 50 mean {M.val_loss_w50.mean():.3f} -> window 300 mean {M.val_loss_w300.mean():.3f} (ln 8 = {np.log(8):.3f})")
print("final-epoch train loss (mean over 18 runs):", round(float(C[C.epoch == 300].train_loss.mean()), 3), "| val loss at epoch 300 (mean):", round(float(C[C.epoch == 300].val_loss.mean()), 3))

R = pd.read_csv(f"{root}/cv_metrics_with_mlp.csv")                                   # LR, MLP(50), BiLSTMs
mr = []
for (a, m, s), d in P.groupby(["actor", "model", "seed"]):
    ok = d.pred_label == d.true_label
    mr.append(dict(actor=a, model=m, seed=s, f1=f1_score(d.true_label, d.pred_label, average="macro", labels=CLASSES), acc=ok.mean(), correct=int(ok.sum())))
mr = pd.DataFrame(mr); R2 = pd.concat([R, mr], ignore_index=True); R2.to_csv(f"{root}/cv_metrics_with_mlp_ext300.csv", index=False)
# sanity: window-50 metrics here equal the original MLP metrics
w50 = mr[mr.model == "mlp_mean_w50"].set_index(["actor", "seed"]).f1; o = R[R.model == "mlp_mean"].set_index(["actor", "seed"]).f1
print("\nwindow-50 macro-F1 equals original MLP macro-F1 for all 18 actor-seeds:", bool(np.allclose(w50.sort_index().to_numpy(), o.sort_index().to_numpy(), atol=1e-12)))

MODELS = [("LR (mean)", "baseline"), ("MLP orig (50 ep)", "mlp_mean"), ("MLP extended (300 ep)", "mlp_mean_w300"), ("shuffled BiLSTM", "shuffled")]
def tab(metric): return pd.DataFrame({l: [R2[(R2.actor == a) & (R2.model == m)][metric].mean() for a in range(1, 7)] for l, m in MODELS}, index=pd.Index(range(1, 7), name="actor"))
def diff(metric, a, b):
    return np.array([(R2[(R2.actor == ac) & (R2.model == a)].sort_values("seed")[metric].to_numpy() - R2[(R2.actor == ac) & (R2.model == b)].sort_values("seed")[metric].to_numpy()).mean() for ac in range(1, 7)])
for metric, title in [("f1", "PRIMARY: macro-F1"), ("acc", "SECONDARY: accuracy")]:
    T = tab(metric); print(f"\n== {title} by test actor (mean over seeds; LR is a single fit) ==")
    T2 = T.copy(); T2["ext - orig MLP"] = T["MLP extended (300 ep)"] - T["MLP orig (50 ep)"]; print(T2.round(3).to_string()); print("mean over actors:", T.mean().round(3).to_dict())
    for nm, a, b in [("extended MLP - original MLP", "mlp_mean_w300", "mlp_mean"), ("extended MLP - LR", "mlp_mean_w300", "baseline"),
                     ("shuffled BiLSTM - extended MLP", "shuffled", "mlp_mean_w300"), ("ordered BiLSTM - extended MLP", "ordered", "mlp_mean_w300")]:
        d = diff(metric, a, b)
        print(f"  {nm:<32} per-actor {[round(float(x), 3) for x in d]} | mean {d.mean():+.4f} | range {d.min():+.4f} to {d.max():+.4f} | pos {(d>1e-12).sum()} zero {(np.abs(d)<=1e-12).sum()} neg {(d<-1e-12).sum()}")
    sd = [R2[(R2.model == "mlp_mean_w300") & (R2.seed == s)][metric].mean() for s in range(3)]; print("  extended MLP mean-over-actors by seed:", [round(float(x), 3) for x in sd])
