"""Report 300-epoch BiLSTM experiment: reproduction checks, selected epochs, per-actor comparison with MLP and original 50-epoch order difference."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score
root = sys.argv[1]; CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
sm = pd.read_csv(f"{root}/split_manifest.csv").set_index("filename")
d = lambda name: pd.concat([pd.read_csv(f"{root}/cv_bilstm_ext300/fold{f}/{name}.csv") for f in range(1, 7)], ignore_index=True)
P, M, C = d("predictions_long"), d("fit_meta"), d("curves")
P.to_csv(f"{root}/cv_bilstm_ext300_oof_test_predictions_long.csv", index=False); M.to_csv(f"{root}/cv_bilstm_ext300_selected_epochs.csv", index=False); C.to_csv(f"{root}/cv_bilstm_ext300_curves.csv", index=False)

print("== integrity ==")
print("fits:", len(M), "(expect 36) | prediction rows:", len(P), "(expect 360 x 2 variants x 3 seeds x 2 windows = 4320) | unique clips", P.filename.nunique(), "| curve rows", len(C), "(expect 10800)",
      "| labels match manifest:", bool((P.true_label.to_numpy() == sm.loc[P.filename, "emotion"].to_numpy()).all()), "| fold == actor:", bool((P.fold == P.actor).all()))
print("each clip has 12 predictions (2 variants x 3 seeds x 2 windows):", bool((P.groupby("filename").size() == 12).all()))
print("\n== window 1-50 vs ORIGINAL 50-epoch run (all 36 fits) ==")
print("selected epoch identical:", int(M.epoch_matches.sum()), "/ 36 | max |val-loss diff|:", f"{M.val_loss_absdiff.max():.1e}", "| max |weight diff| vs original checkpoint:", f"{M.weight_maxabsdiff.max():.1e}",
      "| test labels identical:", int(M.label_agree.sum()), "/", 36 * 60, "| max |prob diff| vs original CSV (5-decimal rounding):", f"{M.max_prob_diff_vs_orig_csv.max():.1e}")
bad = M[(~M.epoch_matches) | (M.label_agree < 60) | (M.weight_maxabsdiff > 1e-6)]
print("DISCREPANCIES:", "none" if bad.empty else bad[["fold", "variant", "seed", "epoch_w50", "orig_epoch", "label_agree", "weight_maxabsdiff"]].to_string(index=False))

print("\n== selected epochs ==")
print(M[["fold", "variant", "seed", "epoch_w50", "epoch_w300", "val_loss_w50", "val_loss_w300"]].round(4).to_string(index=False))
for v in ["ordered", "shuffled", None]:
    m = M if v is None else M[M.variant == v]; nm = "all 36" if v is None else v
    print(f"{nm:>9}: epoch 300 selected {int((m.epoch_w300 == 300).sum())}/{len(m)} | >=290 {int((m.epoch_w300 >= 290).sum())} | window-300 epoch == window-50 epoch (best already within first 50) {int((m.epoch_w300 == m.epoch_w50).sum())} | "
          f"median {int(m.epoch_w300.median())}, range {int(m.epoch_w300.min())}-{int(m.epoch_w300.max())} | val loss w50 {m.val_loss_w50.mean():.3f} -> w300 {m.val_loss_w300.mean():.3f}")
e = C[C.epoch == 300]; print("epoch-300 train loss mean:", round(float(e.train_loss.mean()), 3), "| val loss mean:", round(float(e.val_loss.mean()), 3), "(ln 8 = 2.079)")

mr = []
for (a, m, s), g in P.groupby(["actor", "model", "seed"]):
    ok = g.pred_label == g.true_label
    mr.append(dict(actor=a, model=m, seed=s, f1=f1_score(g.true_label, g.pred_label, average="macro", labels=CLASSES), acc=ok.mean(), correct=int(ok.sum())))
mr = pd.DataFrame(mr); R0 = pd.read_csv(f"{root}/cv_metrics_with_mlp_ext300.csv")
R = pd.concat([R0, mr], ignore_index=True); R.to_csv(f"{root}/cv_metrics_all_models.csv", index=False)
print("\nwindow-50 metrics here equal the original BiLSTM metrics (18 actor-seeds x 2 variants):",
      all(np.allclose(mr[mr.model == f"bilstm_{v}_w50"].sort_values(["actor", "seed"]).f1.to_numpy(), R0[R0.model == v].sort_values(["actor", "seed"]).f1.to_numpy(), atol=1e-12) for v in ["ordered", "shuffled"]))

def per_seed(metric, model): return {a: R[(R.actor == a) & (R.model == model)].sort_values("seed")[metric].to_numpy() for a in range(1, 7)}
for metric, title in [("f1", "PRIMARY: macro-F1"), ("acc", "SECONDARY: accuracy")]:
    mlp, so, ss, oo, os_ = per_seed(metric, "mlp_mean_w300"), per_seed(metric, "bilstm_ordered_w300"), per_seed(metric, "bilstm_shuffled_w300"), per_seed(metric, "ordered"), per_seed(metric, "shuffled")
    T = pd.DataFrame({"MLP ext": [mlp[a].mean() for a in range(1, 7)], "shuffled ext": [ss[a].mean() for a in range(1, 7)], "ordered ext": [so[a].mean() for a in range(1, 7)],
                      "ext ord-shuf": [(so[a] - ss[a]).mean() for a in range(1, 7)], "orig50 ord-shuf": [(oo[a] - os_[a]).mean() for a in range(1, 7)]}, index=pd.Index(range(1, 7), name="actor"))
    print(f"\n== {title} by test actor (mean over seeds) ==\n{T.round(3).to_string()}")
    print("mean over actors:", T.mean().round(3).to_dict())
    for col in ["ext ord-shuf", "orig50 ord-shuf"]:
        x = T[col].to_numpy(); print(f"  {col:<16} mean {x.mean():+.4f} | range {x.min():+.4f} to {x.max():+.4f} | pos {(x>1e-12).sum()} zero {(np.abs(x)<=1e-12).sum()} neg {(x<-1e-12).sum()}")
    for nm, A, B in [("shuffled ext - MLP ext", ss, mlp), ("ordered ext - MLP ext", so, mlp), ("shuffled ext - shuffled orig50", ss, os_), ("ordered ext - ordered orig50", so, oo)]:
        x = np.array([(A[a] - B[a]).mean() for a in range(1, 7)]); print(f"  {nm:<31} per-actor {[round(float(v), 3) for v in x]} | mean {x.mean():+.4f} | range {x.min():+.4f} to {x.max():+.4f} | pos {(x>1e-12).sum()} neg {(x<-1e-12).sum()}")
    sd = np.array([[(so[a][s] - ss[a][s]) for s in range(3)] for a in range(1, 7)]); print("  ext ord-shuf by seed (mean over actors):", sd.mean(0).round(4).tolist(), "| 18 actor-seed diffs: pos", int((sd > 1e-12).sum()), "neg", int((sd < -1e-12).sum()))
