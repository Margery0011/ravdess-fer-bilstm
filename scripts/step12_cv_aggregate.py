"""Aggregate out-of-fold test predictions (folds 1-5 fresh, fold 6 = frozen original results) and report per the frozen plan."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score
root = sys.argv[1]
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
sm = pd.read_csv(f"{root}/split_manifest.csv").set_index("filename")
fresh = [pd.read_csv(f"{root}/cv/fold{f}/predictions_long.csv") for f in range(1, 6)]
f6 = pd.read_csv(f"{root}/final_test_predictions_long.csv")                      # frozen fold-6 results, not retrained
f6["seed"] = f6.seed.replace("-", np.nan).astype(float); f6["fold"] = 6; f6["actor"] = 6; f6["row"] = f6.filename.map(sm.row)
A = pd.concat(fresh + [f6[fresh[0].columns]], ignore_index=True)
A.to_csv(f"{root}/cv_oof_test_predictions_long.csv", index=False)

# ---- integrity ----
print("== integrity ==")
print("total rows:", len(A), "(expect 360 x 7 = 2520) | unique clips:", A.filename.nunique())
A["key"] = A.model + "_" + A.seed.fillna(-1).astype(int).astype(str)
cnt = A.groupby("filename").key.agg(["count", "nunique"]); exp = {"baseline_-1", *[f"{m}_{s}" for m in ["ordered", "shuffled"] for s in range(3)]}
print("every clip has exactly 7 predictions, all distinct:", bool((cnt["count"] == 7).all() and (cnt["nunique"] == 7).all()),
      "| each has the expected 7 model/seed keys:", bool(A.groupby("filename").key.apply(lambda k: set(k) == exp).all()))
print("each clip tested in exactly one fold, and fold matches actor's test fold:", bool((A.groupby("filename").fold.nunique() == 1).all() and (A.fold == A.actor).all()))
print("actor of clip == actor in manifest:", bool((A.actor.to_numpy() == sm.loc[A.filename, "actor"].to_numpy()).all()))
print("true labels agree with manifest:", bool((A.true_label.to_numpy() == sm.loc[A.filename, "emotion"].to_numpy()).all()))
fm = pd.concat([pd.read_csv(f"{root}/cv/fold{f}/fit_meta.csv") for f in range(1, 6)]); print("baseline converged in folds 1-5:", fm[fm.model == "baseline"].converged.tolist())
g6 = A[A.fold == 6]; cor = lambda m, s: int((g6[(g6.model == m) & (g6.seed.fillna(-1) == s)].pipe(lambda d: d.pred_label == d.true_label)).sum())
got = (cor("baseline", -1), [cor("ordered", s) for s in range(3)], [cor("shuffled", s) for s in range(3)])
print("fold 6 counts vs original (26; ordered 37/35/36; shuffled 40/31/30):", got, "-> reproduced:", got == (26, [37, 35, 36], [40, 31, 30]))

# ---- metrics per (actor, model, seed) ----
R = []
for (a, m, s), d in A.groupby(["actor", "model", A.seed.fillna(-1)]):
    ok = d.pred_label == d.true_label; fr = d.true_label == "fearful"
    R.append(dict(actor=a, model=m, seed=int(s), f1=f1_score(d.true_label, d.pred_label, average="macro", labels=CLASSES),
                  acc=ok.mean(), correct=int(ok.sum()), fear=int(ok[fr].sum()), n_fear=int(fr.sum())))
R = pd.DataFrame(R); R.to_csv(f"{root}/cv_metrics_by_actor_model_seed.csv", index=False)

def table(metric, title, fmt="{:.3f}"):
    rows = []
    for a in range(1, 7):
        r = R[R.actor == a]; b = r[r.model == "baseline"][metric].iloc[0]
        o = r[r.model == "ordered"].sort_values("seed")[metric].to_numpy(); s = r[r.model == "shuffled"].sort_values("seed")[metric].to_numpy()
        rows.append(dict(actor=a, baseline=b, ordered=o.mean(), shuffled=s.mean(), diff=(o - s).mean(), d0=o[0] - s[0], d1=o[1] - s[1], d2=o[2] - s[2]))
    T = pd.DataFrame(rows); d = T["diff"].to_numpy()                                    # differences kept unrounded
    print(f"\n== {title} ==")
    print(T.assign(**{c: T[c].map(fmt.format) for c in T.columns if c != "actor"}).rename(columns={"diff": "ord-shuf (mean over seeds)", "d0": "seed0", "d1": "seed1", "d2": "seed2"}).to_string(index=False))
    pos, zero, neg = int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())
    print(f"six actor differences: {[round(x, 4) for x in d]}")
    print(f"mean {d.mean():+.4f} | range {d.min():+.4f} to {d.max():+.4f} | positive {pos}, zero {zero}, negative {neg}")
    print(f"column means over actors: baseline {T.baseline.mean():.3f} | ordered {T.ordered.mean():.3f} | shuffled {T.shuffled.mean():.3f}")
    seedlevel = np.array([T[c] for c in ["d0", "d1", "d2"]]).ravel(); print(f"all 18 actor-seed differences: positive {int((seedlevel>1e-12).sum())}, negative {int((seedlevel<-1e-12).sum())}, zero {int((np.abs(seedlevel)<=1e-12).sum())}")
    return T
table("f1", "PRIMARY: macro-F1 by test actor")
table("acc", "SECONDARY: accuracy by test actor")
print("\n== EXPLORATORY: fearful clips correct (of 8) by test actor ==")
rows = []
for a in range(1, 7):
    r = R[R.actor == a]; o = r[r.model == "ordered"].sort_values("seed").fear.to_numpy(); s = r[r.model == "shuffled"].sort_values("seed").fear.to_numpy()
    rows.append(dict(actor=a, baseline=int(r[r.model == "baseline"].fear.iloc[0]), ordered_mean=o.mean(), shuffled_mean=s.mean(), diff=(o - s).mean(), per_seed_diff=(o - s).tolist()))
Tf = pd.DataFrame(rows); print(Tf.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
d = Tf["diff"].to_numpy(); print(f"mean diff {d.mean():+.2f} clips | range {d.min():+.2f} to {d.max():+.2f} | positive {(d>0).sum()}, zero {(d==0).sum()}, negative {(d<0).sum()} | mean recall ordered {Tf.ordered_mean.mean()/8:.3f} shuffled {Tf.shuffled_mean.mean()/8:.3f} baseline {Tf.baseline.mean()/8:.3f}")
