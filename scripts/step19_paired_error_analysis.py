"""Paired error analysis from saved out-of-fold predictions (300-epoch selection window). No training.
Models: ordered BiLSTM, shuffled BiLSTM, mean-feature MLP (all window w300)."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
root = sys.argv[1]; out = f"{root}/error_analysis"
C = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
MODELS = {"ordered": ("cv_bilstm_ext300_oof_test_predictions_long.csv", "bilstm_ordered_w300"),
          "shuffled": ("cv_bilstm_ext300_oof_test_predictions_long.csv", "bilstm_shuffled_w300"),
          "mlp": ("cv_mlp_ext300_oof_test_predictions_long.csv", "mlp_mean_w300")}
KEY = ["fold", "actor", "filename", "seed"]
D = {}
for k, (f, m) in MODELS.items():
    d = pd.read_csv(f"{root}/{f}"); d = d[d.model == m][KEY + ["true_label", "pred_label"]].copy()
    d["correct"] = d.true_label == d.pred_label; D[k] = d.set_index(KEY).sort_index()
md = []
def emit(s=""): print(s); md.append(s)
def table(df, fmt="{:.3f}"):
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    emit("| " + " | ".join(cols) + " |"); emit("|" + "---|" * len(cols))
    for i, r in df.iterrows(): emit("| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]) + " |")
    emit()

emit("## Matching and integrity")
for k, d in D.items():
    per = d.reset_index().groupby("seed").filename.agg(["count", "nunique"])
    emit(f"- {k}: {len(d)} rows; per seed clips = {per['count'].tolist()}, unique = {per['nunique'].tolist()}")
idx = [set(d.index) for d in D.values()]
emit(f"- identical (fold, actor, filename, seed) keys across all three models: {idx[0] == idx[1] == idx[2]} ({len(idx[0])} keys = 360 clips x 3 seeds)")
tl = pd.concat([d.true_label for d in D.values()], axis=1); emit(f"- true labels agree across models: {bool((tl.nunique(axis=1) == 1).all())}")
emit("- seeds treated as repeated predictions on the same 360 clips; all counts below are computed per actor and seed, then averaged over seeds within actor.")

def paired(a, b):
    A, B = D[a], D[b]; J = A[["correct"]].join(B[["correct"]], lsuffix="_a", rsuffix="_b")
    J["cat"] = np.select([J.correct_a & J.correct_b, J.correct_a & ~J.correct_b, ~J.correct_a & J.correct_b], ["both", "only_a", "only_b"], "neither")
    return J
emit("\n## Paired correctness counts (mean over 3 seeds, 60 clips per actor)")
PAIRS = [("ordered", "mlp", "ordered BiLSTM vs mean-feature MLP"), ("ordered", "shuffled", "ordered vs shuffled BiLSTM")]
accfile = pd.read_csv(f"{root}/cv_metrics_all_models.csv"); modelname = {"ordered": "bilstm_ordered_w300", "shuffled": "bilstm_shuffled_w300", "mlp": "mlp_mean_w300"}
J_all = {}
for a, b, title in PAIRS:
    J = paired(a, b); J_all[(a, b)] = J
    cnt = J.reset_index().groupby(["actor", "seed", "cat"]).size().unstack(fill_value=0)[["both", "only_a", "only_b", "neither"]]
    assert (cnt.sum(1) == 60).all()
    emit(f"\n### {title}  (A = {a}, B = {b})")
    mean = cnt.groupby("actor").mean(); mean.loc["all"] = mean.mean()
    mean.columns = ["both correct", f"only {a}", f"only {b}", "both wrong"]; mean.index.name = "actor"
    mean["net (A-B) clips"] = mean[f"only {a}"] - mean[f"only {b}"]; mean["net / 60 = acc diff"] = mean["net (A-B) clips"] / 60
    mm = mean.copy(); mm["net / 60 = acc diff"] = mm["net / 60 = acc diff"].map("{:+.3f}".format)
    for c in mm.columns[:-1]: mm[c] = mm[c].map("{:.2f}".format)
    table(mm)
    # identity checks: per actor-seed, (only_a - only_b)/60 == acc_a - acc_b ; and actor mean vs previously reported accuracy differences
    ok_seed = True; ok_actor = True
    for (ac, s), r in cnt.iterrows():
        accA = accfile[(accfile.actor == ac) & (accfile.model == modelname[a]) & (accfile.seed == s)].acc.iloc[0]; accB = accfile[(accfile.actor == ac) & (accfile.model == modelname[b]) & (accfile.seed == s)].acc.iloc[0]
        ok_seed &= bool(np.isclose((r.only_a - r.only_b) / 60, accA - accB, atol=1e-12))
    for ac in range(1, 7):
        dA = accfile[(accfile.actor == ac) & (accfile.model == modelname[a])].acc.mean(); dB = accfile[(accfile.actor == ac) & (accfile.model == modelname[b])].acc.mean()
        ok_actor &= bool(np.isclose(mean.loc[ac, "net / 60 = acc diff"], dA - dB, atol=1e-12))
    emit(f"- identity check: (only A − only B)/60 equals the accuracy difference for all 18 actor-seed pairs: {ok_seed}; for the six actor means (vs cv_metrics_all_models.csv): {ok_actor}")
    mean.to_csv(f"{out}/paired_counts_{a}_vs_{b}.csv")
    cons = J.reset_index().groupby(["actor", "filename"]).cat.agg(lambda x: tuple(sorted(x)))
emit()

# per-class F1 within actor and seed, then averaged over seeds
rows = []
for k, d in D.items():
    for (ac, s), g in d.reset_index().groupby(["actor", "seed"]):
        f = f1_score(g.true_label, g.pred_label, labels=C, average=None, zero_division=0)
        for c, v in zip(C, f): rows.append(dict(model=k, actor=ac, seed=s, cls=c, f1=v))
F1 = pd.DataFrame(rows); F1.to_csv(f"{out}/per_class_f1_by_actor_seed.csv", index=False)
M = F1.groupby(["model", "actor", "cls"]).f1.mean().unstack("cls")[C]
macro_chk = M.mean(1)                                                                 # mean of per-class F1 = macro-F1
prev = accfile[accfile.model.isin(modelname.values())].groupby(["model", "actor"]).f1.mean()
okm = all(np.isclose(macro_chk[(k, a)], prev[(modelname[k], a)], atol=1e-12) for k in D for a in range(1, 7))
emit("## Per-class F1 (computed within actor and seed, then averaged over 3 seeds)")
emit(f"- check: mean of the 8 per-class F1 equals the previously reported macro-F1 for every model and actor: {okm}")
def f1_table(ac):
    T = pd.DataFrame({"ordered": M.loc[("ordered", ac)], "shuffled": M.loc[("shuffled", ac)], "MLP": M.loc[("mlp", ac)]})
    T["ord-MLP"] = T.ordered - T.MLP; T["ord-shuf"] = T.ordered - T.shuffled; T.loc["macro-F1"] = T.mean(); T.index.name = "class"; return T
# confusions: off-diagonal true->pred averaged per seed
def top_conf(k, ac, n=4):
    g = D[k].reset_index(); g = g[g.actor == ac]
    cm = confusion_matrix(g.true_label, g.pred_label, labels=C) / 3.0                  # per-seed average
    off = [(cm[i, j], C[i], C[j]) for i in range(8) for j in range(8) if i != j and cm[i, j] > 0]
    off.sort(reverse=True); return ", ".join(f"{t[:4]}→{p[:4]} {v:.1f}" for v, t, p in off[:n])
order_actors = [3, 4, 1, 2, 5, 6]
for ac in order_actors:
    emit(f"\n### Actor {ac:02d}" + ("  (examined first)" if ac in (3, 4) else ""))
    table(f1_table(ac))
    emit("main true→predicted confusions (average clips per seed; 8 clips per class, except neutral which has 4):")
    for k in ["ordered", "shuffled", "mlp"]: emit(f"- {k}: {top_conf(k, ac)}")
    # correct-per-class counts too
emit("\n## Per-class F1 difference across all six actors")
Dm = {}
for nm, a, b in [("ordered − MLP", "ordered", "mlp"), ("ordered − shuffled", "ordered", "shuffled")]:
    X = pd.DataFrame({ac: M.loc[(a, ac)] - M.loc[(b, ac)] for ac in range(1, 7)}).T
    S = pd.DataFrame({"mean over actors": X.mean(), "actors positive": (X > 1e-12).sum(), "actors negative": (X < -1e-12).sum()}); S.index.name = "class"
    S2 = S.copy(); S2["mean over actors"] = S2["mean over actors"].map("{:+.3f}".format)
    S2["actors positive"] = S2["actors positive"].astype(int).astype(str); S2["actors negative"] = S2["actors negative"].astype(int).astype(str)
    emit(f"\n{nm}:"); table(S2)
    X.to_csv(f"{out}/per_class_f1_diff_{a}_vs_{b}.csv")

# clips where one model is right and the other wrong in ALL THREE seeds
emit("\n## Clips with a consistent difference across all three seeds")
rowsout = []
for a, b, title in PAIRS:
    J = J_all[(a, b)].reset_index(); Pd = {k: D[k].reset_index() for k in (a, b)}
    g = J.groupby(["actor", "filename"]).agg(n_a=("correct_a", "sum"), n_b=("correct_b", "sum"))
    onlyA = g[(g.n_a == 3) & (g.n_b == 0)]; onlyB = g[(g.n_a == 0) & (g.n_b == 3)]
    emit(f"\n### {title}: {a} right & {b} wrong in all 3 seeds = {len(onlyA)} clips; {b} right & {a} wrong in all 3 seeds = {len(onlyB)} clips")
    for lab, sub, wrongm in [(f"{a} correct, {b} wrong", onlyA, b), (f"{b} correct, {a} wrong", onlyB, a)]:
        emit(f"\n**{lab}** ({len(sub)} clips)")
        if len(sub):
            emit("| actor | filename | true | wrong model predicted (3 seeds) |"); emit("|---|---|---|---|")
            for (ac, fn), r in sub.iterrows():
                pr = Pd[wrongm][(Pd[wrongm].filename == fn)].sort_values("seed").pred_label.tolist(); tr = Pd[wrongm][Pd[wrongm].filename == fn].true_label.iloc[0]
                emit(f"| {ac:02d} | {fn} | {tr} | {', '.join(pr)} |"); rowsout.append(dict(comparison=f"{a}_vs_{b}", direction=lab, actor=ac, filename=fn, true_label=tr, wrong_preds="|".join(pr)))
    by = pd.DataFrame({f"{a}-only": onlyA.groupby("actor").size(), f"{b}-only": onlyB.groupby("actor").size()}).reindex(range(1, 7)).fillna(0).astype(int); by.index.name = "actor"
    emit("\nper actor:"); table(by)
pd.DataFrame(rowsout).to_csv(f"{out}/consistent_disagreement_clips.csv", index=False)
open(f"{out}/tables.md", "w").write("\n".join(md))
