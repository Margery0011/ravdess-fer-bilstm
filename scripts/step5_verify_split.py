"""Verify outputs/split_manifest.csv against X_all.npy and the expected 240/60/60 design."""
import sys, numpy as np, pandas as pd
root = sys.argv[1]
sm = pd.read_csv(f"{root}/split_manifest.csv"); X = np.load(f"{root}/X_all.npy"); ma = pd.read_csv(f"{root}/manifest_all.csv")
print("columns:", sm.columns.tolist())
print("rows:", len(sm), "| X rows:", len(X))
print("every array row exactly once:", sorted(sm.row.tolist()) == list(range(len(X))))
print("row -> filename agrees with manifest_all:", bool((sm.set_index("row").filename == ma.set_index("row").filename).all()))
print("duplicate filenames:", int(sm.filename.duplicated().sum()))
ap = sm.groupby("actor").split.nunique()
print("actors with >1 split:", ap[ap > 1].index.tolist(), "| actor->split:", sm.groupby("actor").split.first().to_dict())
exp = {"train": [1, 2, 3, 4], "val": [5], "test": [6]}
print("matches intended assignment:", all(sorted(sm.loc[sm.split == s, "actor"].unique()) == a for s, a in exp.items()))
print("split sizes:", sm.split.value_counts().reindex(["train", "val", "test"]).to_dict(), "(expected 240/60/60)")
order = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
ct = pd.crosstab(sm.emotion, sm.split)[["train", "val", "test"]].reindex(order); ct["total"] = ct.sum(1)
ct.loc["ALL"] = ct.sum()
print(ct.to_string())
e = {"train": [16] + [32] * 7, "val": [4] + [8] * 7, "test": [4] + [8] * 7}
print("per-class counts match expected (neutral 16/4/4, others 32/8/8):", all(ct.loc[order, s].tolist() == e[s] for s in e))
