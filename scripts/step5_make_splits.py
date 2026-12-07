"""Milestone 3 (final): labels y and actor-level train/val/test split. No training."""
import sys, numpy as np, pandas as pd
root = sys.argv[1]
SPLIT_OF_ACTOR = {1: "train", 2: "train", 3: "train", 4: "train", 5: "val", 6: "test"}   # each actor in ONE split
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]  # RAVDESS ids 1..8 -> y 0..7

X = np.load(f"{root}/X_all.npy"); M = np.load(f"{root}/mask_all.npy")
man = pd.read_csv(f"{root}/manifest_all.csv")
assert len(man) == len(X) and (man.row.to_numpy() == np.arange(len(man))).all()
man["y"] = man.emotion_id - 1                                  # 0..7, from filename field 3
assert [CLASSES[i] for i in man.y] == man.emotion.tolist()     # label names agree with the filename decode
man["split"] = man.actor.map(SPLIT_OF_ACTOR)
man[["row", "filename", "actor", "emotion_id", "emotion", "y", "intensity", "statement", "repetition", "split"]].to_csv(
    f"{root}/split_manifest.csv", index=False)
y = man.y.to_numpy(); sp = man.split.to_numpy()
np.savez(f"{root}/dataset_actor_split.npz", X=X, y=y, mask=M, actor=man.actor.to_numpy(), split=sp, classes=np.array(CLASSES))

print("X", X.shape, "| y", y.shape, y.dtype, "| classes:", dict(enumerate(CLASSES)))
print("\nactors per split:", {s: sorted(man.loc[man.split == s, "actor"].unique().tolist()) for s in ["train", "val", "test"]})
sets = {s: set(man.loc[man.split == s, "actor"]) for s in ["train", "val", "test"]}
print("actor overlap between splits:", [(a, b, sets[a] & sets[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]])
assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
print("\nvideos per split:", man.split.value_counts().reindex(["train", "val", "test"]).to_dict())
ct = pd.crosstab(man.emotion, man.split)[["train", "val", "test"]].reindex(CLASSES); ct["total"] = ct.sum(1)
print("\nclass counts per split:\n" + ct.to_string())
print("\nclass share (%) per split:\n" + (100 * ct[["train", "val", "test"]] / ct[["train", "val", "test"]].sum()).round(1).to_string())
print("\nmajority-class baseline accuracy (always 'predict most common train class'):",
      {s: round(float((y[sp == s] == np.bincount(y[sp == "train"]).argmax()).mean()), 3) for s in ["val", "test"]},
      "| chance 1/8 = 0.125")
print("statement/repetition mix is balanced per split:", man.groupby("split")[["statement", "repetition"]].agg(lambda c: c.value_counts().to_dict()).to_dict("index"))
