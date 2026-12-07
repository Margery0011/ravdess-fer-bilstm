"""Verify the batch-extracted dataset and reproduce the milestone-2 happy clip."""
import sys, numpy as np, pandas as pd
d = sys.argv[1]; ref = sys.argv[2]
EMO = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
X = np.load(f"{d}/X.npy"); M = np.load(f"{d}/mask.npy"); I = np.load(f"{d}/frame_idx.npy"); NF = np.load(f"{d}/n_faces.npy")
man = pd.read_csv(f"{d}/manifest.csv")
print("X", X.shape, X.dtype, "| mask", M.shape, M.dtype, "| frame_idx", I.shape, "| manifest rows", len(man))
print("X NaN count:", int(np.isnan(X).sum()), "| NaN exactly where mask is False:", bool((np.isnan(X).all(2) == ~M).all()))
print("frames with face:", int(M.sum()), "/", M.size, "| failed frames:", int((~M).sum()),
      "| frames with >1 face:", int((NF > 1).sum()))
print("videos with any failed frame:", man.loc[man.n_detected < 10, ["filename", "emotion", "n_detected"]].values.tolist())
S = X[M]; print("scores finite/in[0,1]:", bool(np.isfinite(S).all() and ((S >= 0) & (S <= 1)).all()),
      "| row sums range:", S.sum(1).min().round(2), "-", S.sum(1).max().round(2))
print("actor ids:", man.actor.unique().tolist(), "| modality:", man.modality.unique().tolist(), "| duplicate filenames:", int(man.filename.duplicated().sum()))
print("\nclass counts (video-level y):")
cc = man.groupby(["emotion_id", "emotion"]).size().rename("n_videos").reset_index()
inten = man.pivot_table(index="emotion", columns="intensity", values="row", aggfunc="count", fill_value=0)
print(cc.merge(inten, left_on="emotion", right_index=True).to_string(index=False), "\n(columns 1/2 = normal/strong intensity)")
# reproduce milestone 2 happy clip
r = man.index[man.filename == "02-01-03-01-01-01-01.mp4"][0]
m2 = pd.read_csv(ref)
print("\nhappy clip row:", int(r))
print("frame indices identical to milestone 2:", bool((I[r] == m2.frame_index.to_numpy()).all()))
diff = np.abs(X[r] - m2[EMO].to_numpy()).max()
print("max |score difference| vs milestone 2:", float(diff))
print("top emotions batch:", [EMO[j] for j in X[r].argmax(1)])
print("top emotions m2   :", m2.top_emotion.tolist())
