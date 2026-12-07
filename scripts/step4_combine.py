"""Combine per-actor arrays into one dataset and report per-actor quality stats."""
import sys, numpy as np, pandas as pd
root = sys.argv[1]; actors = [f"actor0{i}" for i in range(1, 7)]
Xs, Ms, Is, Ns, mans = [], [], [], [], []
for a in actors:
    d = f"{root}/{a}"
    Xs.append(np.load(f"{d}/X.npy")); Ms.append(np.load(f"{d}/mask.npy"))
    Is.append(np.load(f"{d}/frame_idx.npy")); Ns.append(np.load(f"{d}/n_faces.npy"))
    m = pd.read_csv(f"{d}/manifest.csv"); m["actor_dir"] = a; mans.append(m)
X, M, I, NF = map(np.concatenate, (Xs, Ms, Is, Ns)); man = pd.concat(mans, ignore_index=True)
man["row"] = np.arange(len(man))                                  # row index in the combined arrays
np.save(f"{root}/X_all.npy", X); np.save(f"{root}/mask_all.npy", M)
np.save(f"{root}/frame_idx_all.npy", I); np.save(f"{root}/n_faces_all.npy", NF)
man.to_csv(f"{root}/manifest_all.csv", index=False)
print("combined X", X.shape, "| mask", M.shape, "| manifest", len(man), "| NaN in X:", int(np.isnan(X).sum()))
assert (man.actor.to_numpy() == man.actor_dir.str[-2:].astype(int).to_numpy()).all(), "actor id != folder"
print("filename actor field matches folder for all rows; duplicates:", int(man.filename.duplicated().sum()))
print("\nper-actor detection quality:")
rows = []
for a, g in man.groupby("actor_dir"):
    r = g.row.to_numpy()
    rows.append(dict(actor=a, videos=len(g), frames=M[r].size, missing_frames=int((~M[r]).sum()),
                     frames_multi_face=int((NF[r] > 1).sum()), videos_multi_face=int((g.n_multi_face > 0).sum()),
                     videos_any_missing=int((g.n_detected < 10).sum()), max_faces=int(NF[r].max())))
print(pd.DataFrame(rows).to_string(index=False))
print("\nclass counts (videos) per actor:")
print(pd.crosstab(man.emotion, man.actor, margins=True).reindex(["neutral","calm","happy","sad","angry","fearful","disgust","surprised","All"]).to_string())
S = X[M]; print("\nscores finite & in [0,1]:", bool(np.isfinite(S).all() and ((S>=0)&(S<=1)).all()), "| row sums:", S.sum(1).min().round(2), "-", S.sum(1).max().round(2))
bad = man[man.n_detected < 10]; print("videos with missing frames:", bad[["filename","n_detected"]].values.tolist())
