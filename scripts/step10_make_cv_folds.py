"""Leave-one-actor-out folds over actors 01-06: 4 train / 1 validation (checkpoint selection) / 1 test per fold.
Rule: test actor t -> validation actor = previous actor (cyclic), train = the other four. Fold 6 = the original split."""
import sys, pandas as pd
root = sys.argv[1]
ACTORS = [1, 2, 3, 4, 5, 6]
rows = []
for t in ACTORS:
    v = ACTORS[(ACTORS.index(t) - 1) % 6]
    tr = [a for a in ACTORS if a not in (t, v)]
    rows.append(dict(fold=t, test=t, val=v, train=tr))
F = pd.DataFrame(rows)
# constraints
assert sorted(F.test) == ACTORS and sorted(F.val) == ACTORS                       # each actor tests once, validates once
assert all(len(set(r.train) | {r.val, r.test}) == 6 and r.val != r.test and len(r.train) == 4 for r in F.itertuples())
orig = F[(F.test == 6)].iloc[0]; assert orig.train == [1, 2, 3, 4] and orig.val == 5   # original split reproduced
sm = pd.read_csv(f"{root}/split_manifest.csv"); n = sm.groupby("actor").size().to_dict()
long = [dict(fold=r.fold, actor=a, role=("test" if a == r.test else "val" if a == r.val else "train")) for r in F.itertuples() for a in ACTORS]
pd.DataFrame(long).to_csv(f"{root}/cv_folds.csv", index=False)
out = F.assign(train=F.train.map(lambda x: ",".join(f"{a:02d}" for a in x)), test=F.test.map("{:02d}".format), val=F.val.map("{:02d}".format),
               n_train=240, n_val=60, n_test=60)
out["note"] = ["", "", "", "", "", "ORIGINAL split (frozen results reusable)"]
print(out[["fold", "train", "val", "test", "n_train", "n_val", "n_test", "note"]].to_string(index=False))
print("\nroles per actor (T=train, V=val, X=test):")
M = pd.DataFrame(long).pivot(index="actor", columns="fold", values="role").replace({"train": "T", "val": "V", "test": "X"})
print(M.to_string())
print("\ntest count per actor:", (M == "X").sum(1).to_dict(), "| val count per actor:", (M == "V").sum(1).to_dict(),
      "| train count per actor:", (M == "T").sum(1).to_dict())
print("clips per actor:", n)
