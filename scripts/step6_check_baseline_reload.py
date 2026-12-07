"""Reload saved baseline (no refit); recompute Actor 05 probabilities; compare with saved CSV by filename + class name."""
import sys, numpy as np, pandas as pd, joblib
root = sys.argv[1]
b = joblib.load(f"{root}/baseline_logreg.joblib"); clf, CLASSES = b["model"], b["classes"]
sm = pd.read_csv(f"{root}/split_manifest.csv"); X = np.load(f"{root}/X_all.npy")
va = sm[sm.split == "val"].reset_index(drop=True)
proba = clf.predict_proba(X[va.row.to_numpy()].mean(axis=1))
new = pd.DataFrame(proba, columns=[f"p_{CLASSES[c]}" for c in clf.classes_]); new.insert(0, "filename", va.filename)
new["pred_label"] = [CLASSES[c] for c in clf.classes_[proba.argmax(1)]]
old = pd.read_csv(f"{root}/baseline_val_predictions.csv")
m = old.merge(new, on="filename", suffixes=("_old", "_new"), validate="one_to_one")     # align by filename
pc = [f"p_{c}" for c in CLASSES]                                                       # align by class NAME
print("rows aligned:", len(m), "/", len(va), "| fitted model classes:", clf.classes_.tolist())
print(f"label agreement: {(m.pred_label_old == m.pred_label_new).sum()}/{len(m)}")
print("max |prob diff| vs saved CSV:", float(max(np.abs(m[c + "_old"] - m[c + "_new"]).max() for c in pc)),
      "(saved CSV rounded to 4 decimals, so <= 5e-5 expected)")
print("refit performed: no (joblib.load only)")
