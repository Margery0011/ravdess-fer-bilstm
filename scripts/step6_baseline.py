"""Milestone 4a: time-averaged FER features -> multinomial logistic regression. Evaluate on val (Actor 05) only."""
import sys, warnings, numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix, classification_report
root = sys.argv[1]
EMO = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]                    # 7 input features
CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]   # 8 targets (y = 0..7)

sm = pd.read_csv(f"{root}/split_manifest.csv"); X = np.load(f"{root}/X_all.npy")
assert not np.isnan(X).any()                      # no missing detections, so a plain mean is safe
Xm = X.mean(axis=1)                               # [360,10,7] -> [360,7]: average over the time axis
tr, va = sm[sm.split == "train"], sm[sm.split == "val"]    # test (Actor 06) is NOT touched
Xtr, ytr = Xm[tr.row.to_numpy()], tr.y.to_numpy()
Xva, yva = Xm[va.row.to_numpy()], va.y.to_numpy()
print("train:", Xtr.shape, ytr.shape, "actors", sorted(tr.actor.unique()), "| val:", Xva.shape, yva.shape, "actors", sorted(va.actor.unique()))

r = sm.index[sm.filename == "02-01-03-01-01-01-01.mp4"][0]
print("\nmeans for 02-01-03-01-01-01-01.mp4 (row", int(sm.row[r]), "):")
print(pd.Series(Xm[sm.row[r]], index=EMO).round(4).to_string())
print("mean happy ≈ 0.433:", bool(np.isclose(Xm[sm.row[r], EMO.index("happy")], 0.433, atol=0.001)))

clf = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=100, class_weight=None)   # sklearn defaults, spelled out
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); clf.fit(Xtr, ytr)
print("\nconverged:", bool(clf.n_iter_[0] < clf.max_iter), "| n_iter:", int(clf.n_iter_[0]), "/ max_iter", clf.max_iter,
      "| warnings:", [str(x.message)[:80] for x in w])
print("classes seen in training:", clf.classes_.tolist())

proba = clf.predict_proba(Xva); pred = clf.predict(Xva)
n_ok = int((pred == yva).sum())
print(f"\nVAL (Actor 05): correct {n_ok}/{len(yva)} | accuracy {n_ok/len(yva):.3f} | macro-F1 {f1_score(yva, pred, average='macro', labels=range(8)):.3f}")
print("train accuracy (for reference):", round(float(clf.score(Xtr, ytr)), 3))
cm = confusion_matrix(yva, pred, labels=range(8))
print("\nconfusion matrix (rows = true, cols = predicted):")
print(pd.DataFrame(cm, index=[f"T:{c}" for c in CLASSES], columns=[c[:5] for c in CLASSES]).to_string())
print("\nper-class report:\n" + classification_report(yva, pred, labels=range(8), target_names=CLASSES, zero_division=0, digits=3))
print("predicted-class counts:", dict(zip(CLASSES, np.bincount(pred, minlength=8).tolist())))

joblib.dump(dict(model=clf, features=EMO, classes=CLASSES), f"{root}/baseline_logreg.joblib")
out = pd.DataFrame({"filename": va.filename.to_numpy(), "true_label": [CLASSES[i] for i in yva], "pred_label": [CLASSES[i] for i in pred]})
for j, c in enumerate(CLASSES): out[f"p_{c}"] = proba[:, j].round(4)
out.to_csv(f"{root}/baseline_val_predictions.csv", index=False)
print("\nsaved baseline_logreg.joblib, baseline_val_predictions.csv")
