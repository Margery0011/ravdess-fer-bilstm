"""Milestone 2 (raw): run FER on the 10 sampled frames; no thresholds, no human corrections.
Outputs: step3_fer_scores.csv, step3_fer_contact_sheet.png (same frames that were analyzed)."""
import os, sys, platform
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib.metadata import version
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # our own helper module
from step2_sample_frames import sample_frames
from fer.fer import FER

EMO = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]  # FER output order
video, out_dir = sys.argv[1], sys.argv[2]
idx, ts, frames_rgb, total, fps = sample_frames(video, 10)   # frames_rgb are RGB (converted from OpenCV BGR)

detector = FER(mtcnn=False)      # Haar-cascade detector (fer default); no MTCNN
rows, boxes = [], []
for k, rgb in enumerate(frames_rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)       # FER/OpenCV expects BGR -> convert back before inference
    dets = detector.detect_emotions(bgr)             # list of {box:(x,y,w,h), emotions:{...}}
    row = dict(t=k, frame_index=int(idx[k]), timestamp_s=round(float(ts[k]), 3),
               n_faces=len(dets), face_detected=len(dets) > 0)
    if dets:
        areas = [d["box"][2] * d["box"][3] for d in dets]
        s = int(np.argmax(areas))                    # rule: largest box area
        d = dets[s]
        sc = [d["emotions"][e] for e in EMO]
        row.update(selected_face_index=s, selected_rule="largest_area",
                   box_x=int(d["box"][0]), box_y=int(d["box"][1]), box_w=int(d["box"][2]), box_h=int(d["box"][3]))
        row.update({e: v for e, v in zip(EMO, sc)})
        row.update(top_emotion=EMO[int(np.argmax(sc))], max_score=float(max(sc)))
        boxes.append(d["box"])
    else:
        row.update(selected_face_index=np.nan, selected_rule="",
                   box_x=np.nan, box_y=np.nan, box_w=np.nan, box_h=np.nan)
        row.update({e: np.nan for e in EMO}); row.update(top_emotion=None, max_score=np.nan)
        boxes.append(None)
    rows.append(row)

cols = ["t", "frame_index", "timestamp_s", "face_detected", "n_faces", "selected_face_index", "selected_rule",
        "box_x", "box_y", "box_w", "box_h", *EMO, "top_emotion", "max_score"]
df = pd.DataFrame(rows)[cols]
df.to_csv(os.path.join(out_dir, "step3_fer_scores.csv"), index=False)

# contact sheet: exact frames analyzed, with selected box + labels
fig, axes = plt.subplots(2, 5, figsize=(20, 7))
for k, ax in enumerate(axes.ravel()):
    ax.imshow(frames_rgb[k]); ax.axis("off")
    r = df.iloc[k]
    if boxes[k] is not None:
        x, y, w, h = [int(v) for v in boxes[k]]
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="lime", lw=2))
        lab = f"{r.top_emotion} {r.max_score:.2f}"
    else:
        lab = "NO FACE DETECTED"
    ax.set_title(f"t={k} frame {r.frame_index} | {r.timestamp_s:.2f}s\n{lab}", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(out_dir, "step3_fer_contact_sheet.png"), dpi=70)

# report
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df.drop(columns=["selected_rule"]).to_string(index=False))
print("\n== versions / settings ==")
print("python", platform.python_version(), "| fer", version("fer"), "| tensorflow", version("tensorflow"),
      "| opencv", cv2.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
print("face detector: Haar cascade (FER(mtcnn=False)), scaleFactor 1.1, minNeighbors 5, minSize 50 (fer defaults); "
      "emotion model: fer bundled quantized TFLite")
print("BGR/RGB: cv2 decodes BGR -> converted to RGB only for display -> converted back to BGR for FER inference")

print("\n== verification ==")
det = df[df.face_detected]
S = det[EMO].to_numpy(dtype=float)
print("frames detected:", len(det), "/ 10 | failed:", df.loc[~df.face_detected, "t"].tolist())
print("multi-face frames:", df.loc[df.n_faces > 1, ["t", "n_faces", "selected_face_index"]].to_dict("records"))
print("all scores finite:", bool(np.isfinite(S).all()), "| 7 scores per row:", S.shape[1] == 7)
print("all in [0,1]:", bool(((S >= 0) & (S <= 1)).all()))
sums = S.sum(1); print("row sums:", sums.round(2).tolist(), "| max |sum-1| =", float(np.abs(sums - 1).max()))
print("sums within 0.05 of 1:", bool((np.abs(sums - 1) <= 0.05).all()))
print("chronological:", bool((np.diff(df.frame_index) > 0).all()))
