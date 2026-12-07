"""Milestone 2: run FER on each sampled frame -> 10 x 7 table, flag failed detections."""
import os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # our own helper module
from step2_sample_frames import sample_frames
import cv2
from fer.fer import FER   # fer 25.x: class lives in the fer.fer submodule

EMO_COLS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]  # FER's output order

def frame_features(detector, frame_rgb):
    """Return (7 scores or NaNs, n_faces_found, box). Keeps the largest face if several."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)   # FER expects BGR (OpenCV convention)
    res = detector.detect_emotions(bgr)
    if len(res) == 0:
        return np.full(7, np.nan), 0, None
    best = max(res, key=lambda r: r["box"][2] * r["box"][3])
    return np.array([best["emotions"][c] for c in EMO_COLS]), len(res), best["box"]

if __name__ == "__main__":
    path, out_csv = sys.argv[1], sys.argv[2]
    idx, ts, frames, total, fps = sample_frames(path, 10)
    detector = FER(mtcnn=False)    # default Haar-cascade face detector + FER CNN
    rows = []
    for k, f in enumerate(frames):
        scores, nfaces, box = frame_features(detector, f)
        rows.append([k, idx[k], round(ts[k], 2), nfaces, *scores])
    df = pd.DataFrame(rows, columns=["t", "frame", "sec", "n_faces", *EMO_COLS])
    df["face_detected"] = df["n_faces"] > 0
    df["top_emotion"] = df[EMO_COLS].idxmax(axis=1, skipna=True).where(df["face_detected"])
    df.to_csv(out_csv, index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print("\nframes with failed detection:", df.loc[~df.face_detected, "t"].tolist())
    print("row sums (should be ~1):", df[EMO_COLS].sum(axis=1).round(2).tolist())
