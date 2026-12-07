"""Milestone 1: uniformly sample N frames from one video and plot them in time order."""
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def sample_frames(path, n=10):
    """Return (indices, timestamps_s, frames_rgb) for n uniformly spaced frames."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Decode sequentially (seeking can be inexact); keep only the frames we need.
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    total = len(frames)
    idx = np.linspace(0, total - 1, n).round().astype(int)   # first..last frame, evenly spaced
    rgb = [cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in idx]  # OpenCV is BGR; matplotlib wants RGB
    return idx, idx / fps, rgb, total, fps

if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    idx, ts, frames, total, fps = sample_frames(path, 10)
    print(f"total decoded frames = {total}, fps = {fps:.3f}")
    print("sampled indices :", idx.tolist())
    print("timestamps (s)  :", np.round(ts, 3).tolist())
    fig, axes = plt.subplots(2, 5, figsize=(18, 6))
    for k, ax in enumerate(axes.ravel()):
        ax.imshow(frames[k]); ax.axis("off")
        ax.set_title(f"t={k}  frame {idx[k]}  {ts[k]:.2f}s")
    fig.suptitle(path.split("/")[-1] + "  (label: happy)")
    fig.tight_layout(); fig.savefig(out, dpi=80)
