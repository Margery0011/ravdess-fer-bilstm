"""Contact sheet of every frame with >1 detection: all boxes drawn, selected (largest) in green."""
import os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step2_sample_frames import sample_frames
from fer.fer import FER

d, video_dir, out_png = sys.argv[1], sys.argv[2], sys.argv[3]
man = pd.read_csv(f"{d}/manifest.csv"); nf = np.load(f"{d}/n_faces.npy"); I = np.load(f"{d}/frame_idx.npy")
det = FER(mtcnn=False)
panels = []
for _, r in man[man.n_multi_face > 0].iterrows():
    path = [os.path.join(dp, r.filename) for dp, _, fs in os.walk(video_dir) if r.filename in fs][0]
    idx, ts, frames, *_ = sample_frames(path, 10)
    assert (idx == I[r.row]).all()                      # same frames as the batch run
    for k in np.where(nf[r.row] > 1)[0]:
        dets = det.detect_emotions(cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR))
        assert len(dets) == nf[r.row][k]
        panels.append((r.filename, int(idx[k]), frames[k], [tuple(int(v) for v in x["box"]) for x in dets]))
print("panels:", len(panels))
cols = 4; rows = int(np.ceil(len(panels) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.4 * rows))
for ax in axes.ravel(): ax.axis("off")
for ax, (fn, fi, img, boxes) in zip(axes.ravel(), panels):
    ax.imshow(img)
    sel = int(np.argmax([b[2] * b[3] for b in boxes]))
    for j, (x, y, w, h) in enumerate(boxes):
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, lw=3 if j == sel else 2, ec="lime" if j == sel else "red"))
    ax.set_title(f"{fn[:-4]}\nframe {fi}", fontsize=8)
    print(fn, fi, "boxes(x,y,w,h):", boxes, "selected:", sel)
fig.tight_layout(); fig.savefig(out_png, dpi=70)
