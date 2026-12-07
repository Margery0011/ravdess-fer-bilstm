"""Milestone 3a: batch FER feature extraction for every modality-02 clip in a folder.
Saves X [N,10,7] (NaN where no face), mask [N,10], frame_idx [N,10], manifest.csv."""
import os, sys, glob, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # our own helper module
from step2_sample_frames import sample_frames
from fer.fer import FER

EMO = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]   # FER input features (7)
RAVDESS = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}  # classes (8)
N_STEPS = 10

def parse(path):
    f = [int(x) for x in os.path.basename(path)[:-4].split("-")]
    return dict(modality=f[0], channel=f[1], emotion_id=f[2], emotion=RAVDESS[f[2]],
                intensity=f[3], statement=f[4], repetition=f[5], actor=f[6])

def extract(detector, path):
    """Same sampler / detector logic as milestone 2. Returns scores [10,7], mask [10], idx [10], n_faces [10]."""
    idx, ts, frames_rgb, total, fps = sample_frames(path, N_STEPS)
    S = np.full((N_STEPS, 7), np.nan); mask = np.zeros(N_STEPS, bool); nf = np.zeros(N_STEPS, int)
    for k, rgb in enumerate(frames_rgb):
        dets = detector.detect_emotions(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))   # FER wants BGR
        nf[k] = len(dets)
        if dets:
            d = max(dets, key=lambda r: r["box"][2] * r["box"][3])               # largest face
            S[k] = [d["emotions"][e] for e in EMO]; mask[k] = True
    return S, mask, idx, nf

if __name__ == "__main__":
    video_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(video_dir, "**", "02-*.mp4"), recursive=True))   # modality 02 only
    print("modality-02 clips found:", len(files))
    detector = FER(mtcnn=False)                      # initialized ONCE, reused for all videos
    X, M, I, NF, rows, unreadable = [], [], [], [], [], []
    t0 = time.time()
    for i, p in enumerate(files):
        try:
            S, mask, idx, nf = extract(detector, p)
        except Exception as e:
            unreadable.append((os.path.basename(p), repr(e))); continue
        X.append(S); M.append(mask); I.append(idx); NF.append(nf)
        rows.append(dict(row=len(X) - 1, filename=os.path.basename(p), **parse(p),
                         n_detected=int(mask.sum()), n_multi_face=int((nf > 1).sum())))
        if (i + 1) % 10 == 0: print(f"  {i+1}/{len(files)} done  ({time.time()-t0:.0f}s)", flush=True)
    X, M, I, NF = map(np.stack, (X, M, I, NF))
    np.save(f"{out_dir}/X.npy", X); np.save(f"{out_dir}/mask.npy", M)
    np.save(f"{out_dir}/frame_idx.npy", I); np.save(f"{out_dir}/n_faces.npy", NF)
    man = pd.DataFrame(rows); man.to_csv(f"{out_dir}/manifest.csv", index=False)
    print(f"\nsaved to {out_dir}  ({time.time()-t0:.0f}s total)")
    print("unreadable clips:", unreadable)
