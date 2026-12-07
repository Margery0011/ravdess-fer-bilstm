"""Step 1: open one RAVDESS video and report its metadata and decoded label."""
import sys
from pathlib import Path
import cv2

EMOTIONS = {1: "neutral", 2: "calm", 3: "happy", 4: "sad",
            5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}

def parse_name(path):
    # Fields: modality-channel-emotion-intensity-statement-repetition-actor
    f = [int(x) for x in Path(path).stem.split("-")]
    return dict(modality=f[0], channel=f[1], emotion_id=f[2], emotion=EMOTIONS[f[2]],
                intensity=f[3], statement=f[4], repetition=f[5], actor=f[6])

path = sys.argv[1]
meta = parse_name(path)
cap = cv2.VideoCapture(path)
assert cap.isOpened(), "could not open video"
n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# Metadata frame counts can be off, so count by actually decoding.
n_dec = 0
while cap.read()[0]:
    n_dec += 1
cap.release()

print("filename      :", Path(path).name)
print("parsed fields :", meta)
print("label (y)     :", f"{meta['emotion_id']} = {meta['emotion']}")
print("frame size    :", f"{w}x{h}")
print("frames (meta) :", n_meta)
print("frames (decoded):", n_dec)
print("fps           :", round(fps, 3))
print("duration (s)  :", round(n_dec / fps, 3))
