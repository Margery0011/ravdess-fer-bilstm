# Video emotion classification: FER features + BiLSTM on RAVDESS

A small, step-by-step video classification pipeline. Each video is reduced to a sequence of facial-expression scores, and a model predicts **one label for the whole video**: the emotion the actor was asked to portray.

The approach is adapted from the modeling idea in [this JMIR AI paper](https://ai.jmir.org/2026/1/e84699) (sample frames, extract facial-expression features per frame, feed the sequence to a BiLSTM). This repo only covers the facial-expression branch, on public data. It is a learning project, not a replication of the paper.

## Pipeline

```
video (.mp4)
  -> sample 10 frames uniformly (first to last frame)
  -> FER (Haar face detector + pretrained CNN) on each frame -> 7 scores
  -> X[video] = [10 time steps, 7 features]        y[video] = 1 of 8 RAVDESS emotions
  -> models: time-averaged logistic regression  vs  BiLSTM on the ordered sequence
```

- **Data:** RAVDESS speech videos, actors 01-06, **video-only clips (modality `02`)**, 60 clips per actor, 360 total.
- **Target (y):** emotion from the filename (field 3): neutral, calm, happy, sad, angry, fearful, disgust, surprised. Individual frames can look different from this label.
- **Features (X):** FER's seven scores per frame, in the order `angry, disgust, fear, happy, sad, surprise, neutral`. Final array shape `[360, 10, 7]`.
- **Split (by actor, never crossing):** train = actors 01-04 (240 videos), validation = actor 05 (60), test = actor 06 (60). Neutral has half as many clips as the other classes (RAVDESS has no strong-intensity neutral).
- **Models:**
  - *Baseline:* mean over the 10 frames -> multinomial logistic regression (L2, C=1.0, lbfgs, no scaling, no class weights).
  - *BiLSTM:* one bidirectional LSTM layer, 16 units per direction, final forward and backward hidden states concatenated, 8-way output. Adam 1e-3, batch 16, up to 50 epochs, checkpoint with the lowest validation loss, seeds 0/1/2.
  - *Frame-order control:* the same BiLSTM trained and evaluated on frames shuffled within each video (one fixed permutation per video, whole frames moved together, same permutations for all seeds).

## Results

Face detection succeeded on all 3,600 sampled frames. About 0.5% of frames had a second (false) detection; the largest box was the real face in all 17 such frames (contact sheets in `outputs/`).

**Validation (Actor 05), used for checkpoint selection:**

| model | accuracy | macro-F1 |
|---|---|---|
| time-averaged logistic regression | 0.467 | 0.383 |
| BiLSTM, ordered (3 seeds) | 0.606 mean (0.550-0.667) | 0.580 mean (0.526-0.628) |
| BiLSTM, shuffled (3 seeds) | 0.544 mean (0.517-0.583) | 0.524 mean (0.494-0.580) |

**Held-out test (Actor 06), evaluated once with frozen models:**

| model | correct / 60 | accuracy | macro-F1 |
|---|---|---|---|
| time-averaged logistic regression | 26 | 0.433 | 0.318 |
| BiLSTM ordered, seed 0 / 1 / 2 | 37 / 35 / 36 | 0.617 / 0.583 / 0.600 | 0.624 / 0.557 / 0.583 |
| BiLSTM shuffled, seed 0 / 1 / 2 | 40 / 31 / 30 | 0.667 / 0.517 / 0.500 | 0.660 / 0.502 / 0.525 |
| **ordered mean (range)** | | **0.600** (0.583-0.617) | **0.588** (0.557-0.624) |
| **shuffled mean (range)** | | **0.561** (0.500-0.667) | **0.562** (0.502-0.660) |

Ordered minus shuffled, correct clips for matched seeds 0/1/2: -3 / +4 / +6 (mean +2.3); on the 8 fearful clips, -0.3 on average.

**Takeaways**
- Sequence models beat the time-averaged baseline on the held-out actor (all six BiLSTMs got 30-40/60 vs 26/60).
- Frame order itself added little: the ordered-vs-shuffled gap (-3 to +6 clips) is within seed-to-seed noise. A fearful-clip advantage for ordered frames on Actor 05 did **not** replicate on Actor 06.
- Most of the BiLSTM's gain is probably from using the 10 frames' scores nonlinearly, which a plain mean plus logistic regression cannot do.

**Caveats**
- Validation and test are one actor each (60 clips; one clip is 1.7 points), and seeds differ by up to ~10 clips. Treat small differences as noise.
- Only seven FER emotions are available as inputs, so classes like calm have no matching feature.
- Checkpoints were chosen by Actor 05's validation loss, so validation numbers are mildly optimistic. The Actor 06 numbers are the clean estimate.
- The shuffle control uses one fixed permutation per video, not an average over many.

## Setup

```bash
conda create -n ravdess python=3.10 -y && conda activate ravdess
pip install -r requirements.txt
```

`fer` 25.x exposes its class as `from fer.fer import FER` and needs `setuptools<81` (for `pkg_resources`). It prints TensorFlow Lite deprecation warnings; they are harmless.

## Data

Download `Video_Speech_Actor_01.zip` ... `Video_Speech_Actor_06.zip` from the official RAVDESS release on Zenodo, <https://zenodo.org/records/1188976>, and unzip each into its own folder:

```bash
for a in 01 02 03 04 05 06; do mkdir -p data/actor$a && unzip -q Video_Speech_Actor_$a.zip -d data/actor$a; done
```

The videos are **not** included in this repo. RAVDESS is licensed CC BY-NC-SA 4.0; please cite Livingstone & Russo (2018), *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*, PLoS ONE 13(5): e0196391. The arrays and predictions in `outputs/` are derived from it and carry the same terms.

## Reproduce

Run from the repo root. Scripts take paths as arguments.

```bash
# 1-2. inspect one clip, sample 10 frames, run FER on them
python scripts/step1_inspect_video.py data/actor01/Actor_01/02-01-03-01-01-01-01.mp4
python scripts/step2_sample_frames.py data/actor01/Actor_01/02-01-03-01-01-01-01.mp4 outputs/sampled_frames_actor01_happy.png
python scripts/step3_fer_scores.py     data/actor01/Actor_01/02-01-03-01-01-01-01.mp4 outputs

# 3. batch extraction per actor, combine, verify, build the fixed split
for a in 01 02 03 04 05 06; do python scripts/step4_batch_extract.py data/actor$a outputs/actor$a; done
python scripts/step4_verify.py outputs/actor01 outputs/step3_fer_scores.csv   # actor 01 only: happy-clip reproduction
python scripts/step4_combine.py outputs
python scripts/step5_make_splits.py outputs
python scripts/step5_verify_split.py outputs

# 4. models
python scripts/step6_baseline.py outputs                       # logistic regression, validated on actor 05
python scripts/step7_bilstm.py outputs                         # BiLSTM, 3 seeds, validated on actor 05
cp outputs/bilstm_val_predictions.csv outputs/bilstm_val_predictions_original.csv
cp outputs/bilstm_training_curves.csv outputs/bilstm_training_curves_original.csv
python scripts/step8_checkpoints_and_shuffle.py outputs        # saves checkpoints + shuffled-frame control

# final held-out evaluation (actor 06); run once, after all choices are frozen
python scripts/step9_final_test.py outputs
```

Training is on CPU and takes a few minutes. Results reproduced exactly when I reran the ordered seeds (same best epochs, same predictions), with the pinned versions in `requirements.txt`.

## Layout

| path | contents |
|---|---|
| `scripts/step1_*` - `step9_*` | one script per milestone (`step3_fer_features.py` is an earlier version superseded by `step3_fer_scores.py`) |
| `outputs/X_all.npy` | features, `[360, 10, 7]`; with `mask_all.npy`, `frame_idx_all.npy`, `n_faces_all.npy` |
| `outputs/manifest_all.csv`, `split_manifest.csv` | array row -> filename, actor, emotion, split |
| `outputs/dataset_actor_split.npz` | X, y, mask, actor, split, class names in one file |
| `outputs/baseline_*`, `bilstm_*`, `checkpoints/` | fitted baseline, BiLSTM checkpoints (ordered and shuffled), validation predictions and training curves |
| `outputs/final_test_predictions_*.csv` | per-video test predictions and class probabilities for all 7 models |
| `outputs/frame_permutations_*.npy` | the shuffle permutations (train/val/test) |
| `outputs/*.png` | sampled frames, FER contact sheet, two-face detection checks |
