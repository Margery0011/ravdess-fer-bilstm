# Video emotion classification: FER features + BiLSTM on RAVDESS

A small, step-by-step video classification pipeline. Each video is reduced to a sequence of facial-expression scores, and a model predicts **one label for the whole video**: the emotion the actor was asked to portray.

The approach is adapted from the modeling idea in [this JMIR AI paper](https://ai.jmir.org/2026/1/e84699) (sample frames, extract facial-expression features per frame, feed the sequence to a BiLSTM). This repo only covers the facial-expression branch, on public data. It is a learning project, not a replication of the paper.

## Pipeline

```
video (.mp4)
  -> sample 10 frames uniformly (first to last frame)
  -> FER (Haar face detector + pretrained CNN) on each frame -> 7 scores
  -> X[video] = [10 time steps, 7 features]        y[video] = 1 of 8 RAVDESS emotions
  -> models: time-averaged logistic regression / mean-feature MLP  vs  BiLSTM on the ordered sequence
```

- **Data:** RAVDESS speech videos, actors 01-06, **video-only clips (modality `02`)**, 60 clips per actor, 360 total.
- **Target (y):** emotion from the filename (field 3): neutral, calm, happy, sad, angry, fearful, disgust, surprised. Individual frames can look different from this label.
- **Features (X):** FER's seven scores per frame, in the order `angry, disgust, fear, happy, sad, surprise, neutral`. Final array shape `[360, 10, 7]`.
- **Face detection:** succeeded on all 3,600 sampled frames. About 0.5% of frames (17) had a second, false detection; the largest box was the real face in all 17 (contact sheets in `outputs/`).
- **Class balance:** neutral has 4 clips per actor and every other class 8 (RAVDESS has no strong-intensity neutral).
- **Models:**
  - *Baseline:* mean over the 10 frames -> multinomial logistic regression (L2, C=1.0, lbfgs, no scaling, no class weights).
  - *BiLSTM:* one bidirectional LSTM layer, 16 units per direction, final forward and backward hidden states concatenated, 8-way output. Adam 1e-3, batch 16, checkpoint with the lowest validation loss, seeds 0/1/2.
  - *Frame-order control (shuffled BiLSTM):* the same BiLSTM trained and evaluated on frames shuffled within each video (one fixed permutation per video, whole frames moved together, same permutations for all seeds).
  - *Mean-feature MLP:* 7 -> 16 -> ReLU -> 8 on the same time-averaged features as the baseline (unscaled), same optimizer, batch size, seeds and checkpoint rule. A "nonlinearity without sequence" control.

## Evaluation design: leave-one-actor-out across six actors

Results from a single held-out actor are noisy (60 clips), so the main study evaluates every actor as a test actor. Folds are in `outputs/cv_folds.csv`:

| fold | train | validation (checkpoint selection) | test |
|---|---|---|---|
| 1 | 02, 03, 04, 05 | 06 | 01 |
| 2 | 03, 04, 05, 06 | 01 | 02 |
| 3 | 01, 04, 05, 06 | 02 | 03 |
| 4 | 01, 02, 05, 06 | 03 | 04 |
| 5 | 01, 02, 03, 06 | 04 | 05 |
| 6 | 01, 02, 03, 04 | 05 | 06 |

For test actor *t*, the validation actor is the previous actor (cyclic) and the other four train. Each actor is test exactly once and validation exactly once, no actor appears in two roles within a fold, and fold 6 is the original single split (actors 01-04 / 05 / 06). Out-of-fold predictions cover all 360 clips, with exactly one baseline, three ordered and three shuffled predictions per clip (and three per clip for each extra model).

Design notes:
- We fixed the six-fold evaluation plan after reviewing the initial results on validation Actor 05 and held-out Actor 06, and before fitting folds 1–5. Fold 6 reused the original held-out predictions. Each subsequent exploratory model comparison had its own plan, fixed before that comparison was run (`cv_mlp_plan_frozen.md`, `cv_mlp_ext300_plan_frozen.md`, `cv_bilstm_ext300_plan_frozen.md`).
- The six-fold plan (`outputs/cv_plan_frozen.md`) specified: primary metric = per-actor macro-F1 difference between the ordered and shuffled BiLSTM (mean over seeds), reported for all six actors with sign counts; accuracy secondary; fearful-class recall exploratory. The later comparisons are labelled **exploratory** below.
- Raw FER scores are not scaled or thresholded; no human corrections.

## Results

### 1. Pre-specified six-actor study (50-epoch budget)

Macro-F1 / accuracy, mean over six test actors (BiLSTMs: mean over 3 seeds within actor):

| model | macro-F1 | accuracy |
|---|---|---|
| time-averaged logistic regression | 0.383 | 0.472 |
| BiLSTM, shuffled frames | 0.463 | 0.519 |
| BiLSTM, ordered frames | 0.487 | 0.536 |

Ordered minus shuffled macro-F1, per test actor 01-06: +0.055, +0.002, +0.029, +0.038, -0.008, +0.025 (mean +0.024, range -0.008 to +0.055; 5 positive, 1 negative). Accuracy differences: +0.044, +0.006, +0.017, +0.017, -0.022, +0.039 (mean +0.017; 5 positive, 1 negative). At the seed level, 12 of 18 actor-seed differences are positive. The direction is mostly consistent, but the size is small, and individual seeds swing by up to about 0.15.

### 2. Exploratory: matched-budget comparison with a mean-feature MLP

The first MLP (50 epochs) was undertrained: all 18 runs selected epoch 50, the limit. Giving the MLP 300 epochs fixed that, and then the BiLSTMs were also given 300 epochs for a matched comparison. In the BiLSTM runs the extra budget changed almost nothing: 0 of 36 selected epoch 300, and 31 of 36 best epochs were already within the first 50 (the BiLSTMs overfit after about epoch 30-50). The 50-epoch windows of all 36 BiLSTM fits reproduced the original checkpoints exactly (identical weights, epochs and predictions).

Macro-F1 by test actor (mean over seeds; 300-epoch budget with min-validation-loss checkpoint selection):

| test actor | logistic regression | mean-feature MLP | shuffled BiLSTM | ordered BiLSTM | ordered - shuffled |
|---|---|---|---|---|---|
| 01 | 0.349 | 0.473 | 0.417 | 0.453 | +0.036 |
| 02 | 0.485 | 0.552 | 0.563 | 0.565 | +0.002 |
| 03 | 0.280 | 0.336 | 0.404 | 0.440 | +0.036 |
| 04 | 0.477 | 0.502 | 0.429 | 0.467 | +0.038 |
| 05 | 0.388 | 0.388 | 0.416 | 0.401 | -0.015 |
| 06 | 0.318 | 0.548 | 0.562 | 0.575 | +0.012 |
| **mean** | **0.383** | **0.467** | **0.466** | **0.484** | **+0.018** |

Accuracy, mean over actors: logistic regression 0.472, MLP 0.535, shuffled BiLSTM 0.520, ordered BiLSTM 0.530 (ordered - shuffled +0.009; ordered - MLP -0.006).

What this suggests (exploratory, six actors):
- Nearly all of the BiLSTM's gain over logistic regression is also obtained by a small nonlinear model on the **time-averaged** features. The ordered BiLSTM is +0.017 macro-F1 above the extended MLP on average, but the sign differs across actors (4 positive, 2 negative), and on accuracy it is a tie.
- Frame order adds at most a small amount: ordered - shuffled is +0.018 macro-F1 and +0.009 accuracy, positive in 5 of 6 actors.
- A paired error analysis (`outputs/error_analysis/report.md`) shows the model differences are driven by a few classes on a few actors, especially neutral (4 clips per actor, so each neutral F1 rests on 4 clips), plus seed-level churn. Averaged across actors and seeds, the ordered and shuffled BiLSTMs differed in correctness on 7.8 of 60 clips per actor: one model was correct and the other was wrong. The ordered model averaged 0.56 more correct predictions per 60 clips. Across all 360 clips, exactly two showed the same direction of difference in correctness across all three seeds: one consistently favored the ordered model and one consistently favored the shuffled model.

### 3. Initial single split (train 01-04, validation 05, test 06)

| model | actor-05 validation acc / macro-F1 | actor-06 test acc / macro-F1 |
|---|---|---|
| logistic regression | 0.467 / 0.383 | 0.433 / 0.318 |
| BiLSTM ordered (mean of 3 seeds) | 0.606 / 0.580 | 0.600 / 0.588 |
| BiLSTM shuffled (mean of 3 seeds) | 0.544 / 0.524 | 0.561 / 0.562 |

A fearful-clip advantage for ordered frames seen on actor 05's validation did **not** replicate across the six-actor study (mean +0.44 clips of 8, inconsistent sign), and class-level behavior varies by actor (for example, sad was weak on actor 05 but easy on actor 06 for some models), so per-class claims from one actor should be treated as descriptive.

**Caveats**
- Six actors, 60 clips each: one clip is 1.7 points of accuracy, seeds differ by up to ~10 clips, and differences below about 0.03 macro-F1 are within noise.
- Only FER's seven emotions are available as inputs, so classes like calm have no matching feature; richer per-frame features might make order matter more (untested).
- Checkpoints are selected on one validation actor per fold, which makes selection noisy for all models.
- The shuffle control uses one fixed permutation per video, not an average over many.
- The extended-budget MLP and BiLSTM experiments, the per-class analysis and the paired error analysis were added after seeing earlier held-out results and are exploratory, not confirmatory.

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

Run from the repo root. Scripts take paths as arguments, and later scripts read files written by earlier ones, so run in order.

```bash
# 1-2. inspect one clip, sample 10 frames, run FER on them
python scripts/step1_inspect_video.py data/actor01/Actor_01/02-01-03-01-01-01-01.mp4
python scripts/step2_sample_frames.py data/actor01/Actor_01/02-01-03-01-01-01-01.mp4 outputs/sampled_frames_actor01_happy.png
python scripts/step3_fer_scores.py     data/actor01/Actor_01/02-01-03-01-01-01-01.mp4 outputs

# 3. batch extraction per actor, combine, verify, build the fixed single split
for a in 01 02 03 04 05 06; do python scripts/step4_batch_extract.py data/actor$a outputs/actor$a; done
python scripts/step4_verify.py outputs/actor01 outputs/step3_fer_scores.csv   # actor 01 only: happy-clip reproduction
python scripts/step4_combine.py outputs
python scripts/step5_make_splits.py outputs
python scripts/step5_verify_split.py outputs

# 4. single-split models (train 01-04, validation 05) and the final actor-06 test
python scripts/step6_baseline.py outputs
python scripts/step7_bilstm.py outputs
cp outputs/bilstm_val_predictions.csv outputs/bilstm_val_predictions_original.csv
cp outputs/bilstm_training_curves.csv outputs/bilstm_training_curves_original.csv
python scripts/step8_checkpoints_and_shuffle.py outputs        # saves checkpoints + shuffled-frame control
python scripts/step9_final_test.py outputs                     # frozen models, actor 06; run once

# 5. six-actor leave-one-actor-out study (pre-specified, 50-epoch budget)
python scripts/step10_make_cv_folds.py outputs                 # writes outputs/cv_folds.csv
for f in 1 2 3 4 5; do python scripts/step11_cv_fold.py outputs $f; done   # fold 6 reuses the single-split results from step 4
python scripts/step12_cv_aggregate.py outputs                  # out-of-fold predictions, per-actor macro-F1 / accuracy

# 6. exploratory: mean-feature MLP (50 epochs), then 300-epoch MLP and BiLSTMs
for f in 1 2 3 4 5 6; do python scripts/step13_mlp_fold.py outputs $f; done
python scripts/step14_mlp_aggregate.py outputs
for f in 1 2 3 4 5 6; do python scripts/step15_mlp_ext_fold.py outputs $f; done
python scripts/step16_mlp_ext_aggregate.py outputs
for f in 1 2 3 4 5 6; do python scripts/step17_bilstm_ext_fold.py outputs $f; done
python scripts/step18_bilstm_ext_aggregate.py outputs

# 7. exploratory: paired error analysis from the saved 300-epoch-window predictions (no training)
python scripts/step19_paired_error_analysis.py outputs         # writes outputs/error_analysis/ (tables.md, CSVs)
cat outputs/error_analysis/report_head.md outputs/error_analysis/tables.md > outputs/error_analysis/report.md
```

Training is on CPU and takes minutes (the per-fold loops can be run in parallel; on a multi-core machine each stage took a few minutes). Checks built into the scripts: every clip has the expected number of predictions, the fold-6 and 50-epoch-window results reproduce earlier runs exactly, and shuffled frames keep identical per-video feature means. The same pinned versions (`requirements.txt`) reproduced results exactly when I reran the ordered seeds.

## Layout

| path | contents |
|---|---|
| `scripts/step1_*` - `step19_*` | one script per stage (`step3_fer_features.py` is an earlier version superseded by `step3_fer_scores.py`) |
| `outputs/X_all.npy` | features, `[360, 10, 7]`; with `mask_all.npy`, `frame_idx_all.npy`, `n_faces_all.npy` |
| `outputs/manifest_all.csv`, `split_manifest.csv`, `cv_folds.csv` | array row -> filename, actor, emotion; single split; six-fold roles |
| `outputs/dataset_actor_split.npz` | X, y, mask, actor, split, class names in one file |
| `outputs/baseline_*`, `bilstm_*`, `checkpoints/`, `final_test_*` | single-split baseline, BiLSTM checkpoints, predictions and the actor-06 test results |
| `outputs/cv/`, `cv_oof_test_predictions_long.csv`, `cv_metrics_*.csv` | six-fold study: per-fold models/logs, out-of-fold predictions (7 per clip), per-actor metrics |
| `outputs/cv_mlp*/`, `outputs/cv_bilstm_ext300/`, `cv_*ext300*` | exploratory MLP and 300-epoch runs: checkpoints, curves, selected epochs, predictions |
| `outputs/cv_*plan_frozen.md` | analysis plans written before each study stage was run |
| `outputs/error_analysis/` | paired error analysis: `report.md`, paired counts, per-class F1, consistent-disagreement clip lists |
| `outputs/frame_permutations_*` | the shuffle permutations (train/val/test) |
| `outputs/*.png` | sampled frames, FER contact sheet, two-face detection checks |
