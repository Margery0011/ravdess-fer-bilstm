# Frozen addendum: mean-feature MLP control (fixed before any MLP was trained)

- Input: the same 7 time-averaged FER features as the logistic-regression baseline (mean over the 10 frames), unscaled.
- Model: Linear(7,16) -> ReLU -> Linear(16,8) logits; PyTorch default initialization.
- Training: cross-entropy, Adam lr 0.001, batch size 16, up to 50 epochs, seeds 0/1/2 (seed sets python/numpy/torch and the shuffling generator, as for the BiLSTM).
- Checkpoint: lowest validation loss on the fold's validation actor. Same six folds as outputs/cv_folds.csv (all six trained fresh; no frozen MLP exists for fold 6).
- Primary metric: per-test-actor macro-F1; secondary: accuracy. Compared side by side with mean-feature logistic regression, shuffled BiLSTM and ordered BiLSTM (existing results).
- Settings are not changed after seeing results.
