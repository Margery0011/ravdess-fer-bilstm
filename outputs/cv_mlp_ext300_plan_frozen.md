# Frozen addendum 2: extended-budget mean-feature MLP (EXPLORATORY, labelled separately; original 50-epoch MLP results are preserved unchanged)

- Only change vs outputs/cv_mlp_plan_frozen.md: maximum training budget 50 -> 300 epochs. Everything else identical (same six folds, seeds 0/1/2,
  7 unscaled time-mean features, 7->16->ReLU->8, default init, batch 16, Adam 0.001, cross-entropy).
- One 300-epoch run per fold and seed. Record full train/validation loss curves. Select two checkpoints from the same run:
  minimum validation loss within epochs 1-50 (must reproduce the original run) and within epochs 1-300.
- Report: paired change (extended 300-window minus original 50-epoch MLP) in held-out macro-F1 and accuracy per actor, averaged over seeds; side by side with LR and shuffled BiLSTM;
  number of the 18 runs that select epoch 300.
- The protocol is not changed after inspecting held-out results.
