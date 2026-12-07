# Frozen addendum 3: extended-budget BiLSTMs (EXPLORATORY, labelled separately; original 50-epoch results preserved unchanged)

- Only change vs the original BiLSTM protocol: maximum training budget 50 -> 300 epochs. Same six folds, permutations (default_rng([12345, row])), architecture,
  Adam 0.001, batch 16, seeds 0/1/2, cross-entropy, same train/validation/test actors.
- 36 fits = 6 folds x {ordered, shuffled} x 3 seeds, one run each. From each curve select the min-validation-loss checkpoint within epochs 1-50 and 1-300.
- Window 1-50 must reproduce the original selected epoch, weights and held-out predictions; any discrepancy is flagged before interpretation.
- Report per test actor: extended MLP, extended shuffled BiLSTM, extended ordered BiLSTM macro-F1 and the paired ordered-minus-shuffled difference (mean over seeds), beside the original 50-epoch difference.
  Accuracy is secondary. Per-clip predictions saved at full float precision. Protocol not changed after inspecting held-out results.
