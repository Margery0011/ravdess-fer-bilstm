# Frozen cross-actor evaluation plan (frozen before folds 1-5 were run)

- Folds: outputs/cv_folds.csv (sha256 df55f389defc1d60084b36c602c61aa841a01ec66eb8b1868930220b953b9205). Test actor t, validation actor = previous actor (cyclic), other four train. Fold 6 = original split.
- Fixed: 10 frames, 7 FER features, baseline (time-mean + multinomial logistic regression, L2, C=1.0, lbfgs, max_iter=100, no scaling, no class weights),
  BiLSTM (1 layer, 16 units/direction, concat final states, Adam 1e-3, batch 16, <=50 epochs, lowest-validation-loss checkpoint), seeds 0/1/2,
  shuffle rule default_rng([12345, manifest row]).permutation(10) applied to train, validation and test videos.
- Fold 6: reuse the frozen baseline, checkpoints and saved test predictions; verify against the original counts.
- Primary: per test actor, macro-F1 of baseline, ordered (mean over seeds), shuffled (mean over seeds), and mean paired ordered-minus-shuffled difference over seeds.
  Report all six actor differences, mean, range, and number positive/zero/negative. Differences computed before rounding.
- Secondary: accuracy, same layout. Exploratory: fearful recall (8 clips per actor).
- No settings change during the run.
