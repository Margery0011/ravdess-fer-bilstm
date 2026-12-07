## Matching and integrity
- ordered: 1080 rows; per seed clips = [360, 360, 360], unique = [360, 360, 360]
- shuffled: 1080 rows; per seed clips = [360, 360, 360], unique = [360, 360, 360]
- mlp: 1080 rows; per seed clips = [360, 360, 360], unique = [360, 360, 360]
- identical (fold, actor, filename, seed) keys across all three models: True (1080 keys = 360 clips x 3 seeds)
- true labels agree across models: True
- seeds treated as repeated predictions on the same 360 clips; all counts below are computed per actor and seed, then averaged over seeds within actor.

## Paired correctness counts (mean over 3 seeds, 60 clips per actor)

### ordered BiLSTM vs mean-feature MLP  (A = ordered, B = mlp)
| actor | both correct | only ordered | only mlp | both wrong | net (A-B) clips | net / 60 = acc diff |
|---|---|---|---|---|---|---|
| 1 | 26.67 | 3.33 | 5.67 | 24.33 | -2.33 | -0.039 |
| 2 | 29.67 | 5.67 | 3.67 | 21.00 | 2.00 | +0.033 |
| 3 | 22.67 | 5.67 | 2.33 | 29.33 | 3.33 | +0.056 |
| 4 | 31.33 | 2.67 | 4.67 | 21.33 | -2.00 | -0.033 |
| 5 | 23.33 | 5.00 | 4.67 | 27.00 | 0.33 | +0.006 |
| 6 | 29.33 | 5.33 | 8.67 | 16.67 | -3.33 | -0.056 |
| all | 27.17 | 4.61 | 4.94 | 23.28 | -0.33 | -0.006 |

- identity check: (only A − only B)/60 equals the accuracy difference for all 18 actor-seed pairs: True; for the six actor means (vs cv_metrics_all_models.csv): True

### ordered vs shuffled BiLSTM  (A = ordered, B = shuffled)
| actor | both correct | only ordered | only shuffled | both wrong | net (A-B) clips | net / 60 = acc diff |
|---|---|---|---|---|---|---|
| 1 | 25.67 | 4.33 | 3.67 | 26.33 | 0.67 | +0.011 |
| 2 | 31.00 | 4.33 | 4.00 | 20.67 | 0.33 | +0.006 |
| 3 | 24.33 | 4.00 | 2.67 | 29.00 | 1.33 | +0.022 |
| 4 | 30.33 | 3.67 | 2.67 | 23.33 | 1.00 | +0.017 |
| 5 | 24.67 | 3.67 | 4.67 | 27.00 | -1.00 | -0.017 |
| 6 | 29.67 | 5.00 | 4.00 | 21.33 | 1.00 | +0.017 |
| all | 27.61 | 4.17 | 3.61 | 24.61 | 0.56 | +0.009 |

- identity check: (only A − only B)/60 equals the accuracy difference for all 18 actor-seed pairs: True; for the six actor means (vs cv_metrics_all_models.csv): True

## Per-class F1 (computed within actor and seed, then averaged over 3 seeds)
- check: mean of the 8 per-class F1 equals the previously reported macro-F1 for every model and actor: True

### Actor 03  (examined first)
| class | ordered | shuffled | MLP | ord-MLP | ord-shuf |
|---|---|---|---|---|---|
| neutral | 0.587 | 0.419 | 0.000 | 0.587 | 0.168 |
| calm | 0.134 | 0.160 | 0.137 | -0.003 | -0.026 |
| happy | 0.448 | 0.448 | 0.448 | 0.000 | 0.000 |
| sad | 0.650 | 0.694 | 0.678 | -0.028 | -0.044 |
| angry | 0.460 | 0.414 | 0.263 | 0.198 | 0.046 |
| fearful | 0.294 | 0.261 | 0.458 | -0.164 | 0.033 |
| disgust | 0.753 | 0.779 | 0.707 | 0.045 | -0.027 |
| surprised | 0.196 | 0.061 | 0.000 | 0.196 | 0.135 |
| macro-F1 | 0.440 | 0.404 | 0.336 | 0.104 | 0.036 |

main true→predicted confusions (average clips per seed; 8 clips per class, except neutral which has 4):
- ordered: happ→calm 5.3, calm→angr 3.7, surp→disg 2.7, calm→sad 2.3
- shuffled: happ→calm 5.3, calm→angr 4.3, surp→fear 2.7, surp→disg 2.7
- mlp: happ→calm 5.7, calm→angr 5.0, neut→angr 4.0, surp→fear 3.0

### Actor 04  (examined first)
| class | ordered | shuffled | MLP | ord-MLP | ord-shuf |
|---|---|---|---|---|---|
| neutral | 0.000 | 0.000 | 0.095 | -0.095 | 0.000 |
| calm | 0.226 | 0.174 | 0.137 | 0.089 | 0.053 |
| happy | 0.730 | 0.706 | 0.696 | 0.035 | 0.024 |
| sad | 0.554 | 0.567 | 0.526 | 0.027 | -0.013 |
| angry | 0.061 | 0.000 | 0.061 | 0.000 | 0.061 |
| fearful | 0.670 | 0.625 | 0.762 | -0.092 | 0.045 |
| disgust | 0.800 | 0.614 | 0.963 | -0.163 | 0.186 |
| surprised | 0.697 | 0.750 | 0.775 | -0.078 | -0.054 |
| macro-F1 | 0.467 | 0.429 | 0.502 | -0.035 | 0.038 |

main true→predicted confusions (average clips per seed; 8 clips per class, except neutral which has 4):
- ordered: calm→happ 6.0, angr→surp 5.0, neut→calm 3.0, sad→fear 2.0
- shuffled: calm→happ 6.7, angr→surp 4.3, neut→calm 3.0, sad→fear 2.3
- mlp: calm→happ 7.0, angr→surp 4.3, sad→fear 2.7, neut→calm 2.7

### Actor 01
| class | ordered | shuffled | MLP | ord-MLP | ord-shuf |
|---|---|---|---|---|---|
| neutral | 0.434 | 0.349 | 0.344 | 0.089 | 0.085 |
| calm | 0.791 | 0.763 | 0.708 | 0.083 | 0.028 |
| happy | 0.978 | 1.000 | 1.000 | -0.022 | -0.022 |
| sad | 0.487 | 0.451 | 0.528 | -0.041 | 0.036 |
| angry | 0.404 | 0.327 | 0.489 | -0.085 | 0.077 |
| fearful | 0.097 | 0.056 | 0.218 | -0.121 | 0.042 |
| disgust | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| surprised | 0.433 | 0.392 | 0.500 | -0.067 | 0.041 |
| macro-F1 | 0.453 | 0.417 | 0.473 | -0.020 | 0.036 |

main true→predicted confusions (average clips per seed; 8 clips per class, except neutral which has 4):
- ordered: disg→sad 5.7, fear→sad 3.7, angr→neut 2.7, fear→surp 2.3
- shuffled: disg→sad 6.7, fear→sad 3.7, surp→sad 3.0, fear→surp 3.0
- mlp: fear→sad 5.7, disg→sad 5.0, disg→fear 3.0, neut→calm 2.7

### Actor 02
| class | ordered | shuffled | MLP | ord-MLP | ord-shuf |
|---|---|---|---|---|---|
| neutral | 0.559 | 0.539 | 0.586 | -0.027 | 0.020 |
| calm | 0.424 | 0.525 | 0.498 | -0.074 | -0.101 |
| happy | 0.956 | 0.978 | 0.853 | 0.102 | -0.022 |
| sad | 0.333 | 0.359 | 0.325 | 0.008 | -0.025 |
| angry | 0.061 | 0.000 | 0.000 | 0.061 | 0.061 |
| fearful | 0.411 | 0.275 | 0.359 | 0.052 | 0.136 |
| disgust | 0.908 | 0.952 | 0.883 | 0.025 | -0.044 |
| surprised | 0.869 | 0.879 | 0.908 | -0.039 | -0.010 |
| macro-F1 | 0.565 | 0.563 | 0.552 | 0.014 | 0.002 |

main true→predicted confusions (average clips per seed; 8 clips per class, except neutral which has 4):
- ordered: angr→fear 6.0, calm→neut 5.7, sad→fear 5.3, fear→sad 2.7
- shuffled: angr→fear 5.0, fear→sad 4.3, sad→fear 3.7, calm→neut 3.7
- mlp: angr→fear 6.0, sad→fear 5.3, calm→neut 4.7, fear→sad 3.7

### Actor 05
| class | ordered | shuffled | MLP | ord-MLP | ord-shuf |
|---|---|---|---|---|---|
| neutral | 0.111 | 0.299 | 0.000 | 0.111 | -0.188 |
| calm | 0.373 | 0.539 | 0.385 | -0.012 | -0.167 |
| happy | 0.729 | 0.755 | 0.750 | -0.021 | -0.026 |
| sad | 0.067 | 0.000 | 0.133 | -0.067 | 0.067 |
| angry | 0.217 | 0.243 | 0.410 | -0.193 | -0.026 |
| fearful | 0.251 | 0.067 | 0.067 | 0.184 | 0.184 |
| disgust | 0.879 | 0.879 | 0.769 | 0.109 | 0.000 |
| surprised | 0.583 | 0.548 | 0.593 | -0.010 | 0.035 |
| macro-F1 | 0.401 | 0.416 | 0.388 | 0.013 | -0.015 |

main true→predicted confusions (average clips per seed; 8 clips per class, except neutral which has 4):
- ordered: fear→surp 6.0, calm→happ 3.7, neut→calm 3.3, angr→surp 3.3
- shuffled: fear→surp 7.7, angr→surp 3.7, calm→happ 3.0, sad→neut 2.7
- mlp: fear→surp 7.0, sad→calm 5.0, neut→calm 4.0, angr→calm 3.0

### Actor 06
| class | ordered | shuffled | MLP | ord-MLP | ord-shuf |
|---|---|---|---|---|---|
| neutral | 0.841 | 0.800 | 0.000 | 0.841 | 0.041 |
| calm | 0.219 | 0.252 | 0.392 | -0.172 | -0.032 |
| happy | 0.941 | 0.943 | 0.941 | 0.000 | -0.002 |
| sad | 0.564 | 0.666 | 0.623 | -0.058 | -0.101 |
| angry | 0.408 | 0.272 | 0.617 | -0.209 | 0.136 |
| fearful | 0.396 | 0.454 | 0.626 | -0.230 | -0.058 |
| disgust | 0.910 | 0.928 | 0.961 | -0.050 | -0.017 |
| surprised | 0.316 | 0.185 | 0.222 | 0.094 | 0.131 |
| macro-F1 | 0.575 | 0.562 | 0.548 | 0.027 | 0.012 |

main true→predicted confusions (average clips per seed; 8 clips per class, except neutral which has 4):
- ordered: calm→sad 4.3, surp→angr 3.3, fear→angr 3.3, angr→calm 3.0
- shuffled: surp→angr 4.7, angr→calm 3.7, fear→angr 2.7, calm→angr 2.3
- mlp: surp→angr 6.7, calm→sad 4.7, neut→calm 4.0, fear→angr 2.3

## Per-class F1 difference across all six actors

ordered − MLP:
| class | mean over actors | actors positive | actors negative |
|---|---|---|---|
| neutral | +0.251 | 4 | 2 |
| calm | -0.015 | 2 | 4 |
| happy | +0.016 | 2 | 2 |
| sad | -0.026 | 2 | 4 |
| angry | -0.038 | 2 | 3 |
| fearful | -0.062 | 2 | 4 |
| disgust | -0.006 | 3 | 2 |
| surprised | +0.016 | 2 | 4 |


ordered − shuffled:
| class | mean over actors | actors positive | actors negative |
|---|---|---|---|
| neutral | +0.021 | 4 | 1 |
| calm | -0.041 | 2 | 4 |
| happy | -0.008 | 1 | 4 |
| sad | -0.013 | 2 | 4 |
| angry | +0.059 | 5 | 1 |
| fearful | +0.064 | 5 | 1 |
| disgust | +0.016 | 1 | 3 |
| surprised | +0.047 | 4 | 2 |


## Clips with a consistent difference across all three seeds

### ordered BiLSTM vs mean-feature MLP: ordered right & mlp wrong in all 3 seeds = 8 clips; mlp right & ordered wrong in all 3 seeds = 4 clips

**ordered correct, mlp wrong** (8 clips)
| actor | filename | true | wrong model predicted (3 seeds) |
|---|---|---|---|
| 01 | 02-01-01-01-01-01-01.mp4 | neutral | calm, calm, calm |
| 03 | 02-01-01-01-01-01-03.mp4 | neutral | angry, angry, angry |
| 03 | 02-01-05-01-01-02-03.mp4 | angry | disgust, disgust, disgust |
| 03 | 02-01-08-02-01-02-03.mp4 | surprised | fearful, fearful, fearful |
| 05 | 02-01-03-02-01-01-05.mp4 | happy | surprised, surprised, surprised |
| 06 | 02-01-01-01-01-02-06.mp4 | neutral | calm, calm, calm |
| 06 | 02-01-01-01-02-01-06.mp4 | neutral | calm, calm, calm |
| 06 | 02-01-01-01-02-02-06.mp4 | neutral | calm, calm, calm |

**mlp correct, ordered wrong** (4 clips)
| actor | filename | true | wrong model predicted (3 seeds) |
|---|---|---|---|
| 02 | 02-01-02-02-01-02-02.mp4 | calm | neutral, neutral, neutral |
| 03 | 02-01-06-01-01-02-03.mp4 | fearful | angry, surprised, sad |
| 06 | 02-01-06-02-02-01-06.mp4 | fearful | angry, disgust, surprised |
| 06 | 02-01-06-02-02-02-06.mp4 | fearful | angry, disgust, surprised |

per actor:
| actor | ordered-only | mlp-only |
|---|---|---|
| 1 | 1 | 0 |
| 2 | 0 | 1 |
| 3 | 3 | 1 |
| 4 | 0 | 0 |
| 5 | 1 | 0 |
| 6 | 3 | 2 |


### ordered vs shuffled BiLSTM: ordered right & shuffled wrong in all 3 seeds = 1 clips; shuffled right & ordered wrong in all 3 seeds = 1 clips

**ordered correct, shuffled wrong** (1 clips)
| actor | filename | true | wrong model predicted (3 seeds) |
|---|---|---|---|
| 05 | 02-01-03-02-01-01-05.mp4 | happy | fearful, surprised, surprised |

**shuffled correct, ordered wrong** (1 clips)
| actor | filename | true | wrong model predicted (3 seeds) |
|---|---|---|---|
| 06 | 02-01-06-02-02-01-06.mp4 | fearful | angry, disgust, surprised |

per actor:
| actor | ordered-only | shuffled-only |
|---|---|---|
| 1 | 0 | 0 |
| 2 | 0 | 0 |
| 3 | 0 | 0 |
| 4 | 0 | 0 |
| 5 | 1 | 0 |
| 6 | 0 | 1 |
