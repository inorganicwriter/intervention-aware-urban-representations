"""Baselines for predicting station response labels in held-out cities.

* :mod:`.tasks` - unit-level prediction tasks from released labels, feature
  sets (pre-opening state, AlphaEarth embeddings) and shared city folds;
* :mod:`.models` - label regressors (train mean, pre-trend, ridge, kNN,
  LightGBM) and panel-level causal learners (T-/X-learner, optional causal
  forest) that never see the constructed labels;
* :mod:`.evaluate` - out-of-fold predictions and metrics, each reported for
  real labels and for the placebo floor, including a label-free targeting
  uplift computed from raw outcome changes only.
"""
