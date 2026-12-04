"""Baseline predictors.

Label regressors implement ``fit(x, y, groups) / predict(x)``; ``groups`` are
city codes, used for inner leave-city tuning so hyperparameters never see the
held-out cities. Causal learners implement ``fit(x, change, treated, groups) /
predict(x)`` and are trained on raw outcome changes of treated cells
(``treated=1``) and pseudo-treated donor cells (``treated=0``), not on labels.

Missing feature values (e.g. AlphaEarth before 2017) are mean-imputed with a
missing indicator for the linear and neighbour models; LightGBM handles them
natively.
"""

from __future__ import annotations

import numpy as np


class Prep:
    """Train-only standardization with mean imputation and missing indicators."""

    def fit(self, x: np.ndarray) -> Prep:
        finite = np.isfinite(x)
        self.keep = finite.any(axis=0)
        x = x[:, self.keep]
        finite = finite[:, self.keep]
        self.mean = np.nanmean(x, axis=0)
        filled = np.where(finite, x, self.mean)
        self.std = filled.std(axis=0)
        self.std = np.where(self.std > 1e-12, self.std, 1.0)
        self.flag = (~finite).any(axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = x[:, self.keep]
        finite = np.isfinite(x)
        z = (np.where(finite, x, self.mean) - self.mean) / self.std
        if self.flag.any():
            z = np.hstack([z, (~finite[:, self.flag]).astype(float)])
        return z


def inner_folds(groups: np.ndarray, n_folds: int = 3) -> np.ndarray | None:
    """Fold index per row with whole groups (cities) held out; None if too few groups."""
    unique = np.unique(groups)
    if len(unique) < n_folds:
        return None
    fold_of = {g: i % n_folds for i, g in enumerate(unique)}
    return np.array([fold_of[g] for g in groups])


def _tune(make, grid, x, y, groups):
    """Pick the grid value with the lowest inner leave-city MSE (first value if untunable)."""
    folds = inner_folds(groups)
    if folds is None or len(grid) == 1:
        return grid[0]
    best, best_mse = grid[0], np.inf
    for value in grid:
        error = 0.0
        for fold in np.unique(folds):
            held = folds == fold
            model = make(value).fit(x[~held], y[~held], groups[~held])
            error += float(((model.predict(x[held]) - y[held]) ** 2).sum())
        if error < best_mse:
            best, best_mse = value, error
    return best


class TrainMean:
    name = "train_mean"

    def fit(self, x, y, groups=None):
        self.value = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.value)


class _RidgeFixed:
    def __init__(self, alpha: float):
        self.alpha = alpha

    def fit(self, x, y, groups=None):
        self.prep = Prep().fit(x)
        z = self.prep.transform(x)
        self.intercept = float(y.mean())
        if z.shape[1] == 0:  # no usable feature: reduces to the training mean
            self.beta = np.zeros(0)
            return self
        self.beta = np.linalg.solve(z.T @ z + self.alpha * np.eye(z.shape[1]), z.T @ (y - self.intercept))
        return self

    def predict(self, x):
        return self.prep.transform(x) @ self.beta + self.intercept


class Ridge:
    name = "ridge"

    def __init__(self, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
        self.alphas = tuple(alphas)

    def fit(self, x, y, groups):
        self.alpha = _tune(_RidgeFixed, self.alphas, x, y, groups)
        self.model = _RidgeFixed(self.alpha).fit(x, y)
        return self

    def predict(self, x):
        return self.model.predict(x)


class _KNNFixed:
    def __init__(self, k: int):
        self.k = k

    def fit(self, x, y, groups=None):
        self.prep = Prep().fit(x)
        self.z = self.prep.transform(x)
        self.y = np.asarray(y, dtype=float)
        return self

    def predict(self, x):
        q = self.prep.transform(x)
        k = min(self.k, len(self.y))
        out = np.empty(len(q))
        for start in range(0, len(q), 2048):
            block = q[start:start + 2048]
            d = (block**2).sum(1)[:, None] - 2 * block @ self.z.T + (self.z**2).sum(1)[None, :]
            idx = np.argpartition(d, k - 1, axis=1)[:, :k]
            out[start:start + len(block)] = self.y[idx].mean(axis=1)
        return out


class KNN:
    """Analog stations: mean response of the k most similar training cells."""

    name = "knn"

    def __init__(self, ks=(5, 10, 25, 50, 100)):
        self.ks = tuple(ks)

    def fit(self, x, y, groups):
        self.k = _tune(_KNNFixed, self.ks, x, y, groups)
        self.model = _KNNFixed(self.k).fit(x, y)
        return self

    def predict(self, x):
        return self.model.predict(x)


class LightGBM:
    """Gradient-boosted trees; rounds chosen by early stopping on held-out training cities."""

    name = "lightgbm"

    def __init__(self, seed: int = 0, max_rounds: int = 2000, params: dict | None = None):
        self.seed, self.max_rounds = seed, max_rounds
        self.params = {
            "objective": "regression", "learning_rate": 0.03, "num_leaves": 15,
            "min_data_in_leaf": 20, "feature_fraction": 0.8, "bagging_fraction": 0.8,
            "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "seed": seed,
            "deterministic": True, "num_threads": 4, **(params or {}),
        }

    def fit(self, x, y, groups):
        import lightgbm as lgb

        folds = inner_folds(groups, n_folds=5)
        rounds = 200
        if folds is not None:
            held = folds == 0
            train = lgb.Dataset(x[~held], y[~held])
            valid = lgb.Dataset(x[held], y[held], reference=train)
            booster = lgb.train(self.params, train, self.max_rounds, valid_sets=[valid],
                                callbacks=[lgb.early_stopping(100, verbose=False)])
            rounds = max(int(booster.best_iteration or self.max_rounds), 10)
        self.rounds = rounds
        self.booster = lgb.train(self.params, lgb.Dataset(x, y), rounds)
        return self

    def predict(self, x):
        return self.booster.predict(x)


# ---------------------------------------------------------------- causal learners


class TLearner:
    """tau(x) = mu1(x) - mu0(x), each outcome model fitted on raw changes."""

    name = "t_learner"

    def __init__(self, base):
        self.base = base

    def fit(self, x, change, treated, groups):
        t = treated.astype(bool)
        self.mu1 = self.base().fit(x[t], change[t], groups[t])
        self.mu0 = self.base().fit(x[~t], change[~t], groups[~t])
        return self

    def predict(self, x):
        return self.mu1.predict(x) - self.mu0.predict(x)


class XLearner:
    """Kunzel et al. (2019): imputed effects per arm, blended by the treated share."""

    name = "x_learner"

    def __init__(self, base):
        self.base = base

    def fit(self, x, change, treated, groups):
        t = treated.astype(bool)
        mu1 = self.base().fit(x[t], change[t], groups[t])
        mu0 = self.base().fit(x[~t], change[~t], groups[~t])
        self.tau1 = self.base().fit(x[t], change[t] - mu0.predict(x[t]), groups[t])
        self.tau0 = self.base().fit(x[~t], mu1.predict(x[~t]) - change[~t], groups[~t])
        self.g = float(t.mean())  # propensity weight; constant by design of the sample
        return self

    def predict(self, x):
        return self.g * self.tau0.predict(x) + (1 - self.g) * self.tau1.predict(x)


class CausalForest:
    """Wager & Athey (2018) via econml's CausalForestDML (optional dependency)."""

    name = "causal_forest"

    def __init__(self, seed: int = 0, n_estimators: int = 500):
        self.seed, self.n_estimators = seed, n_estimators

    @staticmethod
    def available() -> bool:
        import importlib.util

        return importlib.util.find_spec("econml") is not None

    def fit(self, x, change, treated, groups):
        from econml.dml import CausalForestDML

        self.prep = Prep().fit(x)
        self.model = CausalForestDML(discrete_treatment=True, n_estimators=self.n_estimators,
                                     random_state=self.seed, cv=3)
        self.model.fit(change, treated.astype(int), X=self.prep.transform(x), groups=groups)
        return self

    def predict(self, x):
        return np.ravel(self.model.effect(self.prep.transform(x)))
