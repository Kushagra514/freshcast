"""Forecasting models: simple baselines + a global LightGBM.

LightGBM learns a *scale-free* target y / (rm28 + eps) with sample weight (rm28 + eps). For the L1
objective, this weighted loss equals the absolute error in original units, so training optimises
the same thing WAPE measures, while one model serves fast and slow SKUs alike.
Quantile models use the same trick with the pinball loss.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl

from freshcast.features import CAT_FEATURES, EPS, feature_names


def seasonal_naive(df: pl.DataFrame) -> np.ndarray:
    return df["lag_dow1"].to_numpy()


def moving_average(df: pl.DataFrame) -> np.ndarray:
    return df["rm7"].to_numpy()


DEFAULT_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=1.0,
    cat_smooth=20,
    max_cat_to_onehot=8,
    verbose=-1,
    num_threads=0,
)


class GlobalLGBM:
    def __init__(self, objective: str = "l1", alpha: float | None = None, rounds: int = 600, **params):
        self.params = {**DEFAULT_PARAMS, **params, "objective": objective}
        if alpha is not None:
            self.params["alpha"] = alpha
        self.rounds = rounds
        self.booster: lgb.Booster | None = None
        self.features: list[str] = []

    @staticmethod
    def _scale(df: pl.DataFrame) -> np.ndarray:
        return df["rm28"].to_numpy() + EPS

    def _matrix(self, df: pl.DataFrame):
        return df.select(self.features).to_pandas()

    def fit(self, train: pl.DataFrame, valid: pl.DataFrame | None = None) -> GlobalLGBM:
        self.features = feature_names(train)
        sc = self._scale(train)
        dtrain = lgb.Dataset(
            self._matrix(train),
            train["y"].to_numpy() / sc,
            weight=sc,
            categorical_feature=CAT_FEATURES,
            free_raw_data=True,
        )
        sets, cbs = [dtrain], [lgb.log_evaluation(100)]
        if valid is not None:
            vs = self._scale(valid)
            sets.append(
                lgb.Dataset(
                    self._matrix(valid),
                    valid["y"].to_numpy() / vs,
                    weight=vs,
                    categorical_feature=CAT_FEATURES,
                    reference=dtrain,
                )
            )
            cbs.append(lgb.early_stopping(50, verbose=False))
        self.booster = lgb.train(self.params, dtrain, self.rounds, valid_sets=sets, callbacks=cbs)
        if valid is not None:
            self.rounds = self.booster.best_iteration or self.rounds
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        assert self.booster is not None
        raw = self.booster.predict(self._matrix(df), num_iteration=self.rounds)
        return np.maximum(raw, 0) * self._scale(df)

    def importance(self, top: int = 15) -> list[tuple[str, float]]:
        gain = self.booster.feature_importance("gain")
        order = np.argsort(gain)[::-1][:top]
        return [(self.features[i], float(gain[i] / gain.sum())) for i in order]
