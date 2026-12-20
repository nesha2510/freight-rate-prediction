"""Freight rate model: cleaning, features, models, temporal validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

EQUIP = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
HGB_FEATURES = ["ld", "eq", "weight", "mi"] + GEO
EWM_ALPHA = 0.01  # chosen by rolling-origin CV (0.01-0.02 both beat the raw index)
OUTLIER_LOG_THRESHOLD = 0.5  # |log residual| > 0.5 => rate off by >1.65x


def load(data_dir: str):
    train = pd.read_csv(f"{data_dir}/train_test.csv", parse_dates=["date"])
    val = pd.read_csv(f"{data_dir}/validation.csv", parse_dates=["date"])
    return train, val


class Featurizer:
    """Fit on labelled data only for weight median; market index per date uses
    feature columns (never labels) so it can also use validation-period dates."""

    def __init__(self, train: pd.DataFrame, extra_feature_frames=()):
        self.weight_median = train["weight"].abs().median()
        frames = [train[["date", "market_index"]]] + [f[["date", "market_index"]] for f in extra_feature_frames]
        self.mi_by_date = pd.concat(frames).groupby("date")["market_index"].mean().sort_index()
        # Daily price level is a smooth latent series; the same-day mean market index is a noisy proxy
        # for it, a slow EWM of the index is a stable one. Their geometric mean worked best in CV.
        # Uses only feature columns (no labels), and is causal, so it is valid for future dates.
        ewm = np.exp(np.log(self.mi_by_date).ewm(alpha=EWM_ALPHA).mean())
        self.mi_blend = np.sqrt(self.mi_by_date * ewm)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["weight_missing"] = d["weight"].isna().astype(int)
        d["weight"] = d["weight"].abs().fillna(self.weight_median)  # sign errors -> abs, NaN -> median
        d["mi"] = d["date"].map(self.mi_blend)  # date-level, so row-level NaNs in market_index don't matter
        d["ld"] = np.log(d["distance"])
        d["eq"] = d["equipment"].map(EQUIP)
        return d


def hgb(loss="squared_error", iters=500):
    return HistGradientBoostingRegressor(
        loss=loss, max_iter=iters, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, random_state=0,
    )


def spline_ridge():
    ct = ColumnTransformer([
        ("spl", SplineTransformer(n_knots=8, degree=3), ["ld", "weight", "mi"]),
        ("ohe", OneHotEncoder(handle_unknown="ignore"), ["equipment", "pickup", "delivery"]),
    ])
    return make_pipeline(ct, Ridge(alpha=1.0))


def flag_outliers(X: pd.DataFrame, y_log: pd.Series) -> pd.Series:
    """True for rows whose target is a corrupted value. Uses a robust (absolute
    loss) model so the outliers themselves do not drag the fit."""
    m = hgb("absolute_error", 200).fit(X[HGB_FEATURES], y_log)
    return np.abs(y_log - m.predict(X[HGB_FEATURES])) > OUTLIER_LOG_THRESHOLD


class RateModel:
    """Blend of gradient boosting and spline-ridge on log(rate), trained after
    removing corrupted target rows."""

    def fit(self, X: pd.DataFrame, rate: pd.Series):
        y = np.log(rate)
        self.outliers_ = flag_outliers(X, y)
        Xc, yc = X[~self.outliers_], y[~self.outliers_]
        self.gbm_ = hgb().fit(Xc[HGB_FEATURES], yc)
        self.lin_ = spline_ridge().fit(Xc, yc)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p = 0.5 * self.gbm_.predict(X[HGB_FEATURES]) + 0.5 * self.lin_.predict(X)
        return np.exp(p)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE_%": 100 * np.abs(e / y).mean(), "MdAPE_%": 100 * np.median(np.abs(e / y)),
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()}
