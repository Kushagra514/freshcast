"""Load FreshRetailNet-50K into dense tensors.

The raw parquet has one row per (store, product, day) with 24-hour list columns.
Everything downstream works on dense arrays indexed [series, day, hour], which is
~10x faster than row-wise processing and makes the censoring logic easy to read.

Conventions (verified in notebooks/explore, see README):
  * ``stock[..., h] == 1`` means the SKU was OUT OF STOCK during hour h.
  * ``sales`` are normalised units (the dataset is anonymised), daily total = sum of hours.
  * ``discount`` is a price ratio: 1.0 = full price, 0.85 = 15% off.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

ID_COLS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
]
COVARIATES = [
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]
HOURS = 24
# Store operating window used for stockout statistics (paper uses hours 6-22).
OPEN_HOURS = slice(6, 23)


@dataclass
class Panel:
    """Dense panel of S series x D days (x 24 hours)."""

    ids: pl.DataFrame  # S rows, one per series, in tensor order
    dates: np.ndarray  # D dates (numpy datetime64[D])
    sales: np.ndarray  # float32 [S, D, 24]
    stock: np.ndarray  # int8    [S, D, 24]  1 = out of stock
    cov: dict[str, np.ndarray]  # each float32 [S, D]
    n_train_days: int  # first n_train_days are the official train split

    @property
    def n_series(self) -> int:
        return self.sales.shape[0]

    @property
    def n_days(self) -> int:
        return self.sales.shape[1]

    @property
    def daily_sales(self) -> np.ndarray:
        return self.sales.sum(axis=2)

    @property
    def stockout_hours_open(self) -> np.ndarray:
        """Number of out-of-stock hours inside the operating window, [S, D]."""
        return self.stock[:, :, OPEN_HOURS].sum(axis=2)


def _read(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path).with_columns(pl.col("dt").str.to_date())


def load_panel(raw_dir: str | Path = "data/raw", cache_dir: str | Path | None = "data/processed") -> Panel:
    """Load the panel, using a validated .npz cache after the first call."""
    if cache_dir is not None:
        cache = Path(cache_dir)
        npz, ids_path = cache / "panel.npz", cache / "ids.parquet"
        if npz.exists() and ids_path.exists():
            z = np.load(npz)
            cov = {c: z[c] for c in COVARIATES}
            return Panel(pl.read_parquet(ids_path), z["dates"], z["sales"], z["stock"], cov, int(z["n_train_days"]))
        panel = _load_raw(Path(raw_dir))
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(
            npz, dates=panel.dates, sales=panel.sales, stock=panel.stock, n_train_days=panel.n_train_days, **panel.cov
        )
        panel.ids.write_parquet(ids_path)
        return panel
    return _load_raw(Path(raw_dir))


def _load_raw(raw_dir: Path) -> Panel:
    train = _read(raw_dir / "train.parquet")
    eval_ = _read(raw_dir / "eval.parquet")
    n_train_days = train["dt"].n_unique()
    df = pl.concat([train, eval_]).sort(["store_id", "product_id", "dt"])

    dates = np.array(df["dt"].unique().sort().to_numpy(), dtype="datetime64[D]")
    n_days = len(dates)
    n_rows = df.height
    if n_rows % n_days:
        raise ValueError("panel is not rectangular: some series miss days")
    n_series = n_rows // n_days

    def tensor(col: str, dtype) -> np.ndarray:
        arr = df[col].list.to_array(HOURS).to_numpy().astype(dtype, copy=False)
        return arr.reshape(n_series, n_days, HOURS)

    sales = tensor("hours_sale", np.float32)
    stock = tensor("hours_stock_status", np.int8)
    cov = {c: df[c].to_numpy().astype(np.float32).reshape(n_series, n_days) for c in COVARIATES}
    ids = df.select(ID_COLS).gather_every(n_days)
    panel = Panel(ids, dates, sales, stock, cov, n_train_days)
    validate(panel, df)
    return panel


def validate(panel: Panel, df: pl.DataFrame) -> None:
    """Cheap data contracts. Fail loudly instead of training on garbage."""
    s = panel
    # every series has a contiguous, identical date index
    first_dates = df["dt"].gather_every(s.n_days).to_numpy()
    assert (first_dates == first_dates[0]).all(), "series start on different dates"
    assert np.all(np.diff(s.dates).astype(int) == 1), "dates are not contiguous"
    # ids are constant within a series
    per_series = df.select(["store_id", "product_id"]).to_numpy().reshape(s.n_series, s.n_days, 2)
    assert (per_series == per_series[:, :1]).all(), "ids change inside a series"
    # value ranges
    assert np.isfinite(s.sales).all() and (s.sales >= 0).all(), "bad sales values"
    assert set(np.unique(s.stock)) <= {0, 1}, "stock status must be 0/1"
    assert np.allclose(s.sales.sum(2), df["sale_amount"].to_numpy().reshape(s.n_series, s.n_days), atol=1e-3)
    for name, arr in s.cov.items():
        assert np.isfinite(arr).all(), f"non-finite covariate {name}"
