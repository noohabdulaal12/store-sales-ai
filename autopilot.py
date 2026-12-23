import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor, Pool
    HAS_CAT = True
except ImportError:
    HAS_CAT = False


# Exact 6 chronological 16-day walk-forward folds (older -> newer, matching test.csv horizon)
WF_FOLDS = [
    ("F1_2016_Aug16_31",    pd.Timestamp("2016-08-16"), pd.Timestamp("2016-08-31")),
    ("F2_2016_Nov16_Dec1",  pd.Timestamp("2016-11-16"), pd.Timestamp("2016-12-01")),
    ("F3_2017_Feb16_Mar3",  pd.Timestamp("2017-02-16"), pd.Timestamp("2017-03-03")),
    ("F4_2017_May16_31",    pd.Timestamp("2017-05-16"), pd.Timestamp("2017-05-31")),
    ("F5_2017_Jul15_30",    pd.Timestamp("2017-07-15"), pd.Timestamp("2017-07-30")),
    ("F6_2017_Jul31_Aug15", pd.Timestamp("2017-07-31"), pd.Timestamp("2017-08-15")),
]

BASE_PARAMS = {
    "history_days": 1048,
    "decay_days": 600.0,
    "eq_weight": 0.25,
    "min_child_samples": 20,
    "subsample": 0.90,
    "colsample_bytree": 0.5407036759780526,
    "reg_alpha": 0.02,
    "reg_lambda": 0.5150463821755598,
    "family_weight": 0.15555838708578967,
}

L2_GRID = (1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2)
CAT_COLS = ["store_nbr", "family_code", "city_code", "state_code", "type_code", "dow"]
FAM_CAT_COLS = ["store_nbr", "city_code", "state_code", "type_code", "dow"]

# Full proven 52-feature wf_v7 backbone + targeted v4.1 fixes (roll14, nonzero_roll28, zero_rate28, dow_ratio, promo_lag7/ratio28, centered open-store YoY)
FEATURE_COLS = [
    "store_nbr", "cluster", "family_code", "city_code", "state_code", "type_code",
    "dow", "day", "month", "horizon", "is_weekend", "is_payday", "is_payday_after",
    "days_to_payday", "days_since_payday",
    "is_nat_holiday", "is_reg_holiday", "is_loc_holiday", "is_workday", "is_earthquake",
    "days_to_hol", "days_since_hol",
    "oil_ma7", "oil_diff7",
    "tx_lag_16", "tx_roll28_s16", "tx_dow_mean_s16", "tx_roll28_fresh",
    "promo_log", "promo_lag1", "promo_lag7", "promo_lead1", "promo_lead3",
    "promo_roll7", "promo_ratio28", "promo_next7_mean", "store_promo_total", "fam_promo_total",
    "y_lag_16", "y_lag_21", "y_lag_28", "y_lag_35", "y_lag_42", "y_lag_364", "y_lag_371",
    "y_roll7_s16", "y_roll14_s16", "y_roll28_s16", "y_roll56_s16", "y_std28_s16",
    "y_nonzero_roll28_s16", "y_zero_rate_28_s16",
    "y_trend_s16", "y_dow_mean_s16", "y_dow_ratio_s16", "y_dow_fresh",
    "y_roll7_fresh", "y_roll28_fresh",
    "yoy_roll7_mean", "yoy_surge",
]
FAM_FEATURE_COLS = [c for c in FEATURE_COLS if c != "family_code"]


def build_pure_l2_queue():
    """GPU-first, 3-architecture-first pure-L2 queue (LGB + XGB GPU + CAT GPU in first 3 slots)."""
    q = []
    if HAS_LGB:
        q.append(("lgb_l2_deep",       "lgb", {"resid": False, "seed": 202, "n_est": 1050, "lr": 0.040, "leaves": 127, "col": 0.50}))
    if HAS_XGB:
        q.append(("xgb_l2_resid",      "xgb", {"resid": True,  "seed": 77,  "n_est": 875,  "lr": 0.045, "depth": 8, "mcw": 25, "col": 0.54}))
    if HAS_CAT:
        q.append(("cat_l2_resid",      "cat", {"resid": True,  "seed": 77,  "iters": 2200, "lr": 0.050, "depth": 8, "l2": 5.0}))
    if HAS_LGB:
        q.append(("lgb_l2_resid",      "lgb", {"resid": True,  "seed": 77,  "n_est": 700,  "lr": 0.055, "leaves": 100, "col": 0.54}))
    if HAS_XGB:
        q.append(("xgb_l2_direct",     "xgb", {"resid": False, "seed": 42,  "n_est": 875,  "lr": 0.045, "depth": 8, "mcw": 25, "col": 0.54}))
    if HAS_LGB:
        q.append(("lgb_l2_deep_resid", "lgb", {"resid": True,  "seed": 101, "n_est": 1050, "lr": 0.040, "leaves": 127, "col": 0.50}))
    if HAS_CAT:
        q.append(("cat_l2_resid_d7",   "cat", {"resid": True,  "seed": 202, "iters": 2200, "lr": 0.050, "depth": 7, "l2": 6.0}))
    if HAS_XGB:
        q.append(("xgb_l2_d7_resid",   "xgb", {"resid": True,  "seed": 202, "n_est": 1050, "lr": 0.038, "depth": 7, "mcw": 25, "col": 0.55}))
    if HAS_CAT:
        q.append(("cat_l2_direct_d8",  "cat", {"resid": False, "seed": 42,  "iters": 2200, "lr": 0.050, "depth": 8, "l2": 5.0}))
    if HAS_LGB:
        q.append(("lgb_l2_direct",     "lgb", {"resid": False, "seed": 42,  "n_est": 700,  "lr": 0.060, "leaves": 100, "col": 0.54}))
    return q


def rmsle(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def atomic_save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def resolve_data_dir(user_arg: Path | None) -> Path:
    cands = []
    if user_arg is not None:
        cands.append(user_arg)
    cands.extend([Path("data"), Path("store-sales-time-series-forecasting"), Path(".")])
    for cand in cands:
        if (cand / "train.csv").exists() and (cand / "test.csv").exists():
            return cand
    raise FileNotFoundError(f"Could not locate train.csv and test.csv in: {cands}. Pass --data-dir <path>.")


def project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.ones(len(v), dtype=np.float64) / len(v)
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def solve_simplex_l2(P: np.ndarray, y: np.ndarray, l2_reg: float, n_iter: int = 450) -> np.ndarray:
    """Pure-NumPy FISTA solver for convex simplex blend weights (zero SciPy dependency)."""
    m = P.shape[1]
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    n = float(max(P.shape[0], 1))
    G = (P.T @ P) / n + l2_reg * np.eye(m, dtype=np.float64)
    c = (P.T @ y) / n
    L = max(float(np.linalg.eigvalsh(G)[-1]), 1e-6)
    w = np.ones(m, dtype=np.float64) / m
    v = w.copy()
    t = 1.0
    for _ in range(n_iter):
        w_new = project_simplex(v - (G @ v - c) / L)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        v = w_new + ((t - 1.0) / t_new) * (w_new - w)
        if np.max(np.abs(w_new - w)) < 1e-10:
            w = w_new
            break
        w = w_new
        t = t_new
    s = float(np.sum(w))
    return w / s if s > 0 else np.ones(m, dtype=np.float64) / m


# ---------------------------------------------------------------------------
# Feature Preparation (Cached Full Panel + Test Frame, 100% Causal)
# ---------------------------------------------------------------------------

def _add_shared_calendar_and_lags(df: pd.DataFrame, data_dir: Path, is_combined_test: bool = False) -> pd.DataFrame:
    """Shared feature builder for full train panel and train-tail+test panel (exact same formulas)."""
    stores_path = data_dir / "stores.csv"
    if stores_path.exists():
        stores = pd.read_csv(stores_path)
    else:
        u_st = np.sort(df["store_nbr"].unique())
        stores = pd.DataFrame({"store_nbr": u_st, "city": "UNK", "state": "UNK", "type": "A", "cluster": 0})
    df = df.merge(stores, on="store_nbr", how="left")

    all_dates = pd.DataFrame({"date": pd.date_range(df["date"].min(), df["date"].max(), freq="D")})
    oil_path = data_dir / "oil.csv"
    if oil_path.exists():
        oil = pd.read_csv(oil_path, parse_dates=["date"])
        oil_full = all_dates.merge(oil, on="date", how="left")
        oil_full["dcoilwtico"] = oil_full["dcoilwtico"].ffill().bfill()
        oil_full["oil_ma7"] = oil_full["dcoilwtico"].rolling(7, min_periods=1).mean().astype("float32")
        oil_full["oil_ma28"] = oil_full["dcoilwtico"].rolling(28, min_periods=1).mean().astype("float32")
        oil_full["oil_diff7"] = (oil_full["oil_ma7"] - oil_full["oil_ma28"]).astype("float32")
        df = df.merge(oil_full[["date", "oil_ma7", "oil_diff7"]], on="date", how="left")
    else:
        df["oil_ma7"] = np.float32(0.0)
        df["oil_diff7"] = np.float32(0.0)

    tx_path = data_dir / "transactions.csv"
    if tx_path.exists():
        tx = pd.read_csv(tx_path, parse_dates=["date"], dtype={"store_nbr": "int16", "transactions": "float32"})
        store_grid = pd.MultiIndex.from_product(
            [df["store_nbr"].unique(), all_dates["date"]], names=["store_nbr", "date"]
        ).to_frame(index=False)
        tx_full = store_grid.merge(tx, on=["store_nbr", "date"], how="left").sort_values(["store_nbr", "date"]).reset_index(drop=True)
        tx_full["tx_log"] = np.log1p(np.clip(tx_full["transactions"].to_numpy(dtype=np.float32), 0.0, None))
        tx_s16 = tx_full.groupby("store_nbr", observed=True)["tx_log"].shift(16)
        tx_full["tx_lag_16"] = tx_s16.astype("float32")
        tx_full["tx_roll28_s16"] = (
            tx_s16.groupby(tx_full["store_nbr"], observed=True)
            .rolling(28, min_periods=1).mean().reset_index(level=0, drop=True).astype("float32")
        )
        tx_full["dow_tmp"] = tx_full["date"].dt.day_of_week
        tx_s3w = tx_full.groupby(["store_nbr", "dow_tmp"], observed=True)["tx_log"].shift(3)
        tx_full["tx_dow_mean_s16"] = (
            tx_s3w.groupby([tx_full["store_nbr"], tx_full["dow_tmp"]], observed=True)
            .rolling(6, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype("float32")
        )
        tx_cols = ["store_nbr", "date", "tx_lag_16", "tx_roll28_s16", "tx_dow_mean_s16"]
        if not is_combined_test:
            tx_full["tx_roll28_raw"] = (
                tx_full.groupby("store_nbr", observed=True)["tx_log"]
                .rolling(28, min_periods=1).mean().reset_index(level=0, drop=True).astype("float32")
            )
            tx_cols.append("tx_roll28_raw")
        df = df.merge(tx_full[tx_cols], on=["store_nbr", "date"], how="left")
    else:
        for col in ("tx_lag_16", "tx_roll28_s16", "tx_dow_mean_s16"):
            df[col] = np.float32(0.0)
        if not is_combined_test:
            df["tx_roll28_raw"] = np.float32(0.0)

    hol_path = data_dir / "holidays_events.csv"
    if hol_path.exists():
        holidays = pd.read_csv(hol_path, parse_dates=["date"])
        if "transferred" in holidays.columns:
            tr_flag = holidays["transferred"].astype(str).str.lower().isin(["true", "1"])
            hol = holidays[~tr_flag].copy()
        else:
            hol = holidays.copy()
        nat_dates = set(hol[(hol["locale"] == "National") & (hol["type"] != "Work Day")]["date"])
        work_dates = set(hol[hol["type"] == "Work Day"]["date"])
        reg_pairs = set(zip(hol[hol["locale"] == "Regional"]["date"], hol[hol["locale"] == "Regional"]["locale_name"]))
        loc_pairs = set(zip(hol[hol["locale"] == "Local"]["date"], hol[hol["locale"] == "Local"]["locale_name"]))
        df["is_nat_holiday"] = df["date"].isin(nat_dates).astype("int8")
        df["is_workday"] = df["date"].isin(work_dates).astype("int8")
        df["is_reg_holiday"] = pd.Series([1 if (d, st) in reg_pairs else 0 for d, st in zip(df["date"], df["state"])], dtype="int8")
        df["is_loc_holiday"] = pd.Series([1 if (d, ct) in loc_pairs else 0 for d, ct in zip(df["date"], df["city"])], dtype="int8")
    else:
        for col in ("is_nat_holiday", "is_workday", "is_reg_holiday", "is_loc_holiday"):
            df[col] = np.int8(0)

    df["is_earthquake"] = ((df["date"] >= pd.Timestamp("2016-04-16")) & (df["date"] <= pd.Timestamp("2016-05-07"))).astype("int8")

    df["dow"] = df["date"].dt.day_of_week.astype("int8")
    df["day"] = df["date"].dt.day.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    days_in_m = df["date"].dt.days_in_month.astype("int8")
    df["is_payday"] = ((df["day"] == 15) | df["date"].dt.is_month_end).astype("int8")
    df["is_payday_after"] = ((df["day"] == 16) | (df["day"] == 1)).astype("int8")
    df["days_since_payday"] = np.where(df["day"] >= 15, df["day"] - 15, df["day"]).astype("int8")
    df["days_to_payday"] = np.where(df["day"] <= 15, 15 - df["day"], days_in_m - df["day"]).astype("int8")

    st_promo = df.groupby(["date", "store_nbr"], observed=True)["onpromotion"].transform("sum")
    fm_promo = df.groupby(["date", "family"], observed=True)["onpromotion"].transform("sum")
    df["store_promo_total"] = np.log1p(np.clip(st_promo.to_numpy(dtype=np.float32), 0.0, None))
    df["fam_promo_total"] = np.log1p(np.clip(fm_promo.to_numpy(dtype=np.float32), 0.0, None))

    df["y"] = np.log1p(np.clip(df["sales"].to_numpy(dtype=np.float32), 0.0, None))
    df["promo_log"] = np.log1p(np.clip(df["onpromotion"].to_numpy(dtype=np.float32), 0.0, None))

    sf_keys = [df["family"], df["store_nbr"]]
    grp = df.groupby(sf_keys, observed=True, sort=False)

    any_hol = ((df["is_nat_holiday"] | df["is_reg_holiday"] | df["is_loc_holiday"]) > 0).to_numpy()
    d_idx = np.arange(len(df), dtype=np.int32)
    hol_pos = pd.Series(np.where(any_hol, d_idx, np.nan))
    last_hol = hol_pos.groupby(sf_keys, observed=True, sort=False).ffill().to_numpy()
    next_hol = hol_pos.groupby(sf_keys, observed=True, sort=False).bfill().to_numpy()
    df["days_since_hol"] = np.clip(np.nan_to_num(d_idx - last_hol, nan=7.0), 0.0, 7.0).astype("int8")
    df["days_to_hol"] = np.clip(np.nan_to_num(next_hol - d_idx, nan=7.0), 0.0, 7.0).astype("int8")

    df["promo_lag1"] = grp["promo_log"].shift(1).fillna(0.0).astype("float32")
    df["promo_lag7"] = grp["promo_log"].shift(7).fillna(0.0).astype("float32")
    df["promo_lead1"] = grp["promo_log"].shift(-1).fillna(df["promo_log"]).astype("float32")
    df["promo_lead3"] = grp["promo_log"].shift(-3).fillna(df["promo_log"]).astype("float32")
    df["promo_roll7"] = grp["promo_log"].rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    promo_r28 = grp["promo_log"].rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
    df["promo_ratio28"] = (df["promo_log"].to_numpy(dtype=np.float32) / (promo_r28 + 0.1)).astype("float32")
    rev_promo = (
        df.iloc[::-1].groupby(["family", "store_nbr"], observed=True, sort=False)["promo_log"]
        .rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    )
    df["promo_next7_mean"] = rev_promo[::-1]

    for lag in (16, 21, 28, 35, 42, 364, 371):
        df[f"y_lag_{lag}"] = grp["y"].shift(lag).astype("float32")

    y_s16 = df["y_lag_16"]
    s16_grp = y_s16.groupby(sf_keys, observed=True, sort=False)
    df["y_roll7_s16"] = s16_grp.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    df["y_roll14_s16"] = s16_grp.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)
    df["y_roll28_s16"] = s16_grp.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
    df["y_roll56_s16"] = s16_grp.rolling(56, min_periods=1).mean().to_numpy(dtype=np.float32)
    df["y_std28_s16"] = s16_grp.rolling(28, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float32)
    df["y_trend_s16"] = (df["y_roll7_s16"] - df["y_roll56_s16"]).astype("float32")

    # Intermittent-demand features (directly addresses BOOKS / BABY CARE / LIQUOR overprediction)
    is_zero_s16 = (y_s16 == 0.0).astype("float32")
    df["y_zero_rate_28_s16"] = is_zero_s16.groupby(sf_keys, observed=True, sort=False).rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
    nz_s16 = y_s16.where(y_s16 > 0.0)
    df["y_nonzero_roll28_s16"] = (
        nz_s16.groupby(sf_keys, observed=True, sort=False).rolling(28, min_periods=1).mean().fillna(0.0).to_numpy(dtype=np.float32)
    )

    # Centered YoY 7-day rolling mean around d-364 (shift(361) covers [d-367..d-361]) with strict open-store guard!
    st_daily_sum = df.groupby(["date", "store_nbr"], observed=True)["sales"].transform("sum")
    st_open_f = (st_daily_sum.fillna(0.0) > 0.0).astype("float32")
    y_r7_raw = grp["y"].rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
    open_r7_raw = st_open_f.groupby(sf_keys, observed=True, sort=False).rolling(7, min_periods=1).sum().to_numpy(dtype=np.float32)
    yoy_r7_raw = pd.Series(y_r7_raw).groupby(sf_keys, observed=True, sort=False).shift(361).to_numpy(dtype=np.float32)
    yoy_open7 = pd.Series(open_r7_raw).groupby(sf_keys, observed=True, sort=False).shift(361).to_numpy(dtype=np.float32)
    r56_arr = df["y_roll56_s16"].to_numpy(dtype=np.float32)
    valid_yoy = (~np.isnan(yoy_r7_raw)) & (np.nan_to_num(yoy_open7, nan=0.0) >= 6.0)
    df["yoy_roll7_mean"] = np.where(valid_yoy, yoy_r7_raw, r56_arr).astype("float32")
    df["yoy_surge"] = (df["yoy_roll7_mean"] - df["y_roll56_s16"]).fillna(0.0).astype("float32")

    if not is_combined_test:
        df["y_roll7_raw"] = y_r7_raw
        df["y_roll28_raw"] = grp["y"].rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)

    sfd_keys = [df["family"], df["store_nbr"], df["dow"]]
    grp_dow = df.groupby(sfd_keys, observed=True, sort=False)
    df["y_dow_l1"] = grp_dow["y"].shift(1).astype("float32")
    df["y_dow_l2"] = grp_dow["y"].shift(2).astype("float32")
    df["y_dow_l3"] = grp_dow["y"].shift(3).astype("float32")
    df["y_dow_mean_s16"] = (
        df["y_dow_l3"].groupby(sfd_keys, observed=True, sort=False)
        .rolling(6, min_periods=1).mean().to_numpy(dtype=np.float32)
    )
    df["y_dow_ratio_s16"] = ((df["y_dow_mean_s16"] + 0.05) / (df["y_roll28_s16"] + 0.05)).fillna(1.0).astype("float32")
    return df


def load_or_prepare_full_history(data_dir: Path, cache_dir: Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "wf_base_v41.pkl"
    if cache_path.exists():
        t0 = time.perf_counter()
        df = pd.read_pickle(cache_path)
        print(f"Loaded cached v4.1 panel ({len(df):,} rows, {len(FEATURE_COLS)} features) in {time.perf_counter() - t0:.2f}s")
        return df

    print(f"Preparing full chronological v4.1 panel from '{data_dir}'...")
    t0 = time.perf_counter()
    df = pd.read_csv(
        data_dir / "train.csv",
        parse_dates=["date"],
        dtype={"store_nbr": "int16", "family": "string", "sales": "float32", "onpromotion": "float32"},
    )
    # Sort by (family, store_nbr, date) to match calibrate.py alignment identically!
    df = df.sort_values(["family", "store_nbr", "date"], kind="mergesort").reset_index(drop=True)
    df["family"] = pd.Categorical(df["family"], categories=sorted(df["family"].unique()), ordered=True)
    df = _add_shared_calendar_and_lags(df, data_dir, is_combined_test=False)

    for col in ("family", "city", "state", "type"):
        df[f"{col}_code"] = df[col].astype("category").cat.codes.astype("int16")

    df.to_pickle(cache_path)
    print(f"Prepared and cached {len(df):,} rows ({len(FEATURE_COLS)} features) in {time.perf_counter() - t0:.2f}s")
    return df


def load_or_build_test_frame(data_dir: Path, cache_dir: Path, df_full: pd.DataFrame) -> pd.DataFrame:
    cache_path = cache_dir / "wf_test_v41.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    max_train_date = df_full["date"].max()
    code_maps = {
        col: dict(df_full[[col, f"{col}_code"]].drop_duplicates().itertuples(index=False, name=None))
        for col in ("family", "city", "state", "type")
    }
    fam_cats = list(df_full["family"].cat.categories)

    test = pd.read_csv(
        data_dir / "test.csv",
        parse_dates=["date"],
        dtype={"store_nbr": "int16", "family": "string", "onpromotion": "float32"},
    )
    test["sales"] = np.float32(np.nan)
    test["is_test"] = True

    tail_cutoff = max_train_date - pd.Timedelta(days=400)
    tail_tr = df_full[df_full["date"] >= tail_cutoff][["id", "date", "store_nbr", "family", "sales", "onpromotion"]].copy()
    tail_tr["family"] = tail_tr["family"].astype("string")
    tail_tr["is_test"] = False

    comb = pd.concat([tail_tr, test], ignore_index=True)
    comb = comb.sort_values(["family", "store_nbr", "date"], kind="mergesort").reset_index(drop=True)
    comb["family"] = pd.Categorical(comb["family"], categories=fam_cats, ordered=True)
    comb = _add_shared_calendar_and_lags(comb, data_dir, is_combined_test=True)

    test_df = comb[comb["is_test"]].copy()
    test_df["horizon"] = (test_df["date"] - max_train_date).dt.days.astype("int8")
    test_df["y_dow_fresh"] = np.where(
        test_df["horizon"] <= 7, test_df["y_dow_l1"],
        np.where(test_df["horizon"] <= 14, test_df["y_dow_l2"], test_df["y_dow_l3"]),
    ).astype("float32")

    for col in ("family", "city", "state", "type"):
        test_df[f"{col}_code"] = test_df[col].astype(str).map(code_maps[col]).astype("int16")

    orig_sf = df_full.loc[df_full["date"] == max_train_date, ["store_nbr", "family_code", "y_roll7_raw", "y_roll28_raw"]].rename(
        columns={"y_roll7_raw": "y_roll7_fresh", "y_roll28_raw": "y_roll28_fresh"}
    )
    orig_tx = df_full.loc[df_full["date"] == max_train_date, ["store_nbr", "tx_roll28_raw"]].drop_duplicates("store_nbr").rename(
        columns={"tx_roll28_raw": "tx_roll28_fresh"}
    )
    test_df = test_df.merge(orig_sf, on=["store_nbr", "family_code"], how="left")
    test_df = test_df.merge(orig_tx, on="store_nbr", how="left")
    # Deterministic exact test.csv ID order (matches calibrate.py and Kaggle test.csv)
    test_df = test_df.sort_values("id", kind="mergesort").reset_index(drop=True)

    test_df.to_pickle(cache_path)
    return test_df


def filter_pre_opening_store_rows(tr: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal filter removing non-existent pre-opening zero history (fixes Store 52 +10% drag)."""
    st_day = tr.groupby(["store_nbr", "date"], observed=True)["sales"].sum()
    pos_days = st_day[st_day > 0.0]
    if len(pos_days) == 0:
        return tr
    first_open = pos_days.reset_index().groupby("store_nbr", observed=True)["date"].min()
    open_series = tr["store_nbr"].map(first_open)
    keep = open_series.notna() & (tr["date"] >= open_series)
    return tr.loc[keep]


def attach_causal_train_fresh(tr: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Exact wf_v7 causal horizon-matched fresh rollups on training rows (pre-opening zeros stripped first)."""
    tr = filter_pre_opening_store_rows(tr).copy()
    d_tr = (tr["date"] - origin).dt.days
    tr["horizon"] = (((d_tr - 1) % 16) + 1).astype("int8")

    tr_sf = [tr["family_code"], tr["store_nbr"]]
    r7_f = np.full(len(tr), np.nan, dtype=np.float32)
    r28_f = np.full(len(tr), np.nan, dtype=np.float32)
    tx28_f = np.full(len(tr), np.nan, dtype=np.float32)
    h_arr = tr["horizon"].to_numpy()

    grp_r7 = tr.groupby(tr_sf, observed=True, sort=False)["y_roll7_raw"]
    grp_r28 = tr.groupby(tr_sf, observed=True, sort=False)["y_roll28_raw"]
    grp_tx = tr.groupby(tr_sf, observed=True, sort=False)["tx_roll28_raw"]
    for h in range(1, 17):
        m = h_arr == h
        r7_f[m] = grp_r7.shift(h).to_numpy(dtype=np.float32)[m]
        r28_f[m] = grp_r28.shift(h).to_numpy(dtype=np.float32)[m]
        tx28_f[m] = grp_tx.shift(h).to_numpy(dtype=np.float32)[m]

    tr["y_roll7_fresh"] = r7_f
    tr["y_roll28_fresh"] = r28_f
    tr["tx_roll28_fresh"] = tx28_f
    tr["y_dow_fresh"] = np.where(
        tr["horizon"] <= 7, tr["y_dow_l1"],
        np.where(tr["horizon"] <= 14, tr["y_dow_l2"], tr["y_dow_l3"]),
    ).astype("float32")
    return tr


def build_causal_fold(df_full: pd.DataFrame, val_start: pd.Timestamp, val_end: pd.Timestamp, history_days: int):
    origin = val_start - pd.Timedelta(days=1)
    hist_start = origin - pd.Timedelta(days=history_days)

    tr_raw = df_full[(df_full["date"] >= hist_start) & (df_full["date"] <= origin)]
    va = df_full[(df_full["date"] >= val_start) & (df_full["date"] <= val_end)].copy()

    va["horizon"] = ((va["date"] - val_start).dt.days + 1).astype("int8")
    orig_sf = tr_raw.loc[tr_raw["date"] == origin, ["store_nbr", "family_code", "y_roll7_raw", "y_roll28_raw"]].rename(
        columns={"y_roll7_raw": "y_roll7_fresh", "y_roll28_raw": "y_roll28_fresh"}
    )
    orig_tx = tr_raw.loc[tr_raw["date"] == origin, ["store_nbr", "tx_roll28_raw"]].drop_duplicates("store_nbr").rename(
        columns={"tx_roll28_raw": "tx_roll28_fresh"}
    )
    va = va.merge(orig_sf, on=["store_nbr", "family_code"], how="left")
    va = va.merge(orig_tx, on="store_nbr", how="left")
    va["y_dow_fresh"] = np.where(
        va["horizon"] <= 7, va["y_dow_l1"],
        np.where(va["horizon"] <= 14, va["y_dow_l2"], va["y_dow_l3"]),
    ).astype("float32")

    tr = attach_causal_train_fresh(tr_raw, origin)
    return tr, va


def compute_sample_weights(tr_df: pd.DataFrame) -> np.ndarray:
    tr_end = tr_df["date"].max()
    age_days = (tr_end - tr_df["date"]).dt.days.to_numpy(dtype=np.float32)
    w = np.exp(-age_days / max(1.0, float(BASE_PARAMS["decay_days"])))
    return np.where(tr_df["is_earthquake"].to_numpy() == 1, w * float(BASE_PARAMS["eq_weight"]), w)


def get_dead_mask(tr_tail: pd.DataFrame, va_df: pd.DataFrame, window_days: int = 21) -> np.ndarray:
    cutoff = tr_tail["date"].max() - pd.Timedelta(days=window_days - 1)
    recent = tr_tail[tr_tail["date"] >= cutoff]
    max_sales = recent.groupby(["store_nbr", "family_code"], observed=True)["sales"].max()
    dead_pairs = set(max_sales[max_sales <= 0.0].index)
    if not dead_pairs:
        return np.zeros(len(va_df), dtype=bool)
    is_dead = np.fromiter(
        ((s, f) in dead_pairs for s, f in zip(va_df["store_nbr"], va_df["family_code"])),
        dtype=bool, count=len(va_df),
    )
    return is_dead & (va_df["onpromotion"].to_numpy() <= 0.0)


# ---------------------------------------------------------------------------
# Pure-L2 Tree Trainers (Native Categoricals + Fast Soft Family Blend + GPU Fallback)
# ---------------------------------------------------------------------------

def fit_soft_family_lgb(tr_sub, va_df, y_tr, sw, seed: int, col: float, n_est_fam: int = 300, leaves_fam: int = 63):
    pred_fam = np.full(len(va_df), np.nan, dtype=np.float64)
    fam_codes = va_df["family_code"].to_numpy()
    tr_fam_codes = tr_sub["family_code"].to_numpy()
    for fc in np.unique(fam_codes):
        tr_m = tr_fam_codes == fc
        va_m = fam_codes == fc
        if int(np.sum(tr_m)) < 80:
            continue
        mf = lgb.LGBMRegressor(
            objective="regression", n_estimators=n_est_fam, learning_rate=0.06, num_leaves=leaves_fam,
            min_child_samples=int(BASE_PARAMS["min_child_samples"]), subsample=float(BASE_PARAMS["subsample"]),
            subsample_freq=1, colsample_bytree=col, reg_alpha=float(BASE_PARAMS["reg_alpha"]),
            reg_lambda=float(BASE_PARAMS["reg_lambda"]), n_jobs=-1, random_state=seed, verbose=-1,
        )
        mf.fit(tr_sub.loc[tr_m, FAM_FEATURE_COLS], y_tr[tr_m], sample_weight=sw[tr_m], categorical_feature=FAM_CAT_COLS)
        pred_fam[va_m] = mf.predict(va_df.loc[va_m, FAM_FEATURE_COLS])
    return pred_fam


def fit_predict_candidate(tr_sub, va_df, m_type: str, mp: dict, use_gpu: bool) -> np.ndarray:
    seed = int(mp["seed"])
    fw = float(BASE_PARAMS["family_weight"]) if HAS_LGB else 0.0
    sw = compute_sample_weights(tr_sub)
    y_raw = tr_sub["y"].to_numpy(dtype=np.float32)

    # Single unified residual target/reconstruction path used identically for all 6 folds & test.csv
    if mp.get("resid", False):
        anc_tr = np.nan_to_num(tr_sub["y_roll28_fresh"].to_numpy(dtype=np.float32), nan=0.0)
        anc_va = np.nan_to_num(va_df["y_roll28_fresh"].to_numpy(dtype=np.float32), nan=0.0)
        y_tr = y_raw - anc_tr
    else:
        anc_va = None
        y_tr = y_raw

    if m_type == "lgb":
        m = lgb.LGBMRegressor(
            objective="regression", n_estimators=int(mp["n_est"]), learning_rate=float(mp["lr"]),
            num_leaves=int(mp["leaves"]), min_child_samples=int(BASE_PARAMS["min_child_samples"]),
            subsample=float(BASE_PARAMS["subsample"]), subsample_freq=1, colsample_bytree=float(mp["col"]),
            reg_alpha=float(BASE_PARAMS["reg_alpha"]), reg_lambda=float(BASE_PARAMS["reg_lambda"]),
            n_jobs=-1, random_state=seed, verbose=-1,
        )
        m.fit(tr_sub[FEATURE_COLS], y_tr, sample_weight=sw, categorical_feature=CAT_COLS)
        pred_glob = m.predict(va_df[FEATURE_COLS])
        col_f = float(mp["col"])

    elif m_type == "xgb":
        X_tr = tr_sub[FEATURE_COLS].copy()
        X_va = va_df[FEATURE_COLS].copy()
        for c in CAT_COLS:
            X_tr[c] = X_tr[c].astype("category")
            X_va[c] = pd.Categorical(X_va[c], categories=X_tr[c].cat.categories)
        kw = dict(
            objective="reg:squarederror", tree_method="hist", enable_categorical=True, max_cat_to_onehot=8,
            n_estimators=int(mp["n_est"]), learning_rate=float(mp["lr"]), max_depth=int(mp["depth"]),
            min_child_weight=int(mp.get("mcw", 25)), subsample=float(BASE_PARAMS["subsample"]),
            colsample_bytree=float(mp["col"]), reg_alpha=0.2, reg_lambda=2.0, random_state=seed, n_jobs=-1,
        )
        pred_glob = None
        if use_gpu:
            try:
                m = xgb.XGBRegressor(**kw, device="cuda")
                m.fit(X_tr, y_tr, sample_weight=sw, verbose=False)
                pred_glob = m.predict(X_va)
            except Exception as exc:
                print(f"    [XGB GPU fallback -> CPU: {exc}]")
        if pred_glob is None:
            m = xgb.XGBRegressor(**kw, device="cpu")
            m.fit(X_tr, y_tr, sample_weight=sw, verbose=False)
            pred_glob = m.predict(X_va)
        col_f = float(mp["col"])

    elif m_type == "cat":
        X_tr = tr_sub[FEATURE_COLS].copy()
        X_va = va_df[FEATURE_COLS].copy()
        for c in CAT_COLS:
            X_tr[c] = X_tr[c].astype(np.int32)
            X_va[c] = X_va[c].astype(np.int32)
        pool_tr = Pool(X_tr, y_tr, weight=sw, cat_features=CAT_COLS)
        pool_va = Pool(X_va, cat_features=CAT_COLS)
        kw = dict(
            loss_function="RMSE", iterations=int(mp["iters"]), learning_rate=float(mp["lr"]),
            depth=int(mp["depth"]), l2_leaf_reg=float(mp.get("l2", 5.0)), random_seed=seed, verbose=False,
        )
        pred_glob = None
        if use_gpu:
            try:
                m = CatBoostRegressor(**kw, task_type="GPU")
                m.fit(pool_tr)
                pred_glob = m.predict(pool_va)
            except Exception as exc:
                print(f"    [CatBoost GPU fallback -> CPU: {exc}]")
        if pred_glob is None:
            m = CatBoostRegressor(**kw, task_type="CPU", thread_count=-1)
            m.fit(pool_tr)
            pred_glob = m.predict(pool_va)
        col_f = float(BASE_PARAMS["colsample_bytree"])
    else:
        raise ValueError(m_type)

    if fw > 0.0:
        pred_fam = fit_soft_family_lgb(tr_sub, va_df, y_tr, sw, seed, col_f, n_est_fam=300, leaves_fam=63)
        pred = (1.0 - fw) * pred_glob + fw * np.where(np.isnan(pred_fam), pred_glob, pred_fam)
    else:
        pred = pred_glob

    if anc_va is not None:
        pred = pred + anc_va
    return np.clip(pred, 0.0, None).astype(np.float32)


# ---------------------------------------------------------------------------
# Strict Forward-Only Evaluation, Architecture-Preserving Pruning & Export
# ---------------------------------------------------------------------------

def eval_forward_only(pool_names, preds, fold_targets, fold_open, f_names):
    best = None
    for l2 in L2_GRID:
        clean_y, clean_p, raw_y, raw_p = [], [], [], []
        step_logs = []
        for k in range(1, len(f_names)):
            past_fns = f_names[:k]
            cur_fn = f_names[k]
            P_past = np.column_stack([np.concatenate([preds[n][fn][fold_open[fn]] for fn in past_fns]) for n in pool_names])
            y_past = np.concatenate([fold_targets[fn][fold_open[fn]] for fn in past_fns])
            w_k = solve_simplex_l2(P_past, y_past, l2)

            P_cur = np.column_stack([preds[n][cur_fn] for n in pool_names])
            p_cur = P_cur @ w_k
            om = fold_open[cur_fn]
            clean_y.append(fold_targets[cur_fn][om])
            clean_p.append(p_cur[om])
            raw_y.append(fold_targets[cur_fn])
            raw_p.append(p_cur)
            step_logs.append((k, cur_fn, rmsle(p_cur[om], fold_targets[cur_fn][om]), rmsle(p_cur, fold_targets[cur_fn]), w_k))

        score_clean = rmsle(np.concatenate(clean_p), np.concatenate(clean_y))
        score_raw = rmsle(np.concatenate(raw_p), np.concatenate(raw_y))
        if best is None or score_clean < best[0]:
            best = (score_clean, score_raw, l2, step_logs)
    return best


def evaluate_and_export(queue, fold_dir: Path, compat_dir: Path, out_dir: Path, fold_targets, fold_open, fold_clamps, test_ids, test_stores, dm_test):
    f_names = [f[0] for f in WF_FOLDS]
    arch_map = {c[0]: c[1] for c in queue}
    preds, test_preds = {}, {}

    for c_name, _, _ in queue:
        fold_files = [fold_dir / f"{fn}_{c_name}.npz" for fn in f_names]
        tfile = fold_dir / f"test_{c_name}.npz"
        if all(fp.exists() for fp in fold_files) and tfile.exists():
            preds[c_name] = {}
            raw_fold_dict = {}
            for i, (fn, fp) in enumerate(zip(f_names, fold_files)):
                p = np.load(fp)["pred"].astype(np.float64)
                pc = np.where(fold_clamps[fn], 0.0, np.clip(p, 0.0, None))
                preds[c_name][fn] = pc
                raw_fold_dict[f"f{i}"] = pc.astype(np.float32)
            p_t = np.load(tfile)["pred"].astype(np.float64)
            pt_c = np.where(dm_test, 0.0, np.clip(p_t, 0.0, None))
            test_preds[c_name] = pt_c

            # Also write combined calibrate.py-compatible checkpoint (f0..f5 + test)
            compat_fp = compat_dir / f"{c_name}.npz"
            if not compat_fp.exists():
                atomic_save_npz(compat_fp, test=pt_c.astype(np.float32), **raw_fold_dict)

    ready = list(preds.keys())
    if not ready:
        print("No complete models (6 folds + test) ready to blend yet.")
        return

    short_hdr = " | ".join(f"{fn[:9]:>9}" for fn in f_names)
    print(f"\n================ CLEAN OPEN-STORE Summary ({len(ready)} Complete Pure-L2 Models) ================")
    print(f"  {'Model':<18} | {short_hdr} | {'Aug(F1+F6)':>10} | {'All 6F':>7} | {'TestMean':>8}")
    print("  " + "-" * (21 + 12 * len(f_names) + 33))
    model_rows = []
    for n in ready:
        f_sc = [rmsle(preds[n][fn][fold_open[fn]], fold_targets[fn][fold_open[fn]]) for fn in f_names]
        y_aug = np.concatenate([fold_targets[f_names[0]][fold_open[f_names[0]]], fold_targets[f_names[-1]][fold_open[f_names[-1]]]])
        p_aug = np.concatenate([preds[n][f_names[0]][fold_open[f_names[0]]], preds[n][f_names[-1]][fold_open[f_names[-1]]]])
        y_all = np.concatenate([fold_targets[fn][fold_open[fn]] for fn in f_names])
        p_all = np.concatenate([preds[n][fn][fold_open[fn]] for fn in f_names])
        r_all = rmsle(p_all, y_all)
        r_aug = rmsle(p_aug, y_aug)
        tm = float(np.mean(test_preds[n]))
        flag = "!" if not (3.20 <= tm <= 4.00) else " "
        row_s = " | ".join(f"{s:>9.5f}" for s in f_sc)
        print(f"  {n:<18} | {row_s} | {r_aug:>10.5f} | {r_all:>7.5f} | {tm:>7.4f}{flag}")
        model_rows.append({"name": n, "arch": arch_map[n], "all6_clean": r_all, "aug_clean": r_aug, "test_mean": tm})

    # Greedy pruning on Forward-Only Clean RMSLE while preserving every present architecture
    active = list(ready)
    best_res = eval_forward_only(active, preds, fold_targets, fold_open, f_names)
    dropped = []
    present_arches = {arch_map[n] for n in active}

    while len(active) > len(present_arches):
        best_drop = None
        for i in range(len(active)):
            trial = active[:i] + active[i + 1 :]
            if {arch_map[n] for n in trial} != present_arches:
                continue
            res = eval_forward_only(trial, preds, fold_targets, fold_open, f_names)
            if res[0] < best_res[0] - 5e-6:
                if best_drop is None or res[0] < best_drop[0][0]:
                    best_drop = (res, active[i], trial)
        if best_drop is None:
            break
        best_res, d_name, active = best_drop
        dropped.append(d_name)

    score_clean, score_raw, best_l2, step_logs = best_res
    print(f"\n=== Strict Chronological Forward-Only Blend (Pure-L2 v4.1 | L2={best_l2:.0e}) ===")
    if dropped:
        print(f"  Pruned models: {dropped}")
    for k, cur_fn, r_c, r_r, _ in step_logs:
        print(f"  Fit F1..F{k} -> {cur_fn:<19} | Clean Open-Store: {r_c:.5f} | Raw: {r_r:.5f}")
    print(f"  Overall Forward-Only (F2..F6) -> Clean Open-Store: {score_clean:.5f} | Raw: {score_raw:.5f}")

    P_all = np.column_stack([np.concatenate([preds[n][fn][fold_open[fn]] for fn in f_names]) for n in active])
    y_all = np.concatenate([fold_targets[fn][fold_open[fn]] for fn in f_names])
    w_final = solve_simplex_l2(P_all, y_all, best_l2)

    arch_tot = {a: sum(wt for n, wt in zip(active, w_final) if arch_map[n] == a) for a in ("lgb", "xgb", "cat")}
    print(f"  Architecture Split: LGB={arch_tot['lgb']:.1%} | XGB={arch_tot['xgb']:.1%} | CAT={arch_tot['cat']:.1%}")
    for n, wt in sorted(zip(active, w_final), key=lambda x: -x[1]):
        if wt >= 0.005:
            print(f"    {n:<18}: {wt:.2%}")

    P_test = np.column_stack([test_preds[n] for n in active])
    ens_test = np.where(dm_test, 0.0, np.clip(P_test @ w_final, 0.0, None))
    sales_out = np.maximum(0.0, np.expm1(ens_test))

    print(
        f"  Final Test log1p(sales): mean={float(np.mean(ens_test)):.4f} std={float(np.std(ens_test)):.4f} "
        f"max={float(np.max(ens_test)):.4f} zeros={int(np.sum(sales_out <= 1e-9))} max_sales={float(np.max(sales_out)):.1f}"
    )
    for s_chk in (18, 25, 52):
        sm = test_stores == s_chk
        if np.any(sm):
            print(f"    Store {s_chk:2d} mean log1p: {float(np.mean(ens_test[sm])):.4f}")

    out_sub = out_dir / "submission_v4_1_autopilot.csv"
    pd.DataFrame({"id": test_ids, "sales": sales_out}).sort_values("id").to_csv(out_sub, index=False)
    atomic_write_json(out_dir / "v4_1_summary.json", {
        "fw_clean": score_clean,
        "fw_raw": score_raw,
        "l2": best_l2,
        "dropped": dropped,
        "weights": {n: float(wt) for n, wt in zip(active, w_final)},
        "models": model_rows,
    })
    print(f">>> Updated {out_sub} ({len(active)} models | FW Clean: {score_clean:.5f} | FW Raw: {score_raw:.5f})\n")


def main():
    parser = argparse.ArgumentParser(description="Pure-L2 Walk-Forward Autopilot v4.1 (Full Features + Pre-Opening Filter + GPU-First)")
    parser.add_argument("pos_minutes", nargs="?", type=float, default=None, help="Optional positional time budget in minutes")
    parser.add_argument("--minutes", type=float, default=None, help="Time budget in minutes (default: 60)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Folder with train.csv & test.csv (auto-detected if omitted)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_v4_1"), help="Output & checkpoint root directory")
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU for XGBoost and CatBoost")
    parser.add_argument("--export-only", action="store_true", help="Skip training and re-blend cached checkpoints")
    args = parser.parse_args()

    minutes = args.minutes if args.minutes is not None else (args.pos_minutes if args.pos_minutes is not None else 60.0)
    t_start = time.perf_counter()
    budget_sec = max(60.0, minutes * 60.0)
    deadline = t_start + max(30.0, budget_sec - 30.0)

    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    fold_dir = out_dir / "fold_checkpoints"
    compat_dir = out_dir / "v4_checkpoints"
    for d in (out_dir, cache_dir, fold_dir, compat_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Autopilot v4.1 Started | Budget: {minutes:.1f} min | Features: {len(FEATURE_COLS)} | "
        f"Libs: LGB={HAS_LGB} XGB={HAS_XGB} CAT={HAS_CAT} | GPU={not args.no_gpu} ==="
    )
    if not (HAS_LGB or HAS_XGB or HAS_CAT):
        raise RuntimeError("Install at least one of lightgbm, xgboost, or catboost.")

    data_dir = resolve_data_dir(args.data_dir)
    df_full = load_or_prepare_full_history(data_dir, cache_dir)
    test_df = load_or_build_test_frame(data_dir, cache_dir, df_full)
    test_ids = test_df["id"].astype("int64").to_numpy()
    test_stores = test_df["store_nbr"].astype("int32").to_numpy()

    fold_targets, fold_open, fold_clamps = {}, {}, {}
    for f_name, v_start, v_end in WF_FOLDS:
        origin = v_start - pd.Timedelta(days=1)
        tr_tail = df_full[(df_full["date"] >= origin - pd.Timedelta(days=20)) & (df_full["date"] <= origin)]
        va_df = df_full[(df_full["date"] >= v_start) & (df_full["date"] <= v_end)]
        fold_targets[f_name] = va_df["y"].to_numpy(dtype=np.float64)
        fold_open[f_name] = (va_df.groupby(["date", "store_nbr"], observed=True)["sales"].transform("sum") > 0.0).to_numpy()
        fold_clamps[f_name] = get_dead_mask(tr_tail, va_df, window_days=21)

    max_train_date = df_full["date"].max()
    dm_test = get_dead_mask(df_full[df_full["date"] >= max_train_date - pd.Timedelta(days=20)], test_df, window_days=21)

    queue = build_pure_l2_queue()
    print("Pure-L2 Queue:", [q[0] for q in queue])
    evaluate_and_export(queue, fold_dir, compat_dir, out_dir, fold_targets, fold_open, fold_clamps, test_ids, test_stores, dm_test)

    if args.export_only:
        print(f"=== Autopilot v4.1 Export-Only Finished in {(time.perf_counter() - t_start)/60:.2f} min ===")
        return

    tr_final_cache = None
    try:
        for c_name, m_type, mp in queue:
            tfile = fold_dir / f"test_{c_name}.npz"
            missing_folds = [f for f in WF_FOLDS if not (fold_dir / f"{f[0]}_{c_name}.npz").exists()]
            if not missing_folds and tfile.exists():
                continue

            if time.perf_counter() >= deadline:
                print(f"Time budget reached before starting {c_name}. Resume anytime to continue.")
                break

            tag = "RESID" if mp.get("resid") else "DIRECT"
            print(f"\n>>> Starting {c_name} [{m_type.upper()} | {tag}] | {(deadline - time.perf_counter())/60:.1f} min left")

            budget_hit = False
            for f_name, v_start, v_end in missing_folds:
                if time.perf_counter() >= deadline:
                    print(f"  Time budget reached before {f_name} for {c_name}.")
                    budget_hit = True
                    break
                tm = time.perf_counter()
                tr_sub, va_df = build_causal_fold(df_full, v_start, v_end, int(BASE_PARAMS["history_days"]))
                p = fit_predict_candidate(tr_sub, va_df, m_type, mp, use_gpu=not args.no_gpu).astype(np.float64)
                atomic_save_npz(fold_dir / f"{f_name}_{c_name}.npz", pred=p.astype(np.float32))
                pc = np.where(fold_clamps[f_name], 0.0, np.clip(p, 0.0, None))
                om = fold_open[f_name]
                print(
                    f"  {c_name:<18} | {f_name:<19} | Clean: {rmsle(pc[om], fold_targets[f_name][om]):.5f} | "
                    f"Raw: {rmsle(pc, fold_targets[f_name]):.5f} ({time.perf_counter() - tm:.1f}s)"
                )

            if budget_hit:
                break

            if not tfile.exists():
                if time.perf_counter() >= deadline:
                    print(f"  Time budget reached before final test refit for {c_name}.")
                    break
                if tr_final_cache is None:
                    hist_start = max_train_date - pd.Timedelta(days=int(BASE_PARAMS["history_days"]))
                    tr_final_cache = attach_causal_train_fresh(df_full[df_full["date"] >= hist_start], max_train_date)
                tm = time.perf_counter()
                p_t = fit_predict_candidate(tr_final_cache, test_df, m_type, mp, use_gpu=not args.no_gpu).astype(np.float64)
                atomic_save_npz(tfile, pred=p_t.astype(np.float32))
                print(f"  -> Saved {tfile.name} | test_mean={float(np.mean(p_t)):.4f} ({time.perf_counter() - tm:.1f}s)")

            evaluate_and_export(queue, fold_dir, compat_dir, out_dir, fold_targets, fold_open, fold_clamps, test_ids, test_stores, dm_test)

    except KeyboardInterrupt:
        print("\nInterrupted cleanly — running final blend on all complete checkpoints...")

    evaluate_and_export(queue, fold_dir, compat_dir, out_dir, fold_targets, fold_open, fold_clamps, test_ids, test_stores, dm_test)
    print(f"=== Autopilot v4.1 Finished in {(time.perf_counter() - t_start)/60:.2f} min ===")


if __name__ == "__main__":
    main()
