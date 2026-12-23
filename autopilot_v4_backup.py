import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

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


# Exact 6 chronological 16-day walk-forward folds
ALL_FOLDS = [
    ("F1_2016_Aug16_31",   pd.Timestamp("2016-08-16"), pd.Timestamp("2016-08-31")),
    ("F2_2016_Nov16_Dec1", pd.Timestamp("2016-11-16"), pd.Timestamp("2016-12-01")),
    ("F3_2017_Feb16_Mar3", pd.Timestamp("2017-02-16"), pd.Timestamp("2017-03-03")),
    ("F4_2017_May16_31",   pd.Timestamp("2017-05-16"), pd.Timestamp("2017-05-31")),
    ("F5_2017_Jul15_30",   pd.Timestamp("2017-07-15"), pd.Timestamp("2017-07-30")),
    ("F6_2017_Jul31_Aug15", pd.Timestamp("2017-07-31"), pd.Timestamp("2017-08-15")),
]

EQ_START = pd.Timestamp("2016-04-16")
EQ_END = pd.Timestamp("2016-05-15")
HIST_DAYS = 1048
DECAY_DAYS = 600.0
EQ_WEIGHT = 0.25
FAMILY_WEIGHT = 0.1556


def resolve_data_dir(user_dir: Path | None) -> Path:
    candidates = []
    if user_dir is not None:
        candidates.append(user_dir)
    candidates.extend([Path("data"), Path("store-sales-time-series-forecasting"), Path(".")])
    for cand in candidates:
        if (cand / "train.csv").exists() and (cand / "test.csv").exists():
            return cand
    raise FileNotFoundError(f"Could not find train.csv and test.csv in: {candidates}. Pass --data-dir <path>.")


def rmsle(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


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


def solve_simplex_l2(P: np.ndarray, y: np.ndarray, l2: float = 0.015, n_iter: int = 400) -> np.ndarray:
    m = P.shape[1]
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    n = float(max(P.shape[0], 1))
    G = (P.T @ P) / n + l2 * np.eye(m, dtype=np.float64)
    c = (P.T @ y) / n
    L = max(float(np.linalg.eigvalsh(G)[-1]), 1e-6)
    w = np.ones(m, dtype=np.float64) / m
    v = w.copy()
    t = 1.0
    for _ in range(n_iter):
        w_new = project_simplex(v - (G @ v - c) / L)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        v = w_new + ((t - 1.0) / t_new) * (w_new - w)
        if np.max(np.abs(w_new - w)) < 1e-9:
            w = w_new
            break
        w = w_new
        t = t_new
    s = float(np.sum(w))
    return w / s if s > 0 else np.ones(m, dtype=np.float64) / m


# ---------------------------------------------------------------------------
# Data Loading & Proven v6.1 Causal Feature Backbone
# ---------------------------------------------------------------------------

def load_data(data_dir: Path) -> dict:
    print(f"Loading Favorita dataset from '{data_dir}'...")
    t0 = time.perf_counter()

    tr_df = pd.read_csv(
        data_dir / "train.csv",
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
        parse_dates=["date"],
    )
    te_df = pd.read_csv(
        data_dir / "test.csv",
        usecols=["id", "date", "store_nbr", "family", "onpromotion"],
        parse_dates=["date"],
    )

    stores_path = data_dir / "stores.csv"
    if stores_path.exists():
        stores_df = pd.read_csv(stores_path).sort_values("store_nbr").reset_index(drop=True)
    else:
        u_s = np.sort(np.unique(np.concatenate([tr_df["store_nbr"].unique(), te_df["store_nbr"].unique()])))
        stores_df = pd.DataFrame({"store_nbr": u_s, "city": "UNK", "state": "UNK", "type": "A", "cluster": 0})

    store_vals = stores_df["store_nbr"].to_numpy()
    store_to_idx = {int(s): i for i, s in enumerate(store_vals)}
    n_stores = len(store_vals)

    fams = sorted(tr_df["family"].unique())
    fam_to_idx = {f: i for i, f in enumerate(fams)}
    n_fams = len(fams)
    n_series = n_stores * n_fams

    min_date = tr_df["date"].min()
    max_date = te_df["date"].max()
    all_dates = pd.date_range(min_date, max_date, freq="D")
    n_cal = len(all_dates)
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    tr_df["d_idx"] = (tr_df["date"] - min_date).dt.days.astype(np.int32)
    tr_df["st_idx"] = tr_df["store_nbr"].map(store_to_idx).astype(np.int32)
    tr_df["f_idx"] = tr_df["family"].map(fam_to_idx).astype(np.int32)
    tr_df["sid"] = (tr_df["f_idx"] * n_stores + tr_df["st_idx"]).astype(np.int32)
    tr_df["sales_raw"] = np.maximum(0.0, tr_df["sales"].to_numpy(dtype=np.float32))
    tr_df["y"] = np.log1p(tr_df["sales_raw"]).astype(np.float32)
    tr_df["p_raw"] = np.maximum(0.0, tr_df["onpromotion"].to_numpy(dtype=np.float32))
    tr_df["lp"] = np.log1p(tr_df["p_raw"]).astype(np.float32)
    tr_df = tr_df.sort_values(["sid", "d_idx"], kind="mergesort").reset_index(drop=True)

    te_df["d_idx"] = (te_df["date"] - min_date).dt.days.astype(np.int32)
    te_df["st_idx"] = te_df["store_nbr"].map(store_to_idx).astype(np.int32)
    te_df["f_idx"] = te_df["family"].map(fam_to_idx).astype(np.int32)
    te_df["sid"] = (te_df["f_idx"] * n_stores + te_df["st_idx"]).astype(np.int32)
    te_df["p_raw"] = np.maximum(0.0, te_df["onpromotion"].to_numpy(dtype=np.float32))
    te_df["lp"] = np.log1p(te_df["p_raw"]).astype(np.float32)

    sales_grid = np.full((n_series, n_cal), np.nan, dtype=np.float32)
    sales_raw_grid = np.full((n_series, n_cal), np.nan, dtype=np.float32)
    sales_grid[tr_df["sid"].to_numpy(), tr_df["d_idx"].to_numpy()] = tr_df["y"].to_numpy()
    sales_raw_grid[tr_df["sid"].to_numpy(), tr_df["d_idx"].to_numpy()] = tr_df["sales_raw"].to_numpy()

    # Known-future promo grids (zero target leakage)
    promo_grid = np.full((n_series, n_cal), np.nan, dtype=np.float32)
    promo_raw_grid = np.full((n_series, n_cal), np.nan, dtype=np.float32)
    promo_grid[tr_df["sid"].to_numpy(), tr_df["d_idx"].to_numpy()] = tr_df["lp"].to_numpy()
    promo_raw_grid[tr_df["sid"].to_numpy(), tr_df["d_idx"].to_numpy()] = tr_df["p_raw"].to_numpy()
    promo_grid[te_df["sid"].to_numpy(), te_df["d_idx"].to_numpy()] = te_df["lp"].to_numpy()
    promo_raw_grid[te_df["sid"].to_numpy(), te_df["d_idx"].to_numpy()] = te_df["p_raw"].to_numpy()

    p_valid = (~np.isnan(promo_grid)).astype(np.float32)
    p_fill = np.where(np.isnan(promo_grid), 0.0, promo_grid)
    cs_pv = np.concatenate([np.zeros((n_series, 1), dtype=np.float32), np.cumsum(p_fill, axis=1)], axis=1)
    cs_pc = np.concatenate([np.zeros((n_series, 1), dtype=np.float32), np.cumsum(p_valid, axis=1)], axis=1)
    d_all = np.arange(n_cal)

    def promo_roll(lo_arr, hi_arr):
        c = cs_pc[:, hi_arr] - cs_pc[:, lo_arr]
        return np.where(c > 0, (cs_pv[:, hi_arr] - cs_pv[:, lo_arr]) / np.maximum(c, 1.0), p_fill).astype(np.float32)

    promo_r7 = promo_roll(np.maximum(0, d_all - 6), d_all + 1)
    promo_r28 = promo_roll(np.maximum(0, d_all - 27), d_all + 1)
    promo_next7 = promo_roll(d_all, np.minimum(n_cal, d_all + 7))
    promo_lead1 = np.where(np.isnan(promo_grid[:, np.minimum(n_cal - 1, d_all + 1)]), p_fill, promo_grid[:, np.minimum(n_cal - 1, d_all + 1)]).astype(np.float32)
    promo_lead3 = np.where(np.isnan(promo_grid[:, np.minimum(n_cal - 1, d_all + 3)]), p_fill, promo_grid[:, np.minimum(n_cal - 1, d_all + 3)]).astype(np.float32)

    pr_fill = np.where(np.isnan(promo_raw_grid), 0.0, promo_raw_grid).reshape(n_fams, n_stores, n_cal)
    st_promo_tot = np.log1p(np.sum(pr_fill, axis=0)).astype(np.float32)
    fm_promo_tot = np.log1p(np.sum(pr_fill, axis=1)).astype(np.float32)

    # Calendar features
    cal = pd.DataFrame({"date": all_dates})
    dow = all_dates.day_of_week.to_numpy()
    dom = all_dates.day.to_numpy()
    month = all_dates.month.to_numpy()
    doy = all_dates.day_of_year.to_numpy()
    is_eom = all_dates.is_month_end.astype(np.float32)
    dsp = np.where(is_eom > 0, 0.0, np.where(dom >= 15, dom - 15.0, dom.astype(np.float32)))
    dtp = np.where(is_eom > 0, 0.0, np.where(dom < 15, 15.0 - dom, np.maximum(0.0, all_dates.days_in_month.to_numpy() - dom)))

    cal["dow"] = dow.astype(np.int8)
    cal["dom"] = dom.astype(np.int8)
    cal["month"] = month.astype(np.int8)
    cal["doy"] = doy.astype(np.int16)
    cal["is_weekend"] = (dow >= 5).astype(np.float32)
    cal["is_eom"] = is_eom
    cal["is_payday"] = ((dom == 15) | (is_eom > 0)).astype(np.float32)
    cal["dsp"] = dsp.astype(np.float32)
    cal["dtp"] = dtp.astype(np.float32)
    cal["dom_sin"] = np.sin(2.0 * np.pi * dom / 31.0).astype(np.float32)
    cal["dom_cos"] = np.cos(2.0 * np.pi * dom / 31.0).astype(np.float32)
    cal["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    cal["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    years = all_dates.year.to_numpy()
    sierra_dist = np.array([(d - pd.Timestamp(y, 8, 25)).days for d, y in zip(all_dates, years)], dtype=np.float32)
    costa_dist = np.array([(d - pd.Timestamp(y, 4, 15)).days for d, y in zip(all_dates, years)], dtype=np.float32)
    cal["school_sierra"] = np.exp(-0.5 * (sierra_dist / 18.0) ** 2).astype(np.float32)
    cal["school_costa"] = np.exp(-0.5 * (costa_dist / 18.0) ** 2).astype(np.float32)
    cal["eq_decay"] = np.where((all_dates - EQ_START).days >= 0, np.exp(-(all_dates - EQ_START).days / 21.0), 0.0).astype(np.float32)
    cal["is_eq_win"] = ((all_dates >= EQ_START) & (all_dates <= EQ_END)).astype(np.int8)
    cal["trend"] = (d_all / float(max(n_cal, 1))).astype(np.float32)

    oil_path = data_dir / "oil.csv"
    has_oil = oil_path.exists()
    if has_oil:
        oil_df = pd.read_csv(oil_path, parse_dates=["date"])
        oil_s = oil_df.set_index("date")["dcoilwtico"].reindex(all_dates).ffill().bfill()
        cal["oil"] = oil_s.to_numpy(dtype=np.float32)
        cal["oil_r28"] = oil_s.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)

    # Holidays & Events matched per store
    hol_path = data_dir / "holidays_events.csv"
    has_hol = hol_path.exists()
    hol_arr = np.zeros((n_cal, n_stores, 4), dtype=np.float32)
    hol_prev1 = np.zeros((n_cal, n_stores), dtype=np.float32)
    hol_next1 = np.zeros((n_cal, n_stores), dtype=np.float32)
    if has_hol:
        hol_df = pd.read_csv(hol_path, parse_dates=["date"])
        if "transferred" in hol_df.columns:
            hol_df = hol_df[~hol_df["transferred"].astype(str).str.lower().isin(["true", "1"])]
        cities = stores_df["city"].to_numpy()
        states = stores_df["state"].to_numpy()
        for row in hol_df.itertuples(index=False):
            di = date_to_idx.get(row.date)
            if di is None:
                continue
            htype = str(row.type)
            ch = 2 if htype == "Event" else (3 if htype == "Work Day" else (0 if str(row.locale) == "National" else 1))
            loc, loc_name = str(row.locale), str(row.locale_name)
            if loc == "National":
                hol_arr[di, :, ch] = 1.0
            elif loc == "Regional":
                hol_arr[di, states == loc_name, ch] = 1.0
            elif loc == "Local":
                hol_arr[di, cities == loc_name, ch] = 1.0
        any_h = (np.maximum(hol_arr[:, :, 0], hol_arr[:, :, 1]) > 0.0).astype(np.float32)
        hol_prev1[1:] = any_h[:-1]
        hol_next1[:-1] = any_h[1:]

    # Transactions
    tx_path = data_dir / "transactions.csv"
    has_tx = tx_path.exists()
    tx_grid = None
    if has_tx:
        tx_df = pd.read_csv(tx_path, parse_dates=["date"])
        tx_grid = np.full((n_stores, n_cal), np.nan, dtype=np.float32)
        tx_s = tx_df["store_nbr"].map(store_to_idx)
        tx_d = (tx_df["date"] - min_date).dt.days
        ok = tx_s.notna() & (tx_d >= 0) & (tx_d < n_cal)
        tx_grid[tx_s[ok].astype(np.int32).to_numpy(), tx_d[ok].astype(np.int32).to_numpy()] = np.log1p(
            np.maximum(0.0, tx_df.loc[ok, "transactions"].to_numpy(dtype=np.float32))
        )

    # Compact base frame spanning max train history + test
    max_tr_idx = int(tr_df["d_idx"].max())
    min_keep = max(0, max_tr_idx - HIST_DAYS - 100)
    tr_s = tr_df.loc[tr_df["d_idx"] >= min_keep, ["date", "d_idx", "st_idx", "f_idx", "sid", "sales_raw", "y", "lp"]].copy()
    tr_s["is_test"] = np.int8(0)
    tr_s["id"] = np.int64(-1)
    te_s = te_df[["id", "date", "d_idx", "st_idx", "f_idx", "sid", "lp"]].copy()
    te_s["sales_raw"] = np.float32(np.nan)
    te_s["y"] = np.float32(np.nan)
    te_s["is_test"] = np.int8(1)
    df = pd.concat([tr_s, te_s], ignore_index=True)

    d = df["d_idx"].to_numpy()
    st = df["st_idx"].to_numpy()
    sid = df["sid"].to_numpy()
    fam = df["f_idx"].to_numpy()

    city_codes = pd.factorize(stores_df["city"].astype(str))[0].astype(np.int16)
    state_codes = pd.factorize(stores_df["state"].astype(str))[0].astype(np.int16)
    type_codes = pd.factorize(stores_df["type"].astype(str))[0].astype(np.int8)
    clus_codes = pd.factorize(stores_df["cluster"].astype(str))[0].astype(np.int8)

    df["city_i"] = city_codes[st]
    df["state_i"] = state_codes[st]
    df["type_i"] = type_codes[st]
    df["clus_i"] = clus_codes[st]

    for cn in ("dow", "dom", "month", "doy", "is_weekend", "is_eom", "is_payday", "dsp", "dtp",
               "dom_sin", "dom_cos", "doy_sin", "doy_cos", "school_sierra", "school_costa", "eq_decay", "is_eq_win", "trend"):
        df[cn] = cal[cn].to_numpy()[d]
    if has_oil:
        df["oil"] = cal["oil"].to_numpy()[d]
        df["oil_r28"] = cal["oil_r28"].to_numpy()[d]
    if has_hol:
        df["is_nat_hol"] = hol_arr[d, st, 0]
        df["is_regloc_hol"] = hol_arr[d, st, 1]
        df["is_event"] = hol_arr[d, st, 2]
        df["is_workday"] = hol_arr[d, st, 3]
        df["hol_prev1"] = hol_prev1[d, st]
        df["hol_next1"] = hol_next1[d, st]

    df["promo_is"] = (df["lp"].to_numpy() > 0.0).astype(np.float32)
    df["promo_r7"] = promo_r7[sid, d]
    df["promo_r28"] = promo_r28[sid, d]
    df["promo_next7"] = promo_next7[sid, d]
    df["promo_lead1"] = promo_lead1[sid, d]
    df["promo_lead3"] = promo_lead3[sid, d]
    df["promo_diff_r7"] = df["lp"].to_numpy() - df["promo_r7"].to_numpy()
    df["st_promo_tot"] = st_promo_tot[st, d]
    df["fm_promo_tot"] = fm_promo_tot[fam, d]

    print(
        f"Loaded in {time.perf_counter() - t0:.2f}s | {n_stores} stores x {n_fams} families | "
        f"frame={len(df):,} rows | oil={has_oil} tx={has_tx} hol={has_hol}"
    )

    return {
        "df": df,
        "sales_grid": sales_grid,
        "sales_raw_grid": sales_raw_grid,
        "tx_grid": tx_grid,
        "has_oil": has_oil,
        "has_tx": has_tx,
        "has_hol": has_hol,
        "n_stores": n_stores,
        "n_fams": n_fams,
        "n_series": n_series,
        "n_cal": n_cal,
        "min_date": min_date,
        "max_tr_idx": max_tr_idx,
        "fams": fams,
    }


def compute_roll_grids(grid: np.ndarray, origin_idx: int):
    n_rows, n_cal = grid.shape
    g = grid.copy()
    if origin_idx + 1 < n_cal:
        g[:, origin_idx + 1 :] = np.nan
    valid = (~np.isnan(g)).astype(np.float32)
    g_fill = np.where(np.isnan(g), 0.0, g)
    cs_v = np.concatenate([np.zeros((n_rows, 1), dtype=np.float32), np.cumsum(g_fill, axis=1)], axis=1)
    cs_c = np.concatenate([np.zeros((n_rows, 1), dtype=np.float32), np.cumsum(valid, axis=1)], axis=1)
    cs_z = np.concatenate([np.zeros((n_rows, 1), dtype=np.float32), np.cumsum(((g_fill == 0.0) & (valid > 0.0)).astype(np.float32), axis=1)], axis=1)
    d = np.arange(n_cal)
    hi = d + 1

    def rm(win: int):
        lo = np.maximum(0, d - win + 1)
        c = cs_c[:, hi] - cs_c[:, lo]
        return np.where(c > 0, (cs_v[:, hi] - cs_v[:, lo]) / np.maximum(c, 1.0), 0.0).astype(np.float32)

    lo28 = np.maximum(0, d - 27)
    c28 = cs_c[:, hi] - cs_c[:, lo28]
    z28 = np.where(c28 > 0, (cs_z[:, hi] - cs_z[:, lo28]) / np.maximum(c28, 1.0), 0.0).astype(np.float32)
    return g, g_fill, valid, rm(7), rm(28), rm(56), z28


def build_causal_feature_matrix(data: dict, origin_idx: int):
    """Builds the leak-free v6.1-style feature matrix with smooth *_fresh rollups (NO y_lag_fresh / ewm_fresh)."""
    df = data["df"]
    d = df["d_idx"].to_numpy()
    st = df["st_idx"].to_numpy()
    sid = df["sid"].to_numpy()
    fam = df["f_idx"].to_numpy()

    # Exact horizon h in 1..16 (for both validation/test rows > origin and causal training rows <= origin)
    h = np.where(d > origin_idx, np.clip(d - origin_idx, 1, 16), (((d - origin_idx - 1) % 16) + 1)).astype(np.int32)
    ref = np.clip(d - h, 0, origin_idx)
    vr = (d - h) >= 0

    g, g_fill, valid, raw_r7, raw_r28, raw_r56, raw_z28 = compute_roll_grids(data["sales_grid"], origin_idx)
    r7 = np.where(vr, raw_r7[sid, ref], 0.0)
    r28 = np.where(vr, raw_r28[sid, ref], 0.0)
    r56 = np.where(vr, raw_r56[sid, ref], 0.0)
    z28 = np.where(vr, raw_z28[sid, ref], 0.0)

    # Smooth 4-week same-weekday rollup shifted >= horizon (lags 21, 28, 35, 42)
    ds = np.zeros(len(d), dtype=np.float32)
    dc = np.zeros(len(d), dtype=np.float32)
    for lag in (21, 28, 35, 42):
        src = d - lag
        ok = (src >= 0) & (src <= origin_idx)
        sc = np.clip(src, 0, origin_idx)
        ds += np.where(ok, g_fill[sid, sc], 0.0)
        dc += np.where(ok, valid[sid, sc], 0.0)
    dow_fresh = np.where(dc > 0, ds / np.maximum(dc, 1.0), r28).astype(np.float32)

    # Cross-sectional family/store baselines at exact horizon-shifted ref
    r28_3d = raw_r28.reshape(data["n_fams"], data["n_stores"], data["n_cal"])
    fm_r28 = np.where(vr, np.mean(r28_3d, axis=1)[fam, ref], r28).astype(np.float32)
    st_r28 = np.where(vr, np.mean(r28_3d, axis=0)[st, ref], r28).astype(np.float32)

    # Open-store-guarded YoY baseline (~364 days back)
    s_3d = data["sales_raw_grid"][:, : origin_idx + 1].reshape(data["n_fams"], data["n_stores"], origin_idx + 1)
    st_open = np.max(np.where(np.isnan(s_3d), 0.0, s_3d), axis=0) > 0.0
    cs_open = np.concatenate([np.zeros((data["n_stores"], 1), dtype=np.int32), np.cumsum(st_open.astype(np.int32), axis=1)], axis=1)
    src_yoy = np.clip(d - 361, 0, origin_idx)
    open7 = cs_open[st, src_yoy + 1] - cs_open[st, np.maximum(0, src_yoy - 6)]
    yoy_r28 = np.where((d >= 367) & ((d - 361) <= origin_idx) & (open7 >= 6), raw_r28[sid, src_yoy], r56).astype(np.float32)

    cat_cols = ["st_idx", "f_idx", "city_i", "state_i", "type_i", "clus_i"]
    base_num_cols = [
        "lp", "promo_is", "promo_r7", "promo_r28", "promo_next7", "promo_lead1", "promo_lead3",
        "promo_diff_r7", "st_promo_tot", "fm_promo_tot",
        "dow", "dom", "month", "doy", "is_weekend", "is_eom", "is_payday", "dsp", "dtp",
        "dom_sin", "dom_cos", "doy_sin", "doy_cos", "school_sierra", "school_costa", "eq_decay", "trend",
    ]
    if data["has_oil"]:
        base_num_cols.extend(["oil", "oil_r28"])
    if data["has_hol"]:
        base_num_cols.extend(["is_nat_hol", "is_regloc_hol", "is_event", "is_workday", "hol_prev1", "hol_next1"])

    dyn_names = ["h", "r7_fresh", "r28_fresh", "r56_fresh", "dow_fresh", "z28_fresh", "fm_r28_fresh", "st_r28_fresh", "yoy_r28"]
    dyn_cols = [h.astype(np.float32), r7, r28, r56, dow_fresh, z28, fm_r28, st_r28, yoy_r28]

    if data["has_tx"] and data["tx_grid"] is not None:
        _, _, _, _, tx_raw_r28, _, _ = compute_roll_grids(data["tx_grid"], origin_idx)
        tx_r28 = np.where(vr, tx_raw_r28[st, ref], 0.0).astype(np.float32)
        dyn_names.append("tx_r28_fresh")
        dyn_cols.append(tx_r28)

    all_cols = cat_cols + base_num_cols + dyn_names
    feat_df = pd.DataFrame({c: df[c].to_numpy() for c in cat_cols + base_num_cols})
    for nm, arr in zip(dyn_names, dyn_cols):
        feat_df[nm] = arr

    return feat_df, cat_cols, all_cols, r28.astype(np.float64)


def make_cat_frame(df_sub: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    out = df_sub.copy()
    for c in cat_cols:
        out[c] = out[c].astype("category")
    return out


def compute_dead_mask(sales_raw_grid: np.ndarray, origin_idx: int, sid_arr: np.ndarray, lp_arr: np.ndarray) -> np.ndarray:
    lo = max(0, origin_idx - 20)
    recent = sales_raw_grid[:, lo : origin_idx + 1]
    dead_s = np.max(np.where(np.isnan(recent), -1.0, recent), axis=1) <= 0.0
    return dead_s[sid_arr] & (lp_arr <= 0.0)


# ---------------------------------------------------------------------------
# Tree Model Runners (All Pure L2, Native Categoricals + GPU Fallback)
# ---------------------------------------------------------------------------

def fit_predict_tree(
    cfg: dict,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: pd.DataFrame,
    f_tr: np.ndarray,
    f_va: np.ndarray,
    cat_cols: list[str],
    use_gpu: bool,
) -> np.ndarray:
    lib = cfg["lib"]
    p = cfg["params"]
    fam_w = float(cfg.get("family_weight", 0.0))

    if lib == "lgb":
        cat_idx = [X_tr.columns.get_loc(c) for c in cat_cols]
        mdl = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=p["n_est"],
            num_leaves=p["num_leaves"],
            learning_rate=p["lr"],
            min_child_samples=p["mcs"],
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=p["col"],
            reg_alpha=p["alpha"],
            reg_lambda=p["lam"],
            n_jobs=-1,
            random_state=p["seed"],
            verbose=-1,
        )
        mdl.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_idx)
        pred_g = mdl.predict(X_va)

        if fam_w <= 0.0:
            return pred_g
        pred_f = pred_g.copy()
        f_nest = max(120, int(p["n_est"] * 0.5))
        f_leaves = max(15, min(31, int(p["num_leaves"] * 0.35)))
        f_cats = [c for c in cat_cols if c != "f_idx"]
        f_cat_idx = [X_tr.columns.get_loc(c) for c in f_cats]
        for fi in np.unique(f_va):
            tm = f_tr == fi
            vm = f_va == fi
            if np.sum(tm) < 200:
                continue
            mf = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=f_nest,
                num_leaves=f_leaves,
                learning_rate=p["lr"],
                min_child_samples=max(20, p["mcs"] // 2),
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=p["col"],
                reg_alpha=p["alpha"],
                reg_lambda=p["lam"],
                n_jobs=-1,
                random_state=p["seed"] + int(fi),
                verbose=-1,
            )
            mf.fit(X_tr.iloc[tm], y_tr[tm], sample_weight=w_tr[tm], categorical_feature=f_cat_idx)
            pred_f[vm] = mf.predict(X_va.iloc[vm])
        return (1.0 - fam_w) * pred_g + fam_w * pred_f

    elif lib == "xgb":
        Xc_tr = make_cat_frame(X_tr, cat_cols)
        Xc_va = make_cat_frame(X_va, cat_cols)
        # Align category levels strictly
        for c in cat_cols:
            Xc_va[c] = pd.Categorical(X_va[c], categories=Xc_tr[c].cat.categories)

        def run_xgb(df_t, yt, wt, df_v, nest, depth, seed_val):
            kw = dict(
                objective="reg:squarederror",
                tree_method="hist",
                enable_categorical=True,
                max_cat_to_onehot=8,
                n_estimators=nest,
                max_depth=depth,
                learning_rate=p["lr"],
                min_child_weight=p["mcw"],
                subsample=0.80,
                colsample_bytree=p["col"],
                reg_alpha=p["alpha"],
                reg_lambda=p["lam"],
                random_state=seed_val,
                n_jobs=-1,
            )
            if use_gpu:
                try:
                    m = xgb.XGBRegressor(**kw, device="cuda")
                    m.fit(df_t, yt, sample_weight=wt, verbose=False)
                    return m.predict(df_v)
                except Exception:
                    pass
            m = xgb.XGBRegressor(**kw, device="cpu")
            m.fit(df_t, yt, sample_weight=wt, verbose=False)
            return m.predict(df_v)

        pred_g = run_xgb(Xc_tr, y_tr, w_tr, Xc_va, p["n_est"], p["depth"], p["seed"])
        if fam_w <= 0.0:
            return pred_g
        pred_f = pred_g.copy()
        f_nest = max(120, int(p["n_est"] * 0.5))
        f_depth = max(4, p["depth"] - 2)
        for fi in np.unique(f_va):
            tm = f_tr == fi
            vm = f_va == fi
            if np.sum(tm) < 200:
                continue
            pred_f[vm] = run_xgb(Xc_tr.iloc[tm], y_tr[tm], w_tr[tm], Xc_va.iloc[vm], f_nest, f_depth, p["seed"] + int(fi))
        return (1.0 - fam_w) * pred_g + fam_w * pred_f

    elif lib == "cat":
        Xc_tr = X_tr.copy()
        Xc_va = X_va.copy()
        for c in cat_cols:
            Xc_tr[c] = Xc_tr[c].astype(np.int32)
            Xc_va[c] = Xc_va[c].astype(np.int32)
        pool_tr = Pool(Xc_tr, y_tr, weight=w_tr, cat_features=cat_cols)
        pool_va = Pool(Xc_va, cat_features=cat_cols)
        kw = dict(
            loss_function="RMSE",
            iterations=p["n_est"],
            depth=p["depth"],
            learning_rate=p["lr"],
            l2_leaf_reg=p["lam"],
            random_seed=p["seed"],
            verbose=False,
        )
        if use_gpu:
            try:
                m = CatBoostRegressor(**kw, task_type="GPU")
                m.fit(pool_tr)
                return m.predict(pool_va)
            except Exception as e:
                print(f"    [CatBoost GPU fallback -> CPU: {e}]")
        m = CatBoostRegressor(**kw, task_type="CPU", thread_count=-1)
        m.fit(pool_tr)
        return m.predict(pool_va)

    raise ValueError(f"Unknown lib: {lib}")


# ---------------------------------------------------------------------------
# Prioritized Pure-L2 Queue (LB-Aligned 3-Architecture Diversity)
# ---------------------------------------------------------------------------

def build_model_queue() -> list[dict]:
    q = []
    if HAS_LGB:
        q.extend([
            {"name": "lgb_l2_deep_s42", "lib": "lgb", "target": "direct", "family_weight": FAMILY_WEIGHT,
             "params": {"n_est": 1050, "num_leaves": 127, "lr": 0.040, "mcs": 45, "col": 0.78, "alpha": 1.0, "lam": 6.0, "seed": 42}},
            {"name": "lgb_l2_direct_s42", "lib": "lgb", "target": "direct", "family_weight": FAMILY_WEIGHT,
             "params": {"n_est": 900, "num_leaves": 95, "lr": 0.045, "mcs": 45, "col": 0.78, "alpha": 1.0, "lam": 6.0, "seed": 42}},
            {"name": "lgb_l2_resid_s42", "lib": "lgb", "target": "r28_resid", "family_weight": FAMILY_WEIGHT,
             "params": {"n_est": 950, "num_leaves": 95, "lr": 0.045, "mcs": 45, "col": 0.76, "alpha": 1.0, "lam": 8.0, "seed": 42}},
        ])
    if HAS_XGB:
        q.append(
            {"name": "xgb_l2_resid_s42", "lib": "xgb", "target": "r28_resid", "family_weight": FAMILY_WEIGHT,
             "params": {"n_est": 850, "depth": 8, "lr": 0.045, "mcw": 35, "col": 0.76, "alpha": 1.0, "lam": 8.0, "seed": 42}}
        )
    if HAS_CAT:
        q.append(
            {"name": "cat_l2_resid_d8_s42", "lib": "cat", "target": "r28_resid", "family_weight": 0.0,
             "params": {"n_est": 1400, "depth": 8, "lr": 0.055, "lam": 6.0, "seed": 42}}
        )
    if HAS_XGB:
        q.append(
            {"name": "xgb_l2_direct_s77", "lib": "xgb", "target": "direct", "family_weight": FAMILY_WEIGHT,
             "params": {"n_est": 875, "depth": 8, "lr": 0.045, "mcw": 35, "col": 0.78, "alpha": 1.0, "lam": 6.0, "seed": 77}}
        )
    if HAS_LGB:
        q.append(
            {"name": "lgb_l2_deep_resid_s77", "lib": "lgb", "target": "r28_resid", "family_weight": FAMILY_WEIGHT,
             "params": {"n_est": 1050, "num_leaves": 127, "lr": 0.040, "mcs": 45, "col": 0.75, "alpha": 1.0, "lam": 8.0, "seed": 77}}
        )
    if HAS_CAT:
        q.append(
            {"name": "cat_l2_direct_d7_s202", "lib": "cat", "target": "direct", "family_weight": 0.0,
             "params": {"n_est": 1400, "depth": 7, "lr": 0.060, "lam": 5.0, "seed": 202}}
        )
    if HAS_LGB:
        q.append(
            {"name": "lgb_l2_deep_s303", "lib": "lgb", "target": "direct", "family_weight": FAMILY_WEIGHT,
             "params": {"n_est": 1100, "num_leaves": 127, "lr": 0.038, "mcs": 50, "col": 0.74, "alpha": 1.5, "lam": 8.0, "seed": 303}}
        )
    return q


def evaluate_and_export_blend(
    ckpt_dir: Path,
    out_dir: Path,
    completed: list[dict],
    y_list: list[np.ndarray],
    open_list: list[np.ndarray],
    test_ids: np.ndarray,
    test_stores: np.ndarray,
):
    if not completed:
        return
    names = [c["name"] for c in completed]
    m = len(completed)
    oofs = []
    tests = []
    for c in completed:
        z = np.load(ckpt_dir / f"{c['name']}.npz")
        oofs.append([z[f"f{i}"].astype(np.float64) for i in range(6)])
        tests.append(z["test"].astype(np.float64))

    P_cl = [np.column_stack([oofs[j][i][open_list[i]] for j in range(m)]) for i in range(6)]
    P_rw = [np.column_stack([oofs[j][i] for j in range(m)]) for i in range(6)]
    y_cl = [y_list[i][open_list[i]] for i in range(6)]

    # Tune L2 shrinkage strictly on Forward-Only F2..F6 Clean Open-Store RMSLE
    best_l2, best_fw_cl, best_fw_rw = 0.015, 1e9, 1e9
    for l2 in (0.002, 0.005, 0.015, 0.04, 0.10):
        cl_se = cl_n = rw_se = rw_n = 0.0
        for k in range(1, 6):
            wk = solve_simplex_l2(np.vstack(P_cl[:k]), np.concatenate(y_cl[:k]), l2=l2)
            p_cl = P_cl[k] @ wk
            p_rw = P_rw[k] @ wk
            cl_se += float(np.sum((p_cl - y_cl[k]) ** 2)); cl_n += len(y_cl[k])
            rw_se += float(np.sum((p_rw - y_list[k]) ** 2)); rw_n += len(y_list[k])
        r_cl = float(np.sqrt(cl_se / max(cl_n, 1)))
        r_rw = float(np.sqrt(rw_se / max(rw_n, 1)))
        if r_cl < best_fw_cl:
            best_fw_cl, best_fw_rw, best_l2 = r_cl, r_rw, l2

    w_all = solve_simplex_l2(np.vstack(P_cl), np.concatenate(y_cl), l2=best_l2)
    T_mat = np.column_stack(tests)
    blend_log = np.clip(T_mat @ w_all, 0.0, None)
    sales_out = np.maximum(0.0, np.expm1(blend_log))

    print(f"\n=== Live Ensemble Update ({m} models | L2={best_l2:g}) ===")
    print(f"  Strict Forward-Only F2..F6 -> Clean: {best_fw_cl:.5f} | Raw: {best_fw_rw:.5f}")
    for nm, wt, c in sorted(zip(names, w_all, completed), key=lambda x: -x[1]):
        print(f"    {wt:6.2%} | {nm:<24} | All6 Clean: {c['all6_clean']:.5f} | Raw: {c['all6_raw']:.5f}")
    print(
        f"  Test log1p(sales): mean={float(np.mean(blend_log)):.4f} std={float(np.std(blend_log)):.4f} "
        f"max={float(np.max(blend_log)):.4f} zeros={int(np.sum(sales_out <= 1e-9))} max_sales={float(np.max(sales_out)):.1f}"
    )
    for s_chk in (18, 25, 52):
        sm = test_stores == s_chk
        if np.any(sm):
            print(f"    Store {s_chk:2d} mean log1p: {float(np.mean(blend_log[sm])):.4f}")

    sub_path = out_dir / "submission_v4_autopilot.csv"
    pd.DataFrame({"id": test_ids.astype(np.int64), "sales": sales_out}).sort_values("id").to_csv(sub_path, index=False)
    atomic_write_json(out_dir / "v4_summary.json", {
        "fw_clean": best_fw_cl,
        "fw_raw": best_fw_rw,
        "l2": best_l2,
        "weights": {nm: float(wt) for nm, wt in zip(names, w_all)},
        "models": completed,
    })
    print(f"  Updated {sub_path} ({len(test_ids):,} rows).")


def main():
    parser = argparse.ArgumentParser(description="Standalone Pure-L2 3-Architecture Walk-Forward Autopilot v4")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_v4"))
    parser.add_argument("--minutes", type=float, default=90.0, help="Time budget in minutes (resumable)")
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU for XGBoost/CatBoost")
    args = parser.parse_args()

    t_start = time.time()
    deadline = t_start + max(1.0, args.minutes) * 60.0
    out_dir = args.out_dir
    ckpt_dir = out_dir / "v4_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ckpt_dir / "metrics.json"

    print(
        f"=== Autopilot v4 | Budget: {args.minutes:.1f} min | "
        f"Libs: LGB={HAS_LGB} XGB={HAS_XGB} CAT={HAS_CAT} | GPU={not args.no_gpu} ==="
    )
    if not (HAS_LGB or HAS_XGB or HAS_CAT):
        raise RuntimeError("Install at least one of lightgbm, xgboost, or catboost to run autopilot_v4.py.")

    data_dir = resolve_data_dir(args.data_dir)
    data = load_data(data_dir)
    df = data["df"]
    d_arr = df["d_idx"].to_numpy()
    is_tr_all = df["is_test"].to_numpy() == 0
    te_mask = df["is_test"].to_numpy() == 1
    sid_arr = df["sid"].to_numpy()
    lp_arr = df["lp"].to_numpy(dtype=np.float64)
    fam_arr = df["f_idx"].to_numpy()
    y_all = df["y"].to_numpy(dtype=np.float64)
    is_eq_arr = df["is_eq_win"].to_numpy()
    test_ids = df.loc[te_mask, "id"].to_numpy()
    test_stores = (df.loc[te_mask, "st_idx"].to_numpy())  # used only for index lookup if needed
    store_vals = data["df"].loc[te_mask, "st_idx"].to_numpy() + 1  # rough fallback; exact lookup below
    if (data_dir / "stores.csv").exists():
        sv = pd.read_csv(data_dir / "stores.csv").sort_values("store_nbr")["store_nbr"].to_numpy()
        test_stores = sv[df.loc[te_mask, "st_idx"].to_numpy()]
    else:
        test_stores = store_vals

    # Ground-truth validation masks once
    y_list, open_list = [], []
    for _, v_start, v_end in ALL_FOLDS:
        vs, ve = (v_start - data["min_date"]).days, (v_end - data["min_date"]).days
        va_m = is_tr_all & (d_arr >= vs) & (d_arr <= ve)
        vsub = df.loc[va_m]
        y_list.append(vsub["y"].to_numpy(dtype=np.float64))
        open_list.append(vsub.groupby(["d_idx", "st_idx"], observed=True)["sales_raw"].transform("sum").to_numpy() > 0.0)

    # Precompute causal fold feature matrices lazily & keep only one active fold at a time (RAM-safe for 16 GB!)
    completed = []
    if meta_path.exists():
        completed = json.loads(meta_path.read_text(encoding="utf-8"))
    done_names = {c["name"] for c in completed if (ckpt_dir / f"{c['name']}.npz").exists()}
    completed = [c for c in completed if c["name"] in done_names]

    queue = build_model_queue()
    pending = [cfg for cfg in queue if cfg["name"] not in done_names]
    print(f"Queue: {len(queue)} models | Cached: {len(done_names)} | Pending: {len(pending)}")

    if completed:
        evaluate_and_export_blend(ckpt_dir, out_dir, completed, y_list, open_list, test_ids, test_stores)

    for cfg in pending:
        if time.time() >= deadline:
            print(f"\nTime budget reached ({args.minutes:.1f} min). Resume anytime to continue.")
            break
        t_m0 = time.perf_counter()
        print(f"\n>>> Training [{cfg['name']}] ({cfg['lib'].upper()} | target={cfg['target']} | fam_w={cfg['family_weight']})")

        fold_preds = {}
        try:
            for fi, (f_name, v_start, v_end) in enumerate(ALL_FOLDS):
                vs, ve = (v_start - data["min_date"]).days, (v_end - data["min_date"]).days
                origin = vs - 1
                feat_df, cat_cols, _, r28_all = build_causal_feature_matrix(data, origin)
                tr_m = is_tr_all & (d_arr >= origin - HIST_DAYS) & (d_arr <= origin)
                va_m = is_tr_all & (d_arr >= vs) & (d_arr <= ve)

                age = (origin - d_arr[tr_m]).astype(np.float64)
                w_tr = np.exp(-age / DECAY_DAYS)
                w_tr = np.where(is_eq_arr[tr_m] == 1, w_tr * EQ_WEIGHT, w_tr)

                # Single unified target/reconstruct path (prevents residual double-counting)
                y_tr = y_all[tr_m] - r28_all[tr_m] if cfg["target"] == "r28_resid" else y_all[tr_m]
                pred_raw = fit_predict_tree(
                    cfg, feat_df.loc[tr_m], y_tr, w_tr, feat_df.loc[va_m],
                    fam_arr[tr_m], fam_arr[va_m], cat_cols, use_gpu=not args.no_gpu,
                )
                if cfg["target"] == "r28_resid":
                    pred_raw = pred_raw + r28_all[va_m]
                dead_va = compute_dead_mask(data["sales_raw_grid"], origin, sid_arr[va_m], lp_arr[va_m])
                pred_f = np.where(dead_va, 0.0, np.clip(pred_raw, 0.0, None)).astype(np.float32)
                fold_preds[f"f{fi}"] = pred_f
                print(
                    f"  {f_name}: Clean={rmsle(pred_f[open_list[fi]], y_list[fi][open_list[fi]]):.5f} | "
                    f"Raw={rmsle(pred_f, y_list[fi]):.5f}"
                )

            # Full test.csv refit using identical target/reconstruct path
            origin_t = data["max_tr_idx"]
            feat_df, cat_cols, _, r28_all = build_causal_feature_matrix(data, origin_t)
            tr_m = is_tr_all & (d_arr >= origin_t - HIST_DAYS) & (d_arr <= origin_t)
            age = (origin_t - d_arr[tr_m]).astype(np.float64)
            w_tr = np.exp(-age / DECAY_DAYS)
            w_tr = np.where(is_eq_arr[tr_m] == 1, w_tr * EQ_WEIGHT, w_tr)
            y_tr = y_all[tr_m] - r28_all[tr_m] if cfg["target"] == "r28_resid" else y_all[tr_m]

            pred_t_raw = fit_predict_tree(
                cfg, feat_df.loc[tr_m], y_tr, w_tr, feat_df.loc[te_mask],
                fam_arr[tr_m], fam_arr[te_mask], cat_cols, use_gpu=not args.no_gpu,
            )
            if cfg["target"] == "r28_resid":
                pred_t_raw = pred_t_raw + r28_all[te_mask]
            dead_te = compute_dead_mask(data["sales_raw_grid"], origin_t, sid_arr[te_mask], lp_arr[te_mask])
            pred_t = np.where(dead_te, 0.0, np.clip(pred_t_raw, 0.0, None)).astype(np.float32)

        except KeyboardInterrupt:
            print("\nInterrupted cleanly — previous checkpoints remain intact.")
            break
        except Exception as exc:
            print(f"  [ERROR skipping {cfg['name']}]: {exc}")
            continue

        cl_se = sum(float(np.sum((fold_preds[f"f{i}"][open_list[i]] - y_list[i][open_list[i]]) ** 2)) for i in range(6))
        cl_n = sum(int(np.sum(open_list[i])) for i in range(6))
        rw_se = sum(float(np.sum((fold_preds[f"f{i}"] - y_list[i]) ** 2)) for i in range(6))
        rw_n = sum(len(y_list[i]) for i in range(6))

        atomic_save_npz(ckpt_dir / f"{cfg['name']}.npz", test=pred_t, **fold_preds)
        rec = {
            "name": cfg["name"],
            "lib": cfg["lib"],
            "target": cfg["target"],
            "all6_clean": float(np.sqrt(cl_se / max(cl_n, 1))),
            "all6_raw": float(np.sqrt(rw_se / max(rw_n, 1))),
            "test_mean": float(np.mean(pred_t)),
            "sec": round(time.perf_counter() - t_m0, 1),
        }
        completed.append(rec)
        done_names.add(cfg["name"])
        atomic_write_json(meta_path, completed)
        print(
            f"  -> Saved {cfg['name']} | All6 Clean: {rec['all6_clean']:.5f} | Raw: {rec['all6_raw']:.5f} | "
            f"test_mean={rec['test_mean']:.4f} ({rec['sec']:.1f}s)"
        )
        evaluate_and_export_blend(ckpt_dir, out_dir, completed, y_list, open_list, test_ids, test_stores)

    print(f"\n=== Autopilot v4 Finished in {(time.time() - t_start) / 60.0:.2f} min ===")


if __name__ == "__main__":
    main()