"""
Strong Linear / Pure Time-Series Diversity Models for Store Sales (Zero GBDT Trees!)
Builds and checkpoints 3 fast, 100% leak-free, vectorized closed-form models across F1..F6 + test:

  1. ts_ridge_hybrid  : Per-series Ridge on trend + DOW + Fourier (annual & monthly) + payday
                        + holidays + promo_log (with earthquake downweighting).
  2. ts_huber_fourier : Pure time-series (NO exogenous features!) IRLS Huber-loss Ridge-Fourier
                        so shocks (dry laws, stockouts, earthquake) don't distort trend/seasonality.
  3. ts_ar_seasonal   : Pure time-series AR-Seasonal Ridge using ONLY historical sales lags
                        (16, 21, 28, 35, 364, 371) + rolling means + DOW + annual Fourier + trend.
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd

import calibrate


def load_full_panel(data_dir: Path):
    tr = pd.read_csv(
        data_dir / "train.csv",
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
        parse_dates=["date"],
    )
    te = pd.read_csv(
        data_dir / "test.csv",
        usecols=["id", "date", "store_nbr", "family", "onpromotion"],
        parse_dates=["date"],
    ).sort_values("id", kind="mergesort").reset_index(drop=True)
    stores = pd.read_csv(data_dir / "stores.csv").sort_values("store_nbr").reset_index(drop=True)
    holidays = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])

    store_vals = stores["store_nbr"].to_numpy()
    fams = sorted(tr["family"].unique())
    st_map = {int(s): i for i, s in enumerate(store_vals)}
    fm_map = {f: i for i, f in enumerate(fams)}
    n_stores, n_fams = len(store_vals), len(fams)
    n_series = n_stores * n_fams

    min_date = tr["date"].min()
    max_date = te["date"].max()
    n_cal = (max_date - min_date).days + 1
    dates = pd.date_range(min_date, max_date, freq="D")

    y_grid = np.full((n_series, n_cal), np.nan, dtype=np.float64)
    raw_grid = np.full((n_series, n_cal), np.nan, dtype=np.float64)
    promo_grid = np.zeros((n_series, n_cal), dtype=np.float64)

    d_tr = (tr["date"] - min_date).dt.days.to_numpy(dtype=np.int32)
    sid_tr = (tr["family"].map(fm_map).to_numpy(dtype=np.int32) * n_stores
              + tr["store_nbr"].map(st_map).to_numpy(dtype=np.int32))
    raw_tr = np.maximum(0.0, tr["sales"].to_numpy(dtype=np.float64))
    y_grid[sid_tr, d_tr] = np.log1p(raw_tr)
    raw_grid[sid_tr, d_tr] = raw_tr
    promo_grid[sid_tr, d_tr] = np.log1p(np.maximum(0.0, tr["onpromotion"].to_numpy(dtype=np.float64)))

    d_te = (te["date"] - min_date).dt.days.to_numpy(dtype=np.int32)
    sid_te = (te["family"].map(fm_map).to_numpy(dtype=np.int32) * n_stores
              + te["store_nbr"].map(st_map).to_numpy(dtype=np.int32))
    promo_grid[sid_te, d_te] = np.log1p(np.maximum(0.0, te["onpromotion"].to_numpy(dtype=np.float64)))

    # Open store-day mask
    store_open = np.zeros((n_stores, n_cal), dtype=bool)
    for st in range(n_stores):
        store_open[st, :] = np.nansum(raw_grid[st::n_stores, :], axis=0) > 0.0

    # Holidays per store
    hol = holidays[holidays["transferred"] == False].copy()
    nat_dates = set(hol[(hol["locale"] == "National") & (hol["type"] != "Work Day")]["date"])
    work_dates = set(hol[hol["type"] == "Work Day"]["date"])
    reg_pairs = set(zip(hol[hol["locale"] == "Regional"]["date"], hol[hol["locale"] == "Regional"]["locale_name"]))
    loc_pairs = set(zip(hol[hol["locale"] == "Local"]["date"], hol[hol["locale"] == "Local"]["locale_name"]))

    nat_vec = np.array([1.0 if d in nat_dates else 0.0 for d in dates], dtype=np.float64)
    work_vec = np.array([1.0 if d in work_dates else 0.0 for d in dates], dtype=np.float64)
    eq_vec = ((dates >= pd.Timestamp("2016-04-16")) & (dates <= pd.Timestamp("2016-05-07"))).astype(np.float64)

    st_hol = np.zeros((n_stores, n_cal), dtype=np.float64)
    for si, row in stores.iterrows():
        s_state, s_city = row["state"], row["city"]
        for di, d in enumerate(dates):
            if (d, s_state) in reg_pairs or (d, s_city) in loc_pairs:
                st_hol[si, di] = 1.0

    return {
        "y_grid": y_grid,
        "promo_grid": promo_grid,
        "store_open": store_open,
        "nat_vec": nat_vec,
        "work_vec": work_vec,
        "eq_vec": eq_vec,
        "st_hol": st_hol,
        "dates": dates,
        "min_date": min_date,
        "n_stores": n_stores,
        "n_fams": n_fams,
        "n_series": n_series,
        "te_df": te,
    }


def build_base_time_design(dates: pd.DatetimeIndex, origin_idx: int) -> np.ndarray:
    t = (np.arange(len(dates), dtype=np.float64) - origin_idx) / 365.25
    dow = dates.day_of_week.to_numpy()
    dom = dates.day.to_numpy()
    doy = dates.day_of_year.to_numpy()
    cols = [np.ones(len(dates)), t, np.clip(t + 0.5, 0.0, None)]
    for d in range(1, 7):
        cols.append((dow == d).astype(np.float64))
    for k in range(1, 5):
        ang = 2.0 * np.pi * k * doy / 365.25
        cols.extend([np.sin(ang), np.cos(ang)])
    for k in range(1, 3):
        ang = 2.0 * np.pi * k * (dom - 1) / 30.44
        cols.extend([np.sin(ang), np.cos(ang)])
    cols.append(((dom == 15) | dates.is_month_end).astype(np.float64))
    cols.append(((dom == 16) | (dom == 1)).astype(np.float64))
    return np.column_stack(cols)


def fit_fold_models(panel: dict, origin_idx: int, vs_i: int, ve_i: int, target_sids: np.ndarray, target_didx: np.ndarray):
    y_grid = panel["y_grid"]
    promo_grid = panel["promo_grid"]
    store_open = panel["store_open"]
    nat_vec, work_vec, eq_vec, st_hol = panel["nat_vec"], panel["work_vec"], panel["eq_vec"], panel["st_hol"]
    dates = panel["dates"]
    n_stores, n_series = panel["n_stores"], panel["n_series"]
    n_va = ve_i - vs_i + 1

    X_base = build_base_time_design(dates, origin_idx)
    p_base = X_base.shape[1]

    # --- 1. ts_ridge_hybrid (hist=900, decay=300, promo + holidays + earthquake downweight) ---
    lo_h = max(0, origin_idx - 900 + 1)
    n_tr_h = origin_idx - lo_h + 1
    age_h = np.arange(n_tr_h - 1, -1, -1, dtype=np.float64)
    w_h = np.exp(-age_h / 300.0) * np.where(eq_vec[lo_h : origin_idx + 1] > 0, 0.25, 1.0)
    reg_h = np.eye(p_base + 5, dtype=np.float64) * 6.0
    reg_h[0, 0] = 1e-4
    reg_h[1, 1] = 60.0
    reg_h[2, 2] = 100.0
    for d in range(3, 9):
        reg_h[d, d] = 1.5
    reg_h[p_base, p_base] = 25.0      # promo_log (heavier reg to prevent F1/F2 spikes)
    reg_h[p_base + 1, p_base + 1] = 40.0  # promo_lag1
    reg_h[p_base + 2, p_base + 2] = 15.0  # nat_hol
    reg_h[p_base + 3, p_base + 3] = 15.0  # reg/loc hol
    reg_h[p_base + 4, p_base + 4] = 15.0  # workday

    pred_hyb = np.zeros((n_series, n_va), dtype=np.float64)

    # --- 2. ts_huber_fourier (PURE time-series, NO exogenous, IRLS Huber loss!) ---
    lo_f = max(0, origin_idx - 730 + 1)
    n_tr_f = origin_idx - lo_f + 1
    age_f = np.arange(n_tr_f - 1, -1, -1, dtype=np.float64)
    w_f = np.exp(-age_f / 260.0) * np.where(eq_vec[lo_f : origin_idx + 1] > 0, 0.25, 1.0)
    reg_f = np.eye(p_base, dtype=np.float64) * 8.0
    reg_f[0, 0] = 1e-4
    reg_f[1, 1] = 80.0
    reg_f[2, 2] = 120.0
    for d in range(3, 9):
        reg_f[d, d] = 1.5
    pred_hub = np.zeros((n_series, n_va), dtype=np.float64)

    # --- 3. ts_ar_seasonal (PURE historical sales lags + DOW + annual Fourier, NO exogenous!) ---
    lo_a = max(0, origin_idx - 730 + 1)
    n_tr_a = origin_idx - lo_a + 1
    age_a = np.arange(n_tr_a - 1, -1, -1, dtype=np.float64)
    w_a = np.exp(-age_a / 240.0) * np.where(eq_vec[lo_a : origin_idx + 1] > 0, 0.25, 1.0)
    # Use lag 16, 21, 28, 35, 364 + roll28_s16
    p_ar = 6 + 6 + 1 + 4  # intercept + DOW(6) + trend(1) + annual k=1..2(4) + 5 lags
    dow_all = dates.day_of_week.to_numpy()
    doy_all = dates.day_of_year.to_numpy()
    t_all = (np.arange(len(dates), dtype=np.float64) - origin_idx) / 365.25
    cols_ar = [np.ones(len(dates)), t_all]
    for d in range(1, 7):
        cols_ar.append((dow_all == d).astype(np.float64))
    for k in range(1, 3):
        ang = 2.0 * np.pi * k * doy_all / 365.25
        cols_ar.extend([np.sin(ang), np.cos(ang)])
    X_ar_base = np.column_stack(cols_ar)  # (N_cal, 12)
    lags = (16, 21, 28, 35, 364)
    reg_a = np.eye(X_ar_base.shape[1] + len(lags), dtype=np.float64) * 10.0
    reg_a[0, 0] = 1e-4
    reg_a[1, 1] = 80.0
    for d in range(2, 8):
        reg_a[d, d] = 2.0
    pred_ar = np.zeros((n_series, n_va), dtype=np.float64)

    X_base_va = X_base[vs_i : ve_i + 1]
    X_base_tr_h = X_base[lo_h : origin_idx + 1]
    X_base_tr_f = X_base[lo_f : origin_idx + 1]
    X_ar_tr_b = X_ar_base[lo_a : origin_idx + 1]
    X_ar_va_b = X_ar_base[vs_i : ve_i + 1]

    for sid in range(n_series):
        st = sid % n_stores
        # 1. Hybrid Ridge
        ys_h = y_grid[sid, lo_h : origin_idx + 1]
        ok_h = np.isfinite(ys_h) & store_open[st, lo_h : origin_idx + 1]
        if ok_h.sum() < 28:
            pred_hyb[sid, :] = max(0.0, float(np.nanmean(ys_h[ok_h]))) if ok_h.any() else 0.0
        else:
            p_tr = promo_grid[sid, lo_h : origin_idx + 1]
            p_lag1_tr = promo_grid[sid, np.maximum(0, np.arange(lo_h, origin_idx + 1) - 1)]
            X_tr_s = np.column_stack([
                X_base_tr_h, p_tr, p_lag1_tr,
                nat_vec[lo_h : origin_idx + 1], st_hol[st, lo_h : origin_idx + 1], work_vec[lo_h : origin_idx + 1]
            ])
            p_va = promo_grid[sid, vs_i : ve_i + 1]
            p_lag1_va = promo_grid[sid, np.arange(vs_i, ve_i + 1) - 1]
            X_va_s = np.column_stack([
                X_base_va, p_va, p_lag1_va,
                nat_vec[vs_i : ve_i + 1], st_hol[st, vs_i : ve_i + 1], work_vec[vs_i : ve_i + 1]
            ])
            sw = np.sqrt(w_h[ok_h])
            Xw = X_tr_s[ok_h] * sw[:, None]
            yw = ys_h[ok_h] * sw
            beta = np.linalg.solve(Xw.T @ Xw + reg_h, Xw.T @ yw)
            pred_hyb[sid, :] = np.clip(X_va_s @ beta, 0.0, float(np.max(ys_h[ok_h])) + 0.5)

        # 2. Pure Time-Series Huber-Fourier (3 IRLS iterations, delta=0.6)
        ys_f = y_grid[sid, lo_f : origin_idx + 1]
        ok_f = np.isfinite(ys_f) & store_open[st, lo_f : origin_idx + 1]
        if ok_f.sum() < 28:
            pred_hub[sid, :] = max(0.0, float(np.nanmean(ys_f[ok_f]))) if ok_f.any() else 0.0
        else:
            Xf = X_base_tr_f[ok_f]
            yf = ys_f[ok_f]
            wf = w_f[ok_f].copy()
            wt = wf
            beta = None
            for _ in range(3):
                sw = np.sqrt(wt)
                Xw = Xf * sw[:, None]
                yw = yf * sw
                beta = np.linalg.solve(Xw.T @ Xw + reg_f, Xw.T @ yw)
                res = np.abs(yf - Xf @ beta)
                hub = np.where(res <= 0.6, 1.0, 0.6 / np.maximum(res, 1e-12))
                wt = wf * hub
            pred_hub[sid, :] = np.clip(X_base_va @ beta, 0.0, None)

        # 3. Pure Time-Series AR-Seasonal (lags 16,21,28,35,364 — 100% safe for h=1..16!)
        ys_a = y_grid[sid, lo_a : origin_idx + 1]
        ok_a = np.isfinite(ys_a) & store_open[st, lo_a : origin_idx + 1]
        if ok_a.sum() < 35:
            pred_ar[sid, :] = max(0.0, float(np.nanmean(ys_a[ok_a]))) if ok_a.any() else 0.0
        else:
            fill_val = float(np.nanmean(ys_a[ok_a]))
            tr_idx = np.arange(lo_a, origin_idx + 1)
            va_idx = np.arange(vs_i, ve_i + 1)
            lag_tr = np.column_stack([
                np.where((tr_idx - lg) >= 0, y_grid[sid, np.maximum(0, tr_idx - lg)], fill_val)
                for lg in lags
            ])
            lag_va = np.column_stack([
                np.where((va_idx - lg) >= 0, y_grid[sid, np.maximum(0, va_idx - lg)], fill_val)
                for lg in lags
            ])
            lag_tr = np.where(np.isfinite(lag_tr), lag_tr, fill_val)
            lag_va = np.where(np.isfinite(lag_va), lag_va, fill_val)
            Xa_tr = np.hstack([X_ar_tr_b, lag_tr])[ok_a]
            Xa_va = np.hstack([X_ar_va_b, lag_va])
            sw = np.sqrt(w_a[ok_a])
            Xw = Xa_tr * sw[:, None]
            yw = ys_a[ok_a] * sw
            beta = np.linalg.solve(Xw.T @ Xw + reg_a, Xw.T @ yw)
            pred_ar[sid, :] = np.clip(Xa_va @ beta, 0.0, None)

    off = target_didx - vs_i
    return pred_hyb[target_sids, off], pred_hub[target_sids, off], pred_ar[target_sids, off]


def main():
    t0 = time.perf_counter()
    data_dir = Path("data")
    ckpt_dir = Path("outputs_v4_1/v4_checkpoints")
    aligned = calibrate.load_aligned_folds_and_test(data_dir)
    folds = aligned["folds"]
    panel = load_full_panel(data_dir)
    min_date = panel["min_date"]
    n_series = panel["n_series"]
    print(f"Loaded full panel in {time.perf_counter()-t0:.2f}s")

    out_hyb, out_hub, out_ar = {}, {}, {}
    for k, (f_name, vs, ve) in enumerate(calibrate.ALL_FOLDS):
        t1 = time.perf_counter()
        vs_i = (vs - min_date).days
        ve_i = (ve - min_date).days
        n_d = ve_i - vs_i + 1
        sids = np.repeat(np.arange(n_series, dtype=np.int32), n_d)
        didx = np.tile(np.arange(vs_i, ve_i + 1, dtype=np.int32), n_series)
        ph, pu, pa = fit_fold_models(panel, vs_i - 1, vs_i, ve_i, sids, didx)
        dm = folds[k]["dead"]
        ph = np.where(dm, 0.0, ph); pu = np.where(dm, 0.0, pu); pa = np.where(dm, 0.0, pa)
        out_hyb[f"f{k}"] = ph.astype(np.float32)
        out_hub[f"f{k}"] = pu.astype(np.float32)
        out_ar[f"f{k}"] = pa.astype(np.float32)
        om = folds[k]["open"]; yt = folds[k]["y"]
        print(f"  [{f_name}] hybrid={calibrate.rmsle(ph[om],yt[om]):.5f} | huber_fourier={calibrate.rmsle(pu[om],yt[om]):.5f} | ar_seasonal={calibrate.rmsle(pa[om],yt[om]):.5f} ({time.perf_counter()-t1:.1f}s)")

    # Test predictions
    max_tr_idx = (pd.Timestamp("2017-08-15") - min_date).days
    te_vs = max_tr_idx + 1
    te_ve = len(panel["dates"]) - 1
    te_sids = aligned["test"]["sid"]
    te_didx = (panel["te_df"]["date"] - min_date).dt.days.to_numpy(dtype=np.int32)
    ph_t, pu_t, pa_t = fit_fold_models(panel, max_tr_idx, te_vs, te_ve, te_sids, te_didx)
    dm_t = aligned["test"]["dead"]
    out_hyb["test"] = np.where(dm_t, 0.0, ph_t).astype(np.float32)
    out_hub["test"] = np.where(dm_t, 0.0, pu_t).astype(np.float32)
    out_ar["test"] = np.where(dm_t, 0.0, pa_t).astype(np.float32)

    np.savez_compressed(ckpt_dir / "ts_ridge_hybrid.npz", **out_hyb)
    np.savez_compressed(ckpt_dir / "ts_huber_fourier.npz", **out_hub)
    np.savez_compressed(ckpt_dir / "ts_ar_seasonal.npz", **out_ar)

    print("\n=== Standalone Walk-Forward Summary ===")
    for nm, d in [("ts_ridge_hybrid", out_hyb), ("ts_huber_fourier", out_hub), ("ts_ar_seasonal", out_ar)]:
        se_a = n_a = se_26 = n_26 = 0.0
        pfs = []
        for k in range(6):
            om = folds[k]["open"]; yt = folds[k]["y"]; p = d[f"f{k}"].astype(np.float64)
            se = float(np.sum((p[om] - yt[om]) ** 2)); nn = int(om.sum())
            pfs.append(np.sqrt(se / nn))
            se_a += se; n_a += nn
            if k >= 1: se_26 += se; n_26 += nn
        print(f"  {nm:<18} | All6={np.sqrt(se_a/n_a):.5f} | F2..F6={np.sqrt(se_26/n_26):.5f} | {[round(float(x),4) for x in pfs]}")


if __name__ == "__main__":
    main()
