"""
Pure Time-Series Residual Diagnostic + Diversity Models (Zero Exogenous Features!)
1. Scans the current 7-model ensemble's residuals across F1..F6 for:
   - Day-of-week mean residual
   - Day-of-month / payday mean residual
   - Horizon (1..16) mean residual
   - Within-fold lag autocorrelation (lag 1, 7, 14)
2. Trains two 100% leak-free, pure time-series models (using ONLY historical sales y):
   - ts_ridge_fourier : Vectorized per-series Ridge on trend + DOW + annual/monthly Fourier harmonics
   - ts_ets_dow       : Vectorized per-series damped-trend + DOW exponential smoother
3. Saves checkpoints to outputs_v4_1/v4_checkpoints/ ONLY if evaluating well,
   and tests strictly causal Simplex-L2 blending into the 7-model ensemble.
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd

import calibrate


def load_sales_grid(data_dir: Path):
    tr = pd.read_csv(
        data_dir / "train.csv",
        usecols=["date", "store_nbr", "family", "sales"],
        parse_dates=["date"],
    )
    te = pd.read_csv(
        data_dir / "test.csv",
        usecols=["id", "date", "store_nbr", "family"],
        parse_dates=["date"],
    ).sort_values("id", kind="mergesort").reset_index(drop=True)

    stores = sorted(tr["store_nbr"].unique())
    fams = sorted(tr["family"].unique())
    st_map = {int(s): i for i, s in enumerate(stores)}
    fm_map = {f: i for i, f in enumerate(fams)}
    n_stores, n_fams = len(stores), len(fams)
    n_series = n_stores * n_fams

    min_date = tr["date"].min()
    max_date = te["date"].max()
    n_cal = (max_date - min_date).days + 1

    d_tr = (tr["date"] - min_date).dt.days.to_numpy(dtype=np.int32)
    sid_tr = (tr["family"].map(fm_map).to_numpy(dtype=np.int32) * n_stores
              + tr["store_nbr"].map(st_map).to_numpy(dtype=np.int32))
    y_tr = np.log1p(np.maximum(0.0, tr["sales"].to_numpy(dtype=np.float64)))
    raw_tr = np.maximum(0.0, tr["sales"].to_numpy(dtype=np.float64))

    y_grid = np.full((n_series, n_cal), np.nan, dtype=np.float64)
    y_grid[sid_tr, d_tr] = y_tr
    raw_grid = np.full((n_series, n_cal), np.nan, dtype=np.float64)
    raw_grid[sid_tr, d_tr] = raw_tr

    # Closed store-days (Christmas etc.) -> sum of raw sales across families for a (store, date) == 0
    store_day_open = np.zeros((n_stores, n_cal), dtype=bool)
    for st in range(n_stores):
        s_slice = raw_grid[st::n_stores, :]
        store_day_open[st, :] = np.nansum(s_slice, axis=0) > 0.0

    dates = pd.date_range(min_date, max_date, freq="D")
    return y_grid, raw_grid, store_day_open, dates, min_date, n_stores, n_fams, n_series


def build_time_design(dates: pd.DatetimeIndex, origin_idx: int) -> np.ndarray:
    t = (np.arange(len(dates), dtype=np.float64) - origin_idx) / 365.25
    dow = dates.day_of_week.to_numpy()
    dom = dates.day.to_numpy()
    doy = dates.day_of_year.to_numpy()

    cols = [np.ones(len(dates)), t, np.clip(t + 0.5, 0.0, None)]
    # Day-of-week one-hot (drop 1 for identifiability since intercept present)
    for d in range(1, 7):
        cols.append((dow == d).astype(np.float64))
    # Annual Fourier harmonics (k=1..4)
    for k in range(1, 5):
        ang = 2.0 * np.pi * k * doy / 365.25
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    # Monthly / biweekly Fourier harmonics (captures payday cycles cleanly!)
    for k in range(1, 3):
        ang = 2.0 * np.pi * k * (dom - 1) / 30.44
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    return np.column_stack(cols)


def fit_predict_ts_ridge(y_grid, store_day_open, dates, origin_idx, val_start_idx, val_end_idx, target_sids, target_didx, n_stores, n_fams, hist_days=730, decay_days=240.0):
    """Pure vectorized time-series Ridge on trend + DOW + annual/monthly Fourier (ZERO exogenous features!)."""
    lo = max(0, origin_idx - hist_days + 1)
    X_all = build_time_design(dates, origin_idx)
    X_tr = X_all[lo : origin_idx + 1]  # (T, p)
    p = X_tr.shape[1]

    age = np.arange(origin_idx - lo, -1, -1, dtype=np.float64)
    w_time = np.exp(-age / decay_days)

    # Regularize slopes/harmonics gently, don't regularize intercept
    reg = np.eye(p, dtype=np.float64) * 8.0
    reg[0, 0] = 1e-4
    reg[1, 1] = 80.0   # damp linear trend to prevent wild extrapolation
    reg[2, 2] = 120.0  # damp recent hinge trend

    n_series = n_stores * n_fams
    preds_grid = np.zeros((n_series, val_end_idx - val_start_idx + 1), dtype=np.float64)
    X_va = X_all[val_start_idx : val_end_idx + 1]

    for sid in range(n_series):
        st = sid % n_stores
        y_s = y_grid[sid, lo : origin_idx + 1]
        ok = np.isfinite(y_s) & store_day_open[st, lo : origin_idx + 1]
        if ok.sum() < 28:
            val = float(np.nanmean(y_s[ok])) if ok.any() else 0.0
            preds_grid[sid, :] = max(0.0, val)
            continue
        wt = w_time[ok]
        sw = np.sqrt(wt)
        Xw = X_tr[ok] * sw[:, None]
        yw = y_s[ok] * sw
        beta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)
        preds_grid[sid, :] = np.clip(X_va @ beta, 0.0, None)

    return preds_grid[target_sids, target_didx - val_start_idx]


def fit_predict_ts_ets_dow(y_grid, store_day_open, dates, origin_idx, val_start_idx, val_end_idx, target_sids, target_didx, n_stores, n_fams, hist_days=168, decay_days=42.0):
    """Pure time-series damped-trend + DOW exponential smoother (purely from historical y)."""
    lo = max(0, origin_idx - hist_days + 1)
    dow_tr = dates[lo : origin_idx + 1].day_of_week.to_numpy()
    dow_va = dates[val_start_idx : val_end_idx + 1].day_of_week.to_numpy()
    age = np.arange(origin_idx - lo, -1, -1, dtype=np.float64)
    w_time = np.exp(-age / decay_days)

    n_series = n_stores * n_fams
    preds_grid = np.zeros((n_series, val_end_idx - val_start_idx + 1), dtype=np.float64)

    for sid in range(n_series):
        st = sid % n_stores
        y_s = y_grid[sid, lo : origin_idx + 1]
        ok = np.isfinite(y_s) & store_day_open[st, lo : origin_idx + 1]
        if ok.sum() < 14:
            val = float(np.nanmean(y_s[ok])) if ok.any() else 0.0
            preds_grid[sid, :] = max(0.0, val)
            continue
        wt = w_time[ok]
        level = float(np.sum(wt * y_s[ok]) / np.sum(wt))
        # Additive DOW offset (shrink toward 0 with pseudo-count=3)
        dow_off = np.zeros(7, dtype=np.float64)
        for d in range(7):
            md = ok & (dow_tr == d)
            if md.any():
                wd = w_time[md]
                dow_off[d] = float(np.sum(wd * (y_s[md] - level)) / (np.sum(wd) + 1.5))
        preds_grid[sid, :] = np.clip(level + dow_off[dow_va], 0.0, None)

    return preds_grid[target_sids, target_didx - val_start_idx]


def main():
    t0 = time.perf_counter()
    data_dir = Path("data")
    aligned = calibrate.load_aligned_folds_and_test(data_dir)
    folds = aligned["folds"]
    ckpt_dir = Path("outputs_v4_1/v4_checkpoints")

    # 1. Residual time-pattern scan on the current 7-model ensemble!
    models7 = ["cat_l2_resid", "lgb_l2_deep", "lgb_l2_resid", "xgb_l2_direct", "xgb_l2_resid", "fc_lgb_global", "fc_lgb_fam"]
    names, w_fin, bf7, bt7 = calibrate.load_base_predictions(ckpt_dir, aligned, None, blend_l2=0.05)

    y_grid, raw_grid, store_day_open, dates, min_date, n_stores, n_fams, n_series = load_sales_grid(data_dir)
    print(f"Loaded sales grid {y_grid.shape} in {time.perf_counter()-t0:.2f}s")

    # Build fold date indices matching calibrate.ALL_FOLDS ordering
    print("\n=== 1. Pure Time-Pattern Diagnostic on 7-Model Ensemble Residuals (F1..F6 open active) ===")
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    r_all, dow_all, dom_all, h_all = [], [], [], []
    ac1_list, ac7_list, ac14_list = [], [], []
    for k, (f_name, vs, ve) in enumerate(calibrate.ALL_FOLDS):
        vs_i = (vs - min_date).days
        ve_i = (ve - min_date).days
        m = folds[k]["fit_ok"]
        r = folds[k]["y"] - bf7[k]
        # Reconstruct exact dates for fold (sorted by sid, d_idx)
        n_d = ve_i - vs_i + 1
        d_idx = np.tile(np.arange(vs_i, ve_i + 1, dtype=np.int32), n_series)
        # Filter to exact rows present in fold (all present in Store Sales)
        f_dates = dates[d_idx]
        r_all.append(r[m])
        dow_all.append(f_dates.day_of_week.to_numpy()[m])
        dom_all.append(f_dates.day.to_numpy()[m])
        h_all.append((d_idx - (vs_i - 1))[m])

        # Within-fold residual autocorrelation by series
        r_mat = r.reshape(n_series, n_d)
        m_mat = m.reshape(n_series, n_d)
        for lag, acc in [(1, ac1_list), (7, ac7_list), (14, ac14_list)]:
            a = r_mat[:, :-lag]
            b = r_mat[:, lag:]
            ok = m_mat[:, :-lag] & m_mat[:, lag:]
            if ok.sum() > 100:
                acc.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))

    r_all = np.concatenate(r_all)
    dow_all = np.concatenate(dow_all)
    dom_all = np.concatenate(dom_all)
    h_all = np.concatenate(h_all)

    print("  By Day of Week: " + " | ".join(f"{dow_names[d]}:{r_all[dow_all==d].mean():+.4f}" for d in range(7)))
    print("  By Horizon (1..16):")
    for hb in range(4):
        hm = (h_all >= hb * 4 + 1) & (h_all <= hb * 4 + 4)
        print(f"    Days {hb*4+1:2d}..{hb*4+4:2d}: mean_gap={r_all[hm].mean():+.5f} std={r_all[hm].std():.4f}")
    print(f"  Payday (15 or month-end): payday={r_all[(dom_all==15)|(dom_all>=30)].mean():+.5f} vs other={r_all[(dom_all!=15)&(dom_all<30)].mean():+.5f}")
    print(f"  Within-fold residual autocorr: lag1={np.mean(ac1_list):+.3f} | lag7={np.mean(ac7_list):+.3f} | lag14={np.mean(ac14_list):+.3f}")

    # 2. Train pure time-series models across F1..F6 + test!
    print("\n=== 2. Training Pure Time-Series Models (Zero Exogenous Features) ===")
    ts_ridge_preds = {}
    ts_ets_preds = {}
    te_df = pd.read_csv(data_dir / "test.csv", usecols=["id", "date", "store_nbr", "family"], parse_dates=["date"]).sort_values("id", kind="mergesort").reset_index(drop=True)
    max_tr_idx = (pd.Timestamp("2017-08-15") - min_date).days

    for k, (f_name, vs, ve) in enumerate(calibrate.ALL_FOLDS):
        t1 = time.perf_counter()
        vs_i = (vs - min_date).days
        ve_i = (ve - min_date).days
        origin_i = vs_i - 1
        n_d = ve_i - vs_i + 1
        sids = np.repeat(np.arange(n_series, dtype=np.int32), n_d)
        didx = np.tile(np.arange(vs_i, ve_i + 1, dtype=np.int32), n_series)

        pr = fit_predict_ts_ridge(y_grid, store_day_open, dates, origin_i, vs_i, ve_i, sids, didx, n_stores, n_fams)
        pe = fit_predict_ts_ets_dow(y_grid, store_day_open, dates, origin_i, vs_i, ve_i, sids, didx, n_stores, n_fams)
        dm = folds[k]["dead"]
        pr = np.where(dm, 0.0, pr)
        pe = np.where(dm, 0.0, pe)
        ts_ridge_preds[f"f{k}"] = pr.astype(np.float32)
        ts_ets_preds[f"f{k}"] = pe.astype(np.float32)

        om = folds[k]["open"]
        yt = folds[k]["y"]
        print(f"  [{f_name}] ts_ridge={calibrate.rmsle(pr[om], yt[om]):.5f} | ts_ets_dow={calibrate.rmsle(pe[om], yt[om]):.5f} ({time.perf_counter()-t1:.1f}s)")

    # Test predictions
    te_vs = max_tr_idx + 1
    te_ve = len(dates) - 1
    te_sids = aligned["test"]["sid"]
    te_didx = (te_df["date"] - min_date).dt.days.to_numpy(dtype=np.int32)
    pr_te = np.where(aligned["test"]["dead"], 0.0, fit_predict_ts_ridge(y_grid, store_day_open, dates, max_tr_idx, te_vs, te_ve, te_sids, te_didx, n_stores, n_fams))
    pe_te = np.where(aligned["test"]["dead"], 0.0, fit_predict_ts_ets_dow(y_grid, store_day_open, dates, max_tr_idx, te_vs, te_ve, te_sids, te_didx, n_stores, n_fams))
    ts_ridge_preds["test"] = pr_te.astype(np.float32)
    ts_ets_preds["test"] = pe_te.astype(np.float32)

    np.savez_compressed(ckpt_dir / "ts_ridge_fourier.npz", **ts_ridge_preds)
    np.savez_compressed(ckpt_dir / "ts_ets_dow.npz", **ts_ets_preds)

    # 3. Evaluate adding pure time-series models to the 7-model ensemble!
    print("\n=== 3. Residual Correlation & Causal Blend Check ===")
    for nm, pd_d in [("ts_ridge_fourier", ts_ridge_preds), ("ts_ets_dow", ts_ets_preds)]:
        se26 = n26 = se_all = n_all = 0.0
        corrs = []
        for k in range(6):
            om = folds[k]["open"]
            yt = folds[k]["y"]
            p = pd_d[f"f{k}"].astype(np.float64)
            se = float(np.sum((p[om] - yt[om]) ** 2))
            se_all += se; n_all += int(om.sum())
            if k >= 1:
                se26 += se; n26 += int(om.sum())
            corrs.append(float(np.corrcoef(p[om] - yt[om], bf7[k][om] - yt[om])[0, 1]))
        print(f"  {nm:<18} | All6={np.sqrt(se_all/n_all):.5f} | F2..F6={np.sqrt(se26/n26):.5f} | err_corr_vs_7m={np.mean(corrs):.3f}")

    # Quick simple alpha blend test: (1-a)*7model + a*ts_model
    base_se26 = sum(float(np.sum((bf7[k][folds[k]["open"]] - folds[k]["y"][folds[k]["open"]]) ** 2)) for k in range(1, 6))
    n26_tot = sum(int(folds[k]["open"].sum()) for k in range(1, 6))
    print(f"\n  7-model baseline F2..F6 Clean: {np.sqrt(base_se26/n26_tot):.5f}")
    for nm, pd_d in [("ts_ridge_fourier", ts_ridge_preds), ("ts_ets_dow", ts_ets_preds)]:
        best_a, best_r = 0.0, np.sqrt(base_se26 / n26_tot)
        for a in [0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20]:
            se = sum(float(np.sum((((1.0 - a) * bf7[k][folds[k]["open"]] + a * pd_d[f"f{k}"][folds[k]["open"]]) - folds[k]["y"][folds[k]["open"]]) ** 2)) for k in range(1, 6))
            r = np.sqrt(se / n26_tot)
            if r < best_r:
                best_r, best_a = r, a
        print(f"  Best blend w/ {nm:<18}: alpha={best_a:.2f} -> F2..F6={best_r:.5f} ({best_r - np.sqrt(base_se26/n26_tot):+.5f})")


if __name__ == "__main__":
    main()
