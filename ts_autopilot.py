"""
Resumable Time-Budgeted Autopilot for Pure-Y Time-Series & Hybrid Diversity Models.
Matches store-sales-ai/ (calibrate.py, strong_ts_models.py, ensemble_best.py) exactly.

Usage:
    python ts_autopilot.py --budget 300
    python ts_autopilot.py --budget 600 --keep-top-ts 8
    python ts_autopilot.py --reset
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import calibrate
import strong_ts_models as stm


GBDT_BASE = [
    "cat_l2_resid",
    "lgb_l2_deep",
    "lgb_l2_resid",
    "xgb_l2_direct",
    "xgb_l2_resid",
    "fc_lgb_global",
    "fc_lgb_fam",
]

EXISTING_TS = [
    "ts_ridge_fourier",
    "ts_ets_dow",
    "ts_huber_fourier",
    "ts_ar_seasonal",
    "ts_ridge_hybrid",
]


def _replace_with_retry(tmp: Path, path: Path, retries: int = 8, delay: float = 0.25):
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(delay * (1 + i * 0.5))


def atomic_save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    try:
        _replace_with_retry(tmp, path)
    except PermissionError:
        np.savez_compressed(path, **arrays)
        tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        _replace_with_retry(tmp, path)
    except PermissionError:
        path.write_text(text, encoding="utf-8")
        tmp.unlink(missing_ok=True)


def solve_simplex_prior(P: np.ndarray, y: np.ndarray, w_prior: np.ndarray, l2: float, n_iter: int = 250) -> np.ndarray:
    m = P.shape[1]
    n = float(max(P.shape[0], 1))
    G = (P.T @ P) / n + l2 * np.eye(m, dtype=np.float64)
    c = (P.T @ y) / n + l2 * w_prior
    L = max(float(np.linalg.eigvalsh(G)[-1]), 1e-6)
    w = w_prior.copy()
    v = w.copy()
    t = 1.0
    for _ in range(n_iter):
        w_new = calibrate.project_simplex(v - (G @ v - c) / L)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        v = w_new + ((t - 1.0) / t_new) * (w_new - w)
        if np.max(np.abs(w_new - w)) < 1e-9:
            w = w_new
            break
        w = w_new
        t = t_new
    s = float(np.sum(w))
    return w / s if s > 0 else w_prior.copy()


def build_time_design(dates: pd.DatetimeIndex, origin_idx: int, k_ann: int, k_mon: int, use_payday: bool) -> np.ndarray:
    t = (np.arange(len(dates), dtype=np.float64) - origin_idx) / 365.25
    dow = dates.day_of_week.to_numpy()
    dom = dates.day.to_numpy()
    doy = dates.day_of_year.to_numpy()
    cols = [np.ones(len(dates)), t, np.clip(t + 0.5, 0.0, None)]
    for d in range(1, 7):
        cols.append((dow == d).astype(np.float64))
    for k in range(1, k_ann + 1):
        ang = 2.0 * np.pi * k * doy / 365.25
        cols.extend([np.sin(ang), np.cos(ang)])
    for k in range(1, k_mon + 1):
        ang = 2.0 * np.pi * k * (dom - 1) / 30.44
        cols.extend([np.sin(ang), np.cos(ang)])
    if use_payday:
        cols.append(((dom == 15) | dates.is_month_end).astype(np.float64))
        cols.append(((dom == 16) | (dom == 1)).astype(np.float64))
    return np.column_stack(cols)


def fit_fold_candidate(cfg: dict, panel: dict, origin_idx: int, vs_i: int, ve_i: int,
                       target_sids: np.ndarray, target_didx: np.ndarray) -> np.ndarray:
    family = cfg["family"]
    y_grid = panel["y_grid"]
    promo_grid = panel["promo_grid"]
    store_open = panel["store_open"]
    nat_vec, work_vec, eq_vec, st_hol = panel["nat_vec"], panel["work_vec"], panel["eq_vec"], panel["st_hol"]
    dates = panel["dates"]
    n_stores, n_series = panel["n_stores"], panel["n_series"]
    n_va = ve_i - vs_i + 1
    preds_grid = np.zeros((n_series, n_va), dtype=np.float64)

    hist_days = int(cfg["hist_days"])
    decay_days = float(cfg["decay_days"])
    eq_wt = float(cfg.get("eq_wt", 0.25))
    lo = max(0, origin_idx - hist_days + 1)
    n_tr = origin_idx - lo + 1
    age = np.arange(n_tr - 1, -1, -1, dtype=np.float64)
    w_time = np.exp(-age / decay_days) * np.where(eq_vec[lo : origin_idx + 1] > 0, eq_wt, 1.0)

    if family in ("fourier_ridge", "fourier_huber", "hybrid_ridge"):
        k_ann = int(cfg["k_ann"])
        k_mon = int(cfg["k_mon"])
        use_payday = bool(cfg.get("use_payday", True))
        X_base = build_time_design(dates, origin_idx, k_ann, k_mon, use_payday)
        p_base = X_base.shape[1]
        reg_val = float(cfg["reg"])
        reg_trend = float(cfg.get("reg_trend", 80.0))
        reg_dow = float(cfg.get("reg_dow", 1.5))

        if family == "hybrid_ridge":
            reg = np.eye(p_base + 5, dtype=np.float64) * reg_val
            reg[p_base, p_base] = float(cfg.get("reg_promo", 25.0))
            reg[p_base + 1, p_base + 1] = float(cfg.get("reg_promo", 25.0)) * 1.5
            reg[p_base + 2, p_base + 2] = float(cfg.get("reg_hol", 15.0))
            reg[p_base + 3, p_base + 3] = float(cfg.get("reg_hol", 15.0))
            reg[p_base + 4, p_base + 4] = float(cfg.get("reg_hol", 15.0))
        else:
            reg = np.eye(p_base, dtype=np.float64) * reg_val

        reg[0, 0] = 1e-4
        reg[1, 1] = reg_trend
        reg[2, 2] = reg_trend * 1.5
        for d in range(3, 9):
            reg[d, d] = reg_dow

        X_tr_b = X_base[lo : origin_idx + 1]
        X_va_b = X_base[vs_i : ve_i + 1]
        huber_delta = float(cfg.get("delta", 0.6))
        huber_iters = int(cfg.get("iters", 3))

        for sid in range(n_series):
            st = sid % n_stores
            ys = y_grid[sid, lo : origin_idx + 1]
            ok = np.isfinite(ys) & store_open[st, lo : origin_idx + 1]
            if ok.sum() < 28:
                preds_grid[sid, :] = max(0.0, float(np.nanmean(ys[ok]))) if ok.any() else 0.0
                continue

            if family == "hybrid_ridge":
                p_tr = promo_grid[sid, lo : origin_idx + 1]
                p_lag1_tr = promo_grid[sid, np.maximum(0, np.arange(lo, origin_idx + 1) - 1)]
                X_tr_s = np.column_stack([
                    X_tr_b, p_tr, p_lag1_tr,
                    nat_vec[lo : origin_idx + 1], st_hol[st, lo : origin_idx + 1], work_vec[lo : origin_idx + 1],
                ])[ok]
                p_va = promo_grid[sid, vs_i : ve_i + 1]
                p_lag1_va = promo_grid[sid, np.arange(vs_i, ve_i + 1) - 1]
                X_va_s = np.column_stack([
                    X_va_b, p_va, p_lag1_va,
                    nat_vec[vs_i : ve_i + 1], st_hol[st, vs_i : ve_i + 1], work_vec[vs_i : ve_i + 1],
                ])
                sw = np.sqrt(w_time[ok])
                Xw = X_tr_s * sw[:, None]
                yw = ys[ok] * sw
                beta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)
                preds_grid[sid, :] = np.clip(X_va_s @ beta, 0.0, float(np.max(ys[ok])) + 0.5)
            elif family == "fourier_huber":
                Xf = X_tr_b[ok]
                yf = ys[ok]
                wf = w_time[ok]
                wt = wf
                beta = None
                for _ in range(huber_iters):
                    sw = np.sqrt(wt)
                    Xw = Xf * sw[:, None]
                    yw = yf * sw
                    beta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)
                    res = np.abs(yf - Xf @ beta)
                    wt = wf * np.where(res <= huber_delta, 1.0, huber_delta / np.maximum(res, 1e-12))
                preds_grid[sid, :] = np.clip(X_va_b @ beta, 0.0, float(np.max(yf)) + 0.5)
            else:
                sw = np.sqrt(w_time[ok])
                Xw = X_tr_b[ok] * sw[:, None]
                yw = ys[ok] * sw
                beta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)
                preds_grid[sid, :] = np.clip(X_va_b @ beta, 0.0, float(np.max(ys[ok])) + 0.5)

    elif family == "ar_seasonal":
        lags = tuple(cfg["lags"])
        k_ann = int(cfg.get("k_ann", 2))
        reg_val = float(cfg["reg"])
        reg_trend = float(cfg.get("reg_trend", 80.0))
        dow_all = dates.day_of_week.to_numpy()
        doy_all = dates.day_of_year.to_numpy()
        t_all = (np.arange(len(dates), dtype=np.float64) - origin_idx) / 365.25
        cols = [np.ones(len(dates)), t_all]
        for d in range(1, 7):
            cols.append((dow_all == d).astype(np.float64))
        for k in range(1, k_ann + 1):
            ang = 2.0 * np.pi * k * doy_all / 365.25
            cols.extend([np.sin(ang), np.cos(ang)])
        X_base = np.column_stack(cols)
        use_roll28 = bool(cfg.get("use_roll28", True))
        extra = len(lags) + (1 if use_roll28 else 0)
        reg = np.eye(X_base.shape[1] + extra, dtype=np.float64) * reg_val
        reg[0, 0] = 1e-4
        reg[1, 1] = reg_trend
        for d in range(2, 8):
            reg[d, d] = 2.0

        tr_idx = np.arange(lo, origin_idx + 1)
        va_idx = np.arange(vs_i, ve_i + 1)
        X_tr_b = X_base[lo : origin_idx + 1]
        X_va_b = X_base[vs_i : ve_i + 1]

        for sid in range(n_series):
            st = sid % n_stores
            ys = y_grid[sid, lo : origin_idx + 1]
            ok = np.isfinite(ys) & store_open[st, lo : origin_idx + 1]
            if ok.sum() < 35:
                preds_grid[sid, :] = max(0.0, float(np.nanmean(ys[ok]))) if ok.any() else 0.0
                continue
            fill_val = float(np.nanmean(ys[ok]))
            tr_cols = [np.where((tr_idx - lg) >= 0, y_grid[sid, np.maximum(0, tr_idx - lg)], fill_val) for lg in lags]
            va_cols = [np.where((va_idx - lg) >= 0, y_grid[sid, np.maximum(0, va_idx - lg)], fill_val) for lg in lags]
            if use_roll28:
                row = y_grid[sid, :origin_idx + 1]
                valid = np.isfinite(row).astype(np.float64)
                vals = np.where(np.isfinite(row), row, 0.0)
                cs_v = np.concatenate(([0.0], np.cumsum(vals)))
                cs_c = np.concatenate(([0.0], np.cumsum(valid)))

                def _roll28_s16(idxs):
                    R = np.clip(idxs - 15, 1, origin_idx + 1)
                    L = np.clip(idxs - 43, 0, R)
                    cnt = cs_c[R] - cs_c[L]
                    return np.where(cnt > 0, (cs_v[R] - cs_v[L]) / np.maximum(cnt, 1.0), fill_val)

                tr_cols.append(_roll28_s16(tr_idx))
                va_cols.append(_roll28_s16(va_idx))
            L_tr = np.column_stack(tr_cols)
            L_va = np.column_stack(va_cols)
            L_tr = np.where(np.isfinite(L_tr), L_tr, fill_val)
            L_va = np.where(np.isfinite(L_va), L_va, fill_val)
            Xa_tr = np.hstack([X_tr_b, L_tr])[ok]
            Xa_va = np.hstack([X_va_b, L_va])
            sw = np.sqrt(w_time[ok])
            Xw = Xa_tr * sw[:, None]
            yw = ys[ok] * sw
            beta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw)
            preds_grid[sid, :] = np.clip(Xa_va @ beta, 0.0, float(np.max(ys[ok])) + 0.5)

    elif family == "ets_dow_damped":
        win = min(int(cfg["hist_days"]), 365)
        alpha = float(cfg["alpha"])
        phi = float(cfg["phi"])
        slope_wt = float(cfg["slope_wt"])
        dow_all = dates.day_of_week.to_numpy()
        lo_e = max(0, origin_idx - win + 1)
        idx_e = np.arange(lo_e, origin_idx + 1)
        dow_tr = dow_all[lo_e : origin_idx + 1]
        dow_va = dow_all[vs_i : ve_i + 1]
        age_e = (origin_idx - idx_e).astype(np.float64)
        w_e = np.exp(-age_e / decay_days) * np.where(eq_vec[lo_e : origin_idx + 1] > 0, eq_wt, 1.0)

        for sid in range(n_series):
            st = sid % n_stores
            ys = y_grid[sid, lo_e : origin_idx + 1]
            ok = np.isfinite(ys) & store_open[st, lo_e : origin_idx + 1]
            if ok.sum() < 21:
                preds_grid[sid, :] = max(0.0, float(np.nanmean(ys[ok]))) if ok.any() else 0.0
                continue
            y_ok = ys[ok]
            w_ok = w_e[ok]
            d_ok = dow_tr[ok]
            base_mean = float(np.sum(w_ok * y_ok) / max(np.sum(w_ok), 1e-12))

            dow_off = np.zeros(7, dtype=np.float64)
            for wd in range(7):
                m = d_ok == wd
                if m.any():
                    ws = float(np.sum(w_ok[m]))
                    dow_off[wd] = float(np.sum(w_ok[m] * (y_ok[m] - base_mean))) / (ws + 6.0)

            deseas = y_ok - dow_off[d_ok]
            lvl = float(np.mean(deseas[: min(14, len(deseas))]))
            for v in deseas:
                lvl = alpha * float(v) + (1.0 - alpha) * lvl

            if len(deseas) >= 56:
                slope = (float(np.mean(deseas[-28:])) - float(np.mean(deseas[-56:-28]))) / 28.0
                slope = float(np.clip(slope * slope_wt, -0.02, 0.02))
            else:
                slope = 0.0
            h_arr = np.arange(1, n_va + 1, dtype=np.float64)
            damp = np.cumsum(phi ** h_arr)
            preds_grid[sid, :] = np.clip(lvl + slope * damp + dow_off[dow_va], 0.0, float(np.max(y_ok)) + 0.5)

    off = target_didx - vs_i
    return preds_grid[target_sids, off]


def seed_configs() -> list[dict]:
    return [
        # Fourier Ridge (Pure Y)
        {"id": "fr_h1095_d360_a4m2_r6", "family": "fourier_ridge", "hist_days": 1095, "decay_days": 360.0, "k_ann": 4, "k_mon": 2, "reg": 6.0, "reg_trend": 60.0, "reg_dow": 1.5, "use_payday": True},
        {"id": "fr_h730_d220_a3m2_r10", "family": "fourier_ridge", "hist_days": 730, "decay_days": 220.0, "k_ann": 3, "k_mon": 2, "reg": 10.0, "reg_trend": 80.0, "reg_dow": 2.0, "use_payday": True},
        {"id": "fr_h540_d160_a2m2_r12", "family": "fourier_ridge", "hist_days": 540, "decay_days": 160.0, "k_ann": 2, "k_mon": 2, "reg": 12.0, "reg_trend": 100.0, "reg_dow": 2.0, "use_payday": True},
        # IRLS Huber-Fourier (Pure Y, shock-resistant)
        {"id": "fh_h900_d300_d05_r8", "family": "fourier_huber", "hist_days": 900, "decay_days": 300.0, "k_ann": 4, "k_mon": 2, "reg": 8.0, "reg_trend": 80.0, "delta": 0.5, "iters": 4, "use_payday": True},
        {"id": "fh_h730_d180_d04_r12", "family": "fourier_huber", "hist_days": 730, "decay_days": 180.0, "k_ann": 3, "k_mon": 2, "reg": 12.0, "reg_trend": 100.0, "delta": 0.4, "iters": 4, "use_payday": True},
        # AR-Seasonal (Pure Y lags + DOW + annual Fourier)
        {"id": "ar_h900_d280_r10_roll", "family": "ar_seasonal", "hist_days": 900, "decay_days": 280.0, "lags": [16, 21, 28, 35, 364], "k_ann": 2, "reg": 10.0, "use_roll28": True},
        {"id": "ar_h730_d180_r15_long", "family": "ar_seasonal", "hist_days": 730, "decay_days": 180.0, "lags": [16, 21, 28, 35, 42, 364, 371], "k_ann": 3, "reg": 15.0, "use_roll28": True},
        # Pure-Y Damped-Trend + DOW Exponential Smoother
        {"id": "ets_h240_d90_a012_p090", "family": "ets_dow_damped", "hist_days": 240, "decay_days": 90.0, "alpha": 0.12, "phi": 0.90, "slope_wt": 0.35},
        {"id": "ets_h180_d60_a018_p085", "family": "ets_dow_damped", "hist_days": 180, "decay_days": 60.0, "alpha": 0.18, "phi": 0.85, "slope_wt": 0.25},
        # Tuned Hybrid Ridge (Y + promo + holidays)
        {"id": "hr_h1048_d360_p30_r6", "family": "hybrid_ridge", "hist_days": 1048, "decay_days": 360.0, "k_ann": 4, "k_mon": 2, "reg": 6.0, "reg_promo": 30.0, "reg_hol": 15.0, "reg_trend": 60.0, "use_payday": True},
    ]


def mutate_config(parent: dict, rng: random.Random, idx: int) -> dict:
    c = dict(parent)
    fam = c["family"]
    c["hist_days"] = int(np.clip(c["hist_days"] + rng.choice([-180, -90, 0, 90, 180]), 180, 1200))
    c["decay_days"] = round(float(np.clip(c["decay_days"] * rng.uniform(0.7, 1.35), 45.0, 600.0)), 1)
    if fam in ("fourier_ridge", "fourier_huber", "hybrid_ridge"):
        c["k_ann"] = int(np.clip(c["k_ann"] + rng.choice([-1, 0, 1]), 2, 5))
        c["k_mon"] = int(np.clip(c["k_mon"] + rng.choice([-1, 0, 1]), 1, 3))
        c["reg"] = round(float(np.clip(c["reg"] * rng.uniform(0.6, 1.6), 2.0, 35.0)), 2)
        c["reg_trend"] = round(float(np.clip(c["reg_trend"] * rng.uniform(0.7, 1.4), 25.0, 200.0)), 1)
        if fam == "fourier_huber":
            c["delta"] = round(float(np.clip(c["delta"] + rng.choice([-0.15, 0.0, 0.15]), 0.3, 1.0)), 2)
        if fam == "hybrid_ridge":
            c["reg_promo"] = round(float(np.clip(c["reg_promo"] * rng.uniform(0.6, 1.6), 10.0, 80.0)), 1)
    elif fam == "ar_seasonal":
        c["reg"] = round(float(np.clip(c["reg"] * rng.uniform(0.6, 1.6), 4.0, 40.0)), 2)
        c["k_ann"] = int(np.clip(c["k_ann"] + rng.choice([-1, 0, 1]), 1, 4))
        c["use_roll28"] = rng.choice([True, False])
    elif fam == "ets_dow_damped":
        c["alpha"] = round(float(np.clip(c["alpha"] * rng.uniform(0.7, 1.4), 0.05, 0.35)), 3)
        c["phi"] = round(float(np.clip(c["phi"] + rng.choice([-0.05, 0.0, 0.05]), 0.70, 0.96)), 2)
        c["slope_wt"] = round(float(np.clip(c["slope_wt"] + rng.choice([-0.1, 0.0, 0.1]), 0.0, 0.6)), 2)
    c["id"] = f"mut{idx:03d}_{fam[:3]}_h{c['hist_days']}_d{int(c['decay_days'])}"
    return c


def eval_forward_blend(models: list[str], ckpt_dir: Path, aligned: dict, l2_global: float = 0.05, l2_fam: float = 0.05):
    folds = aligned["folds"]
    n_fams = aligned["n_fams"]
    m = len(models)
    f_arrs = []
    for nm in models:
        z = np.load(ckpt_dir / f"{nm}.npz")
        f_arrs.append([np.clip(z[f"f{i}"].astype(np.float64), 0.0, None) for i in range(6)])

    P_cl = [np.column_stack([f_arrs[j][i][folds[i]["open"]] for j in range(m)]) for i in range(6)]
    P_all = [np.column_stack([f_arrs[j][i] for j in range(m)]) for i in range(6)]
    y_cl = [folds[i]["y"][folds[i]["open"]] for i in range(6)]

    bf_g = [np.where(folds[0]["dead"], 0.0, np.clip(P_all[0] @ (np.ones(m) / m), 0.0, None))]
    bf_pf = [bf_g[0].copy()]

    for k in range(1, 6):
        P_tr = np.vstack(P_cl[:k])
        y_tr = np.concatenate(y_cl[:k])
        wg = calibrate.solve_simplex_l2(P_tr, y_tr, l2=l2_global)
        bf_g.append(np.where(folds[k]["dead"], 0.0, np.clip(P_all[k] @ wg, 0.0, None)))

        fm_tr = np.concatenate([folds[i]["fam"][folds[i]["open"]] for i in range(k)])
        fm_k = folds[k]["fam"]
        pk = np.empty(len(folds[k]["y"]), dtype=np.float64)
        for fc in range(n_fams):
            mt = fm_tr == fc
            mk = fm_k == fc
            wf = wg if mt.sum() < 20 else solve_simplex_prior(P_tr[mt], y_tr[mt], wg, l2=l2_fam)
            pk[mk] = P_all[k][mk] @ wf
        bf_pf.append(np.where(folds[k]["dead"], 0.0, np.clip(pk, 0.0, None)))

    def score(preds_list):
        cl_se = cl_n = rw_se = rw_n = 0.0
        for k in range(1, 6):
            fd = folds[k]
            p = preds_list[k]
            om = fd["open"]
            cl_se += float(np.sum((p[om] - fd["y"][om]) ** 2))
            cl_n += int(np.sum(om))
            rw_se += float(np.sum((p - fd["y"]) ** 2))
            rw_n += len(fd["y"])
        return float(np.sqrt(cl_se / cl_n)), float(np.sqrt(rw_se / rw_n))

    g_cl, g_rw = score(bf_g)
    pf_cl, pf_rw = score(bf_pf)
    return (g_cl, g_rw, bf_g), (pf_cl, pf_rw, bf_pf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=300.0, help="Search time budget in seconds")
    ap.add_argument("--keep-top-ts", type=int, default=6, help="Max new/existing TS models in final blend")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_dir = Path("data")
    out_dir = Path("outputs_v4_1")
    ckpt_dir = out_dir / "v4_checkpoints"
    log_path = out_dir / "ts_autopilot_log.json"

    if args.reset and log_path.exists():
        log_path.unlink()

    aligned = calibrate.load_aligned_folds_and_test(data_dir)
    folds = aligned["folds"]
    panel = stm.load_full_panel(data_dir)
    min_date = panel["min_date"]
    n_series = panel["n_series"]
    te_sids = aligned["test"]["sid"]
    te_didx = (panel["te_df"]["date"] - min_date).dt.days.to_numpy(dtype=np.int32)
    max_tr_idx = (pd.Timestamp("2017-08-15") - min_date).days
    te_vs, te_ve = max_tr_idx + 1, len(panel["dates"]) - 1

    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {"evaluated": []}
    seen_ids = {r["id"] for r in log["evaluated"]}

    avail_gbdt = [m for m in GBDT_BASE if (ckpt_dir / f"{m}.npz").exists()]
    avail_ex_ts = [m for m in EXISTING_TS if (ckpt_dir / f"{m}.npz").exists()]
    print(f"Loaded {len(avail_gbdt)} GBDT + {len(avail_ex_ts)} existing TS checkpoints | Budget: {args.budget:.0f}s")
    (g_cl, g_rw, _), (pf_cl, pf_rw, _) = eval_forward_blend(avail_gbdt + avail_ex_ts, ckpt_dir, aligned)
    print(f"Baseline (GBDT + existing TS) F2..F6 -> Global: {g_cl:.5f} (raw {g_rw:.5f}) | PerFam: {pf_cl:.5f} (raw {pf_rw:.5f})\n")

    rng = random.Random(args.seed)
    seeds = seed_configs()
    deadline = t0 + max(10.0, args.budget - 15.0)
    idx = len(log["evaluated"])

    while time.perf_counter() < deadline:
        if any(c["id"] not in seen_ids for c in seeds):
            cfg = next(c for c in seeds if c["id"] not in seen_ids)
        else:
            top = sorted(log["evaluated"], key=lambda r: r["fw_clean"])[: min(5, len(log["evaluated"]))]
            parent = rng.choice(top)["cfg"]
            idx += 1
            cfg = mutate_config(parent, rng, idx)

        cid = cfg["id"]
        name = f"ts_auto_{cid}"
        seen_ids.add(cid)
        t1 = time.perf_counter()

        out = {}
        se_26 = n_26 = se_a = n_a = 0.0
        for k, (_, vs, ve) in enumerate(calibrate.ALL_FOLDS):
            vs_i = (vs - min_date).days
            ve_i = (ve - min_date).days
            n_d = ve_i - vs_i + 1
            sids = np.repeat(np.arange(n_series, dtype=np.int32), n_d)
            didx = np.tile(np.arange(vs_i, ve_i + 1, dtype=np.int32), n_series)
            p = fit_fold_candidate(cfg, panel, vs_i - 1, vs_i, ve_i, sids, didx)
            p = np.where(folds[k]["dead"], 0.0, p)
            out[f"f{k}"] = p.astype(np.float32)
            om = folds[k]["open"]
            yt = folds[k]["y"]
            se = float(np.sum((p[om] - yt[om]) ** 2))
            nn = int(om.sum())
            se_a += se
            n_a += nn
            if k >= 1:
                se_26 += se
                n_26 += nn

        pt = fit_fold_candidate(cfg, panel, max_tr_idx, te_vs, te_ve, te_sids, te_didx)
        out["test"] = np.where(aligned["test"]["dead"], 0.0, pt).astype(np.float32)
        atomic_save_npz(ckpt_dir / f"{name}.npz", **out)

        all6 = float(np.sqrt(se_a / n_a))
        fw_clean = float(np.sqrt(se_26 / n_26))
        dt = time.perf_counter() - t1
        rec = {"id": cid, "name": name, "family": cfg["family"], "all6": all6, "fw_clean": fw_clean, "cfg": cfg}
        log["evaluated"].append(rec)
        atomic_write_json(log_path, log)
        print(f"[{len(log['evaluated']):>2}] {name:<36} | All6={all6:.5f} | F2..F6={fw_clean:.5f} ({dt:.1f}s)")

    all_ts_cands = []
    for nm in avail_ex_ts:
        z = np.load(ckpt_dir / f"{nm}.npz")
        se = sum(
            float(np.sum((np.clip(z[f"f{k}"].astype(np.float64), 0, None)[folds[k]["open"]] - folds[k]["y"][folds[k]["open"]]) ** 2))
            for k in range(1, 6)
        )
        nn = sum(int(folds[k]["open"].sum()) for k in range(1, 6))
        all_ts_cands.append((float(np.sqrt(se / nn)), nm))
    for r in log["evaluated"]:
        if (ckpt_dir / f"{r['name']}.npz").exists():
            all_ts_cands.append((r["fw_clean"], r["name"]))

    all_ts_cands.sort(key=lambda x: x[0])
    seen_nm, top_ts = set(), []
    for sc, nm in all_ts_cands:
        if nm not in seen_nm:
            seen_nm.add(nm)
            top_ts.append(nm)
        if len(top_ts) >= args.keep_top_ts:
            break

    final_models = avail_gbdt + top_ts
    print(f"\n=== Final Pool ({len(final_models)} models) ===")
    print("  GBDTs:", avail_gbdt)
    print("  Top TS:", top_ts)

    best_cfg = None
    best_score = 1e9
    for l2_g in (0.02, 0.05, 0.10):
        for l2_f in (0.03, 0.05, 0.10):
            (g_cl, g_rw, _), (pf_cl, pf_rw, _) = eval_forward_blend(final_models, ckpt_dir, aligned, l2_g, l2_f)
            if pf_cl < best_score:
                best_score = pf_cl
                best_cfg = ("per_fam", l2_g, l2_f, pf_cl, pf_rw)
            if g_cl < best_score:
                best_score = g_cl
                best_cfg = ("global", l2_g, l2_f, g_cl, g_rw)

    mode, l2_g, l2_f, uncal_cl, uncal_rw = best_cfg
    print(f"\nBest Uncalibrated F2..F6: mode={mode} l2_g={l2_g} l2_f={l2_f} | Clean={uncal_cl:.5f} | Raw={uncal_rw:.5f}")

    m = len(final_models)
    f_arrs, t_arrs = [], []
    for nm in final_models:
        z = np.load(ckpt_dir / f"{nm}.npz")
        f_arrs.append([np.clip(z[f"f{i}"].astype(np.float64), 0.0, None) for i in range(6)])
        t_arrs.append(np.clip(z["test"].astype(np.float64), 0.0, None))

    P_cl = [np.column_stack([f_arrs[j][i][folds[i]["open"]] for j in range(m)]) for i in range(6)]
    P_all = [np.column_stack([f_arrs[j][i] for j in range(m)]) for i in range(6)]
    y_cl = [folds[i]["y"][folds[i]["open"]] for i in range(6)]
    P_tr_all = np.vstack(P_cl)
    y_tr_all = np.concatenate(y_cl)
    fm_tr_all = np.concatenate([folds[i]["fam"][folds[i]["open"]] for i in range(6)])
    wg = calibrate.solve_simplex_l2(P_tr_all, y_tr_all, l2=l2_g)

    print("\nGlobal Blend Weights:")
    for nm, wt in sorted(zip(final_models, wg), key=lambda x: -x[1]):
        if wt >= 0.005:
            print(f"  {wt*100:5.2f}%  {nm}")

    T_mat = np.column_stack(t_arrs)
    if mode == "global":
        bt = np.where(aligned["test"]["dead"], 0.0, np.clip(T_mat @ wg, 0.0, None))
        (_, _, bf_use), _ = eval_forward_blend(final_models, ckpt_dir, aligned, l2_g, l2_f)
    else:
        bt = np.empty(len(aligned["test"]["id"]), dtype=np.float64)
        fm_te = aligned["test"]["fam"]
        for fc in range(aligned["n_fams"]):
            mt = fm_tr_all == fc
            mk = fm_te == fc
            wf = wg if mt.sum() < 20 else solve_simplex_prior(P_tr_all[mt], y_tr_all[mt], wg, l2=l2_f)
            bt[mk] = T_mat[mk] @ wf
        bt = np.where(aligned["test"]["dead"], 0.0, np.clip(bt, 0.0, None))
        _, (_, _, bf_use) = eval_forward_blend(final_models, ckpt_dir, aligned, l2_g, l2_f)

    sub_nocal = out_dir / "submission_ts_autopilot_no_cal.csv"
    pd.DataFrame({"id": aligned["test"]["id"], "sales": np.maximum(0.0, np.expm1(bt))}).to_csv(sub_nocal, index=False)

    cal_cfg = {"form": "LogAdd", "grp": "fam_promo", "mem": "expanding", "lam": 200.0, "l1": 0.03, "winsor": None}
    cal_preds = [
        calibrate.fit_and_apply_calibrator(cal_cfg, aligned, bf_use, list(range(k)), folds[k], bf_use[k])
        for k in range(1, 6)
    ]
    c_se = c_n = r_se = r_n = 0.0
    for idx_p, k in enumerate(range(1, 6)):
        fd = folds[k]
        om = fd["open"]
        p = cal_preds[idx_p]
        c_se += float(np.sum((p[om] - fd["y"][om]) ** 2))
        c_n += int(np.sum(om))
        r_se += float(np.sum((p - fd["y"]) ** 2))
        r_n += len(fd["y"])
    cal_cl, cal_rw = float(np.sqrt(c_se / c_n)), float(np.sqrt(r_se / r_n))
    bt_cal = calibrate.fit_and_apply_calibrator(cal_cfg, aligned, bf_use, list(range(6)), aligned["test"], bt)
    sub_cal = out_dir / "submission_ts_autopilot.csv"
    pd.DataFrame({"id": aligned["test"]["id"], "sales": np.maximum(0.0, np.expm1(bt_cal))}).to_csv(sub_cal, index=False)

    print(f"Calibrated F2..F6 (LogAdd fam_promo): Clean={cal_cl:.5f} | Raw={cal_rw:.5f}")
    print(f"Wrote:\n  - {sub_nocal}\n  - {sub_cal}")
    print(f"Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()