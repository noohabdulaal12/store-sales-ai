import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


ALL_FOLDS = [
    ("F1_2016_Aug16_31",   pd.Timestamp("2016-08-16"), pd.Timestamp("2016-08-31")),
    ("F2_2016_Nov16_Dec1", pd.Timestamp("2016-11-16"), pd.Timestamp("2016-12-01")),
    ("F3_2017_Feb16_Mar3", pd.Timestamp("2017-02-16"), pd.Timestamp("2017-03-03")),
    ("F4_2017_May16_31",   pd.Timestamp("2017-05-16"), pd.Timestamp("2017-05-31")),
    ("F5_2017_Jul15_30",   pd.Timestamp("2017-07-15"), pd.Timestamp("2017-07-30")),
    ("F6_2017_Jul31_Aug15", pd.Timestamp("2017-07-31"), pd.Timestamp("2017-08-15")),
]

Z_REF = 3.6  # Approximate mean log1p(sales) for orthogonalizing slope & intercept


def rmsle(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def resolve_data_dir(user_dir: Path | None) -> Path:
    candidates = []
    if user_dir is not None:
        candidates.append(user_dir)
    candidates.extend([Path("data"), Path("store-sales-time-series-forecasting"), Path(".")])
    for cand in candidates:
        if (cand / "train.csv").exists() and (cand / "test.csv").exists():
            return cand
    raise FileNotFoundError(f"Could not find train.csv and test.csv in: {candidates}. Pass --data-dir <path>.")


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


def solve_simplex_l2(P: np.ndarray, y: np.ndarray, l2: float = 0.01, n_iter: int = 350) -> np.ndarray:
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
# Alignment Loader (Matches autopilot_v4.py Exact Row Ordering)
# ---------------------------------------------------------------------------

def load_aligned_folds_and_test(data_dir: Path):
    tr_df = pd.read_csv(
        data_dir / "train.csv",
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
        parse_dates=["date"],
    )
    te_df = pd.read_csv(
        data_dir / "test.csv",
        usecols=["id", "date", "store_nbr", "family", "onpromotion"],
        parse_dates=["date"],
    ).sort_values("id", kind="mergesort").reset_index(drop=True)

    stores_path = data_dir / "stores.csv"
    if stores_path.exists():
        stores_df = pd.read_csv(stores_path).sort_values("store_nbr").reset_index(drop=True)
    else:
        u_s = np.sort(np.unique(np.concatenate([tr_df["store_nbr"].unique(), te_df["store_nbr"].unique()])))
        stores_df = pd.DataFrame({"store_nbr": u_s})

    store_vals = stores_df["store_nbr"].to_numpy()
    store_to_idx = {int(s): i for i, s in enumerate(store_vals)}
    n_stores = len(store_vals)

    fams = sorted(tr_df["family"].unique())
    fam_to_idx = {f: i for i, f in enumerate(fams)}
    n_fams = len(fams)
    n_series = n_stores * n_fams

    min_date = tr_df["date"].min()
    max_date = te_df["date"].max()
    n_cal = (max_date - min_date).days + 1

    tr_df["d_idx"] = (tr_df["date"] - min_date).dt.days.astype(np.int32)
    tr_df["st_idx"] = tr_df["store_nbr"].map(store_to_idx).astype(np.int32)
    tr_df["f_idx"] = tr_df["family"].map(fam_to_idx).astype(np.int32)
    tr_df["sid"] = (tr_df["f_idx"] * n_stores + tr_df["st_idx"]).astype(np.int32)
    tr_df["sales_raw"] = np.maximum(0.0, tr_df["sales"].to_numpy(dtype=np.float32))
    tr_df["y"] = np.log1p(tr_df["sales_raw"]).astype(np.float32)
    tr_df["lp"] = np.log1p(np.maximum(0.0, tr_df["onpromotion"].to_numpy(dtype=np.float32)))
    tr_df = tr_df.sort_values(["sid", "d_idx"], kind="mergesort").reset_index(drop=True)

    te_df["d_idx"] = (te_df["date"] - min_date).dt.days.astype(np.int32)
    te_df["st_idx"] = te_df["store_nbr"].map(store_to_idx).astype(np.int32)
    te_df["f_idx"] = te_df["family"].map(fam_to_idx).astype(np.int32)
    te_df["sid"] = (te_df["f_idx"] * n_stores + te_df["st_idx"]).astype(np.int32)
    te_df["lp"] = np.log1p(np.maximum(0.0, te_df["onpromotion"].to_numpy(dtype=np.float32)))

    # Raw sales grid for exact 21-day dormant-series mask
    sales_raw_grid = np.full((n_series, n_cal), np.nan, dtype=np.float32)
    sales_raw_grid[tr_df["sid"].to_numpy(), tr_df["d_idx"].to_numpy()] = tr_df["sales_raw"].to_numpy()

    def dead_mask_at(origin_idx: int, sid_arr: np.ndarray, lp_arr: np.ndarray) -> np.ndarray:
        lo = max(0, origin_idx - 20)
        recent = sales_raw_grid[:, lo : origin_idx + 1]
        dead_s = np.max(np.where(np.isnan(recent), -1.0, recent), axis=1) <= 0.0
        return dead_s[sid_arr] & (lp_arr <= 0.0)

    d_all = tr_df["d_idx"].to_numpy()
    folds = []
    for f_name, v_start, v_end in ALL_FOLDS:
        vs = (v_start - min_date).days
        ve = (v_end - min_date).days
        origin = vs - 1
        vsub = tr_df.loc[(d_all >= vs) & (d_all <= ve)].reset_index(drop=True)
        open_m = vsub.groupby(["d_idx", "st_idx"], observed=True)["sales_raw"].transform("sum").to_numpy() > 0.0
        sid_v = vsub["sid"].to_numpy()
        lp_v = vsub["lp"].to_numpy(dtype=np.float64)
        dead_v = dead_mask_at(origin, sid_v, lp_v)
        h_v = (vsub["d_idx"].to_numpy() - origin).astype(np.int32)
        h_bkt = np.clip((h_v - 1) // 4, 0, 3).astype(np.int32)
        folds.append({
            "name": f_name,
            "y": vsub["y"].to_numpy(dtype=np.float64),
            "open": open_m,
            "dead": dead_v,
            "fit_ok": open_m & (~dead_v),
            "fam": vsub["f_idx"].to_numpy(dtype=np.int32),
            "st": vsub["st_idx"].to_numpy(dtype=np.int32),
            "sid": sid_v.astype(np.int32),
            "fam_promo": (vsub["f_idx"].to_numpy(dtype=np.int32) * 2 + (lp_v > 0.0).astype(np.int32)).astype(np.int32),
            "hbkt": h_bkt,
            "center_day": 0.5 * (vs + ve),
        })

    max_tr_idx = int(tr_df["d_idx"].max())
    te_h = (te_df["d_idx"].to_numpy() - max_tr_idx).astype(np.int32)
    te_lp = te_df["lp"].to_numpy(dtype=np.float64)
    test_pack = {
        "id": te_df["id"].to_numpy(dtype=np.int64),
        "store_nbr": te_df["store_nbr"].to_numpy(dtype=np.int32),
        "dead": dead_mask_at(max_tr_idx, te_df["sid"].to_numpy(), te_lp),
        "fam": te_df["f_idx"].to_numpy(dtype=np.int32),
        "st": te_df["st_idx"].to_numpy(dtype=np.int32),
        "sid": te_df["sid"].to_numpy(dtype=np.int32),
        "fam_promo": (te_df["f_idx"].to_numpy(dtype=np.int32) * 2 + (te_lp > 0.0).astype(np.int32)).astype(np.int32),
        "hbkt": np.clip((te_h - 1) // 4, 0, 3).astype(np.int32),
        "center_day": 0.5 * (float(te_df["d_idx"].min()) + float(te_df["d_idx"].max())),
    }

    return {
        "folds": folds,
        "test": test_pack,
        "fams": fams,
        "store_vals": store_vals,
        "n_fams": n_fams,
        "n_stores": n_stores,
        "n_series": n_series,
    }


def load_base_predictions(ckpt_dir: Path, aligned: dict, model_name: str | None, blend_l2: float):
    npz_files = sorted([p for p in ckpt_dir.glob("*.npz") if not p.name.endswith(".tmp.npz")])
    if not npz_files:
        raise FileNotFoundError(f"No .npz checkpoint files found in '{ckpt_dir}'.")

    if model_name:
        matched = [p for p in npz_files if p.stem == model_name]
        if not matched:
            avail = [p.stem for p in npz_files]
            raise ValueError(f"Model '{model_name}' not found in '{ckpt_dir}'. Available: {avail}")
        npz_files = matched

    loaded = []
    for fp in npz_files:
        z = np.load(fp)
        if not all(f"f{i}" in z for i in range(6)) or "test" not in z:
            continue
        f_arrs = [np.clip(z[f"f{i}"].astype(np.float64), 0.0, None) for i in range(6)]
        t_arr = np.clip(z["test"].astype(np.float64), 0.0, None)
        for i in range(6):
            if len(f_arrs[i]) != len(aligned["folds"][i]["y"]):
                raise ValueError(f"Row mismatch on {fp.name} fold f{i}: {len(f_arrs[i])} vs {len(aligned['folds'][i]['y'])}")
        if len(t_arr) != len(aligned["test"]["id"]):
            raise ValueError(f"Row mismatch on {fp.name} test: {len(t_arr)} vs {len(aligned['test']['id'])}")
        loaded.append((fp.stem, f_arrs, t_arr))

    if not loaded:
        raise RuntimeError(f"No valid 6-fold+test .npz files in '{ckpt_dir}'.")

    names = [x[0] for x in loaded]
    m = len(loaded)
    folds = aligned["folds"]

    # Build strictly causal base predictions: F1 = equal avg, Fk = Simplex-L2 fitted on F1..Fk-1
    base_folds = []
    P_cl = [np.column_stack([loaded[j][1][i][folds[i]["open"]] for j in range(m)]) for i in range(6)]
    P_all = [np.column_stack([loaded[j][1][i] for j in range(m)]) for i in range(6)]
    y_cl = [folds[i]["y"][folds[i]["open"]] for i in range(6)]

    w_eq = np.ones(m, dtype=np.float64) / m
    base_folds.append(P_all[0] @ w_eq)
    for k in range(1, 6):
        wk = solve_simplex_l2(np.vstack(P_cl[:k]), np.concatenate(y_cl[:k]), l2=blend_l2)
        base_folds.append(P_all[k] @ wk)

    w_final = solve_simplex_l2(np.vstack(P_cl), np.concatenate(y_cl), l2=blend_l2)
    base_test = np.column_stack([loaded[j][2] for j in range(m)]) @ w_final

    # Enforce dormant zero-clamp cleanly
    for i in range(6):
        base_folds[i] = np.where(folds[i]["dead"], 0.0, np.clip(base_folds[i], 0.0, None))
    base_test = np.where(aligned["test"]["dead"], 0.0, np.clip(base_test, 0.0, None))

    return names, w_final, base_folds, base_test


# ---------------------------------------------------------------------------
# Vectorized RMSLE-Optimal Calibrators (Zero SciPy)
# ---------------------------------------------------------------------------

def soft_threshold(x: np.ndarray, thr: float) -> np.ndarray:
    """L1 proximal operator: zeroes out small noisy gaps while shrinking large ones smoothly."""
    if thr <= 0.0:
        return x
    return np.sign(x) * np.maximum(0.0, np.abs(x) - thr)


def fit_log_add(z_hat, z_true, w, grp, ng, lam, clip_b=0.25, winsor=None, l1_thr=0.0):
    r = z_true - z_hat
    if winsor is not None:
        r = np.clip(r, -winsor, winsor)
    num = np.bincount(grp, weights=w * r, minlength=ng)
    den = np.bincount(grp, weights=w, minlength=ng) + lam
    b = soft_threshold(num / np.maximum(den, 1e-12), l1_thr)
    return np.clip(b, -clip_b, clip_b)


def fit_log_both(z_hat, z_true, w, grp, ng, lam_b, lam_a_mult=8.0, clip_a=0.10, clip_b=0.25, winsor=None, l1_thr=0.0):
    """Per-group centered slope + intercept: z_out = z + a * (z - mu_g) + b."""
    r = z_true - z_hat
    if winsor is not None:
        r = np.clip(r, -winsor, winsor)
    gw = np.bincount(grp, weights=w, minlength=ng)
    gz = np.bincount(grp, weights=w * z_hat, minlength=ng)
    mu = np.where(gw > 0, gz / np.maximum(gw, 1e-12), Z_REF)
    zc = z_hat - mu[grp]
    lam_a = lam_b * lam_a_mult
    s_xx = np.bincount(grp, weights=w * zc * zc, minlength=ng) + lam_a
    s_x1 = np.bincount(grp, weights=w * zc, minlength=ng)
    s_11 = np.bincount(grp, weights=w, minlength=ng) + lam_b
    s_xr = np.bincount(grp, weights=w * zc * r, minlength=ng)
    s_1r = np.bincount(grp, weights=w * r, minlength=ng)
    det = np.maximum(s_xx * s_11 - s_x1 * s_x1, 1e-12)
    alpha = np.clip((s_11 * s_xr - s_x1 * s_1r) / det, -clip_a, clip_a)
    b0 = np.clip(soft_threshold((-s_x1 * s_xr + s_xx * s_1r) / det, l1_thr), -clip_b, clip_b)
    return alpha, b0, mu


def fit_raw_mult(z_hat, z_true, w, grp, ng, lam, clip_u=0.25, n_iter=7, winsor=None, l1_thr=0.0):
    """Fits c = exp(u) minimizing sum w_i * (log1p(c * y_hat_i) - z_true_i)^2 + lam * u^2, with optional L1 soft-threshold."""
    y_hat = np.expm1(z_hat)
    z_tgt = z_true if winsor is None else z_hat + np.clip(z_true - z_hat, -winsor, winsor)
    u = np.zeros(ng, dtype=np.float64)
    for _ in range(n_iter):
        cy = np.exp(u[grp]) * y_hat
        f = np.log1p(cy)
        fp = cy / (1.0 + cy)
        err = f - z_tgt
        num = np.bincount(grp, weights=w * err * fp, minlength=ng) + lam * u
        den = np.bincount(grp, weights=w * fp * fp, minlength=ng) + lam
        u = np.clip(u - num / np.maximum(den, 1e-12), -clip_u, clip_u)
    return np.clip(soft_threshold(u, l1_thr), -clip_u, clip_u)


def fit_raw_add(y_scaled, z_true, w, grp, ng, lam_d, d_max=2.5, winsor=None):
    """Exact coarse-to-fine grid search for d in log1p(max(0, y_scaled + d))."""
    z_base = np.log1p(np.maximum(0.0, y_scaled))
    z_tgt = z_true if winsor is None else z_base + np.clip(z_true - z_base, -winsor, winsor)
    best_d = np.zeros(ng, dtype=np.float64)
    best_loss = np.full(ng, np.inf, dtype=np.float64)

    for d_val in np.linspace(-d_max, d_max, 51):
        err = np.log1p(np.maximum(0.0, y_scaled + d_val)) - z_tgt
        loss = np.bincount(grp, weights=w * err * err, minlength=ng) + lam_d * (d_val * d_val)
        imp = loss < best_loss
        best_loss = np.where(imp, loss, best_loss)
        best_d = np.where(imp, d_val, best_d)

    center = best_d.copy()
    for off in np.linspace(-0.10, 0.10, 21):
        d_cand = np.clip(center + off, -d_max, d_max)
        err = np.log1p(np.maximum(0.0, y_scaled + d_cand[grp])) - z_tgt
        loss = np.bincount(grp, weights=w * err * err, minlength=ng) + lam_d * (d_cand * d_cand)
        imp = loss < best_loss
        best_loss = np.where(imp, loss, best_loss)
        best_d = np.where(imp, d_cand, best_d)
    return best_d


def fit_raw_both(z_hat, z_true, w, grp, ng, lam_u, lam_d, clip_u=0.25, d_max=2.0, winsor=None, l1_thr=0.0):
    """Joint raw multiplier c = exp(u) + raw addition d via alternating Gauss-Newton + grid."""
    y_hat = np.expm1(z_hat)
    z_tgt = z_true if winsor is None else z_hat + np.clip(z_true - z_hat, -winsor, winsor)
    u = np.zeros(ng, dtype=np.float64)
    d = np.zeros(ng, dtype=np.float64)
    for _ in range(2):
        for _ in range(5):
            cy = np.exp(u[grp]) * y_hat
            val = cy + d[grp]
            pos = val > 0.0
            f = np.log1p(np.maximum(0.0, val))
            fp = np.where(pos, cy / (1.0 + np.maximum(0.0, val)), 0.0)
            num = np.bincount(grp, weights=w * (f - z_tgt) * fp, minlength=ng) + lam_u * u
            den = np.bincount(grp, weights=w * fp * fp, minlength=ng) + lam_u
            u = np.clip(u - num / np.maximum(den, 1e-12), -clip_u, clip_u)
        d = fit_raw_add(np.exp(u[grp]) * y_hat, z_tgt, w, grp, ng, lam_d=lam_d, d_max=d_max, winsor=None)
    return np.clip(soft_threshold(u, l1_thr), -clip_u, clip_u), d


# ---------------------------------------------------------------------------
# Unified Fit & Apply Interface Across All Forms, Groupings & Memory Modes
# ---------------------------------------------------------------------------

def get_memory_weights(n_prior: int, mem_mode: str, prior_days: list[float] | None = None, target_day: float | None = None) -> list[float]:
    if mem_mode == "prev_only":
        return [0.0] * (n_prior - 1) + [1.0]
    if mem_mode == "recency":
        raw = [0.55 ** (n_prior - 1 - i) for i in range(n_prior)]
        s = sum(raw)
        return [x * (n_prior / s) for x in raw]
    if mem_mode == "tau90" and prior_days is not None and target_day is not None:
        raw = [float(np.exp(-max(0.0, target_day - d) / 90.0)) for d in prior_days]
        s = sum(raw)
        return [x * (n_prior / s) for x in raw]
    return [1.0] * n_prior


def collect_prior_data(folds: list, base_folds: list, prior_indices: list[int], mem_mode: str, target_day: float | None = None):
    p_days = [folds[i]["center_day"] for i in prior_indices]
    fw = get_memory_weights(len(prior_indices), mem_mode, p_days, target_day)
    zs, ys, ws, fams, sts, sids, fps, hbkts = [], [], [], [], [], [], [], []
    for idx, wt in zip(prior_indices, fw):
        if wt <= 0.0:
            continue
        fd = folds[idx]
        m = fd["fit_ok"]
        zs.append(base_folds[idx][m])
        ys.append(fd["y"][m])
        ws.append(np.full(int(np.sum(m)), wt, dtype=np.float64))
        fams.append(fd["fam"][m])
        sts.append(fd["st"][m])
        sids.append(fd["sid"][m])
        fps.append(fd["fam_promo"][m])
        hbkts.append(fd["hbkt"][m])
    return (
        np.concatenate(zs),
        np.concatenate(ys),
        np.concatenate(ws),
        np.concatenate(fams),
        np.concatenate(sts),
        np.concatenate(sids),
        np.concatenate(fps),
        np.concatenate(hbkts),
    )


def fit_and_apply_calibrator(cfg: dict, aligned: dict, base_folds: list, prior_idx: list[int], target_pack: dict, z_target: np.ndarray, return_params: bool = False):
    z_tr, y_tr, w_tr, fam_tr, st_tr, sid_tr, fp_tr, hb_tr = collect_prior_data(
        aligned["folds"], base_folds, prior_idx, cfg["mem"], target_pack.get("center_day")
    )
    form = cfg["form"]
    grp_kind = cfg["grp"]
    lam = float(cfg["lam"])
    l1_thr = float(cfg.get("l1", 0.0))
    win = cfg.get("winsor", None)

    n_fams, n_stores, n_series = aligned["n_fams"], aligned["n_stores"], aligned["n_series"]
    dead_t = target_pack["dead"]
    fitted_params = None

    def grp_pair(kind: str):
        if kind == "Global":
            return np.zeros(len(z_tr), dtype=np.int32), np.zeros(len(z_target), dtype=np.int32), 1
        if kind == "family":
            return fam_tr, target_pack["fam"], n_fams
        if kind == "fam_promo":
            return fp_tr, target_pack["fam_promo"], n_fams * 2
        if kind == "store_nbr":
            return st_tr, target_pack["st"], n_stores
        if kind == "horizon":
            return hb_tr, target_pack["hbkt"], 4
        if kind == "store_x_fam":
            return sid_tr, target_pack["sid"], n_series
        raise ValueError(kind)

    if grp_kind in ("Global", "family", "fam_promo", "store_nbr", "horizon", "store_x_fam"):
        g_tr, g_te, ng = grp_pair(grp_kind)
        if form == "LogAdd":
            b = fit_log_add(z_tr, y_tr, w_tr, g_tr, ng, lam=lam, winsor=win, l1_thr=l1_thr)
            z_out = z_target + b[g_te]
            fitted_params = b
        elif form == "LogBoth":
            a, b, mu = fit_log_both(z_tr, y_tr, w_tr, g_tr, ng, lam_b=lam, winsor=win, l1_thr=l1_thr)
            z_out = z_target + a[g_te] * (z_target - mu[g_te]) + b[g_te]
            fitted_params = b
        elif form == "RawMult":
            u = fit_raw_mult(z_tr, y_tr, w_tr, g_tr, ng, lam=lam, winsor=win, l1_thr=l1_thr)
            z_out = np.log1p(np.maximum(0.0, np.exp(u[g_te]) * np.expm1(z_target)))
            fitted_params = u
        elif form == "RawAdd":
            d = fit_raw_add(np.expm1(z_tr), y_tr, w_tr, g_tr, ng, lam_d=lam, winsor=win)
            z_out = np.log1p(np.maximum(0.0, np.expm1(z_target) + d[g_te]))
            fitted_params = d
        elif form == "RawBoth":
            u, d = fit_raw_both(z_tr, y_tr, w_tr, g_tr, ng, lam_u=lam, lam_d=lam * 0.25, winsor=win, l1_thr=l1_thr)
            z_out = np.log1p(np.maximum(0.0, np.exp(u[g_te]) * np.expm1(z_target) + d[g_te]))
            fitted_params = u
        else:
            raise ValueError(form)

    elif grp_kind in ("Hier_GFS", "Hier_GFSS"):
        use_sf = grp_kind == "Hier_GFSS"
        lam_g = lam * 0.5
        lam_f = lam
        lam_st = lam * 1.5
        lam_sf = lam * 0.35

        if form == "LogAdd":
            bg = 0.0
            bf = np.zeros(n_fams, dtype=np.float64)
            bst = np.zeros(n_stores, dtype=np.float64)
            bsf = np.zeros(n_series, dtype=np.float64)
            g0 = np.zeros(len(z_tr), dtype=np.int32)
            for _ in range(3):
                bg = float(fit_log_add(z_tr + bf[fam_tr] + bst[st_tr] + bsf[sid_tr], y_tr, w_tr, g0, 1, lam_g, winsor=win)[0])
                bf = fit_log_add(z_tr + bg + bst[st_tr] + bsf[sid_tr], y_tr, w_tr, fam_tr, n_fams, lam_f, winsor=win, l1_thr=l1_thr)
                bst = fit_log_add(z_tr + bg + bf[fam_tr] + bsf[sid_tr], y_tr, w_tr, st_tr, n_stores, lam_st, winsor=win, l1_thr=l1_thr)
                if use_sf:
                    bsf = fit_log_add(z_tr + bg + bf[fam_tr] + bst[st_tr], y_tr, w_tr, sid_tr, n_series, lam_sf, clip_b=0.14, winsor=win, l1_thr=l1_thr)
            shift = np.clip(bg + bf[target_pack["fam"]] + bst[target_pack["st"]] + bsf[target_pack["sid"]], -0.25, 0.25)
            z_out = z_target + shift

        elif form == "LogBoth":
            g0 = np.zeros(len(z_tr), dtype=np.int32)
            ag, bg, mug = fit_log_both(z_tr, y_tr, w_tr, g0, 1, lam_b=lam_g, winsor=win)
            z1 = np.clip(z_tr + ag[0] * (z_tr - mug[0]) + bg[0], 0.0, None)
            zt1 = np.clip(z_target + ag[0] * (z_target - mug[0]) + bg[0], 0.0, None)
            af, bf, muf = fit_log_both(z1, y_tr, w_tr, fam_tr, n_fams, lam_b=lam_f, winsor=win, l1_thr=l1_thr)
            z2 = np.clip(z1 + af[fam_tr] * (z1 - muf[fam_tr]) + bf[fam_tr], 0.0, None)
            zt2 = np.clip(zt1 + af[target_pack["fam"]] * (zt1 - muf[target_pack["fam"]]) + bf[target_pack["fam"]], 0.0, None)
            ast, bst, must = fit_log_both(z2, y_tr, w_tr, st_tr, n_stores, lam_b=lam_st, winsor=win, l1_thr=l1_thr)
            z_out = zt2 + ast[target_pack["st"]] * (zt2 - must[target_pack["st"]]) + bst[target_pack["st"]]
            if use_sf:
                z3 = np.clip(z2 + ast[st_tr] * (z2 - must[st_tr]) + bst[st_tr], 0.0, None)
                bsf = fit_log_add(z3, y_tr, w_tr, sid_tr, n_series, lam=lam_sf, clip_b=0.14, winsor=win, l1_thr=l1_thr)
                z_out = z_out + bsf[target_pack["sid"]]

        elif form == "RawMult":
            g0 = np.zeros(len(z_tr), dtype=np.int32)
            ug = fit_raw_mult(z_tr, y_tr, w_tr, g0, 1, lam=lam_g, winsor=win)[0]
            z1 = np.log1p(np.maximum(0.0, np.exp(ug) * np.expm1(z_tr)))
            uf = fit_raw_mult(z1, y_tr, w_tr, fam_tr, n_fams, lam=lam_f, winsor=win, l1_thr=l1_thr)
            z2 = np.log1p(np.maximum(0.0, np.exp(uf[fam_tr]) * np.expm1(z1)))
            ust = fit_raw_mult(z2, y_tr, w_tr, st_tr, n_stores, lam=lam_st, winsor=win, l1_thr=l1_thr)
            u_tot = ug + uf[target_pack["fam"]] + ust[target_pack["st"]]
            if use_sf:
                z3 = np.log1p(np.maximum(0.0, np.exp(ust[st_tr]) * np.expm1(z2)))
                usf = fit_raw_mult(z3, y_tr, w_tr, sid_tr, n_series, lam=lam_sf, clip_u=0.15, winsor=win, l1_thr=l1_thr)
                u_tot = u_tot + usf[target_pack["sid"]]
            u_tot = np.clip(u_tot, -0.25, 0.25)
            z_out = np.log1p(np.maximum(0.0, np.exp(u_tot) * np.expm1(z_target)))
        else:
            raise ValueError(f"Unsupported form {form} for {grp_kind}")
    else:
        raise ValueError(grp_kind)

    z_out = np.where(dead_t, 0.0, np.clip(z_out, 0.0, None))
    if return_params:
        return z_out, fitted_params
    return z_out


def build_candidate_grid() -> list[dict]:
    cands = []
    # 1. Core Form x Grouping comparison (Pure L2 Ridge baseline)
    for mem in ("expanding", "recency", "prev_only"):
        for form in ("RawMult", "RawAdd", "RawBoth", "LogAdd", "LogBoth"):
            lams = (200.0, 1500.0) if form in ("RawAdd", "RawBoth") else (300.0, 2000.0)
            for grp in ("Global", "family", "store_nbr"):
                for lam in lams:
                    cands.append({"form": form, "grp": grp, "mem": mem, "lam": lam, "l1": 0.0, "winsor": None})

    # 2. ElasticNet (L1 soft-threshold + L2 ridge) on family & fam_promo (key discovery!)
    for mem in ("expanding", "recency", "prev_only"):
        for grp in ("family", "fam_promo"):
            for form in ("RawMult", "LogAdd", "RawBoth", "LogBoth"):
                lams = (200.0, 1000.0) if grp == "family" else (200.0, 500.0)
                wins = (None, 1.0) if form in ("RawMult", "LogAdd") else (None,)
                for lam in lams:
                    for l1 in (0.03, 0.05, 0.07):
                        for win in wins:
                            cands.append({"form": form, "grp": grp, "mem": mem, "lam": lam, "l1": l1, "winsor": win})

    # 3. Hierarchical & Horizon & Robust Winsorized
    for mem in ("expanding", "recency"):
        for win in (None, 1.0):
            for grp in ("horizon", "Hier_GFS", "Hier_GFSS"):
                for form in ("LogAdd", "RawMult"):
                    for lam in (600.0, 2500.0, 8000.0):
                        cands.append({"form": form, "grp": grp, "mem": mem, "lam": lam, "l1": 0.0, "winsor": win})
    return cands


def print_gap_diagnostics(aligned: dict, base_folds: list):
    print("\n=== Observed Prediction Gaps Across F1..F6 (Open Active Store-Days Only) ===")
    print("  Positive gap = actual > pred (model underpredicts -> needs >1.00x multiplier / +shift)")
    print("  Negative gap = actual < pred (model overpredicts  -> needs <1.00x multiplier / -shift)")

    folds = aligned["folds"]
    print("\n--- Per-Fold Global Gap ---")
    for i, fd in enumerate(folds):
        m = fd["fit_ok"]
        g = fd["y"][m] - base_folds[i][m]
        mean_g = float(np.mean(g))
        print(
            f"  {fd['name']:<20} | mean_log_gap: {mean_g:+.5f} (~{np.exp(mean_g):.4f}x) | "
            f"Clean RMSLE: {rmsle(base_folds[i][fd['open']], fd['y'][fd['open']]):.5f}"
        )

    # Pool F1..F6 open active rows for family & store gap inspection
    z_all = np.concatenate([base_folds[i][folds[i]["fit_ok"]] for i in range(6)])
    y_all = np.concatenate([folds[i]["y"][folds[i]["fit_ok"]] for i in range(6)])
    fam_all = np.concatenate([folds[i]["fam"][folds[i]["fit_ok"]] for i in range(6)])
    st_all = np.concatenate([folds[i]["st"][folds[i]["fit_ok"]] for i in range(6)])
    gap_all = y_all - z_all

    fams = aligned["fams"]
    fam_rows = []
    for fi in range(aligned["n_fams"]):
        fm = fam_all == fi
        if not np.any(fm):
            continue
        # Also compute consistency across folds (how many of 6 folds have same sign)
        f_means = []
        for k in range(6):
            mk = folds[k]["fit_ok"] & (folds[k]["fam"] == fi)
            if np.any(mk):
                f_means.append(float(np.mean(folds[k]["y"][mk] - base_folds[k][mk])))
        mg = float(np.mean(gap_all[fm]))
        same_sign = sum(1 for x in f_means if (x > 0) == (mg > 0))
        fam_rows.append((fams[fi], mg, float(np.exp(mg)), same_sign, len(f_means), int(np.sum(fm))))
    fam_rows.sort(key=lambda x: -abs(x[1]))

    print("\n--- Top 10 Largest Product Family Gaps (F1..F6 Active Open-Store) ---")
    print(f"  {'Family':<28} | {'LogGap':>8} | {'ApproxMult':>10} | {'SignConsist':>11} | {'Rows':>6}")
    for nm, mg, mult, ss, nf, cnt in fam_rows[:10]:
        print(f"  {nm:<28} | {mg:+8.5f} | {mult:9.4f}x | {ss:>5d}/{nf:<5d} | {cnt:6d}")

    st_vals = aligned["store_vals"]
    st_rows = []
    for si in range(aligned["n_stores"]):
        sm = st_all == si
        if not np.any(sm):
            continue
        s_means = []
        for k in range(6):
            mk = folds[k]["fit_ok"] & (folds[k]["st"] == si)
            if np.any(mk):
                s_means.append(float(np.mean(folds[k]["y"][mk] - base_folds[k][mk])))
        mg = float(np.mean(gap_all[sm]))
        same_sign = sum(1 for x in s_means if (x > 0) == (mg > 0))
        st_rows.append((int(st_vals[si]), mg, float(np.exp(mg)), same_sign, len(s_means), int(np.sum(sm))))
    st_rows.sort(key=lambda x: -abs(x[1]))

    print("\n--- Top 10 Largest Store Gaps (F1..F6 Active Open-Store) ---")
    print(f"  {'Store':>6} | {'LogGap':>8} | {'ApproxMult':>10} | {'SignConsist':>11} | {'Rows':>6}")
    for s_nbr, mg, mult, ss, nf, cnt in st_rows[:10]:
        print(f"  {s_nbr:6d} | {mg:+8.5f} | {mult:9.4f}x | {ss:>5d}/{nf:<5d} | {cnt:6d}")


def main():
    parser = argparse.ArgumentParser(description="Strict Forward-Only Walk-Forward Gap Calibration Benchmark")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs_v4/v4_checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_v4"))
    parser.add_argument("--model", type=str, default=None, help="Optional single checkpoint stem (default: causal blend of all)")
    parser.add_argument("--blend-l2", type=float, default=0.005, help="Simplex L2 for base blend weights")
    parser.add_argument("--sub-name", type=str, default="submission_v4_calibrated.csv", help="Output submission filename inside --out-dir")
    parser.add_argument("--write-sub", action="store_true", help="Export calibrated submission if calibration beats baseline")
    parser.add_argument("--force-write", action="store_true", help="Write calibrated submission even if gain is tiny/negative")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = resolve_data_dir(args.data_dir)
    aligned = load_aligned_folds_and_test(data_dir)
    names, w_final, base_folds, base_test = load_base_predictions(args.ckpt_dir, aligned, args.model, args.blend_l2)

    print(f"Loaded {len(names)} checkpoint(s) from '{args.ckpt_dir}': {names}")
    if len(names) > 1:
        w_str = ", ".join(f"{nm}:{wt:.1%}" for nm, wt in zip(names, w_final))
        print(f"  Final F1..F6 blend weights: {w_str}")

    folds = aligned["folds"]
    print_gap_diagnostics(aligned, base_folds)

    # Uncalibrated baseline on strict Forward-Only F2..F6
    def eval_f26(preds_f26: list[np.ndarray]):
        cl_se = cl_n = rw_se = rw_n = 0.0
        per_fold = []
        for idx_p, k in enumerate(range(1, 6)):
            fd = folds[k]
            p = preds_f26[idx_p]
            om = fd["open"]
            per_fold.append(rmsle(p[om], fd["y"][om]))
            cl_se += float(np.sum((p[om] - fd["y"][om]) ** 2)); cl_n += int(np.sum(om))
            rw_se += float(np.sum((p - fd["y"]) ** 2)); rw_n += len(fd["y"])
        return float(np.sqrt(cl_se / cl_n)), float(np.sqrt(rw_se / rw_n)), per_fold

    base_cl, base_rw, base_pf = eval_f26(base_folds[1:])
    print("\n========================================================================")
    print(
        f"UNCALIBRATED BASELINE (Strict Forward-Only F2..F6) -> "
        f"Clean: {base_cl:.5f} | Raw: {base_rw:.5f} | "
        f"F2:{base_pf[0]:.4f} F3:{base_pf[1]:.4f} F4:{base_pf[2]:.4f} F5:{base_pf[3]:.4f} F6:{base_pf[4]:.4f}"
    )
    print("========================================================================")

    cands = build_candidate_grid()
    print(f"Evaluating {len(cands)} causal gap-calibration strategies across F2..F6...")
    rows = []
    for cfg in cands:
        preds_f26 = []
        for k in range(1, 6):
            p_k = fit_and_apply_calibrator(cfg, aligned, base_folds, list(range(k)), folds[k], base_folds[k])
            preds_f26.append(p_k)
        c_cl, c_rw, c_pf = eval_f26(preds_f26)
        wins = sum(1 for a, b in zip(c_pf, base_pf) if a < b - 1e-6)
        rows.append({
            "form": cfg["form"],
            "grp": cfg["grp"],
            "mem": cfg["mem"],
            "lam": cfg["lam"],
            "l1": cfg.get("l1", 0.0),
            "winsor": "None" if cfg["winsor"] is None else f"{cfg['winsor']:.1f}",
            "fw_clean": c_cl,
            "d_clean": c_cl - base_cl,
            "fw_raw": c_rw,
            "d_raw": c_rw - base_rw,
            "folds_won": f"{wins}/5",
            "F2": c_pf[0], "F3": c_pf[1], "F4": c_pf[2], "F5": c_pf[3], "F6": c_pf[4],
            "_cfg": cfg,
            "_preds": preds_f26,
        })

    rows.sort(key=lambda r: (r["fw_clean"], r["fw_raw"]))
    res_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("_cfg", "_preds")} for r in rows])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(args.out_dir / "gap_calibration_results.csv", index=False)

    # Strict Nested Causal Evaluation (F3..F6: select best config using ONLY prior folds F2..Fk-1)
    uncal_se = nested_se = tot_n = 0.0
    nested_choices = []
    for k_idx in range(1, 5):  # preds_f26 index 1..4 corresponds to F3..F6
        best_r = min(
            rows,
            key=lambda r: sum(
                float(np.sum((r["_preds"][j][folds[j + 1]["open"]] - folds[j + 1]["y"][folds[j + 1]["open"]]) ** 2))
                for j in range(k_idx)
            ),
        )
        om = folds[k_idx + 1]["open"]
        nested_se += float(np.sum((best_r["_preds"][k_idx][om] - folds[k_idx + 1]["y"][om]) ** 2))
        uncal_se += float(np.sum((base_folds[k_idx + 1][om] - folds[k_idx + 1]["y"][om]) ** 2))
        tot_n += int(np.sum(om))
        nested_choices.append(
            f"F{k_idx+2}:{best_r['form']}/{best_r['grp']}/{best_r['mem']}/l={best_r['lam']:g}/l1={best_r['l1']:.2f}"
        )
    nested_rms = float(np.sqrt(nested_se / tot_n))
    uncal_f36 = float(np.sqrt(uncal_se / tot_n))

    print("\n--- Best Result by Calibration Form (Multiplier vs Addition vs Both) ---")
    for form in ("LogAdd", "RawMult", "LogBoth", "RawAdd", "RawBoth"):
        sub = [r for r in rows if r["form"] == form]
        if sub:
            b = sub[0]
            print(
                f"  {form:<8} | Best: {b['grp']:<10} {b['mem']:<9} lam={b['lam']:6.0f} l1={b['l1']:.2f} win={b['winsor']:<4} | "
                f"Clean: {b['fw_clean']:.5f} ({b['d_clean']:+.5f}) | Raw: {b['fw_raw']:.5f} ({b['d_raw']:+.5f}) | Won {b['folds_won']}"
            )

    print("\n--- Best Result by Data Class (Grouping) ---")
    for grp in ("Global", "family", "fam_promo", "store_nbr", "horizon", "Hier_GFS", "Hier_GFSS"):
        sub = [r for r in rows if r["grp"] == grp]
        if sub:
            b = sub[0]
            print(
                f"  {grp:<10} | Best: {b['form']:<8} {b['mem']:<9} lam={b['lam']:6.0f} l1={b['l1']:.2f} win={b['winsor']:<4} | "
                f"Clean: {b['fw_clean']:.5f} ({b['d_clean']:+.5f}) | Raw: {b['fw_raw']:.5f} ({b['d_raw']:+.5f}) | Won {b['folds_won']}"
            )

    print("\n--- Top 12 Gap-Calibration Configs Overall ---")
    for r in rows[:12]:
        print(
            f"  {r['form']:<7} | {r['grp']:<9} | {r['mem']:<9} | l={r['lam']:5.0f} | l1={r['l1']:.2f} | w={r['winsor']:<4} | "
            f"Clean={r['fw_clean']:.5f} ({r['d_clean']:+.5f}) | Raw={r['fw_raw']:.5f} ({r['d_raw']:+.5f}) | "
            f"Won {r['folds_won']} | F2:{r['F2']:.4f} F3:{r['F3']:.4f} F4:{r['F4']:.4f} F5:{r['F5']:.4f} F6:{r['F6']:.4f}"
        )

    print(f"\n--- Strict Nested Causal Check (F3..F6, zero selection bias) ---")
    print(f"  Uncalibrated F3..F6: {uncal_f36:.5f} -> Nested Selected: {nested_rms:.5f} ({nested_rms - uncal_f36:+.5f})")
    print(f"  Choices: {', '.join(nested_choices)}")

    best = rows[0]
    improved_both = (best["d_clean"] < -1e-5) and (best["d_raw"] < -1e-5)
    print(f"\nSaved full table to '{args.out_dir / 'gap_calibration_results.csv'}' in {time.perf_counter() - t0:.2f}s.")
    print(
        f"VERDICT: Best calibrator ({best['form']} / {best['grp']} / {best['mem']} / lam={best['lam']:g} / l1={best['l1']:.2f} / winsor={best['winsor']}) "
        f"changed FW Clean by {best['d_clean']:+.5f} and FW Raw by {best['d_raw']:+.5f} (won {best['folds_won']} folds)."
    )

    if args.write_sub and (improved_both or args.force_write):
        cal_test, params = fit_and_apply_calibrator(
            best["_cfg"], aligned, base_folds, list(range(6)), aligned["test"], base_test, return_params=True
        )
        if params is not None and best["grp"] in ("family", "fam_promo"):
            nz = np.where(np.abs(params) > 1e-6)[0]
            print(f"\n=== Active Non-Zero Adjustments on Test ({len(nz)}/{len(params)} groups) ===")
            for idx in nz[np.argsort(-np.abs(params[nz]))][:12]:
                if best["grp"] == "family":
                    lbl = aligned["fams"][int(idx)]
                else:
                    fi, pr = divmod(int(idx), 2)
                    lbl = f"{aligned['fams'][fi]} [promo={pr}]"
                val = params[idx]
                print(f"    {lbl:<36} | {val:+.4f} (~{np.exp(val):.4f}x)")
        sales_out = np.maximum(0.0, np.expm1(cal_test))
        base_sales = np.maximum(0.0, np.expm1(base_test))
        print("\n=== Calibrated Test Distribution Check (vs Uncalibrated) ===")
        print(
            f"  Uncalibrated: mean={float(np.mean(base_test)):.4f} std={float(np.std(base_test)):.4f} "
            f"max={float(np.max(base_test)):.4f} zeros={int(np.sum(base_sales <= 1e-9))}"
        )
        print(
            f"  Calibrated  : mean={float(np.mean(cal_test)):.4f} std={float(np.std(cal_test)):.4f} "
            f"max={float(np.max(cal_test)):.4f} zeros={int(np.sum(sales_out <= 1e-9))} max_sales={float(np.max(sales_out)):.1f}"
        )
        for s_chk in (18, 25, 52):
            sm = aligned["test"]["store_nbr"] == s_chk
            if np.any(sm):
                print(f"    Store {s_chk:2d}: uncal={float(np.mean(base_test[sm])):.4f} -> cal={float(np.mean(cal_test[sm])):.4f}")
        sub_path = args.out_dir / args.sub_name
        pd.DataFrame({"id": aligned["test"]["id"], "sales": sales_out}).sort_values("id").to_csv(sub_path, index=False)
        print(f"  Wrote {sub_path} ({len(sales_out):,} rows).")
    elif args.write_sub:
        print(f"Skipped writing {args.sub_name} because calibration did not improve BOTH FW Clean and FW Raw (pass --force-write to override).")


if __name__ == "__main__":
    main()