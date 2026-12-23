"""
1-Hour Resumable Diversity Autopilot for store-sales-ai.
Fixes the ts_autopilot.py 0.39079 regression (TS clonal collapse & over-weighting):
  1. Keeps at most 1 best model per TS family + caps total TS share in the blend.
  2. Reuses all existing checkpoints in outputs_v4_1/v4_checkpoints/.
  3. Spends the 60-minute budget training diverse Pure-L2 GBDTs (LGB/XGB GPU/CAT GPU)
     with multi-seed bagging and recency diversity (decay=450 vs 600).
  4. Windows / Google Drive sync safe (retry + fallback on WinError 5).

Usage:
    python longautopilot.py --minutes 60
    python longautopilot.py --minutes 60 --max-ts-share 0.15
    python longautopilot.py --export-only
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import autopilot as ap_v41
import calibrate


GBDT_EXISTING = [
    "cat_l2_resid",
    "lgb_l2_deep",
    "lgb_l2_resid",
    "xgb_l2_direct",
    "xgb_l2_resid",
    "fc_lgb_global",
    "fc_lgb_fam",
]

# High-ROI new Pure-L2 GBDT queue (prioritized for a ~60 min budget)
NEW_GBDT_QUEUE = [
    ("lgb_l2_deep_s42",   "lgb", {"resid": False, "seed": 42,  "n_est": 1050, "lr": 0.040, "leaves": 127, "col": 0.50, "decay": 600.0}),
    ("lgb_l2_deep_d450",  "lgb", {"resid": False, "seed": 77,  "n_est": 1050, "lr": 0.040, "leaves": 127, "col": 0.50, "decay": 450.0}),
    ("xgb_l2_d7_resid",   "xgb", {"resid": True,  "seed": 202, "n_est": 1050, "lr": 0.038, "depth": 7,   "mcw": 25, "col": 0.55, "decay": 600.0}),
    ("cat_l2_direct_d8",  "cat", {"resid": False, "seed": 42,  "iters": 2200, "lr": 0.050, "depth": 8,   "l2": 5.0, "decay": 600.0}),
    ("lgb_l2_deep_resid", "lgb", {"resid": True,  "seed": 101, "n_est": 1050, "lr": 0.040, "leaves": 127, "col": 0.50, "decay": 600.0}),
    ("cat_l2_resid_d7",   "cat", {"resid": True,  "seed": 202, "iters": 2200, "lr": 0.050, "depth": 7,   "l2": 6.0, "decay": 600.0}),
    ("xgb_l2_direct_d7",  "xgb", {"resid": False, "seed": 101, "n_est": 1050, "lr": 0.038, "depth": 7,   "mcw": 25, "col": 0.55, "decay": 600.0}),
    ("lgb_l2_direct_s77", "lgb", {"resid": False, "seed": 77,  "n_est": 700,  "lr": 0.060, "leaves": 100, "col": 0.54, "decay": 600.0}),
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


def infer_ts_family(name: str) -> str:
    if "huber" in name or "_fh_" in name or ("_fou_" in name and "hub" in name):
        return "fourier_huber"
    if "hybrid" in name or "_hyb_" in name or "_hr_" in name:
        return "hybrid_ridge"
    if "ar_" in name or "seasonal" in name:
        return "ar_seasonal"
    if "ets" in name:
        return "ets_dow"
    if "ridge_fourier" in name or "_fr_" in name or "_fou_" in name:
        return "fourier_ridge"
    return name


def select_diverse_ts(ckpt_dir: Path, aligned: dict, max_per_fam: int = 1) -> list[tuple[float, str, str]]:
    """Scores every cached TS checkpoint on F2..F6 Clean and keeps at most `max_per_fam` per TS family."""
    folds = aligned["folds"]
    candidates = []
    for p in sorted(ckpt_dir.glob("ts_*.npz")):
        nm = p.stem
        try:
            z = np.load(p)
            se = 0.0
            nn = 0
            ok = True
            for k in range(1, 6):
                if f"f{k}" not in z:
                    ok = False
                    break
                pred = np.clip(z[f"f{k}"].astype(np.float64), 0.0, None)
                om = folds[k]["open"]
                yt = folds[k]["y"]
                if len(pred) != len(yt):
                    ok = False
                    break
                se += float(np.sum((pred[om] - yt[om]) ** 2))
                nn += int(om.sum())
            if ok and nn > 0 and "test" in z:
                candidates.append((float(np.sqrt(se / nn)), nm, infer_ts_family(nm)))
        except Exception:
            continue

    candidates.sort(key=lambda x: x[0])
    counts: dict[str, int] = {}
    selected = []
    for sc, nm, fam in candidates:
        c = counts.get(fam, 0)
        if c < max_per_fam:
            counts[fam] = c + 1
            selected.append((sc, nm, fam))
    return selected


def cap_ts_weights(w: np.ndarray, is_ts: np.ndarray, max_ts_share: float) -> np.ndarray:
    """Projects weights so total TS share <= max_ts_share, preserving relative proportions."""
    w = np.clip(w.astype(np.float64), 0.0, None)
    s = float(w.sum())
    if s <= 0:
        return np.ones(len(w), dtype=np.float64) / len(w)
    w = w / s
    ts_sum = float(w[is_ts].sum())
    gb_sum = float(w[~is_ts].sum())
    if ts_sum > max_ts_share and gb_sum > 0:
        w[is_ts] *= max_ts_share / ts_sum
        w[~is_ts] *= (1.0 - max_ts_share) / gb_sum
    return w


def eval_forward_blend(models: list[str], is_ts: np.ndarray, ckpt_dir: Path, aligned: dict,
                       l2_global: float = 0.03, l2_fam: float = 0.05, max_ts_share: float = 0.15):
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

    w0 = cap_ts_weights(np.ones(m) / m, is_ts, max_ts_share)
    bf_g = [np.where(folds[0]["dead"], 0.0, np.clip(P_all[0] @ w0, 0.0, None))]
    bf_pf = [bf_g[0].copy()]

    for k in range(1, 6):
        P_tr = np.vstack(P_cl[:k])
        y_tr = np.concatenate(y_cl[:k])
        wg = cap_ts_weights(calibrate.solve_simplex_l2(P_tr, y_tr, l2=l2_global), is_ts, max_ts_share)
        bf_g.append(np.where(folds[k]["dead"], 0.0, np.clip(P_all[k] @ wg, 0.0, None)))

        fm_tr = np.concatenate([folds[i]["fam"][folds[i]["open"]] for i in range(k)])
        fm_k = folds[k]["fam"]
        pk = np.empty(len(folds[k]["y"]), dtype=np.float64)
        for fc in range(n_fams):
            mt = fm_tr == fc
            mk = fm_k == fc
            wf = wg if mt.sum() < 20 else solve_simplex_prior(P_tr[mt], y_tr[mt], wg, l2=l2_fam)
            wf = cap_ts_weights(wf, is_ts, max_ts_share)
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

    return (*score(bf_g), bf_g), (*score(bf_pf), bf_pf)


def print_preflight(label: str, bt_log: np.ndarray, aligned: dict):
    sales = np.maximum(0.0, np.expm1(bt_log))
    print(
        f"  Pre-flight [{label}]: mean_log={np.mean(bt_log):.4f} std={np.std(bt_log):.4f} "
        f"max_sales={np.max(sales):.1f} zeros={int(np.sum(sales == 0.0))}"
    )


def evaluate_and_export(out_dir: Path, ckpt_dir: Path, aligned: dict, max_ts_share: float):
    folds = aligned["folds"]
    gbdt_avail = [m for m in (GBDT_EXISTING + [q[0] for q in NEW_GBDT_QUEUE]) if (ckpt_dir / f"{m}.npz").exists()]
    ts_diverse = select_diverse_ts(ckpt_dir, aligned, max_per_fam=1)
    ts_names = [nm for _, nm, _ in ts_diverse]

    print(f"\n================ Live Evaluation ({len(gbdt_avail)} GBDT + {len(ts_names)} Diverse TS) ================")
    for sc, nm, fam in ts_diverse:
        print(f"  TS [{fam:<14}] {nm:<36} | F2..F6 Clean={sc:.5f}")

    ts_subsets = [
        ("0_TS_GBDT_only", []),
        ("1_TS_best", ts_names[:1]),
        ("2_TS_div", ts_names[:2]),
        ("all_TS_1per_fam", ts_names),
    ]

    best = None
    for sub_label, ts_sub in ts_subsets:
        if sub_label != "0_TS_GBDT_only" and not ts_sub:
            continue
        models = gbdt_avail + ts_sub
        is_ts = np.array([False] * len(gbdt_avail) + [True] * len(ts_sub), dtype=bool)
        cap_grid = (0.0,) if not ts_sub else (0.08, 0.12, max_ts_share)
        for l2_g in (0.01, 0.03, 0.05):
            for cap in cap_grid:
                (g_cl, g_rw, _), (pf_cl, pf_rw, _) = eval_forward_blend(
                    models, is_ts, ckpt_dir, aligned, l2_global=l2_g, l2_fam=0.05, max_ts_share=cap
                )
                for mode, cl, rw in (("global", g_cl, g_rw), ("per_fam", pf_cl, pf_rw)):
                    if best is None or cl < best["cl"]:
                        best = {
                            "sub_label": sub_label,
                            "models": models,
                            "is_ts": is_ts,
                            "mode": mode,
                            "l2_g": l2_g,
                            "cap": cap,
                            "cl": cl,
                            "rw": rw,
                        }

    b = best
    models, is_ts, mode, l2_g, cap = b["models"], b["is_ts"], b["mode"], b["l2_g"], b["cap"]
    print(f"\nBest Uncalibrated F2..F6 [{b['sub_label']} | {mode} | l2={l2_g} | ts_cap={cap:.0%}] -> Clean: {b['cl']:.5f} | Raw: {b['rw']:.5f}")

    m = len(models)
    f_arrs, t_arrs = [], []
    for nm in models:
        z = np.load(ckpt_dir / f"{nm}.npz")
        f_arrs.append([np.clip(z[f"f{i}"].astype(np.float64), 0.0, None) for i in range(6)])
        t_arrs.append(np.clip(z["test"].astype(np.float64), 0.0, None))

    P_cl = [np.column_stack([f_arrs[j][i][folds[i]["open"]] for j in range(m)]) for i in range(6)]
    y_cl = [folds[i]["y"][folds[i]["open"]] for i in range(6)]
    P_tr_all = np.vstack(P_cl)
    y_tr_all = np.concatenate(y_cl)
    fm_tr_all = np.concatenate([folds[i]["fam"][folds[i]["open"]] for i in range(6)])

    wg = cap_ts_weights(calibrate.solve_simplex_l2(P_tr_all, y_tr_all, l2=l2_g), is_ts, cap)
    gb_pct = float(wg[~is_ts].sum()) * 100.0
    ts_pct = float(wg[is_ts].sum()) * 100.0
    print(f"  Total Split: GBDT={gb_pct:.1f}% | TS={ts_pct:.1f}%")
    for nm, wt in sorted(zip(models, wg), key=lambda x: -x[1]):
        if wt >= 0.005:
            print(f"    {wt*100:5.2f}%  {nm}")

    T_mat = np.column_stack(t_arrs)
    if mode == "global":
        bt = np.where(aligned["test"]["dead"], 0.0, np.clip(T_mat @ wg, 0.0, None))
        (_, _, bf_use), _ = eval_forward_blend(models, is_ts, ckpt_dir, aligned, l2_global=l2_g, l2_fam=0.05, max_ts_share=cap)
    else:
        bt = np.empty(len(aligned["test"]["id"]), dtype=np.float64)
        fm_te = aligned["test"]["fam"]
        for fc in range(aligned["n_fams"]):
            mt = fm_tr_all == fc
            mk = fm_te == fc
            wf = wg if mt.sum() < 20 else solve_simplex_prior(P_tr_all[mt], y_tr_all[mt], wg, l2=0.05)
            wf = cap_ts_weights(wf, is_ts, cap)
            bt[mk] = T_mat[mk] @ wf
        bt = np.where(aligned["test"]["dead"], 0.0, np.clip(bt, 0.0, None))
        _, (_, _, bf_use) = eval_forward_blend(models, is_ts, ckpt_dir, aligned, l2_global=l2_g, l2_fam=0.05, max_ts_share=cap)

    sub_nocal = out_dir / "submission_autopilot_1hr_no_cal.csv"
    pd.DataFrame({"id": aligned["test"]["id"], "sales": np.maximum(0.0, np.expm1(bt))}).to_csv(sub_nocal, index=False)
    print_preflight("no_cal", bt, aligned)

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
    sub_cal = out_dir / "submission_autopilot_1hr.csv"
    pd.DataFrame({"id": aligned["test"]["id"], "sales": np.maximum(0.0, np.expm1(bt_cal))}).to_csv(sub_cal, index=False)
    print(f"  Calibrated F2..F6 (LogAdd fam_promo): Clean={cal_cl:.5f} | Raw={cal_rw:.5f}")
    print_preflight("calibrated", bt_cal, aligned)

    atomic_write_json(out_dir / "autopilot_1hr_summary.json", {
        "best_uncal": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in b.items()},
        "cal_clean": cal_cl,
        "cal_raw": cal_rw,
        "gbdt_count": len(gbdt_avail),
        "ts_diverse": [{"family": f, "name": n, "fw_clean": s} for s, n, f in ts_diverse],
    })
    print(f"  Saved: {sub_nocal.name}, {sub_cal.name}")


def train_gbdt_candidate(name: str, arch: str, mp: dict, data: dict, ckpt_dir: Path,
                         fold_ckpt_dir: Path, deadline: float, aligned: dict, use_gpu: bool = True) -> bool:
    """Trains one GBDT candidate across F1..F6 + test.csv using autopilot.py's exact causal pipeline."""
    save_path = ckpt_dir / f"{name}.npz"
    if save_path.exists():
        return True

    old_decay = ap_v41.BASE_PARAMS.get("decay_days", 600.0)
    ap_v41.BASE_PARAMS["decay_days"] = float(mp.get("decay", 600.0))

    try:
        out = {}
        for k, (f_name, vs, ve) in enumerate(ap_v41.WF_FOLDS):
            f_file = fold_ckpt_dir / f"{name}_{f_name}.npz"
            if f_file.exists():
                out[f"f{k}"] = np.load(f_file)["pred"].astype(np.float32)
                continue
            if time.perf_counter() >= deadline:
                print(f"  Time budget reached before {name} / {f_name}. Progress saved.")
                return False

            t1 = time.perf_counter()
            tr_sub, va_df = ap_v41.build_causal_fold(data["df_full"], vs, ve, int(ap_v41.BASE_PARAMS["history_days"]))
            pred = ap_v41.fit_predict_candidate(tr_sub, va_df, arch, mp, use_gpu=use_gpu).astype(np.float32)
            dm = aligned["folds"][k]["dead"]
            pred = np.where(dm, 0.0, np.clip(pred, 0.0, None)).astype(np.float32)
            atomic_save_npz(f_file, pred=pred)
            out[f"f{k}"] = pred
            om = aligned["folds"][k]["open"]
            yt = aligned["folds"][k]["y"]
            print(f"  [{name}] {f_name:<19} | Clean={calibrate.rmsle(pred[om], yt[om]):.5f} ({time.perf_counter()-t1:.1f}s)")

        t_file = fold_ckpt_dir / f"{name}_test.npz"
        if t_file.exists():
            out["test"] = np.load(t_file)["pred"].astype(np.float32)
        else:
            if time.perf_counter() >= deadline:
                print(f"  Time budget reached before {name} / test. Progress saved.")
                return False
            t1 = time.perf_counter()
            max_tr = data["df_full"]["date"].max()
            hist_start = max_tr - pd.Timedelta(days=int(ap_v41.BASE_PARAMS["history_days"]))
            tr_final = ap_v41.attach_causal_train_fresh(
                data["df_full"][data["df_full"]["date"] >= hist_start], max_tr
            )
            pt = ap_v41.fit_predict_candidate(tr_final, data["test_df"], arch, mp, use_gpu=use_gpu).astype(np.float32)
            pt = np.where(aligned["test"]["dead"], 0.0, np.clip(pt, 0.0, None)).astype(np.float32)
            atomic_save_npz(t_file, pred=pt)
            out["test"] = pt
            print(f"  [{name}] test_mean={float(np.mean(pt)):.4f} ({time.perf_counter()-t1:.1f}s)")

        atomic_save_npz(save_path, **out)
        print(f"  -> Saved complete checkpoint: {save_path.name}")
        return True
    finally:
        ap_v41.BASE_PARAMS["decay_days"] = old_decay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60.0, help="Total time budget in minutes (default: 60)")
    ap.add_argument("--max-ts-share", type=float, default=0.15, help="Max combined TS blend weight (default: 0.15)")
    ap.add_argument("--no-gpu", action="store_true", help="Force CPU for XGBoost and CatBoost")
    ap.add_argument("--export-only", action="store_true", help="Skip training and only re-evaluate/export")
    args = ap.parse_args()

    t0 = time.perf_counter()
    deadline = t0 + max(60.0, args.minutes * 60.0 - 45.0)
    data_dir = Path("data")
    out_dir = Path("outputs_v4_1")
    cache_dir = out_dir / "cache"
    ckpt_dir = out_dir / "v4_checkpoints"
    fold_ckpt_dir = out_dir / "fold_checkpoints"
    fold_ckpt_dir.mkdir(parents=True, exist_ok=True)

    aligned = calibrate.load_aligned_folds_and_test(data_dir)
    print(f"=== 1-Hour Diversity Autopilot | Budget: {args.minutes:.1f} min | max_ts_share={args.max_ts_share:.0%} | GPU={not args.no_gpu} ===")

    # Phase 1: Instant zero-retrain re-benchmark on all cached checkpoints
    evaluate_and_export(out_dir, ckpt_dir, aligned, args.max_ts_share)

    if args.export_only:
        print(f"Done in {time.perf_counter() - t0:.1f}s.")
        return

    # Phase 2: Load v4.1 cached data panel once & train prioritized Pure-L2 GBDT additions
    pending = [q for q in NEW_GBDT_QUEUE if not (ckpt_dir / f"{q[0]}.npz").exists()]
    if pending:
        print(f"\nLoading training panel for {len(pending)} pending GBDT models...")
        df_full = ap_v41.load_or_prepare_full_history(data_dir, cache_dir)
        test_df = ap_v41.load_or_build_test_frame(data_dir, cache_dir, df_full)
        data = {"df_full": df_full, "test_df": test_df}
        for name, arch, mp in pending:
            if time.perf_counter() >= deadline:
                print(f"Time budget reached before starting {name}.")
                break
            tag = "RESID" if mp.get("resid") else "DIRECT"
            rem_min = (deadline - time.perf_counter()) / 60.0
            print(f"\n>>> Training [{name}] ({arch.upper()} | {tag} | decay={mp.get('decay', 600)}) | {rem_min:.1f} min left")
            completed = train_gbdt_candidate(
                name, arch, mp, data, ckpt_dir, fold_ckpt_dir, deadline, aligned, use_gpu=not args.no_gpu
            )
            if completed:
                evaluate_and_export(out_dir, ckpt_dir, aligned, args.max_ts_share)
    else:
        print("\nAll queued GBDT models are already cached.")

    print(f"\n=== longautopilot.py finished in {(time.perf_counter() - t0)/60.0:.1f} min ===")


if __name__ == "__main__":
    main()