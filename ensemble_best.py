"""
Final 7-model walk-forward ensemble combining:
  - 5 autopilot.py v4.1 models (CatBoost, LightGBM, XGBoost; direct & residual)
  - 2 forecast.py + best_params_py.json models (tuned global LGB & 33 per-family specialist LGBs)

Blends with strictly causal Per-Family Simplex-L2 (shrunk toward global Simplex-L2 weights)
and applies ElasticNet fam_promo gap calibration (LogAdd, expanding, lam=200, l1=0.03).
"""
from pathlib import Path
import numpy as np
import pandas as pd

import calibrate


MODELS = [
    "cat_l2_resid",
    "lgb_l2_deep",
    "lgb_l2_resid",
    "xgb_l2_direct",
    "xgb_l2_resid",
    "fc_lgb_global",
    "fc_lgb_fam",
]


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


def main():
    data_dir = Path("data")
    ckpt_dir = Path("outputs_v4_1/v4_checkpoints")
    out_dir = Path("outputs_v4_1")
    out_sub = out_dir / "submission_best_final.csv"

    l2_global = 0.05
    l2_fam = 0.05
    cal_cfg = {"form": "LogAdd", "grp": "fam_promo", "mem": "expanding", "lam": 200.0, "l1": 0.03, "winsor": None}

    aligned = calibrate.load_aligned_folds_and_test(data_dir)
    folds = aligned["folds"]
    n_fams = aligned["n_fams"]
    m = len(MODELS)

    f_arrs, t_arrs = [], []
    for nm in MODELS:
        z = np.load(ckpt_dir / f"{nm}.npz")
        f_arrs.append([np.clip(z[f"f{i}"].astype(np.float64), 0.0, None) for i in range(6)])
        t_arrs.append(np.clip(z["test"].astype(np.float64), 0.0, None))

    P_cl = [np.column_stack([f_arrs[j][i][folds[i]["open"]] for j in range(m)]) for i in range(6)]
    P_all = [np.column_stack([f_arrs[j][i] for j in range(m)]) for i in range(6)]
    y_cl = [folds[i]["y"][folds[i]["open"]] for i in range(6)]

    # Strictly causal Per-Family Simplex-L2 blend
    bf_pf = [np.where(folds[0]["dead"], 0.0, np.clip(P_all[0] @ (np.ones(m) / m), 0.0, None))]
    for k in range(1, 6):
        wg = calibrate.solve_simplex_l2(np.vstack(P_cl[:k]), np.concatenate(y_cl[:k]), l2=l2_global)
        P_tr = np.vstack(P_cl[:k])
        y_tr = np.concatenate(y_cl[:k])
        fm_tr = np.concatenate([folds[i]["fam"][folds[i]["open"]] for i in range(k)])
        pk = np.empty(len(folds[k]["y"]), dtype=np.float64)
        fm_k = folds[k]["fam"]
        for fc in range(n_fams):
            mt = fm_tr == fc
            mk = fm_k == fc
            wf = wg if mt.sum() < 20 else solve_simplex_prior(P_tr[mt], y_tr[mt], wg, l2=l2_fam)
            pk[mk] = P_all[k][mk] @ wf
        bf_pf.append(np.where(folds[k]["dead"], 0.0, np.clip(pk, 0.0, None)))

    # Evaluate uncalibrated & calibrated across strict forward-only F2..F6
    def eval_f26(preds_f26):
        cl_se = cl_n = rw_se = rw_n = 0.0
        pfs = []
        for idx_p, k in enumerate(range(1, 6)):
            fd = folds[k]
            p = preds_f26[idx_p]
            om = fd["open"]
            sk = float(np.sum((p[om] - fd["y"][om]) ** 2))
            nk = int(np.sum(om))
            pfs.append(float(np.sqrt(sk / nk)))
            cl_se += sk; cl_n += nk
            rw_se += float(np.sum((p - fd["y"]) ** 2)); rw_n += len(fd["y"])
        return float(np.sqrt(cl_se / cl_n)), float(np.sqrt(rw_se / rw_n)), pfs

    uncal_cl, uncal_rw, uncal_pf = eval_f26(bf_pf[1:])
    cal_preds = [
        calibrate.fit_and_apply_calibrator(cal_cfg, aligned, bf_pf, list(range(k)), folds[k], bf_pf[k])
        for k in range(1, 6)
    ]
    cal_cl, cal_rw, cal_pf = eval_f26(cal_preds)

    # Fit final per-family weights on all 6 folds F1..F6 -> test
    P_tr_all = np.vstack(P_cl)
    y_tr_all = np.concatenate(y_cl)
    fm_tr_all = np.concatenate([folds[i]["fam"][folds[i]["open"]] for i in range(6)])
    w_global = calibrate.solve_simplex_l2(P_tr_all, y_tr_all, l2=l2_global)

    T_mat = np.column_stack(t_arrs)
    bt_pf = np.empty(len(aligned["test"]["id"]), dtype=np.float64)
    fm_te = aligned["test"]["fam"]
    for fc in range(n_fams):
        mt = fm_tr_all == fc
        mk = fm_te == fc
        wf = w_global if mt.sum() < 20 else solve_simplex_prior(P_tr_all[mt], y_tr_all[mt], w_global, l2=l2_fam)
        bt_pf[mk] = T_mat[mk] @ wf
    bt_pf = np.where(aligned["test"]["dead"], 0.0, np.clip(bt_pf, 0.0, None))

    # Apply ElasticNet fam_promo gap calibration trained on F1..F6
    cal_test, params = calibrate.fit_and_apply_calibrator(
        cal_cfg, aligned, bf_pf, list(range(6)), aligned["test"], bt_pf, return_params=True
    )
    sales_out = np.maximum(0.0, np.expm1(cal_test))

    print("=== Final 7-Model Per-Family Simplex-L2 + ElasticNet Calibration ===")
    print("  Global final weights:", ", ".join(f"{n}:{w:.1%}" for n, w in zip(MODELS, w_global)))
    print(f"  F2..F6 Uncalibrated : Clean={uncal_cl:.5f} | Raw={uncal_rw:.5f} | {[round(x,4) for x in uncal_pf]}")
    print(f"  F2..F6 Calibrated   : Clean={cal_cl:.5f} ({cal_cl-uncal_cl:+.5f}) | Raw={cal_rw:.5f} ({cal_rw-uncal_rw:+.5f}) | {[round(x,4) for x in cal_pf]}")
    print(f"  Test distribution   : mean={cal_test.mean():.4f} std={cal_test.std():.4f} max={cal_test.max():.4f} zeros={int(np.sum(sales_out <= 1e-9))} max_sales={sales_out.max():.1f}")

    sub = pd.DataFrame({"id": aligned["test"]["id"], "sales": sales_out}).sort_values("id").reset_index(drop=True)
    sub.to_csv(out_sub, index=False)
    assert len(sub) == 28512, f"Expected 28512 rows, got {len(sub)}"
    assert sub["sales"].isna().sum() == 0, "NaNs found in submission!"
    assert (sub["sales"] >= 0).all(), "Negative values found in submission!"
    print(f"  Verified & wrote {out_sub} ({len(sub):,} rows, 0 NaNs, all >= 0).")


if __name__ == "__main__":
    main()
