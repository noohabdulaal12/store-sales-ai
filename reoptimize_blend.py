import numpy as np
import pandas as pd
from pathlib import Path
import calibrate

aligned = calibrate.load_aligned_folds_and_test(Path("data"))
folds = aligned["folds"]
n_fams = aligned["n_fams"]
ckpt_dir = Path("outputs_v4_1/v4_checkpoints")

# 1. Discover all complete 6-fold + test checkpoints
gbdt_all = [
    "cat_l2_resid",
    "lgb_l2_deep",
    "lgb_l2_deep_s42",
    "lgb_l2_deep_d450",
    "lgb_l2_resid",
    "xgb_l2_direct",
    "xgb_l2_resid",
    "xgb_l2_d7_resid",
    "fc_lgb_global",
    "fc_lgb_fam",
]

# Verify they exist and load them once
def load_npz(nm):
    z = np.load(ckpt_dir / f"{nm}.npz")
    fa = [np.clip(z[f"f{i}"].astype(np.float64), 0.0, None) for i in range(6)]
    ta = np.clip(z["test"].astype(np.float64), 0.0, None)
    return fa, ta

gbdt_data = {nm: load_npz(nm) for nm in gbdt_all}

# Build 10-GBDT equal average as reference for scanning TS diversity
ref_f = [np.mean([gbdt_data[nm][0][k] for nm in gbdt_all], axis=0) for k in range(6)]

def score_folds(preds_6):
    se_a = n_a = se_26 = n_26 = 0.0
    pfs = []
    for k in range(6):
        om = folds[k]["open"]; yt = folds[k]["y"]
        sk = float(np.sum((preds_6[k][om] - yt[om])**2)); nk = int(om.sum())
        pfs.append(float(np.sqrt(sk / nk)))
        se_a += sk; n_a += nk
        if k >= 1: se_26 += sk; n_26 += nk
    return float(np.sqrt(se_a / n_a)), float(np.sqrt(se_26 / n_26)), pfs

def score_cal_f26(bf):
    cfg = {"form": "LogAdd", "grp": "fam_promo", "mem": "expanding", "lam": 200.0, "l1": 0.03, "winsor": None}
    se = n = 0.0
    for k in range(1, 6):
        pk = calibrate.fit_and_apply_calibrator(cfg, aligned, bf, list(range(k)), folds[k], bf[k])
        om = folds[k]["open"]; yt = folds[k]["y"]
        se += float(np.sum((pk[om] - yt[om])**2)); n += int(om.sum())
    return float(np.sqrt(se / n))

print("=== 1. All 10 Complete GBDT Checkpoints ===")
for nm in gbdt_all:
    a6, f26, pfs = score_folds(gbdt_data[nm][0])
    print(f"  {nm:<20} | All6={a6:.5f} | F2..6={f26:.5f} | {[round(x,4) for x in pfs]}")

# 2. Scan ALL ts_* checkpoints for standalone All6 AND error correlation vs 10-GBDT ref!
ts_files = sorted([p.stem for p in ckpt_dir.glob("ts_*.npz") if not p.name.endswith(".tmp.npz")])
print(f"\nScanning {len(ts_files)} TS checkpoints for accuracy + diversity...")
ts_stats = []
for nm in ts_files:
    try:
        z = np.load(ckpt_dir / f"{nm}.npz")
        if not all(f"f{i}" in z for i in range(6)) or "test" not in z:
            continue
        fa = [np.clip(z[f"f{i}"].astype(np.float64), 0.0, None) for i in range(6)]
        a6, f26, pfs = score_folds(fa)
        corrs = [float(np.corrcoef(fa[k][folds[k]["open"]] - folds[k]["y"][folds[k]["open"]], ref_f[k][folds[k]["open"]] - folds[k]["y"][folds[k]["open"]])[0, 1]) for k in range(6)]
        ec = float(np.mean(corrs))
        # Test exact 10% blend with 10-GBDT ref
        b_all = [(0.9 * ref_f[k] + 0.1 * fa[k]) for k in range(6)]
        ba6, bf26, _ = score_folds(b_all)
        ts_stats.append((ba6, bf26, a6, f26, ec, nm, pfs))
    except Exception:
        continue

ts_stats.sort(key=lambda x: x[0])
print("\n=== 2. Top 10 TS Checkpoints by (90% 10-GBDT + 10% TS) All6 Clean ===")
for ba6, bf26, a6, f26, ec, nm, pfs in ts_stats[:10]:
    print(f"  {nm:<36} | Blend All6={ba6:.5f} F2..6={bf26:.5f} | Solo All6={a6:.5f} | err_corr={ec:.3f}")

# Load top TS candidates + known anchors
cand_ts_names = []
for _, _, _, _, _, nm, _ in ts_stats[:4]:
    if nm not in cand_ts_names:
        cand_ts_names.append(nm)
for nm in ["ts_ridge_hybrid", "ts_auto_hr_h1048_d360_p30_r6", "ts_ridge_fourier", "ts_auto_mut109_ar__h460_d161", "ts_auto_mut011_fou_h360_d170"]:
    if nm in ts_files and nm not in cand_ts_names:
        cand_ts_names.append(nm)

ts_data = {nm: load_npz(nm) for nm in cand_ts_names}
all_data = {**gbdt_data, **ts_data}

# 3. Build grouped GBDT macro-models (prevents adding LGB/XGB clones from diluting fc_lgb_fam / fc_lgb_global!)
def avg_group(names):
    fa = [np.mean([all_data[nm][0][k] for nm in names], axis=0) for k in range(6)]
    ta = np.mean([all_data[nm][1] for nm in names], axis=0)
    return fa, ta

all_data["GRP_lgb_deep_3"] = avg_group(["lgb_l2_deep", "lgb_l2_deep_s42", "lgb_l2_deep_d450"])
all_data["GRP_xgb_resid_2"] = avg_group(["xgb_l2_resid", "xgb_l2_d7_resid"])
all_data["GRP_gbdt_all10"] = avg_group(gbdt_all)
all_data["GRP_old7"] = avg_group(["cat_l2_resid", "lgb_l2_deep", "lgb_l2_resid", "xgb_l2_direct", "xgb_l2_resid", "fc_lgb_global", "fc_lgb_fam"])

def eval_causal_simplex(names, l2):
    m = len(names)
    fa = [all_data[nm][0] for nm in names]
    ta = [all_data[nm][1] for nm in names]
    P_cl = [np.column_stack([fa[j][i][folds[i]["open"]] for j in range(m)]) for i in range(6)]
    P_all = [np.column_stack([fa[j][i] for j in range(m)]) for i in range(6)]
    y_cl = [folds[i]["y"][folds[i]["open"]] for i in range(6)]
    bf = [np.where(folds[0]["dead"], 0.0, np.clip(P_all[0] @ (np.ones(m)/m), 0.0, None))]
    for k in range(1, 6):
        wk = calibrate.solve_simplex_l2(np.vstack(P_cl[:k]), np.concatenate(y_cl[:k]), l2=l2)
        bf.append(np.where(folds[k]["dead"], 0.0, np.clip(P_all[k] @ wk, 0.0, None)))
    w_fin = calibrate.solve_simplex_l2(np.vstack(P_cl), np.concatenate(y_cl), l2=l2)
    bt = np.where(aligned["test"]["dead"], 0.0, np.clip(np.column_stack(ta) @ w_fin, 0.0, None))
    a6, f26, pfs = score_folds(bf)
    c26 = score_cal_f26(bf)
    return a6, f26, c26, pfs, w_fin, bf, bt

# Also grouped (6 architecture-balanced GBDTs + best TS!)
arch6 = ["cat_l2_resid", "GRP_lgb_deep_3", "lgb_l2_resid", "xgb_l2_direct", "GRP_xgb_resid_2", "fc_lgb_global", "fc_lgb_fam"]
best_ts = ts_stats[0][5]
old7 = ["cat_l2_resid", "lgb_l2_deep", "lgb_l2_resid", "xgb_l2_direct", "xgb_l2_resid", "fc_lgb_global", "fc_lgb_fam"]

print("\n=== 3. Anti-Dilution Blend Comparison (Strictly Causal Simplex-L2) ===")
results = []
configs = [
    ("OLD7 + ts_ridge_hybrid (l2=0.05)", old7 + ["ts_ridge_hybrid"], 0.05),
    ("ARCH7(all10) + ts_ridge_hybrid (l2=0.05)", arch6 + ["ts_ridge_hybrid"], 0.05),
    ("ARCH7(all10) + ts_ridge_hybrid (l2=0.01)", arch6 + ["ts_ridge_hybrid"], 0.01),
    ("ARCH7(all10) + best_ts (l2=0.05)", arch6 + [best_ts], 0.05),
    ("ARCH7(all10) + best_ts (l2=0.01)", arch6 + [best_ts], 0.01),
    ("ALL10 + ts_ridge_hybrid (l2=0.005)", gbdt_all + ["ts_ridge_hybrid"], 0.005),
    ("ALL10 + ts_ridge_hybrid (l2=0.01)", gbdt_all + ["ts_ridge_hybrid"], 0.01),
    ("ALL10 + best_ts (l2=0.005)", gbdt_all + [best_ts], 0.005),
    ("ALL10 + best_ts (l2=0.02)", gbdt_all + [best_ts], 0.02),
    ("ARCH7 + ridge_hyb + best_ts (l2=0.02)", arch6 + list(dict.fromkeys(["ts_ridge_hybrid", best_ts])), 0.02),
    ("ALL10 + ridge_hyb + hr (l2=0.01)", gbdt_all + ["ts_ridge_hybrid", "ts_auto_hr_h1048_d360_p30_r6"], 0.01),
    ("ALL10 + hr (l2=0.01)", gbdt_all + ["ts_auto_hr_h1048_d360_p30_r6"], 0.01),
    ("ARCH7 + hr (l2=0.05)", arch6 + ["ts_auto_hr_h1048_d360_p30_r6"], 0.05),
    ("ARCH7 + ridge_hyb + fourier (l2=0.05)", arch6 + ["ts_ridge_hybrid", "ts_ridge_fourier"], 0.05),
]

for label, ml, l2 in configs:
    a6, f26, c26, pfs, wf, bf, bt = eval_causal_simplex(ml, l2)
    print(f"  {label:<42} | All6={a6:.5f} | F2..6={f26:.5f} | +Cal={c26:.5f} | F1={pfs[0]:.4f} F6={pfs[5]:.4f}")
    results.append((a6, c26, f26, label, ml, l2, wf, bf, bt, pfs))

# Sort by All6 (our proven best Kaggle compass!)
results.sort(key=lambda x: (x[0], x[1]))
best = results[0]
a6, c26, f26, label, ml, l2, wf, bf, bt, pfs = best
print(f"\n=== WINNER BY All6 CLEAN: {label} ===")
print(f"  All6={a6:.5f} | F2..6 Uncal={f26:.5f} | F2..6 +Cal={c26:.5f} | F1..F6={[round(x,4) for x in pfs]}")
print("  Weights:", ", ".join(f"{n}:{w:.1%}" for n, w in zip(ml, wf)))

# Also check winner by F2..F6 + Cal
best_cal = min(results, key=lambda x: x[1])
if best_cal[3] != label:
    print(f"\n=== WINNER BY F2..F6 +Cal: {best_cal[3]} ===")
    print(f"  All6={best_cal[0]:.5f} | F2..6 Uncal={best_cal[2]:.5f} | F2..6 +Cal={best_cal[1]:.5f} | F1..F6={[round(x,4) for x in best_cal[9]]}")
    print("  Weights:", ", ".join(f"{n}:{w:.1%}" for n, w in zip(best_cal[4], best_cal[6])))

# Export champion submission (calibrated & uncalibrated)
cal_cfg = {"form": "LogAdd", "grp": "fam_promo", "mem": "expanding", "lam": 200.0, "l1": 0.03, "winsor": None}
cal_te = calibrate.fit_and_apply_calibrator(cal_cfg, aligned, bf, list(range(6)), aligned["test"], bt)
for path, z in [("outputs_v4_1/submission_reoptimized.csv", cal_te), ("outputs_v4_1/submission_reoptimized_no_cal.csv", bt)]:
    s = np.maximum(0.0, np.expm1(z))
    sub = pd.DataFrame({"id": aligned["test"]["id"], "sales": s}).sort_values("id").reset_index(drop=True)
    assert len(sub) == 28512 and sub["sales"].isna().sum() == 0 and (sub["sales"] >= 0).all()
    sub.to_csv(path, index=False)
    print(f"  Wrote {path} (mean={z.mean():.4f} std={z.std():.4f} zeros={int((s<=1e-9).sum())} max={s.max():.1f})")
