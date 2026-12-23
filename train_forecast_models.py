"""
Leak-free walk-forward trainer integrating forecast.py + best_params_py.json
into outputs_v4_1/v4_checkpoints (aligned to calibrate.py & autopilot.py).

Trains two genuinely diverse tuned models across all 6 folds + test:
  1. fc_lgb_global : Global LightGBM using best_params_py.json + forecast.py features
  2. fc_lgb_fam    : 33 per-family specialist LightGBM models using best_params_py.json

Fixes forecast.py's fold-origin horizon alignment so every fold F1..F6 computes
horizon & y_dow_fresh strictly relative to its own origin (vs - 1) with zero leakage.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import forecast
import calibrate


ALL_FOLDS = calibrate.ALL_FOLDS


def prepare_base_frame(data_dir: Path, max_history_days: int = 1500):
    """Calls forecast.load_and_prepare and retains y_dow_lag1/2/3 for leak-free per-fold horizon."""
    t0 = time.perf_counter()
    stores = pd.read_csv(data_dir / "stores.csv")
    oil = pd.read_csv(data_dir / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])
    train = pd.read_csv(
        data_dir / "train.csv",
        parse_dates=["date"],
        dtype={"store_nbr": "int16", "family": "category", "sales": "float32", "onpromotion": "float32"},
    )
    test = pd.read_csv(
        data_dir / "test.csv",
        parse_dates=["date"],
        dtype={"store_nbr": "int16", "family": "category", "onpromotion": "float32"},
    )

    max_train_date = train["date"].max()
    # Need enough history for F1 (2016-08-16) minus 1048 days (~2013-10-03) + 371 lag (~2012-09)
    # Use full train.csv for F1..F6 accuracy!
    train["is_test"] = False
    test["is_test"] = True
    test["sales"] = np.nan

    df = pd.concat([train, test], ignore_index=True)
    df = df.sort_values(["store_nbr", "family", "date"], kind="mergesort").reset_index(drop=True)
    df = df.merge(stores, on="store_nbr", how="left")

    # Oil features (exact match to forecast.py)
    all_dates = pd.DataFrame({"date": pd.date_range(df["date"].min(), df["date"].max(), freq="D")})
    oil_full = all_dates.merge(oil, on="date", how="left")
    oil_full["dcoilwtico"] = oil_full["dcoilwtico"].ffill().bfill()
    oil_full["oil_ma7"] = oil_full["dcoilwtico"].rolling(7, min_periods=1).mean()
    oil_full["oil_ma28"] = oil_full["dcoilwtico"].rolling(28, min_periods=1).mean()
    oil_full["oil_diff7"] = oil_full["oil_ma7"] - oil_full["oil_ma28"]
    df = df.merge(oil_full[["date", "oil_ma7", "oil_diff7"]], on="date", how="left")

    # Transactions features (horizon-safe >= 16-day lags)
    tx_path = data_dir / "transactions.csv"
    if tx_path.exists():
        tx = pd.read_csv(tx_path, parse_dates=["date"], dtype={"store_nbr": "int16", "transactions": "float32"})
        store_grid = pd.MultiIndex.from_product(
            [df["store_nbr"].unique(), all_dates["date"]], names=["store_nbr", "date"]
        ).to_frame(index=False)
        tx_full = store_grid.merge(tx, on=["store_nbr", "date"], how="left")
        tx_full = tx_full.sort_values(["store_nbr", "date"], kind="mergesort").reset_index(drop=True)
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
        df = df.merge(
            tx_full[["store_nbr", "date", "tx_lag_16", "tx_roll28_s16", "tx_dow_mean_s16"]],
            on=["store_nbr", "date"],
            how="left",
        )
    else:
        df["tx_lag_16"] = np.float32(0.0)
        df["tx_roll28_s16"] = np.float32(0.0)
        df["tx_dow_mean_s16"] = np.float32(0.0)

    # Holidays (exact match to forecast.py)
    hol = holidays[holidays["transferred"] == False].copy()
    nat_dates = set(hol[(hol["locale"] == "National") & (hol["type"] != "Work Day")]["date"])
    work_dates = set(hol[hol["type"] == "Work Day"]["date"])
    reg_pairs = set(zip(hol[hol["locale"] == "Regional"]["date"], hol[hol["locale"] == "Regional"]["locale_name"]))
    loc_pairs = set(zip(hol[hol["locale"] == "Local"]["date"], hol[hol["locale"] == "Local"]["locale_name"]))

    df["is_nat_holiday"] = df["date"].isin(nat_dates).astype("int8")
    df["is_workday"] = df["date"].isin(work_dates).astype("int8")
    df["is_reg_holiday"] = pd.Series(
        [1 if (d, st) in reg_pairs else 0 for d, st in zip(df["date"], df["state"])], dtype="int8"
    )
    df["is_loc_holiday"] = pd.Series(
        [1 if (d, ct) in loc_pairs else 0 for d, ct in zip(df["date"], df["city"])], dtype="int8"
    )
    df["is_earthquake"] = (
        (df["date"] >= pd.Timestamp("2016-04-16")) & (df["date"] <= pd.Timestamp("2016-05-07"))
    ).astype("int8")

    # Calendar & payday
    df["dow"] = df["date"].dt.day_of_week.astype("int8")
    df["day"] = df["date"].dt.day.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["is_payday"] = ((df["day"] == 15) | df["date"].dt.is_month_end).astype("int8")
    df["is_payday_after"] = ((df["day"] == 16) | (df["day"] == 1)).astype("int8")

    df["y"] = np.log1p(np.clip(df["sales"].to_numpy(dtype=np.float32), 0.0, None))
    df["promo_log"] = np.log1p(np.clip(df["onpromotion"].to_numpy(dtype=np.float32), 0.0, None))

    sf_keys = [df["store_nbr"], df["family"]]
    grp = df.groupby(sf_keys, observed=True)
    df["promo_lag1"] = grp["promo_log"].shift(1).fillna(0.0).astype("float32")
    df["promo_lead1"] = grp["promo_log"].shift(-1).fillna(0.0).astype("float32")
    df["promo_roll7"] = (
        grp["promo_log"].rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )

    for lag in (16, 21, 28, 35, 42, 364, 371):
        df[f"y_lag_{lag}"] = grp["y"].shift(lag).astype("float32")

    y_s16 = df["y_lag_16"]
    s16_grp = y_s16.groupby(sf_keys, observed=True)
    df["y_roll7_s16"] = s16_grp.rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    df["y_roll28_s16"] = s16_grp.rolling(28, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    df["y_roll56_s16"] = s16_grp.rolling(56, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    df["y_std28_s16"] = (
        s16_grp.rolling(28, min_periods=2).std().reset_index(level=[0, 1], drop=True).fillna(0.0).astype("float32")
    )
    df["y_trend_s16"] = (df["y_roll7_s16"] - df["y_roll56_s16"]).astype("float32")

    sfd_keys = [df["store_nbr"], df["family"], df["dow"]]
    grp_dow = df.groupby(sfd_keys, observed=True)
    df["_ydow1"] = grp_dow["y"].shift(1).astype("float32")
    df["_ydow2"] = grp_dow["y"].shift(2).astype("float32")
    df["_ydow3"] = grp_dow["y"].shift(3).astype("float32")
    df["y_dow_mean_s16"] = (
        df["_ydow3"].groupby(sfd_keys, observed=True)
        .rolling(6, min_periods=1).mean().reset_index(level=[0, 1, 2], drop=True).astype("float32")
    )

    for col in ("family", "city", "state", "type"):
        df[f"{col}_code"] = df[col].astype("category").cat.codes.astype("int16")

    # Sort to exact autopilot.py / calibrate.py ordering: ["family", "store_nbr", "date"]
    df = df.sort_values(["family", "store_nbr", "date"], kind="mergesort").reset_index(drop=True)
    print(f"Prepared full forecast.py frame: {len(df):,} rows in {time.perf_counter() - t0:.2f}s")
    return df, max_train_date


def assign_origin_horizon(frame: pd.DataFrame, origin: pd.Timestamp, is_val: bool) -> pd.DataFrame:
    out = frame.copy()
    d = (out["date"] - origin).dt.days.to_numpy(dtype=np.int32)
    h = d if is_val else (((d - 1) % 16) + 1)
    out["horizon"] = h.astype("int8")
    out["y_dow_fresh"] = np.where(
        h <= 7, out["_ydow1"].to_numpy(dtype=np.float32),
        np.where(h <= 14, out["_ydow2"].to_numpy(dtype=np.float32), out["_ydow3"].to_numpy(dtype=np.float32)),
    ).astype("float32")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--params-json", type=Path, default=Path("best_params_py.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs_v4_1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.params_json, "r") as f:
        raw_params = json.load(f)
    params = forecast.clamp_params(raw_params["params"])
    print(f"Loaded {args.params_json} (saved best_rmsle={raw_params.get('best_rmsle')}):")
    print(json.dumps(params, indent=2))

    df, max_train_date = prepare_base_frame(args.data_dir)
    train_full = df[~df["is_test"]].copy()
    test_df = df[df["is_test"]].sort_values("id", kind="mergesort").reset_index(drop=True)

    fold_dir = args.out_dir / "fold_checkpoints"
    ckpt_dir = args.out_dir / "v4_checkpoints"
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def save_npz(path: Path, **kw):
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **kw)
        tmp.replace(path)

    # Pre-check aligned targets
    aligned = calibrate.load_aligned_folds_and_test(args.data_dir)

    global_preds = {}
    fam_preds = {}

    tasks = [(f_name, vs, ve) for f_name, vs, ve in ALL_FOLDS] + [("test", max_train_date + pd.Timedelta(days=1), None)]
    for idx_t, (f_name, vs, ve) in enumerate(tasks):
        p_g_file = fold_dir / f"{f_name}_fc_lgb_global.npz"
        p_f_file = fold_dir / f"{f_name}_fc_lgb_fam.npz"
        if p_g_file.exists() and p_f_file.exists():
            print(f"[{f_name}] Loaded cached fc_lgb_global & fc_lgb_fam")
            global_preds[f_name] = np.load(p_g_file)["pred"]
            fam_preds[f_name] = np.load(p_f_file)["pred"]
            continue

        t0 = time.perf_counter()
        origin = vs - pd.Timedelta(days=1)
        hist_cutoff = origin - pd.Timedelta(days=int(params["history_days"]))
        tr_sub = train_full[(train_full["date"] >= hist_cutoff) & (train_full["date"] <= origin)]
        if f_name == "test":
            va_df = test_df
        else:
            va_df = train_full[(train_full["date"] >= vs) & (train_full["date"] <= ve)].sort_values(
                ["family", "store_nbr", "date"], kind="mergesort"
            ).reset_index(drop=True)

        tr_sub = assign_origin_horizon(tr_sub, origin, is_val=False)
        va_df = assign_origin_horizon(va_df, origin, is_val=True)

        pg, pf, _ = forecast.fit_predict_components(tr_sub, va_df, params)
        dm = aligned["test"]["dead"] if f_name == "test" else aligned["folds"][idx_t]["dead"]
        pg = np.where(dm, 0.0, np.clip(pg.astype(np.float64), 0.0, None))
        pf = np.where(dm, 0.0, np.clip(pf.astype(np.float64), 0.0, None))

        save_npz(p_g_file, pred=pg.astype(np.float32))
        save_npz(p_f_file, pred=pf.astype(np.float32))
        global_preds[f_name] = pg
        fam_preds[f_name] = pf

        if f_name != "test":
            om = aligned["folds"][idx_t]["open"]
            yt = aligned["folds"][idx_t]["y"]
            rg = calibrate.rmsle(pg[om], yt[om])
            rf = calibrate.rmsle(pf[om], yt[om])
            print(f"[{f_name}] fc_lgb_global Clean={rg:.5f} | fc_lgb_fam Clean={rf:.5f} ({time.perf_counter()-t0:.1f}s)")
        else:
            print(f"[test] fc_lgb_global mean={pg.mean():.4f} | fc_lgb_fam mean={pf.mean():.4f} ({time.perf_counter()-t0:.1f}s)")

    # Write combined v4_checkpoints/*.npz matching calibrate.py schema
    g_kw = {f"f{i}": global_preds[ALL_FOLDS[i][0]].astype(np.float32) for i in range(6)}
    g_kw["test"] = global_preds["test"].astype(np.float32)
    save_npz(ckpt_dir / "fc_lgb_global.npz", **g_kw)

    f_kw = {f"f{i}": fam_preds[ALL_FOLDS[i][0]].astype(np.float32) for i in range(6)}
    f_kw["test"] = fam_preds["test"].astype(np.float32)
    save_npz(ckpt_dir / "fc_lgb_fam.npz", **f_kw)

    print("\n=== Standalone Walk-Forward Summary ===")
    for nm, d in [("fc_lgb_global", global_preds), ("fc_lgb_fam", fam_preds)]:
        se_all = n_all = se_26 = n_26 = 0.0
        pfs = []
        for i in range(6):
            fd = aligned["folds"][i]
            om = fd["open"]
            p = d[ALL_FOLDS[i][0]]
            se = float(np.sum((p[om] - fd["y"][om]) ** 2))
            nn = int(om.sum())
            pfs.append(np.sqrt(se / nn))
            se_all += se; n_all += nn
            if i >= 1:
                se_26 += se; n_26 += nn
        print(f"  {nm:<15} | All6 Clean={np.sqrt(se_all/n_all):.5f} | F2..F6 Clean={np.sqrt(se_26/n_26):.5f} | {[round(x,4) for x in pfs]}")

    print(f"Saved checkpoints to {ckpt_dir / 'fc_lgb_global.npz'} and {ckpt_dir / 'fc_lgb_fam.npz'}")


if __name__ == "__main__":
    main()
