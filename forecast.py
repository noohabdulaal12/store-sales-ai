import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


PARAM_BOUNDS = {
    "history_days": (120, 1300, "int"),
    "decay_days": (60.0, 5000.0, "log"),
    "n_estimators": (150, 2000, "int"),
    "learning_rate": (0.008, 0.20, "log"),
    "num_leaves": (16, 280, "int"),
    "min_child_samples": (5, 200, "int"),
    "subsample": (0.45, 1.0, "float"),
    "colsample_bytree": (0.20, 1.0, "float"),
    "reg_alpha": (1e-4, 20.0, "log"),
    "reg_lambda": (1e-2, 50.0, "log"),
    "family_weight": (0.0, 1.0, "float"),
    "group_shrink": (0.1, 200.0, "log"),
    "ridge_alpha": (0.5, 500.0, "log"),
}


def clamp_params(p: dict) -> dict:
    out = {}
    for k, (lo, hi, kind) in PARAM_BOUNDS.items():
        val = p.get(k)
        if val is None:
            continue
        if kind == "int":
            out[k] = int(np.clip(int(round(val)), lo, hi))
        else:
            out[k] = float(np.clip(float(val), lo, hi))
    return out


def load_and_prepare(data_dir: Path, max_history_days: int = 1350):
    print(f"Loading data from {data_dir} (LightGBM={HAS_LGB}, sklearn={HAS_SKLEARN})...")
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
    pre_cutoff = max_train_date - pd.Timedelta(days=max_history_days + 400)
    train = train[train["date"] >= pre_cutoff].copy()

    train["is_test"] = False
    test["is_test"] = True
    test["sales"] = np.nan

    df = pd.concat([train, test], ignore_index=True)
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    df = df.merge(stores, on="store_nbr", how="left")

    # Oil features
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
        tx_full = tx_full.sort_values(["store_nbr", "date"]).reset_index(drop=True)
        tx_full["tx_log"] = np.log1p(np.clip(tx_full["transactions"].to_numpy(dtype=np.float32), 0.0, None))
        tx_s16 = tx_full.groupby("store_nbr", observed=True)["tx_log"].shift(16)
        tx_full["tx_lag_16"] = tx_s16.astype("float32")
        tx_full["tx_roll28_s16"] = (
            tx_s16.groupby(tx_full["store_nbr"], observed=True)
            .rolling(28, min_periods=1).mean().reset_index(level=0, drop=True).astype("float32")
        )
        tx_full["dow_tmp"] = tx_full["date"].dt.dayofweek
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

    # Holidays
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

    # Calendar & payday features
    df["dow"] = df["date"].dt.dayofweek.astype("int8")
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
    y_dow_lag1 = grp_dow["y"].shift(1).astype("float32")
    y_dow_lag2 = grp_dow["y"].shift(2).astype("float32")
    y_dow_lag3 = grp_dow["y"].shift(3).astype("float32")
    df["y_dow_mean_s16"] = (
        y_dow_lag3.groupby(sfd_keys, observed=True)
        .rolling(6, min_periods=1).mean().reset_index(level=[0, 1, 2], drop=True).astype("float32")
    )

    days_from_end = (df["date"] - max_train_date).dt.days
    horizon = np.where(df["is_test"], days_from_end, ((days_from_end - 1) % 16) + 1)
    df["horizon"] = horizon.astype("int8")
    df["y_dow_fresh"] = np.where(
        df["horizon"] <= 7, y_dow_lag1, np.where(df["horizon"] <= 14, y_dow_lag2, y_dow_lag3)
    ).astype("float32")

    for col in ("family", "city", "state", "type"):
        df[f"{col}_code"] = df[col].astype("category").cat.codes.astype("int16")

    final_cutoff = max_train_date - pd.Timedelta(days=max_history_days)
    df = df[(df["is_test"]) | (df["date"] >= final_cutoff)].reset_index(drop=True)

    print(f"Prepared {len(df):,} rows in {time.perf_counter() - t0:.2f}s")
    return df, max_train_date


FEATURE_COLS = [
    "store_nbr", "cluster", "family_code", "city_code", "state_code", "type_code",
    "dow", "day", "month", "horizon", "is_weekend", "is_payday", "is_payday_after",
    "is_nat_holiday", "is_reg_holiday", "is_loc_holiday", "is_workday", "is_earthquake",
    "oil_ma7", "oil_diff7",
    "tx_lag_16", "tx_roll28_s16", "tx_dow_mean_s16",
    "promo_log", "promo_lag1", "promo_lead1", "promo_roll7",
    "y_lag_16", "y_lag_21", "y_lag_28", "y_lag_35", "y_lag_42", "y_lag_364", "y_lag_371",
    "y_roll7_s16", "y_roll28_s16", "y_roll56_s16", "y_std28_s16",
    "y_trend_s16", "y_dow_mean_s16", "y_dow_fresh",
]

FAM_FEATURE_COLS = [c for c in FEATURE_COLS if c != "family_code"]


def get_dead_mask(tr_df, va_df, window_days: int = 21):
    cutoff = tr_df["date"].max() - pd.Timedelta(days=window_days - 1)
    recent = tr_df[tr_df["date"] >= cutoff]
    max_sales = recent.groupby(["store_nbr", "family_code"], observed=True)["sales"].max()
    dead_pairs = set(max_sales[max_sales <= 0.0].index)
    if not dead_pairs:
        return np.zeros(len(va_df), dtype=bool)
    return np.fromiter(
        ((s, f) in dead_pairs for s, f in zip(va_df["store_nbr"], va_df["family_code"])),
        dtype=bool,
        count=len(va_df),
    )


def compute_sample_weights(tr_df, decay_days: float):
    tr_end = tr_df["date"].max()
    age_days = (tr_end - tr_df["date"]).dt.days.to_numpy(dtype=np.float32)
    w = np.exp(-age_days / max(1.0, float(decay_days)))
    w = np.where(tr_df["is_earthquake"].to_numpy() == 1, w * 0.25, w)
    return w


def fit_predict_np_ridge(X_tr, y_tr, X_va, alpha: float, sample_weight=None):
    ones_tr = np.ones((X_tr.shape[0], 1), dtype=np.float64)
    ones_va = np.ones((X_va.shape[0], 1), dtype=np.float64)
    A_tr = np.hstack([ones_tr, X_tr.astype(np.float64)])
    A_va = np.hstack([ones_va, X_va.astype(np.float64)])
    if sample_weight is not None:
        sw = np.sqrt(sample_weight.astype(np.float64))[:, None]
        A_w = A_tr * sw
        y_w = y_tr.astype(np.float64) * sw[:, 0]
    else:
        A_w = A_tr
        y_w = y_tr.astype(np.float64)
    reg = np.eye(A_tr.shape[1], dtype=np.float64) * alpha
    reg[0, 0] = 1e-4
    beta = np.linalg.solve(A_w.T @ A_w + reg, A_w.T @ y_w)
    return (A_va @ beta).astype(np.float32)


def make_lgb(params, n_est_scale: float = 1.0):
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=max(50, int(params["n_estimators"] * n_est_scale)),
        learning_rate=float(params["learning_rate"]),
        num_leaves=int(params["num_leaves"]),
        min_child_samples=int(params["min_child_samples"]),
        subsample=float(params["subsample"]),
        subsample_freq=1,
        colsample_bytree=float(params["colsample_bytree"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )


def fit_predict_components(tr_df, va_df, params):
    """Returns (pred_glob, pred_fam, dead_mask) for va_df."""
    tr_end = tr_df["date"].max()
    hist_cutoff = tr_end - pd.Timedelta(days=int(params["history_days"]))
    tr_sub = tr_df[tr_df["date"] >= hist_cutoff]
    if len(tr_sub) < 100:
        tr_sub = tr_df

    y_tr = tr_sub["y"].to_numpy(dtype=np.float32)
    sw = compute_sample_weights(tr_sub, float(params["decay_days"]))

    if HAS_LGB:
        m = make_lgb(params, n_est_scale=1.0)
        m.fit(
            tr_sub[FEATURE_COLS], y_tr,
            sample_weight=sw,
            categorical_feature=["store_nbr", "family_code", "city_code", "state_code", "type_code", "dow"],
        )
        pred_glob = m.predict(va_df[FEATURE_COLS])

        pred_fam = np.zeros(len(va_df), dtype=np.float64)
        fam_codes = va_df["family_code"].to_numpy()
        tr_fam_codes = tr_sub["family_code"].to_numpy()
        for fc in np.unique(fam_codes):
            tr_mask = tr_fam_codes == fc
            va_mask = fam_codes == fc
            if tr_mask.sum() < 50:
                pred_fam[va_mask] = pred_glob[va_mask]
                continue
            mf = make_lgb(params, n_est_scale=0.5)
            mf.fit(
                tr_sub.loc[tr_mask, FAM_FEATURE_COLS],
                y_tr[tr_mask],
                sample_weight=sw[tr_mask],
                categorical_feature=["store_nbr", "city_code", "state_code", "type_code", "dow"],
            )
            pred_fam[va_mask] = mf.predict(va_df.loc[va_mask, FAM_FEATURE_COLS])
    elif HAS_SKLEARN:
        m = HistGradientBoostingRegressor(
            max_iter=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_leaf_nodes=int(params["num_leaves"]),
            min_samples_leaf=int(params["min_child_samples"]),
            l2_regularization=float(params["reg_lambda"]),
            categorical_features=["store_nbr", "family_code", "city_code", "state_code", "type_code", "dow"],
            random_state=42,
        )
        m.fit(tr_sub[FEATURE_COLS], y_tr, sample_weight=sw)
        pred_glob = m.predict(va_df[FEATURE_COLS])
        pred_fam = pred_glob.copy()
    else:
        lin_cols = ["promo_log", "is_payday", "is_payday_after", "is_nat_holiday",
                    "is_reg_holiday", "is_loc_holiday", "y_dow_mean_s16", "y_dow_fresh",
                    "y_roll28_s16", "y_trend_s16"]
        pred_glob = fit_predict_np_ridge(
            tr_sub[lin_cols].fillna(0.0).to_numpy(dtype=np.float32),
            y_tr,
            va_df[lin_cols].fillna(0.0).to_numpy(dtype=np.float32),
            float(params["ridge_alpha"]),
            sample_weight=sw,
        )
        pred_fam = pred_glob.copy()

    dead_mask = get_dead_mask(tr_sub, va_df, window_days=21)
    return pred_glob, pred_fam, dead_mask


def solve_family_weights(pred_glob, pred_fam, y_true, fam_codes, dead_mask, prior_w: float, shrink: float):
    """Closed-form Ridge-shrunk optimal blend weight per family group."""
    weights = {}
    for fc in np.unique(fam_codes):
        mask = (fam_codes == fc) & (~dead_mask)
        if mask.sum() < 10:
            weights[int(fc)] = prior_w
            continue
        diff = pred_fam[mask] - pred_glob[mask]
        err = y_true[mask] - pred_glob[mask]
        denom = float(np.dot(diff, diff)) + shrink
        numer = float(np.dot(diff, err)) + shrink * prior_w
        w = numer / denom if denom > 1e-12 else prior_w
        weights[int(fc)] = float(np.clip(w, 0.0, 1.0))
    return weights


def apply_group_blend(pred_glob, pred_fam, fam_codes, dead_mask, fam_weights: dict, default_w: float):
    w_arr = np.array([fam_weights.get(int(fc), default_w) for fc in fam_codes], dtype=np.float64)
    pred = (1.0 - w_arr) * pred_glob + w_arr * pred_fam
    pred = np.where(dead_mask, 0.0, pred)
    return np.clip(pred, 0.0, None)


def evaluate_cv(train_full, max_train_date, params):
    """
    2-fold cross-fit evaluation (100% leak-free):
    - Fold 0: [T-16, T), uses family weights learned strictly on Fold 1
    - Fold 1: [T-32, T-16), uses family weights learned strictly on Fold 0
    Returns (cv_rmsle, avg_fam_weights)
    """
    folds_data = []
    for fold in range(2):
        val_end = max_train_date - pd.Timedelta(days=fold * 16)
        val_start = val_end - pd.Timedelta(days=15)
        tr_df = train_full[train_full["date"] < val_start]
        va_df = train_full[(train_full["date"] >= val_start) & (train_full["date"] <= val_end)]
        pg, pf, dm = fit_predict_components(tr_df, va_df, params)
        folds_data.append((
            pg, pf, dm,
            va_df["y"].to_numpy(dtype=np.float64),
            va_df["family_code"].to_numpy(),
        ))

    prior_w = float(params["family_weight"])
    shrink = float(params["group_shrink"])

    w_from_1 = solve_family_weights(folds_data[1][0], folds_data[1][1], folds_data[1][3],
                                    folds_data[1][4], folds_data[1][2], prior_w, shrink)
    w_from_0 = solve_family_weights(folds_data[0][0], folds_data[0][1], folds_data[0][3],
                                    folds_data[0][4], folds_data[0][2], prior_w, shrink)

    pred_0 = apply_group_blend(folds_data[0][0], folds_data[0][1], folds_data[0][4],
                               folds_data[0][2], w_from_1, prior_w)
    pred_1 = apply_group_blend(folds_data[1][0], folds_data[1][1], folds_data[1][4],
                               folds_data[1][2], w_from_0, prior_w)

    sq_err = float(np.sum((pred_0 - folds_data[0][3]) ** 2) + np.sum((pred_1 - folds_data[1][3]) ** 2))
    cnt = len(pred_0) + len(pred_1)
    cv_rmsle = float(np.sqrt(sq_err / max(1, cnt)))

    avg_weights = {}
    for fc in set(w_from_0.keys()) | set(w_from_1.keys()):
        avg_weights[str(fc)] = 0.5 * (w_from_0.get(fc, prior_w) + w_from_1.get(fc, prior_w))
    return cv_rmsle, avg_weights


def perturb_params(base: dict, rng: np.random.Generator, scale: float, single_param: str | None = None) -> dict:
    p = dict(base)
    keys = [single_param] if single_param else list(
        rng.choice(list(PARAM_BOUNDS.keys()), size=int(rng.integers(1, 4)), replace=False)
    )
    for k in keys:
        lo, hi, kind = PARAM_BOUNDS[k]
        z = float(rng.normal(0.0, scale))
        if kind == "log":
            span = np.log(hi) - np.log(lo)
            p[k] = float(p[k]) * float(np.exp(z * span * 0.22))
        elif kind == "int":
            span = hi - lo
            step = int(round(z * span * 0.18))
            if step == 0:
                step = 1 if z >= 0 else -1
            p[k] = int(p[k]) + step
        else:
            span = hi - lo
            p[k] = float(p[k]) + z * span * 0.18
    return clamp_params(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="store-sales-time-series-forecasting")
    parser.add_argument("--time", type=float, default=600.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--params", type=str, default="best_params_grouped_py.json")
    parser.add_argument("--out", type=str, default="submission_grouped_py.csv")
    parser.add_argument("--max-history-days", type=int, default=1350)
    args = parser.parse_args()

    df, max_train_date = load_and_prepare(Path(args.data), max_history_days=args.max_history_days)
    train_full = df[~df["is_test"]].copy()
    test_df = df[df["is_test"]].copy()

    # Initialized directly from your 0.389323 parameters
    best_params = clamp_params({
        "history_days": 1048,
        "decay_days": 600.0,
        "n_estimators": 700,
        "learning_rate": 0.06,
        "num_leaves": 100,
        "min_child_samples": 20,
        "subsample": 0.9,
        "colsample_bytree": 0.5407036759780526,
        "reg_alpha": 0.02,
        "reg_lambda": 0.5150463821755598,
        "family_weight": 0.15555838708578967,
        "group_shrink": 10.0,
        "ridge_alpha": 50.0,
    })

    if os.path.exists(args.params):
        with open(args.params, "r") as f:
            saved = json.load(f)
        for k, v in saved.get("params", {}).items():
            if k in PARAM_BOUNDS:
                best_params[k] = v
        best_params = clamp_params(best_params)
        best_rmsle, best_fam_weights = evaluate_cv(train_full, max_train_date, best_params)
        print(f"Restored {args.params} (saved={saved['best_rmsle']:.5f}, verified={best_rmsle:.5f})")
    else:
        best_rmsle, best_fam_weights = evaluate_cv(train_full, max_train_date, best_params)
        with open(args.params, "w") as f:
            json.dump({"best_rmsle": best_rmsle, "params": best_params, "fam_weights": best_fam_weights}, f, indent=2)
        print(f"Baseline 2-fold cross-fit RMSLE: {best_rmsle:.5f}")

    rng = np.random.default_rng(42)
    t_start = time.perf_counter()
    iters = 0
    no_improve = 0
    scale = 1.0
    param_keys = list(PARAM_BOUNDS.keys())

    while (time.perf_counter() - t_start) < args.time and no_improve < args.patience:
        if iters % 2 == 0:
            key = param_keys[(iters // 2) % len(param_keys)]
            cand = perturb_params(best_params, rng, scale=scale, single_param=key)
        else:
            cand = perturb_params(best_params, rng, scale=scale, single_param=None)

        score, cand_fw = evaluate_cv(train_full, max_train_date, cand)
        iters += 1

        if score < best_rmsle - 1e-6:
            best_rmsle = score
            best_params = cand
            best_fam_weights = cand_fw
            no_improve = 0
            scale = min(1.2, scale * 1.1)
            with open(args.params, "w") as f:
                json.dump({"best_rmsle": best_rmsle, "params": best_params, "fam_weights": best_fam_weights}, f, indent=2)
            elapsed = time.perf_counter() - t_start
            print(f"[{elapsed:5.1f}s | iter {iters:3d}] New best RMSLE: {best_rmsle:.6f}")
        else:
            no_improve += 1
            if no_improve % 4 == 0:
                scale = max(0.20, scale * 0.75)

    stop_reason = "patience reached" if no_improve >= args.patience else "time limit"
    print(f"Search finished ({iters} iterations, {stop_reason}). Best 2-fold RMSLE = {best_rmsle:.6f}")

    # Final single-seed fit on all training data using the cross-fit per-family weights
    pg_te, pf_te, dm_te = fit_predict_components(train_full, test_df, best_params)
    fw_int = {int(k): float(v) for k, v in best_fam_weights.items()}
    pred_log = apply_group_blend(
        pg_te, pf_te, test_df["family_code"].to_numpy(), dm_te, fw_int, float(best_params["family_weight"])
    )

    sub = pd.DataFrame({
        "id": test_df["id"].astype("int64"),
        "sales": np.expm1(pred_log),
    }).sort_values("id")
    sub.to_csv(args.out, index=False)
    print(f"Wrote {len(sub):,} predictions to {args.out}")


if __name__ == "__main__":
    main()