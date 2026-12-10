from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from data_preparation import get_project_root

NUMERIC_FEATURES = [
    "prev_passing_score",
    "prev_applications",
]
CAT_FEATURES = ["program_id", "faculty"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CAT_FEATURES

DEFAULT_PARAMS = {
    "depth": 4,
    "learning_rate": 0.03,
    "iterations": 500,
    "l2_leaf_reg": 1,
    "loss_function": "MAE",
    "eval_metric": "MAE",
    "random_seed": 42,
    "verbose": 0,
    "allow_writing_files": False,
}

def _prepare_catboost_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    for col in CAT_FEATURES:
        out[col] = (
            out[col]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace("", "unknown")
        )
    return out

def compute_program_year_metrics(
    validation_df: pd.DataFrame,
    specialties_path: Path | None = None,
) -> pd.DataFrame:
    columns = [
        "program_id",
        "specialty_code",
        "program_name",
        "year",
        "places",
        "actual_score",
        "predicted_score",
        "abs_error",
    ]
    if validation_df.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for (program_id, year), grp in validation_df.groupby(
        ["program_id", "year"], sort=True
    ):
        y_true = grp["actual_score"].to_numpy(dtype=float)
        y_pred = grp["predicted_score"].to_numpy(dtype=float)

        actual_val = round(float(np.mean(y_true)), 2)
        predicted_val = round(float(np.mean(y_pred)), 2)
        abs_error_val = round(abs(predicted_val - actual_val), 2)
        places_val = grp["places"].iloc[0] if "places" in grp.columns else np.nan

        rows.append({
            "program_id": str(program_id).strip(),
            "year": int(year),
            "places": places_val,
            "actual_score": actual_val,
            "predicted_score": predicted_val,
            "abs_error": abs_error_val,
        })

    df_out = pd.DataFrame(rows)

    spec_file = specialties_path or (
        get_project_root() / "data" / "processed" / "specialties.csv"
    )
    if Path(spec_file).exists():
        spec_df = pd.read_csv(spec_file, encoding="utf-8-sig")
        keep_cols = [
            c
            for c in ["program_id", "specialty_code", "program_name"]
            if c in spec_df.columns
        ]
        if "program_id" in keep_cols:
            spec_df = spec_df[keep_cols].copy()
            spec_df["program_id"] = spec_df["program_id"].astype(str).str.strip()
            spec_df = spec_df.drop_duplicates(subset=["program_id"], keep="first")
            df_out = df_out.merge(spec_df, on="program_id", how="left")

    for col in ["specialty_code", "program_name"]:
        if col not in df_out.columns:
            df_out[col] = np.nan

    df_out = df_out.sort_values(
        ["abs_error", "program_id", "year"], ascending=[False, True, True]
    ).reset_index(drop=True)

    ordered_cols = [c for c in columns if c in df_out.columns]
    extra_cols = [c for c in df_out.columns if c not in ordered_cols]
    return df_out[ordered_cols + extra_cols]

def train_evaluate_and_predict(
    model_df: pd.DataFrame,
    future_data: pd.DataFrame,
    params: dict | None = None,
    specialties_path: Path | None = None,
) -> dict:
    cb_params = {**DEFAULT_PARAMS, **(params or {})}
    X = _prepare_catboost_frame(model_df)
    y = model_df["passing_score"].astype(float).copy()

    unique_years = np.sort(model_df["year"].unique())
    n_splits = min(3, len(unique_years) - 1)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    mae_scores = []
    rmse_scores = []
    r2_scores = []
    validation_results = []

    print("\n--- Временная кросс-валидация по годам (CatBoost) ---")
    for fold, (train_idx, test_idx) in enumerate(tscv.split(unique_years), 1):
        train_years = unique_years[train_idx]
        test_years = unique_years[test_idx]

        train_mask = model_df["year"].isin(train_years)
        test_mask = model_df["year"].isin(test_years)

        model = CatBoostRegressor(**cb_params)
        model.fit(
            X.loc[train_mask],
            y.loc[train_mask],
            cat_features=CAT_FEATURES,
        )
        y_pred = model.predict(X.loc[test_mask])

        mae = mean_absolute_error(y.loc[test_mask], y_pred)
        rmse = float(np.sqrt(mean_squared_error(y.loc[test_mask], y_pred)))
        r2 = (
            r2_score(y.loc[test_mask], y_pred)
            if len(y.loc[test_mask]) > 1
            else np.nan
        )

        mae_scores.append(mae)
        rmse_scores.append(rmse)
        r2_scores.append(r2)

        fold_df = model_df.loc[
            test_mask, ["year", "program_id", "places"]
        ].copy()
        fold_df["fold"] = fold
        fold_df["actual_score"] = y.loc[test_mask].values
        fold_df["predicted_score"] = np.round(y_pred, 1)
        validation_results.append(fold_df)

        print(
            f"Фолд {fold} | "
            f"обучение: {train_years[0]}–{train_years[-1]} | "
            f"тест: {test_years[0]}–{test_years[-1]} | "
            f"MAE={mae:.2f} | "
            f"RMSE={rmse:.2f} | "
            f"R2={r2:.2f}"
        )

    final_model = CatBoostRegressor(**cb_params)
    final_model.fit(X, y, cat_features=CAT_FEATURES)

    X_future = _prepare_catboost_frame(future_data)
    forecast_df = future_data.copy()
    future_predictions = final_model.predict(X_future)
    forecast_df["predicted_passing_score"] = np.rint(future_predictions).astype(int)
    forecast_df = forecast_df.sort_values("program_id").reset_index(drop=True)

    validation_df = (
        pd.concat(validation_results, ignore_index=True)
        if validation_results
        else pd.DataFrame()
    )
    program_year_metrics_df = compute_program_year_metrics(
        validation_df, specialties_path=specialties_path
    )

    valid_r2 = [score for score in r2_scores if not np.isnan(score)]
    mean_mae = float(np.mean(mae_scores))
    mean_rmse = float(np.mean(rmse_scores))
    mean_r2 = float(np.mean(valid_r2)) if valid_r2 else None

    return {
        "model": "CatBoostRegressor",
        "params": {
            k: cb_params[k]
            for k in ("depth", "learning_rate", "iterations")
            if k in cb_params
        },
        "metrics": {
            "mae": round(mean_mae, 2),
            "rmse": round(mean_rmse, 2),
            "r2": round(mean_r2, 2) if mean_r2 is not None else None,
        },
        "future_forecasts": forecast_df,
        "validation_df": validation_df,
        "program_year_metrics_df": program_year_metrics_df,
    }