from pathlib import Path
import numpy as np
import pandas as pd

def get_project_root() -> Path:
    current = Path(__file__).resolve()
    for parent in [current.parent, *current.parents]:
        if (parent / "data").exists():
            return parent
    return current.parents[1]

def load_faculty_mapping(project_root: Path | None = None) -> pd.DataFrame:
    root = project_root or get_project_root()
    specialties_path = root / "data" / "processed" / "specialties.csv"

    specialties_df = pd.read_csv(specialties_path, encoding="utf-8-sig")
    faculty_df = specialties_df[["program_id", "faculty"]].copy()
    faculty_df["program_id"] = faculty_df["program_id"].astype(str).str.strip()
    faculty_df["faculty"] = (
        faculty_df["faculty"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .replace("", "unknown")
    )
    return faculty_df.drop_duplicates(subset=["program_id"], keep="first")

def _last_non_null_before_year(
    prog_hist: pd.DataFrame, col: str, target_year: int, strict_prev_year: bool = False
) -> float:
    if strict_prev_year:
        year_cond = prog_hist["year"] == (target_year - 1)
    else:
        year_cond = prog_hist["year"] < target_year

    sub = prog_hist[year_cond & prog_hist[col].notna()]
    if sub.empty:
        return np.nan
    return float(sub.iloc[-1][col])

def _build_lag_features(
    history_df: pd.DataFrame, target_pairs_df: pd.DataFrame
) -> pd.DataFrame:
    hist_sorted = history_df.sort_values(["program_id", "year"]).copy()
    hist_by_prog = {
        pid: grp for pid, grp in hist_sorted.groupby("program_id", sort=False)
    }

    last_places, last_applications, last_passing_score = [], [], []
    prev_applications, prev_passing_score = [], []

    for row in target_pairs_df.itertuples(index=False):
        prog_hist = hist_by_prog.get(row.program_id)
        if prog_hist is None or prog_hist.empty:
            last_places.append(np.nan)
            last_applications.append(np.nan)
            last_passing_score.append(np.nan)
            prev_applications.append(np.nan)
            prev_passing_score.append(np.nan)
            continue

        t_year = int(row.year)
        last_places.append(
            _last_non_null_before_year(prog_hist, "places", t_year, strict_prev_year=False)
        )
        last_applications.append(
            _last_non_null_before_year(
                prog_hist, "applications", t_year, strict_prev_year=False
            )
        )
        last_passing_score.append(
            _last_non_null_before_year(
                prog_hist, "passing_score", t_year, strict_prev_year=False
            )
        )
        prev_applications.append(
            _last_non_null_before_year(
                prog_hist, "applications", t_year, strict_prev_year=True
            )
        )
        prev_passing_score.append(
            _last_non_null_before_year(
                prog_hist, "passing_score", t_year, strict_prev_year=True
            )
        )

    out = target_pairs_df.copy()
    out["last_places"] = last_places
    out["last_applications"] = last_applications
    out["last_passing_score"] = last_passing_score
    out["prev_applications"] = prev_applications
    out["prev_passing_score"] = prev_passing_score
    return out

def load_and_prepare_data(
    data_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    project_root = get_project_root()
    source_path = data_path or (
        project_root / "data" / "processed" / "dataset_fulltime_budget.csv"
    )

    df = pd.read_csv(source_path, encoding="utf-8-sig")
    required_columns = [
        "year",
        "program_id",
        "places",
        "applications",
        "passing_score",
    ]
    df = df[required_columns].copy()

    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
    df["program_id"] = df["program_id"].astype(str).str.strip()

    for col in ["places", "applications", "passing_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["program_id", "year"]).reset_index(drop=True)

    lags_df = _build_lag_features(
        history_df=df,
        target_pairs_df=df[["program_id", "year"]],
    )

    data = df.copy()
    lag_cols = [
        "last_places",
        "last_applications",
        "last_passing_score",
        "prev_applications",
        "prev_passing_score",
    ]
    for col in lag_cols:
        data[col] = lags_df[col].values

    faculty_df = load_faculty_mapping(project_root)
    data = data.merge(faculty_df, on="program_id", how="left")
    data["faculty"] = (
        data["faculty"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    )

    model_df = (
        data.dropna(subset=["passing_score"])
        .sort_values(["year", "program_id"])
        .reset_index(drop=True)
    )

    all_feature_cols = sorted(set(lag_cols + ["program_id", "faculty"]))
    X = model_df[all_feature_cols].copy()
    y = model_df["passing_score"].copy()

    return data, model_df, X, y

def build_future_features(
    data: pd.DataFrame,
    latest_year: int,
    require_non_null_cols: tuple[str, ...] = ("passing_score",),
) -> tuple[int, pd.DataFrame]:
    target_future_year = int(latest_year) + 1
    history_up_to_latest = data[data["year"] <= int(latest_year)].copy()

    latest_rows = history_up_to_latest[
        history_up_to_latest["year"] == int(latest_year)
    ].copy()
    latest_rows["program_id"] = latest_rows["program_id"].astype(str).str.strip()

    if require_non_null_cols:
        valid_cols = [c for c in require_non_null_cols if c in latest_rows.columns]
        if valid_cols:
            latest_rows = latest_rows.dropna(subset=valid_cols)

    active_program_ids = sorted(latest_rows["program_id"].unique())
    output_columns = [
        "year",
        "program_id",
        "faculty",
        "last_places",
        "last_applications",
        "last_passing_score",
        "prev_applications",
        "prev_passing_score",
    ]

    if not active_program_ids:
        return target_future_year, pd.DataFrame(columns=output_columns)

    target_pairs = pd.DataFrame({
        "program_id": active_program_ids,
        "year": target_future_year,
    })

    lags_future = _build_lag_features(
        history_df=history_up_to_latest,
        target_pairs_df=target_pairs,
    )

    future_data = pd.DataFrame({
        "year": target_future_year,
        "program_id": lags_future["program_id"].astype(str).values,
        "last_places": lags_future["last_places"].values,
        "last_applications": lags_future["last_applications"].values,
        "last_passing_score": lags_future["last_passing_score"].values,
        "prev_applications": lags_future["prev_applications"].values,
        "prev_passing_score": lags_future["prev_passing_score"].values,
    })

    faculty_df = load_faculty_mapping()
    future_data = future_data.merge(faculty_df, on="program_id", how="left")
    future_data["faculty"] = (
        future_data["faculty"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .replace("", "unknown")
    )
    future_data = (
        future_data[output_columns]
        .sort_values("program_id")
        .reset_index(drop=True)
    )

    return target_future_year, future_data