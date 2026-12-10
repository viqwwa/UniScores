import json
from pathlib import Path
from typing import Any
import pandas as pd
from data_preparation import (
    build_future_features,
    get_project_root,
    load_and_prepare_data,
    load_faculty_mapping,
)
from models import catboost_model, ridge_model

class ForecastFacade:
    def __init__(
        self,
        data_path: Path | None = None,
        specialties_path: Path | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self.project_root = get_project_root()
        self.data_path = data_path or (
            self.project_root / "data" / "processed" / "dataset_fulltime_budget.csv"
        )
        self.specialties_path = specialties_path or (
            self.project_root / "data" / "processed" / "specialties.csv"
        )
        self.output_dir = output_dir or (self.project_root / "data" / "processed")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.data, self.model_df, _, _ = load_and_prepare_data(data_path=self.data_path)
        print("Годы в датасете:", sorted(self.data["year"].unique()))
        print("Количество строк для обучения:", len(self.model_df))

        self.latest_year = int(self.model_df["year"].max())
        self.target_future_year, self.future_data = build_future_features(
            self.data, self.latest_year
        )

    def run_model(
        self,
        model_name: str,
        save: bool = True,
        **model_kwargs: Any,
    ) -> dict[str, Any]:
        key = model_name.strip().lower()

        if key in {"ridge", "linear", "ols"}:
            result = ridge_model.train_evaluate_and_predict(
                data=self.data,
                model_df=self.model_df,
                future_data=self.future_data,
                specialties_path=self.specialties_path,
                **model_kwargs,
            )
            suffix = "ridge"
        elif key in {"catboost", "cb"}:
            result = catboost_model.train_evaluate_and_predict(
                data=self.data,
                model_df=self.model_df,
                future_data=self.future_data,
                specialties_path=self.specialties_path,
                **model_kwargs,
            )
            suffix = "catboost"
        else:
            raise ValueError(
                f"Неизвестная модель '{model_name}'. Доступны: 'ridge', 'catboost'."
            )

        if save:
            self._save_outputs(result, suffix)

        return result

    def run_all(self, save: bool = True) -> dict[str, dict[str, Any]]:
        return {
            "ridge": self.run_model("ridge", save=save),
            "catboost": self.run_model("catboost", save=save),
        }

    def _save_outputs(self, result: dict[str, Any], suffix: str) -> None:
        validation_df = result["validation_df"]
        forecast_df = result["future_forecasts"]
        program_year_metrics_df = result.get("program_year_metrics_df")

        if program_year_metrics_df is not None and not program_year_metrics_df.empty:
            by_prog_year_csv = (
                self.output_dir / f"metrics_by_program_and_year_{suffix}.csv"
            )
            program_year_metrics_df.to_csv(
                by_prog_year_csv, index=False, encoding="utf-8-sig"
            )

        payload = {
            "target_forecast_year": self.target_future_year,
            "future_forecasts": self._build_site_forecasts(forecast_df, self.specialties_path),
        }

        json_path = self.output_dir / f"predictions_{suffix}.json"
        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=4)

        csv_path = self.output_dir / f"predictions_{suffix}.csv"
        forecast_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        print(f"\n[{result['model']}] Прогноз сформирован на {self.target_future_year} год:")
        print(f"  - JSON: {json_path}")
        print(f"  - CSV:  {csv_path}")

    def _build_site_forecasts(
        self,
        forecast_df: pd.DataFrame,
        specialties_path: Path,
    ) -> list[dict[str, Any]]:
        if forecast_df.empty:
            return []

        df = forecast_df.copy()
        df["program_id"] = df["program_id"].astype(str).str.strip()

        if Path(specialties_path).exists():
            spec_df = pd.read_csv(specialties_path, encoding="utf-8-sig")
            keep_cols = [
                c
                for c in ["program_id", "program_name", "specialty_code", "faculty"]
                if c in spec_df.columns
            ]
            if "program_id" in keep_cols:
                spec_df = spec_df[keep_cols].copy()
                spec_df["program_id"] = spec_df["program_id"].astype(str).str.strip()
                spec_df = spec_df.drop_duplicates(subset=["program_id"], keep="first")

                missing_cols = [
                    c for c in ["program_name", "specialty_code", "faculty"]
                    if c not in df.columns and c in spec_df.columns
                ]
                if missing_cols:
                    df = df.merge(spec_df[["program_id", *missing_cols]], on="program_id", how="left")

                for col in ["program_name", "specialty_code"]:
                    if col in spec_df.columns and col not in df.columns:
                        df = df.merge(spec_df[["program_id", col]], on="program_id", how="left")

        for col in ["program_name", "specialty_code", "faculty"]:
            if col not in df.columns:
                df[col] = None

        site_df = pd.DataFrame({
            "program_name": df["program_name"].fillna(""),
            "specialty_code": df["specialty_code"].fillna(""),
            "faculty": df["faculty"].fillna("unknown"),
            "predicted_passing_score": df["predicted_passing_score"].astype(int),
        })

        return site_df.to_dict(orient="records")