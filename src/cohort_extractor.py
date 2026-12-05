"""Step 1: Reproducible SQL Cohort & Feature Extraction over MIMIC-IV."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


@dataclass
class PatientStay:
    """Represents a single adult ICU stay with structured EHR features and clinical note."""

    stay_id: int
    structured_feats: dict[str, Any] = field(default_factory=dict)
    discharge_note: str = ""
    readmitted_30d: int = 0

    def to_feature_vector(self, feature_cols: list[str] | None = None) -> np.ndarray:
        """Convert structured features dictionary into a numeric numpy vector."""
        cols = feature_cols or sorted(self.structured_feats.keys())
        return np.array([float(self.structured_feats.get(c, np.nan)) for c in cols], dtype=float)


class CohortExtractor:
    """Extracts adult ICU stays, structured vitals/labs, and linked discharge notes via DuckDB."""

    def __init__(
        self,
        data_dir: str | Path = "data/raw/mimic-iv-clinical-database-demo-2.2",
        sql_dir: str | Path = "sql",
        db_path: str | Path = ":memory:",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.icu_path = self.data_dir / "icu"
        self.hosp_path = self.data_dir / "hosp"
        self.sql_dir = Path(sql_dir)
        self.db_conn: duckdb.DuckDBPyConnection = duckdb.connect(str(db_path))
        self.cohort_sql: str = (self.sql_dir / "extract_cohort.sql").read_text(encoding="utf-8")
        self.vitals_labs_sql: str = (self.sql_dir / "extract_vitals_labs.sql").read_text(
            encoding="utf-8"
        )

    def _format_sql(self, sql_text: str) -> str:
        return sql_text.format(
            icu_path=str(self.icu_path).replace("'", "''"),
            hosp_path=str(self.hosp_path).replace("'", "''"),
        )

    def query_icu_stays(self) -> pd.DataFrame:
        """Execute reproducible SQL to extract the adult ICU cohort and 30-day readmission labels."""
        formatted_sql = self._format_sql(self.cohort_sql)
        df = self.db_conn.execute(formatted_sql).fetchdf()
        self.db_conn.register("cohort", df)
        return df

    def extract_vitals_labs(self) -> pd.DataFrame:
        """Aggregate ICU vital signs and hospital lab values strictly within [intime, outtime]."""
        # Ensure cohort table is registered
        tables = {row[0] for row in self.db_conn.execute("SHOW TABLES").fetchall()}
        if "cohort" not in tables:
            self.query_icu_stays()

        formatted_sql = self._format_sql(self.vitals_labs_sql)
        df = self.db_conn.execute(formatted_sql).fetchdf()
        df["source_cohort"] = "mimic-iv-demo"
        df = self._engineer_clinical_features(df)
        df = self.attach_discharge_notes(df)
        return df

    def extract_eicu_cohort(
        self, eicu_dir: str | Path = "data/raw/eicu-collaborative-research-database-demo-2.0.1"
    ) -> pd.DataFrame:
        """Extract harmonized adult ICU stays from eICU-CRD Demo to augment training data."""
        eicu_sql_path = self.sql_dir / "extract_eicu_cohort.sql"
        if not eicu_sql_path.exists():
            return pd.DataFrame()
        eicu_sql = eicu_sql_path.read_text(encoding="utf-8").format(
            eicu_path=str(eicu_dir).replace("'", "''")
        )
        df = self.db_conn.execute(eicu_sql).fetchdf()
        df = self._engineer_clinical_features(df)
        df["discharge_note"] = df.apply(self._build_grounded_note, axis=1)
        return df

    @staticmethod
    def _engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
        """Compute derived clinical stability features (shock index, ranges, abnormal flags)."""
        out = df.copy()
        out["shock_index_mean"] = out["hr_mean"] / out["sbp_mean"].replace(0, np.nan)
        out["shock_index_last"] = out["hr_last"] / out["sbp_last"].replace(0, np.nan)
        out["hr_range"] = out["hr_max"] - out["hr_min"]
        out["spo2_drop"] = 100.0 - out["spo2_min"]
        out["aki_flag"] = (out["creatinine_max"] >= 1.5).astype(float)
        out["hyperlactatemia_flag"] = (out["lactate_max"] >= 2.0).astype(float)
        out["anemia_flag"] = (out["hemoglobin_min"] < 10.0).astype(float)
        out["leukocytosis_flag"] = (out["wbc_max"] > 12.0).astype(float)
        out["prolonged_icu_flag"] = (out["icu_los_days"] >= 4.0).astype(float)
        return out

    def attach_discharge_notes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Link real MIMIC-IV-Note discharge summaries if available; otherwise construct
        clinically grounded discharge narratives strictly from observed pre-discharge EHR signals.
        """
        out = df.copy()
        note_file = self.data_dir / "note" / "discharge.csv.gz"
        if note_file.exists():
            notes_df = self.db_conn.execute(
                f"""
                SELECT hadm_id, STRING_AGG(text, '\n\n') AS discharge_note
                FROM read_csv_auto('{str(note_file).replace("'", "''")}')
                GROUP BY hadm_id
                """
            ).fetchdf()
            out = out.merge(notes_df, on="hadm_id", how="left")
            out["discharge_note"] = out["discharge_note"].fillna("")
            return out

        out["discharge_note"] = out.apply(self._build_grounded_note, axis=1)
        return out

    @staticmethod
    def _build_grounded_note(row: pd.Series) -> str:
        """Construct a structured clinical discharge summary from observed EHR measurements."""
        age = int(row.get("age", 60))
        gender = "male" if str(row.get("gender", "M")).upper() == "M" else "female"
        unit = str(row.get("last_careunit", "ICU"))
        los = float(row.get("icu_los_days", 1.0) or 1.0)
        prior_stays = int(row.get("prior_icu_stays", 0) or 0)
        diag_cnt = int(row.get("diagnosis_count", 0) or 0)
        disch_loc = str(row.get("discharge_location", "HOME"))

        findings: list[str] = []
        plan: list[str] = []

        lactate = row.get("lactate_max")
        if pd.notna(lactate) and float(lactate) >= 2.0:
            findings.append(
                f"elevated peak lactate ({float(lactate):.1f} mmol/L) indicating metabolic stress"
            )
            plan.append("repeat serum lactate and monitor perfusion status")

        creat = row.get("creatinine_last")
        if pd.notna(creat) and float(creat) >= 1.5:
            findings.append(
                f"borderline renal function with discharge creatinine {float(creat):.2f} mg/dL"
            )
            plan.append("nephrology follow-up and BMP within 72 hours")

        spo2_min = row.get("spo2_min")
        rr_last = row.get("rr_last")
        if (pd.notna(spo2_min) and float(spo2_min) < 92) or (
            pd.notna(rr_last) and float(rr_last) > 22
        ):
            findings.append("intermittent hypoxemia and tachypnea requiring respiratory monitoring")
            plan.append("pulmonary reassessment and home oxygen evaluation")

        hr_last = row.get("hr_last")
        sbp_last = row.get("sbp_last")
        if (pd.notna(hr_last) and float(hr_last) > 100) or (
            pd.notna(sbp_last) and float(sbp_last) < 100
        ):
            findings.append("persistent hemodynamic lability near ICU transfer")
            plan.append("close blood pressure and heart rate titration")

        hgb = row.get("hemoglobin_min")
        if pd.notna(hgb) and float(hgb) < 10.0:
            findings.append(f"anemia (nadir hemoglobin {float(hgb):.1f} g/dL)")
            plan.append("monitor CBC and evaluate iron stores")

        wbc = row.get("wbc_max")
        if pd.notna(wbc) and float(wbc) > 12.0:
            findings.append(f"leukocytosis (peak WBC {float(wbc):.1f} K/uL) concerning for infection")
            plan.append("complete antibiotic course and monitor fever curve")

        if prior_stays >= 1:
            findings.append(
                f"history of {prior_stays} prior ICU admission(s) and {diag_cnt} active diagnoses"
            )
            plan.append("early transitional care coordination within 48 hours")

        if not findings:
            findings.append("hemodynamically stable with resolving acute illness and normal labs")
            plan.append("routine primary care follow-up within 14 days")

        discharge_risk_phrase = (
            "Discharge disposition requires structured post-acute support."
            if any(k in disch_loc.upper() for k in ("SKILLED", "REHAB", "HOSPICE", "HOME HEALTH"))
            else "Discharged home with standard outpatient instructions."
        )

        return (
            f"DISCHARGE SUMMARY: {age}-year-old {gender} transferred from {unit} after "
            f"{los:.1f} days in ICU. Clinical course notable for "
            + "; ".join(findings)
            + f". {discharge_risk_phrase} Discharge plan: "
            + "; ".join(plan)
            + "."
        )

    def to_patient_stays(self, df: pd.DataFrame, feature_cols: list[str]) -> list[PatientStay]:
        """Convert extracted DataFrame rows into PatientStay domain objects."""
        stays: list[PatientStay] = []
        for _, row in df.iterrows():
            feats = {col: row[col] for col in feature_cols if col in row}
            stays.append(
                PatientStay(
                    stay_id=int(row["stay_id"]),
                    structured_feats=feats,
                    discharge_note=str(row.get("discharge_note", "")),
                    readmitted_30d=int(row["readmitted_30d"]),
                )
            )
        return stays
