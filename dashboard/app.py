"""Step 3: Interpretable Clinical Risk-Stratification Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.run_pipeline import STRUCTURED_FEATURE_COLS, assign_risk_tier


@dataclass
class RiskDashboard:
    """Dashboard state and rendering helpers matching the PPT Class Diagram (Slide 13)."""

    risk_score: float = 0.0
    risk_tier: str = "LOW RISK"
    top_factors: list[dict[str, Any]] = field(default_factory=list)
    models_dir: Path = Path("models")

    def refresh_metrics(self) -> dict[str, Any]:
        """Load latest evaluation metrics from models/metrics.json."""
        metrics_file = self.models_dir / "metrics.json"
        if not metrics_file.exists():
            return {}
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    def load_patient_predictions(self) -> list[dict[str, Any]]:
        """Load patient-level predictions and SHAP drivers."""
        pred_file = self.models_dir / "patient_predictions.json"
        if not pred_file.exists():
            return []
        return json.loads(pred_file.read_text(encoding="utf-8"))

    def render_patient_card(self, patient: dict[str, Any]) -> None:
        """Render a single ICU stay risk card in Streamlit."""
        self.risk_score = float(patient["prob_multimodal"])
        self.risk_tier = str(patient["risk_tier"])
        self.top_factors = list(patient["top_shap_drivers"])

        tier_color = {
            "HIGH RISK": "#D92D20",
            "MEDIUM RISK": "#F79009",
            "LOW RISK": "#12B76A",
        }.get(self.risk_tier, "#475467")

        st.markdown(
            f"""
            <div style="border-left: 6px solid {tier_color}; padding: 14px 18px;
                        background: #F8FAFC; border-radius: 8px; margin-bottom: 12px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0; color:#0F172A;">ICU Stay #{patient['stay_id']}
                        <span style="font-size:14px; color:#64748B;">
                            (Subject {patient['subject_id']} · {patient['age']}y {patient['gender']} · {patient['last_careunit']})
                        </span>
                    </h3>
                    <span style="background:{tier_color}; color:white; padding:4px 12px;
                                 border-radius:999px; font-weight:700; font-size:13px;">
                        {self.risk_tier} · {self.risk_score * 100:.1f}%
                    </span>
                </div>
                <p style="margin:8px 0 0 0; color:#334155; font-size:14px;">
                    <b>ICU LOS:</b> {patient['icu_los_days']} days &nbsp;|&nbsp;
                    <b>Prior ICU Stays:</b> {patient['prior_icu_stays']} &nbsp;|&nbsp;
                    <b>Structured Baseline:</b> {patient['prob_structured']*100:.1f}% &nbsp;|&nbsp;
                    <b>Clinical NLP Only:</b> {patient['prob_nlp']*100:.1f}% &nbsp;|&nbsp;
                    <b>Observed 30d Readmission:</b> {'Yes' if patient['readmitted_30d'] == 1 else 'No'}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_shap_chart(drivers: list[dict[str, Any]], title: str) -> go.Figure:
    df_drv = pd.DataFrame(drivers)
    df_drv["color"] = df_drv["shap_value"].apply(lambda v: "#D92D20" if v > 0 else "#12B76A")
    fig = go.Figure(
        go.Bar(
            x=df_drv["shap_value"],
            y=df_drv["feature"],
            orientation="h",
            marker_color=df_drv["color"],
            text=df_drv["shap_value"].apply(lambda v: f"{v:+.4f}"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="SHAP Contribution to 30-Day Readmission Log-Odds",
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=20, r=40, t=40, b=30),
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="30-Day ICU Readmission Predictor (MIMIC-IV)",
        page_icon="🏥",
        layout="wide",
    )

    st.title("🏥 30-Day ICU Readmission Prediction on MIMIC-IV")
    st.caption(
        "Multimodal Clinical Risk Stratification: DuckDB SQL Cohorting + Clinical NLP (TF-IDF / Bio_ClinicalBERT) + Calibrated ML + SHAP"
    )

    dashboard = RiskDashboard()
    metrics_payload = dashboard.refresh_metrics()
    patients = dashboard.load_patient_predictions()

    if not metrics_payload or not patients:
        st.warning("Model artifacts not found. Run `python -m src.run_pipeline` first.")
        return

    metrics_dict = metrics_payload["metrics"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MIMIC-IV Adult ICU Stays", metrics_payload["cohort_size"])
    col2.metric("30-Day Readmissions", metrics_payload["readmitted_30d_positive"])
    col3.metric(
        "Multimodal AUROC",
        f"{metrics_dict['MultimodalFusion']['auroc']:.3f}",
        delta=f"{metrics_dict['MultimodalFusion']['auroc'] - metrics_dict['StructuredBaseline']['auroc']:+.3f} vs SQL Baseline",
    )
    col4.metric(
        "Multimodal Brier Score",
        f"{metrics_dict['MultimodalFusion']['brier_score']:.3f}",
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🩺 ICU Discharge Risk Monitor",
            "📊 Model Benchmark & Global SHAP",
            "🧪 Interactive Risk Simulator",
        ]
    )

    with tab1:
        f_col1, f_col2 = st.columns([1, 2])
        selected_tier = f_col1.multiselect(
            "Filter by Risk Tier",
            ["HIGH RISK", "MEDIUM RISK", "LOW RISK"],
            default=["HIGH RISK", "MEDIUM RISK", "LOW RISK"],
        )
        filtered = [p for p in patients if p["risk_tier"] in selected_tier]
        filtered.sort(key=lambda x: x["prob_multimodal"], reverse=True)

        if not filtered:
            st.info("No stays match the selected filter.")
        else:
            stay_options = {
                f"Stay #{p['stay_id']} — {p['risk_tier']} ({p['prob_multimodal']*100:.1f}%)": p
                for p in filtered
            }
            chosen_label = f_col2.selectbox("Select ICU Stay to Inspect", list(stay_options.keys()))
            patient = stay_options[chosen_label]

            dashboard.render_patient_card(patient)

            c_left, c_right = st.columns([1.15, 1])
            with c_left:
                st.plotly_chart(
                    _render_shap_chart(
                        patient["top_shap_drivers"],
                        f"Top SHAP Risk Drivers — Stay #{patient['stay_id']}",
                    ),
                    use_container_width=True,
                )
            with c_right:
                st.subheader("Discharge Summary & Extracted Risk Signals")
                st.info(patient["discharge_note"])
                if patient["risk_phrases"]:
                    st.markdown("**Flagged Clinical Note Phrases:**")
                    for phrase in patient["risk_phrases"]:
                        st.markdown(f"- 🔴 `{phrase}`")
                else:
                    st.success("No high-risk clinical phrases flagged in discharge narrative.")

                if patient["risk_tier"] == "HIGH RISK":
                    st.error(
                        "**Recommended Action:** Schedule 48-hour post-discharge transitional care call, "
                        "verify medication reconciliation, and review pending lab trends before ward transfer."
                    )
                elif patient["risk_tier"] == "MEDIUM RISK":
                    st.warning(
                        "**Recommended Action:** Arrange 7-day outpatient follow-up and repeat borderline labs."
                    )
                else:
                    st.success("**Recommended Action:** Standard discharge instructions and 14-day PCP follow-up.")

    with tab2:
        st.subheader("Comparative Benchmark: Structured Baseline vs Clinical NLP Only vs Multimodal Fusion")
        comp_rows = []
        for model_name, vals in metrics_dict.items():
            comp_rows.append(
                {
                    "Model": model_name,
                    "AUROC": vals["auroc"],
                    "AUPRC": vals["auprc"],
                    "Recall @ High Risk": vals["recall_at_high_risk"],
                    "Brier Score (Lower is Better)": vals["brier_score"],
                }
            )
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        melted = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_comp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="5-Fold Stratified Out-of-Fold Evaluation",
            color_discrete_sequence=["#64748B", "#0EA5E9", "#2563EB"],
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        shap_file = Path("models/shap_values.npy")
        feat_file = Path("models/feature_names.json")
        if shap_file.exists() and feat_file.exists():
            shap_vals = np.load(shap_file)
            feat_names = json.loads(feat_file.read_text(encoding="utf-8"))
            mean_abs = np.abs(shap_vals).mean(axis=0)
            top_k = np.argsort(mean_abs)[::-1][:12]
            global_df = pd.DataFrame(
                {
                    "Feature": [feat_names[i] for i in top_k],
                    "Mean |SHAP|": [float(mean_abs[i]) for i in top_k],
                }
            )
            fig_global = px.bar(
                global_df,
                x="Mean |SHAP|",
                y="Feature",
                orientation="h",
                title="Global Multimodal Feature Importance (Mean |SHAP|)",
                color_discrete_sequence=["#2563EB"],
            )
            fig_global.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_global, use_container_width=True)

    with tab3:
        st.subheader("Live Patient Discharge Risk Simulator")
        st.write("Adjust key physiological values and discharge note text to run live Multimodal Fusion scoring.")

        model_path = Path("models/MultimodalFusion.joblib")
        nlp_path = Path("models/nlp_processor.joblib")
        cohort_path = Path("data/processed/icu_cohort.parquet")

        if model_path.exists() and nlp_path.exists() and cohort_path.exists():
            cohort_df = pd.read_parquet(cohort_path)
            cohort_df["gender_male"] = (cohort_df["gender"].astype(str).str.upper() == "M").astype(float)
            medians = cohort_df[["gender_male"] + STRUCTURED_FEATURE_COLS].median(numeric_only=True).to_dict()

            s1, s2, s3, s4 = st.columns(4)
            age = s1.slider("Age", 18, 95, int(medians.get("age", 65)))
            icu_los = s2.slider("ICU LOS (days)", 0.2, 30.0, float(round(medians.get("icu_los_days", 2.5), 1)))
            prior_stays = s3.number_input("Prior ICU Stays", 0, 10, 0)
            lactate = s4.slider("Peak Lactate (mmol/L)", 0.5, 12.0, float(round(medians.get("lactate_max", 1.8), 1)))

            s5, s6, s7, s8 = st.columns(4)
            creatinine = s5.slider("Last Creatinine (mg/dL)", 0.4, 8.0, float(round(medians.get("creatinine_last", 1.1), 1)))
            hr_last = s6.slider("Last Heart Rate (bpm)", 40, 160, int(medians.get("hr_last", 84)))
            spo2_min = s7.slider("Min SpO2 (%)", 70, 100, int(medians.get("spo2_min", 92)))
            hgb_min = s8.slider("Min Hemoglobin (g/dL)", 5.0, 16.0, float(round(medians.get("hemoglobin_min", 10.5), 1)))

            note_text = st.text_area(
                "Clinical Discharge Summary",
                value=(
                    f"DISCHARGE SUMMARY: {age}-year-old patient after {icu_los:.1f} days in ICU. "
                    + ("Elevated peak lactate and borderline renal function. " if lactate >= 2.0 or creatinine >= 1.5 else "Hemodynamically stable with resolving acute illness. ")
                    + (f"History of {prior_stays} prior ICU admission(s). " if prior_stays > 0 else "")
                    + "Discharge plan: outpatient follow-up."
                ),
                height=110,
            )

            if st.button("Predict 30-Day Readmission Risk", type="primary"):
                row_vals = dict(medians)
                row_vals.update(
                    {
                        "age": float(age),
                        "icu_los_days": float(icu_los),
                        "prior_icu_stays": float(prior_stays),
                        "lactate_max": float(lactate),
                        "lactate_last": float(lactate),
                        "creatinine_last": float(creatinine),
                        "creatinine_max": float(creatinine),
                        "hr_last": float(hr_last),
                        "spo2_min": float(spo2_min),
                        "spo2_drop": float(100.0 - spo2_min),
                        "hemoglobin_min": float(hgb_min),
                        "aki_flag": float(creatinine >= 1.5),
                        "hyperlactatemia_flag": float(lactate >= 2.0),
                        "anemia_flag": float(hgb_min < 10.0),
                        "prolonged_icu_flag": float(icu_los >= 4.0),
                    }
                )
                struct_cols = ["gender_male"] + STRUCTURED_FEATURE_COLS
                X_s = np.array([[row_vals[c] for c in struct_cols]], dtype=float)
                nlp_proc = joblib.load(nlp_path)
                X_n = nlp_proc.transform([note_text])
                X_m = np.hstack([X_s, X_n])

                multi_mdl = joblib.load(model_path)
                prob = float(multi_mdl.predict_proba(X_m)[0])
                tier = assign_risk_tier(prob)
                st.metric("Predicted 30-Day Readmission Risk", f"{prob * 100:.1f}%", delta=tier)


if __name__ == "__main__":
    main()
