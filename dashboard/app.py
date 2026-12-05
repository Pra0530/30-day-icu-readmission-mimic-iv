"""Step 3: Interpretable Clinical Risk-Stratification Dashboard (Streamlit + Plotly).

Enhanced with:
- "All Sections Open" mode so all 3 clinical views are visible at once.
- Interactive hover tooltips on every metric, badge, model name, SHAP bar, and flagged clinical phrase.
"""

from __future__ import annotations

import html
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

TERM_EXPLANATIONS: dict[str, str] = {
    "AUROC": "Area Under ROC Curve (0.5 = random, 1.0 = perfect): measures how well the model separates patients who return within 30 days from those who do not.",
    "AUPRC": "Area Under Precision-Recall Curve: measures accuracy at catching rare 30-day readmissions without flooding clinicians with false alarms.",
    "Recall @ High Risk": "Sensitivity in the top risk tier: percentage of true 30-day readmissions caught early by the alert.",
    "Brier Score": "Calibration error (0.0 = perfect): measures how closely predicted % probabilities match real-world readmission rates.",
    "StructuredBaseline": "XGBoost model trained ONLY on numbers from SQL EHR tables (vitals, labs, demographics, length of stay).",
    "ClinicalNLPOnly": "Logistic Regression model trained ONLY on Bio_ClinicalBERT + TF-IDF embeddings from discharge text notes.",
    "MultimodalFusion": "Best calibrated ensemble (LightGBM + Logistic Regression) combining SQL numbers + Bio_ClinicalBERT/TF-IDF text.",
    "HIGH RISK": "30%+ predicted chance of 30-day ICU/hospital readmission. Requires 48-hour transitional care call & lab review.",
    "MEDIUM RISK": "15%–29% predicted chance of readmission. Arrange 7-day outpatient follow-up and repeat borderline labs.",
    "LOW RISK": "Below 15% predicted chance of readmission. Safe for standard discharge and 14-day primary care follow-up.",
    "SHAP": "SHapley Additive exPlanations: shows exactly how much each lab, vital sign, or note signal pushed this patient's risk UP (red) or DOWN (green).",
    "lactate_max": "Peak blood lactate (mmol/L): elevated lactate (>=2.0) signals tissue hypoperfusion or unresolved metabolic stress.",
    "lactate_last": "Final lactate before ICU discharge: high values indicate incomplete recovery.",
    "creatinine_max": "Peak serum creatinine (mg/dL): elevated levels indicate Acute Kidney Injury (AKI) or renal stress.",
    "creatinine_last": "Discharge creatinine (mg/dL): persistent elevation raises readmission risk.",
    "prior_icu_stays": "Number of previous ICU admissions: repeat ICU visits strongly predict future readmission.",
    "icu_los_days": "ICU Length of Stay in days: prolonged ICU stays reflect higher illness severity and deconditioning.",
    "spo2_min": "Lowest blood oxygen saturation (%): drops below 92% indicate respiratory instability.",
    "shock_index_mean": "Heart Rate / Systolic BP: values > 0.9 suggest hemodynamic instability.",
    "hemoglobin_min": "Lowest hemoglobin (g/dL): < 10.0 indicates anemia requiring post-discharge monitoring.",
    "age": "Patient age in years: older adults carry higher post-ICU vulnerability.",
    "diagnosis_count": "Number of distinct ICD diagnoses: reflects overall comorbidity burden.",
}


def explain_feature(name: str) -> str:
    """Return a plain-English clinical explanation for any feature or NLP component."""
    if name in TERM_EXPLANATIONS:
        return TERM_EXPLANATIONS[name]
    if name.startswith("nlp_clinicalbert_svd_"):
        return "Bio_ClinicalBERT semantic text embedding: captures clinical risk patterns in the discharge summary narrative."
    if name.startswith("nlp_tfidf_svd_"):
        return "Clinical TF-IDF keyword pattern: captures high-signal medical phrases (e.g. lactate, renal, prior ICU) in the note."
    return f"Clinical EHR feature '{name}' extracted from MIMIC-IV SQL tables."


def _hover_badge(label: str, tooltip: str, bg: str = "#EFF6FF", fg: str = "#1E40AF") -> str:
    safe_tip = html.escape(tooltip, quote=True)
    safe_lbl = html.escape(label)
    return (
        f'<span class="hover-term" data-tip="{safe_tip}" '
        f'style="background:{bg}; color:{fg}; padding:3px 10px; border-radius:999px; '
        f'font-weight:600; font-size:12px; cursor:help; display:inline-block; margin:2px 4px 2px 0;">'
        f'{safe_lbl} ⓘ</span>'
    )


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
        """Render a single ICU stay risk card with interactive hover tooltips."""
        self.risk_score = float(patient["prob_multimodal"])
        self.risk_tier = str(patient["risk_tier"])
        self.top_factors = list(patient["top_shap_drivers"])

        tier_color = {
            "HIGH RISK": "#D92D20",
            "MEDIUM RISK": "#F79009",
            "LOW RISK": "#12B76A",
        }.get(self.risk_tier, "#475467")

        tier_tip = html.escape(TERM_EXPLANATIONS.get(self.risk_tier, ""), quote=True)
        struct_tip = html.escape(TERM_EXPLANATIONS["StructuredBaseline"], quote=True)
        nlp_tip = html.escape(TERM_EXPLANATIONS["ClinicalNLPOnly"], quote=True)

        st.markdown(
            f"""
            <div style="border-left: 6px solid {tier_color}; padding: 16px 20px;
                        background: linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 100%);
                        border: 1px solid #E2E8F0; border-left-width: 6px;
                        border-radius: 10px; margin-bottom: 14px;
                        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <h3 style="margin:0; color:#0F172A;">ICU Stay #{patient['stay_id']}
                        <span style="font-size:14px; color:#64748B; font-weight:500;">
                            (Subject {patient['subject_id']} · {patient['age']}y {patient['gender']} · {patient['last_careunit']})
                        </span>
                    </h3>
                    <span class="hover-term" data-tip="{tier_tip}"
                          style="background:{tier_color}; color:white; padding:5px 14px;
                                 border-radius:999px; font-weight:700; font-size:13px; cursor:help;">
                        {self.risk_tier} · {self.risk_score * 100:.1f}% ⓘ
                    </span>
                </div>
                <p style="margin:10px 0 0 0; color:#334155; font-size:14px; line-height:1.6;">
                    <span class="hover-term" data-tip="{html.escape(TERM_EXPLANATIONS['icu_los_days'], quote=True)}" style="cursor:help; border-bottom:1px dotted #94A3B8;">
                        <b>ICU LOS:</b> {patient['icu_los_days']} days
                    </span> &nbsp;|&nbsp;
                    <span class="hover-term" data-tip="{html.escape(TERM_EXPLANATIONS['prior_icu_stays'], quote=True)}" style="cursor:help; border-bottom:1px dotted #94A3B8;">
                        <b>Prior ICU Stays:</b> {patient['prior_icu_stays']}
                    </span> &nbsp;|&nbsp;
                    <span class="hover-term" data-tip="{struct_tip}" style="cursor:help; border-bottom:1px dotted #94A3B8;">
                        <b>Structured Baseline:</b> {patient['prob_structured']*100:.1f}%
                    </span> &nbsp;|&nbsp;
                    <span class="hover-term" data-tip="{nlp_tip}" style="cursor:help; border-bottom:1px dotted #94A3B8;">
                        <b>Clinical NLP Only:</b> {patient['prob_nlp']*100:.1f}%
                    </span> &nbsp;|&nbsp;
                    <b>Observed 30d Readmission:</b> {'Yes' if patient['readmitted_30d'] == 1 else 'No'}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _inject_hover_styles() -> None:
    st.markdown(
        """
        <style>
        .hover-term {
            position: relative;
        }
        .hover-term:hover::after {
            content: attr(data-tip);
            position: absolute;
            bottom: 125%;
            left: 50%;
            transform: translateX(-50%);
            background: #0F172A;
            color: #F8FAFC;
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 400;
            line-height: 1.4;
            width: 280px;
            white-space: normal;
            z-index: 9999;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.25);
            pointer-events: none;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_shap_chart(drivers: list[dict[str, Any]], title: str) -> go.Figure:
    df_drv = pd.DataFrame(drivers)
    df_drv["color"] = df_drv["shap_value"].apply(lambda v: "#D92D20" if v > 0 else "#12B76A")
    df_drv["meaning"] = df_drv["feature"].apply(explain_feature)
    fig = go.Figure(
        go.Bar(
            x=df_drv["shap_value"],
            y=df_drv["feature"],
            orientation="h",
            marker_color=df_drv["color"],
            text=df_drv["shap_value"].apply(lambda v: f"{v:+.4f}"),
            textposition="outside",
            customdata=np.stack([df_drv["direction"], df_drv["meaning"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Impact: <b>%{x:+.4f}</b> (%{customdata[0]})<br>"
                "<i>%{customdata[1]}</i><extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="SHAP Contribution (Red = Increases Risk, Green = Decreases Risk)",
        yaxis=dict(autorange="reversed"),
        height=340,
        margin=dict(l=20, r=40, t=44, b=30),
    )
    return fig


def _render_monitor_section(dashboard: RiskDashboard, patients: list[dict[str, Any]]) -> None:
    st.header("🩺 1. ICU Discharge Risk Monitor")
    st.caption("Hover over any Risk Badge, metric, SHAP bar, or highlighted phrase to see why it matters.")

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
        return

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
                f"Top SHAP Risk Drivers — Stay #{patient['stay_id']} (Hover bars for explanation)",
            ),
            use_container_width=True,
        )
    with c_right:
        st.subheader("Discharge Summary & Highlighted Risk Signals")
        note_html = html.escape(patient["discharge_note"])
        for phrase in patient.get("risk_phrases", []):
            safe_p = html.escape(phrase)
            tip = html.escape(
                f"Flagged Risk Signal: '{phrase}' indicates unresolved clinical instability or post-discharge support needs.",
                quote=True,
            )
            badge = (
                f'<span class="hover-term" data-tip="{tip}" '
                f'style="background:#FEE4E2; color:#B42318; padding:1px 6px; border-radius:4px; '
                f'font-weight:600; cursor:help; border-bottom:1px dashed #D92D20;">{safe_p}</span>'
            )
            note_html = note_html.replace(safe_p, badge)

        st.markdown(
            f'<div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; '
            f'padding:14px; line-height:1.65; color:#1E293B; font-size:14px;">{note_html}</div>',
            unsafe_allow_html=True,
        )

        if patient["risk_phrases"]:
            st.markdown("**Flagged Phrases (Hover to inspect):**")
            pills = " ".join(
                _hover_badge(
                    p,
                    f"Clinical NLP detected '{p}' in the discharge narrative, contributing to readmission risk.",
                    bg="#FEF3F2",
                    fg="#B42318",
                )
                for p in patient["risk_phrases"]
            )
            st.markdown(pills, unsafe_allow_html=True)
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


def _render_benchmark_section(metrics_dict: dict[str, Any]) -> None:
    st.header("📊 2. Model Benchmark & Global SHAP")
    st.caption("Hover over any model badge, metric pill, or chart bar for a plain-English explanation.")

    badges_html = " ".join(
        [
            _hover_badge("StructuredBaseline", TERM_EXPLANATIONS["StructuredBaseline"], "#F1F5F9", "#334155"),
            _hover_badge("ClinicalNLPOnly", TERM_EXPLANATIONS["ClinicalNLPOnly"], "#E0F2FE", "#0369A1"),
            _hover_badge("MultimodalFusion (Best)", TERM_EXPLANATIONS["MultimodalFusion"], "#DBEAFE", "#1D4ED8"),
            _hover_badge("AUROC", TERM_EXPLANATIONS["AUROC"], "#F0FDF4", "#15803D"),
            _hover_badge("AUPRC", TERM_EXPLANATIONS["AUPRC"], "#F0FDF4", "#15803D"),
            _hover_badge("Recall @ High Risk", TERM_EXPLANATIONS["Recall @ High Risk"], "#F0FDF4", "#15803D"),
            _hover_badge("Brier Score", TERM_EXPLANATIONS["Brier Score"], "#FEF3C7", "#B45309"),
        ]
    )
    st.markdown(badges_html, unsafe_allow_html=True)

    comp_rows = []
    for model_name, vals in metrics_dict.items():
        comp_rows.append(
            {
                "Model": model_name,
                "AUROC": vals["auroc"],
                "AUPRC": vals["auprc"],
                "Recall @ High Risk": vals["recall_at_high_risk"],
                "Brier Score": vals["brier_score"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    melted = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    melted["ModelMeaning"] = melted["Model"].map(lambda m: TERM_EXPLANATIONS.get(m, ""))
    melted["MetricMeaning"] = melted["Metric"].map(lambda m: TERM_EXPLANATIONS.get(m, ""))

    fig_comp = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="5-Fold Out-of-Fold MIMIC-IV Evaluation (Hover bars for details)",
        color_discrete_sequence=["#64748B", "#0EA5E9", "#2563EB"],
        custom_data=["ModelMeaning", "MetricMeaning"],
    )
    fig_comp.update_traces(
        hovertemplate=(
            "<b>%{fullData.name}</b> — %{x}: <b>%{y:.4f}</b><br>"
            "<i>Model: %{customdata[0]}</i><br>"
            "<i>Metric: %{customdata[1]}</i><extra></extra>"
        )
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
                "Meaning": [explain_feature(feat_names[i]) for i in top_k],
            }
        )
        fig_global = px.bar(
            global_df,
            x="Mean |SHAP|",
            y="Feature",
            orientation="h",
            title="Global Multimodal Feature Importance (Hover any feature for clinical meaning)",
            color_discrete_sequence=["#2563EB"],
            custom_data=["Meaning"],
        )
        fig_global.update_traces(
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: <b>%{x:.4f}</b><br><i>%{customdata[0]}</i><extra></extra>"
        )
        fig_global.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_global, use_container_width=True)


def _render_simulator_section() -> None:
    st.header("🧪 3. Interactive Patient Risk Simulator")
    st.write("Adjust patient vitals, labs, and discharge note text to run live **MultimodalFusion** scoring.")

    model_path = Path("models/MultimodalFusion.joblib")
    nlp_path = Path("models/nlp_processor.joblib")
    cohort_path = Path("data/processed/icu_cohort.parquet")

    if not (model_path.exists() and nlp_path.exists() and cohort_path.exists()):
        st.warning("Run `python -m src.run_pipeline` first to enable live simulation.")
        return

    cohort_df = pd.read_parquet(cohort_path)
    cohort_df["gender_male"] = (cohort_df["gender"].astype(str).str.upper() == "M").astype(float)
    medians = cohort_df[["gender_male"] + STRUCTURED_FEATURE_COLS].median(numeric_only=True).to_dict()

    s1, s2, s3, s4 = st.columns(4)
    age = s1.slider("Age", 18, 95, int(medians.get("age", 65)), help=TERM_EXPLANATIONS["age"])
    icu_los = s2.slider("ICU LOS (days)", 0.2, 30.0, float(round(medians.get("icu_los_days", 2.5), 1)), help=TERM_EXPLANATIONS["icu_los_days"])
    prior_stays = s3.number_input("Prior ICU Stays", 0, 10, 0, help=TERM_EXPLANATIONS["prior_icu_stays"])
    lactate = s4.slider("Peak Lactate (mmol/L)", 0.5, 12.0, float(round(medians.get("lactate_max", 1.8), 1)), help=TERM_EXPLANATIONS["lactate_max"])

    s5, s6, s7, s8 = st.columns(4)
    creatinine = s5.slider("Last Creatinine (mg/dL)", 0.4, 8.0, float(round(medians.get("creatinine_last", 1.1), 1)), help=TERM_EXPLANATIONS["creatinine_last"])
    hr_last = s6.slider("Last Heart Rate (bpm)", 40, 160, int(medians.get("hr_last", 84)), help="Heart rate at ICU discharge.")
    spo2_min = s7.slider("Min SpO2 (%)", 70, 100, int(medians.get("spo2_min", 92)), help=TERM_EXPLANATIONS["spo2_min"])
    hgb_min = s8.slider("Min Hemoglobin (g/dL)", 5.0, 16.0, float(round(medians.get("hemoglobin_min", 10.5), 1)), help=TERM_EXPLANATIONS["hemoglobin_min"])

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


def main() -> None:
    st.set_page_config(
        page_title="30-Day ICU Readmission Predictor (MIMIC-IV)",
        page_icon="🏥",
        layout="wide",
    )
    _inject_hover_styles()

    st.title("🏥 30-Day ICU Readmission Prediction on MIMIC-IV")
    st.caption(
        "Interactive Multimodal Clinical Workspace — Hover over any term, badge, or chart bar to see its clinical importance."
    )

    dashboard = RiskDashboard()
    metrics_payload = dashboard.refresh_metrics()
    patients = dashboard.load_patient_predictions()

    if not metrics_payload or not patients:
        st.warning("Model artifacts not found. Run `python -m src.run_pipeline` first.")
        return

    metrics_dict = metrics_payload["metrics"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MIMIC-IV Evaluation Stays", metrics_payload["cohort_size"], help="Adult ICU stays from MIMIC-IV Demo v2.2.")
    col2.metric(
        "Augmented Training Stays",
        metrics_payload.get("augmented_training_stays", 0) + metrics_payload["cohort_size"],
        help="Combined MIMIC-IV + eICU-CRD Demo ICU stays used for training.",
    )
    col3.metric(
        "Multimodal AUROC",
        f"{metrics_dict['MultimodalFusion']['auroc']:.3f}",
        delta=f"{metrics_dict['MultimodalFusion']['auroc'] - metrics_dict['StructuredBaseline']['auroc']:+.3f} vs SQL Baseline",
        help=TERM_EXPLANATIONS["AUROC"],
    )
    col4.metric(
        "Multimodal Brier Score",
        f"{metrics_dict['MultimodalFusion']['brier_score']:.3f}",
        help=TERM_EXPLANATIONS["Brier Score"],
    )

    with st.expander("📖 Quick Plain-English Glossary (Click or Hover Terms Above)", expanded=False):
        g_cols = st.columns(2)
        items = list(TERM_EXPLANATIONS.items())
        for idx, (term, desc) in enumerate(items):
            g_cols[idx % 2].markdown(f"- **{term}:** {desc}")

    view_mode = st.radio(
        "Workspace Layout",
        ["All Sections Open (Full View)", "Tabbed View"],
        horizontal=True,
    )

    if view_mode == "All Sections Open (Full View)":
        _render_monitor_section(dashboard, patients)
        st.divider()
        _render_benchmark_section(metrics_dict)
        st.divider()
        _render_simulator_section()
    else:
        tab1, tab2, tab3 = st.tabs(
            [
                "🩺 ICU Discharge Risk Monitor",
                "📊 Model Benchmark & Global SHAP",
                "🧪 Interactive Risk Simulator",
            ]
        )
        with tab1:
            _render_monitor_section(dashboard, patients)
        with tab2:
            _render_benchmark_section(metrics_dict)
        with tab3:
            _render_simulator_section()


if __name__ == "__main__":
    main()
