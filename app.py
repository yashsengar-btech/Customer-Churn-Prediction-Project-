"""Streamlit application for Customer Churn Prediction & Retention Analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_prep import FEATURE_COLUMNS
from src.predict import load_artifacts, predict_batch, predict_single

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

MODEL_PATH = Path("models/churn_pipeline.joblib")
META_PATH = Path("models/metadata.json")
FIGURES_DIR = Path("reports/figures")
CLEAN_DATA_PATH = Path("data/processed/telco_cleaned.csv")


@st.cache_resource
def get_model_and_meta():
    return load_artifacts(MODEL_PATH, META_PATH)


def build_gauge(probability: float, threshold: float) -> go.Figure:
    """Create a Plotly gauge chart showing churn probability and decision threshold."""
    pct = probability * 100
    bar_color = "#dc2626" if probability >= 0.65 else ("#d97706" if probability >= 0.35 else "#059669")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Churn Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 35], "color": "#ecfdf5"},
                    {"range": [35, 65], "color": "#fffbeb"},
                    {"range": [65, 100], "color": "#fef2f2"},
                ],
                "threshold": {
                    "line": {"color": "#1e293b", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def main() -> None:
    st.title("📊 Customer Churn Prediction & Retention Dashboard")
    st.caption(
        "End-to-end machine learning workflow for identifying telecom subscription customers at risk of churning."
    )

    if not MODEL_PATH.exists():
        st.error(
            "Trained model artifact not found (`models/churn_pipeline.joblib`). "
            "Run `python -m src.train` from the project root first."
        )
        st.stop()

    pipeline, metadata = get_model_and_meta()
    default_threshold = float(metadata.get("optimal_threshold", 0.5))

    with st.sidebar:
        st.header("⚙️ Prediction Settings")
        threshold = st.slider(
            "Churn Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=default_threshold,
            step=0.01,
            help="Customers with churn probability >= threshold are flagged as likely to churn.",
        )
        st.divider()
        st.subheader("Model Summary")
        st.write(f"**Selected Model:** {metadata.get('best_model', 'N/A')}")
        test_metrics = metadata.get("test_metrics", {})
        if test_metrics:
            st.metric("Test ROC-AUC", f"{test_metrics.get('roc_auc', 0):.3f}")
            st.metric("Test PR-AUC", f"{test_metrics.get('pr_auc', 0):.3f}")
            st.metric("Test F1 Score", f"{test_metrics.get('f1', 0):.3f}")

    tab_single, tab_batch, tab_insights = st.tabs(
        ["🔍 Single Customer Predictor", "📁 Batch CSV Scoring", "📈 Model & Data Insights"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Single Customer Prediction
    # ------------------------------------------------------------------
    with tab_single:
        st.subheader("Customer Profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics**")
            gender = st.selectbox(
                "Gender",
                ["Female", "Male"],
                index=None,
                placeholder="Select Gender",
                filter_mode=None,
            )
            senior = st.selectbox(
                "Senior Citizen",
                ["No", "Yes"],
                index=None,
                placeholder="Select Senior Citizen",
                filter_mode=None,
            )
            partner = st.selectbox(
                "Partner",
                ["Yes", "No"],
                index=None,
                placeholder="Select Partner",
                filter_mode=None,
            )
            dependents = st.selectbox(
                "Dependents",
                ["No", "Yes"],
                index=None,
                placeholder="Select Dependents",
                filter_mode=None,
            )
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=6)

        with col2:
            st.markdown("**Contract & Billing**")
            contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"],
                index=None,
                placeholder="Select Contract Type",
                filter_mode=None,
            )
            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"],
                index=None,
                placeholder="Select Paperless Billing",
                filter_mode=None,
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                index=None,
                placeholder="Select Payment Method",
                filter_mode=None,
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=15.0, max_value=150.0, value=79.50, step=0.5
            )
            default_total = round(monthly_charges * max(tenure, 1), 2) if tenure > 0 else 0.0
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=15000.0, value=default_total, step=10.0
            )

        with col3:
            st.markdown("**Subscribed Services**")
            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"],
                index=None,
                placeholder="Select Phone Service",
                filter_mode=None,
            )
            if phone_service == "No":
                multiple_lines_opts = ["No phone service"]
                multiple_lines_idx = 0
            else:
                multiple_lines_opts = ["No", "Yes"]
                multiple_lines_idx = None
            multiple_lines = st.selectbox(
                "Multiple Lines",
                multiple_lines_opts,
                index=multiple_lines_idx,
                placeholder="Select Multiple Lines",
                filter_mode=None,
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["Fiber optic", "DSL", "No"],
                index=None,
                placeholder="Select Internet Service",
                filter_mode=None,
            )
            if internet_service == "No":
                internet_opts = ["No internet service"]
                internet_idx = 0
            else:
                internet_opts = ["No", "Yes"]
                internet_idx = None

            online_security = st.selectbox(
                "Online Security",
                internet_opts,
                index=internet_idx,
                placeholder="Select Online Security",
                filter_mode=None,
            )
            online_backup = st.selectbox(
                "Online Backup",
                internet_opts,
                index=internet_idx,
                placeholder="Select Online Backup",
                filter_mode=None,
            )
            device_protection = st.selectbox(
                "Device Protection",
                internet_opts,
                index=internet_idx,
                placeholder="Select Device Protection",
                filter_mode=None,
            )
            tech_support = st.selectbox(
                "Tech Support",
                internet_opts,
                index=internet_idx,
                placeholder="Select Tech Support",
                filter_mode=None,
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                internet_opts,
                index=internet_idx,
                placeholder="Select Streaming TV",
                filter_mode=None,
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                internet_opts,
                index=internet_idx,
                placeholder="Select Streaming Movies",
                filter_mode=None,
            )

        submit_clicked = st.button("Submit & Predict Churn", type="primary", use_container_width=True)

        if submit_clicked:
            required_selections = {
                "Gender": gender,
                "Senior Citizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "Contract Type": contract,
                "Paperless Billing": paperless,
                "Payment Method": payment_method,
                "Phone Service": phone_service,
                "Multiple Lines": multiple_lines,
                "Internet Service": internet_service,
                "Online Security": online_security,
                "Online Backup": online_backup,
                "Device Protection": device_protection,
                "Tech Support": tech_support,
                "Streaming TV": streaming_tv,
                "Streaming Movies": streaming_movies,
            }
            missing_fields = [label for label, value in required_selections.items() if value is None]
            if missing_fields:
                st.warning(f"Please select an option for: {', '.join(missing_fields)}")
            else:
                st.session_state["submitted_customer"] = {
                    "gender": gender,
                    "SeniorCitizen": 1 if senior == "Yes" else 0,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment_method,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }

        st.divider()
        if "submitted_customer" not in st.session_state:
            st.info("Fill in the customer profile above and click **Submit & Predict Churn** to process the data and view results.")
        else:
            result = predict_single(st.session_state["submitted_customer"], pipeline, threshold=threshold)

            res_col1, res_col2 = st.columns([1, 1.4])
            with res_col1:
                st.plotly_chart(build_gauge(result["churn_probability"], threshold), use_container_width=True)
                tier = result["risk_tier"]
                status_label = "Will Churn" if result["churn_prediction"] == 1 else "Likely to Retain"
                if tier == "High Risk":
                    st.error(f"**Classification:** {status_label} ({tier})")
                elif tier == "Medium Risk":
                    st.warning(f"**Classification:** {status_label} ({tier})")
                else:
                    st.success(f"**Classification:** {status_label} ({tier})")

            with res_col2:
                st.markdown("### Key Risk Drivers")
                for driver in result["risk_drivers"]:
                    st.markdown(f"- {driver}")

                st.markdown("### Recommended Retention Actions")
                for action in result["recommended_actions"]:
                    st.markdown(f"- {action}")

    # ------------------------------------------------------------------
    # Tab 2: Batch CSV Scoring
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Customer Churn Scoring")
        st.write(
            "Upload a CSV containing customer attributes to score churn probability and prioritize retention outreach."
        )

        if CLEAN_DATA_PATH.exists():
            sample_df = pd.read_csv(CLEAN_DATA_PATH).drop(columns=["Churn"], errors="ignore").head(25)
            st.download_button(
                label="Download Sample Telco CSV (25 rows)",
                data=sample_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_telco_customers.csv",
                mime="text/csv",
            )

        uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                missing_cols = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
                else:
                    scored_df = predict_batch(batch_df, pipeline, threshold=threshold).sort_values(
                        "churn_probability", ascending=False
                    )
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Customers Scored", len(scored_df))
                    m2.metric("Flagged Churners", int(scored_df["churn_prediction"].sum()))
                    m3.metric("High Risk Share", f"{(scored_df['risk_tier'] == 'High Risk').mean() * 100:.1f}%")

                    tier_counts = scored_df["risk_tier"].value_counts().reset_index()
                    tier_counts.columns = ["Risk Tier", "Count"]
                    fig_tier = px.bar(
                        tier_counts,
                        x="Risk Tier",
                        y="Count",
                        color="Risk Tier",
                        color_discrete_map={
                            "High Risk": "#dc2626",
                            "Medium Risk": "#d97706",
                            "Low Risk": "#059669",
                        },
                        title="Customer Distribution by Churn Risk Tier",
                    )
                    st.plotly_chart(fig_tier, use_container_width=True)

                    only_flagged = st.checkbox("Show only predicted churners", value=False)
                    view_df = scored_df[scored_df["churn_prediction"] == 1] if only_flagged else scored_df
                    st.dataframe(view_df, use_container_width=True)

                    st.download_button(
                        label="Download Scored Predictions CSV",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="churn_predictions_scored.csv",
                        mime="text/csv",
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not process uploaded file: {exc}")

    # ------------------------------------------------------------------
    # Tab 3: Model Performance & EDA Insights
    # ------------------------------------------------------------------
    with tab_insights:
        st.subheader("Cross-Validation Model Leaderboard")
        leaderboard = metadata.get("cv_leaderboard", [])
        if leaderboard:
            lb_df = pd.DataFrame(leaderboard).drop(columns=["confusion_matrix"], errors="ignore")
            st.dataframe(lb_df, use_container_width=True)

        st.subheader("Top Feature Importances")
        importances = metadata.get("feature_importances", [])
        if importances:
            imp_df = pd.DataFrame(importances).sort_values("importance", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="importance",
                y="feature",
                orientation="h",
                title="Normalized Feature Importance (Winning Model)",
                color="importance",
                color_continuous_scale="Blues",
            )
            fig_imp.update_layout(height=460, showlegend=False)
            st.plotly_chart(fig_imp, use_container_width=True)

        st.subheader("Evaluation & Exploratory Plots")
        plot_col1, plot_col2 = st.columns(2)
        roc_pr_img = FIGURES_DIR / "roc_pr_curves.png"
        cm_img = FIGURES_DIR / "confusion_matrix.png"
        eda_img = FIGURES_DIR / "eda_churn_overview.png"

        if roc_pr_img.exists():
            plot_col1.image(str(roc_pr_img), caption="ROC & Precision-Recall Curves", use_container_width=True)
        if cm_img.exists():
            plot_col2.image(str(cm_img), caption="Test Set Confusion Matrix", use_container_width=True)
        if eda_img.exists():
            st.image(str(eda_img), caption="Telco Churn Exploratory Overview", use_container_width=True)


if __name__ == "__main__":
    main()
