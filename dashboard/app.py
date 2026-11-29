import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Purchase-Intent XAI", layout="wide")
st.title("E-Commerce Purchase-Intent Prediction & XAI")

tab_live, tab_models, tab_funnel = st.tabs(
    ["Live Session Scoring & XAI", "Model Comparison", "Funnel Overview"]
)

with tab_live:
    st.subheader("Score a Live Session")
    col1, col2, col3 = st.columns(3)

    with col1:
        admin = st.number_input("Administrative Pages", min_value=0, value=2)
        admin_dur = st.number_input("Administrative Duration (s)", min_value=0.0, value=45.0)
        info = st.number_input("Informational Pages", min_value=0, value=0)
        info_dur = st.number_input("Informational Duration (s)", min_value=0.0, value=0.0)
        prod = st.number_input("ProductRelated Pages", min_value=0, value=20)
        prod_dur = st.number_input("ProductRelated Duration (s)", min_value=0.0, value=600.0)

    with col2:
        bounce = st.slider("BounceRates", 0.0, 1.0, 0.01, 0.005)
        exit_r = st.slider("ExitRates", 0.0, 1.0, 0.02, 0.005)
        page_val = st.number_input("PageValues", min_value=0.0, value=18.5)
        special_day = st.slider("SpecialDay", 0.0, 1.0, 0.0, 0.2)
        month = st.selectbox(
            "Month", ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], index=8
        )
        weekend = st.checkbox("Weekend", value=False)

    with col3:
        visitor = st.selectbox("VisitorType", ["Returning_Visitor", "New_Visitor", "Other"])
        os_id = st.number_input("OperatingSystems ID", min_value=1, max_value=8, value=2)
        browser_id = st.number_input("Browser ID", min_value=1, max_value=13, value=2)
        region_id = st.number_input("Region ID", min_value=1, max_value=9, value=1)
        traffic_id = st.number_input("TrafficType ID", min_value=1, max_value=20, value=2)

    include_lime = st.checkbox("Include LIME Local Rules (per-session)", value=True)

    if st.button("Predict Conversion Intent", type="primary"):
        payload = {
            "Administrative": admin,
            "Administrative_Duration": admin_dur,
            "Informational": info,
            "Informational_Duration": info_dur,
            "ProductRelated": prod,
            "ProductRelated_Duration": prod_dur,
            "BounceRates": bounce,
            "ExitRates": exit_r,
            "PageValues": page_val,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": os_id,
            "Browser": browser_id,
            "Region": region_id,
            "TrafficType": traffic_id,
            "VisitorType": visitor,
            "Weekend": weekend,
        }
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            m1, m2, m3 = st.columns(3)
            m1.metric("Conversion Probability", f"{data['conversion_probability']*100:.1f}%")
            m2.metric("Prediction", "Likely to Buy" if data["predicted_conversion"] else "No Purchase")
            m3.metric("Confidence", f"{data['confidence']} (Thr={data['threshold']:.2f})")

            c_shap, c_lime = st.columns(2)
            with c_shap:
                shap_df = pd.DataFrame(data["top_shap_drivers"])
                fig = px.bar(
                    shap_df.sort_values("shap_value"),
                    x="shap_value",
                    y="feature",
                    orientation="h",
                    color="shap_value",
                    color_continuous_scale="RdBu",
                    title="SHAP Per-Session Feature Impact",
                )
                st.plotly_chart(fig, use_container_width=True)

            with c_lime:
                if include_lime:
                    lime_resp = requests.post(f"{API_URL}/explain/lime", json=payload, timeout=20)
                    lime_resp.raise_for_status()
                    lime_df = pd.DataFrame(lime_resp.json()["lime_rules"])
                    fig_l = px.bar(
                        lime_df.sort_values("weight"),
                        x="weight",
                        y="feature_rule",
                        orientation="h",
                        color="weight",
                        color_continuous_scale="RdBu",
                        title="LIME Per-Session Local Rules",
                    )
                    st.plotly_chart(fig_l, use_container_width=True)
        except requests.RequestException as exc:
            st.error(f"API request failed ({API_URL}): {exc}")

with tab_models:
    st.subheader("Model Comparison Leaderboard")
    try:
        info_resp = requests.get(f"{API_URL}/model-info", timeout=10)
        info_resp.raise_for_status()
        info_data = info_resp.json()
        st.success(f"Active Model: **{info_data['best_model']}** | Threshold: **{info_data['threshold']:.2f}**")
        lb_df = pd.DataFrame(info_data["leaderboard"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(lb_df.style.format({c: "{:.4f}" for c in lb_df.columns if c != "Model"}), use_container_width=True)
    except requests.RequestException as exc:
        st.warning(f"Start the FastAPI service at {API_URL} to view live model metadata. ({exc})")

with tab_funnel:
    st.subheader("Session Conversion Funnel")
    try:
        df = pd.read_csv("dataset/ecommerce_sessions.csv")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Sessions", f"{len(df):,}")
        c2.metric("Conversions", f"{int(df['Converted'].sum()):,}")
        c3.metric("Conversion Rate", f"{df['Converted'].mean()*100:.2f}%")

        by_month = df.groupby("Month", as_index=False)["Converted"].mean()
        fig_m = px.bar(by_month, x="Month", y="Converted", title="Conversion Rate by Month")
        st.plotly_chart(fig_m, use_container_width=True)
    except FileNotFoundError:
        st.warning("Dataset not found at dataset/ecommerce_sessions.csv")
