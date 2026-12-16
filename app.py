
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ---------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="SentinelAI | Predictive Maintenance",
    page_icon="🏭",
    layout="wide"
)

# ---------------------------------------
# 2. CUSTOM DESIGN
# ---------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #14213d;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
.section-title {
    color: #14213d;
    font-size: 23px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------
# 3. LOAD TRAINED MODELS
# ---------------------------------------

@st.cache_resource
def load_models():

    rf_model = joblib.load("sentinelai_rf_model.pkl")

    isolation_model = joblib.load(
        "sentinelai_isolation_model.pkl"
    )

    limits = joblib.load("sentinelai_limits.pkl")

    return rf_model, isolation_model, limits


try:
    rf_model, isolation_model, limits = load_models()

except Exception as e:
    st.error(
        "Unable to load model files. "
        "Check that all required .pkl files are in the project folder."
    )
    st.exception(e)
    st.stop()


# ---------------------------------------
# 4. LOAD FEATURE IMPORTANCE
# ---------------------------------------

try:
    importance_df = pd.read_csv("feature_importance.csv")

except FileNotFoundError:
    importance_df = pd.DataFrame(
        columns=["Feature", "Importance"]
    )


# ---------------------------------------
# 5. FEATURE CONFIGURATION
# ---------------------------------------

features = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]


# ---------------------------------------
# 6. RISK CATEGORISATION
# ---------------------------------------

def categorize_risk(score):

    if score < 0.20:
        return "Low Risk"

    elif score < 0.50:
        return "Medium Risk"

    else:
        return "High Risk"


# ---------------------------------------
# 7. MAINTENANCE SUGGESTIONS
# ---------------------------------------

def maintenance_suggestions(machine):

    suggestions = []

    if machine["Tool wear"] >= limits["Tool wear"]["high"]:

        suggestions.append(
            "High tool wear: Inspect the tool and consider replacement."
        )

    if (
        machine["Torque"] < limits["Torque"]["low"]
        or machine["Torque"] > limits["Torque"]["high"]
    ):

        suggestions.append(
            "Unusual torque: Inspect machine load and mechanical components."
        )

    if (
        machine["Rotational speed"] <
        limits["Rotational speed"]["low"]

        or machine["Rotational speed"] >
        limits["Rotational speed"]["high"]
    ):

        suggestions.append(
            "Unusual rotational speed: Inspect motor and speed control."
        )

    temperature_difference = (
        machine["Process temperature"]
        - machine["Air temperature"]
    )

    if temperature_difference < limits["Temperature Difference"]["low"]:

        suggestions.append(
            "Low temperature difference: Inspect cooling and heat dissipation."
        )

    if not suggestions:

        suggestions.append(
            "No unusual readings detected by current maintenance rules. "
            "Continue routine monitoring."
        )

    return suggestions


# ---------------------------------------
# 8. HEADER
# ---------------------------------------

st.markdown(
    '<div class="main-title">🏭 SentinelAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Predictive Maintenance and Early Failure Warning System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------------------------------
# 9. SENSOR INPUT INTERFACE
# ---------------------------------------

st.markdown(
    '<div class="section-title">Machine Sensor Information</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the current machine sensor readings "
    "to analyse its health."
)

with st.form("machine_sensor_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )

        air_temperature = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=300.0,
            step=0.1
        )

    with col2:

        process_temperature = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=310.0,
            step=0.1
        )

        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=0,
            max_value=5000,
            value=1500
        )

    with col3:

        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=0.1
        )

        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=120
        )

    submitted = st.form_submit_button(
        "🔍 Predict Machine Health",
        use_container_width=True
    )


# ---------------------------------------
# 10. PREDICTION
# ---------------------------------------

if submitted:

    machine_data = {
        "Type": machine_type,
        "Air temperature": air_temperature,
        "Process temperature": process_temperature,
        "Rotational speed": rotational_speed,
        "Torque": torque,
        "Tool wear": tool_wear
    }

    machine_df = pd.DataFrame(
        [machine_data],
        columns=features
    )

    # Failure prediction
    failure_prediction = int(
        rf_model.predict(machine_df)[0]
    )

    # Model score
    failure_score = float(
        rf_model.predict_proba(machine_df)[0][1]
    )

    # Risk category
    risk = categorize_risk(failure_score)

    # Anomaly detection using the same fitted preprocessing
    preprocessor = rf_model.named_steps["preprocessor"]

    transformed_data = preprocessor.transform(machine_df)

    anomaly_prediction = int(
        isolation_model.predict(transformed_data)[0]
    )

    anomaly_status = (
        "Anomaly Detected"
        if anomaly_prediction == -1
        else "Normal Pattern"
    )

    # Maintenance suggestions
    suggestions = maintenance_suggestions(machine_data)

    st.divider()

    st.markdown(
        '<div class="section-title">Machine Health Analysis</div>',
        unsafe_allow_html=True
    )

    # -----------------------------------
    # 11. RESULT METRICS
    # -----------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        if failure_prediction == 1:

            st.error("⚠️ Machine Failure Predicted")

        else:

            st.success("✅ No Failure Predicted")

        st.metric(
            "Model Failure Score",
            f"{failure_score:.2%}"
        )

    with col2:

        st.metric(
            "Risk Category",
            risk
        )

        st.caption(
            "Based on provisional score thresholds."
        )

    with col3:

        if anomaly_prediction == -1:

            st.warning("⚠️ Anomaly Detected")

        else:

            st.success("✅ Normal Pattern")

        st.caption(
            "Isolation Forest anomaly detection."
        )

    # -----------------------------------
    # 12. FAILURE SCORE CHART
    # -----------------------------------

    st.subheader("Failure Score")

    score_df = pd.DataFrame({
        "Category": ["Model Failure Score"],
        "Score": [failure_score]
    })

    fig = px.bar(
        score_df,
        x="Category",
        y="Score",
        range_y=[0, 1],
        text=score_df["Score"].apply(
            lambda x: f"{x:.1%}"
        ),
        color="Score",
        color_continuous_scale="RdYlGn_r"
    )

    fig.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        yaxis_title="Score",
        xaxis_title=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # -----------------------------------
    # 13. MAINTENANCE SUGGESTIONS
    # -----------------------------------

    st.subheader("🛠️ Maintenance Recommendations")

    for suggestion in suggestions:

        st.info("🔧 " + suggestion)

    # -----------------------------------
    # 14. SENSOR READING SUMMARY
    # -----------------------------------

    st.subheader("Sensor Reading Summary")

    sensor_df = pd.DataFrame(
        list(machine_data.items()),
        columns=["Sensor Feature", "Input Value"]
    )

    st.dataframe(
        sensor_df,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------
    # 15. FEATURE IMPORTANCE
    # -----------------------------------

    st.subheader("📊 Model Explanation – Feature Importance")

    if not importance_df.empty:

        fig_importance = px.bar(
            importance_df.sort_values(
                "Importance",
                ascending=True
            ),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Which Sensor Features Influence the Model?"
        )

        st.plotly_chart(
            fig_importance,
            use_container_width=True
        )

        st.caption(
            "Permutation importance shows how much model performance "
            "changes when a feature is shuffled. It explains overall "
            "model behaviour, not the physical cause of a failure."
        )

    else:

        st.warning(
            "Feature importance file not found. "
            "Add feature_importance.csv to the project folder."
        )

    # -----------------------------------
    # 16. EXPLANATION PANEL
    # -----------------------------------

    with st.expander("ℹ️ How to understand this report"):

        st.write(
            "**Failure Prediction:** The Random Forest model's "
            "classification using its default decision threshold."
        )

        st.write(
            "**Model Failure Score:** The model's estimated score "
            "for the failure class. It is not a guaranteed real-world "
            "failure probability."
        )

        st.write(
            "**Risk Category:** A category assigned using the "
            "provisional score thresholds."
        )

        st.write(
            "**Anomaly Status:** Isolation Forest identifies unusual "
            "sensor patterns. An anomaly does not automatically "
            "mean machine failure."
        )

        st.write(
            "**Maintenance Suggestions:** Rule-based suggestions "
            "based on the sensor readings and training-data reference limits."
        )

    st.caption(
        "SentinelAI is a prototype decision-support tool. "
        "Its predictions and recommendations should not replace "
        "professional machine inspection."
    )

else:

    st.info(
        "Enter machine sensor readings above and click "
        "'Predict Machine Health' to generate your report."
    )

# ---------------------------------------
# 17. FOOTER
# ---------------------------------------

st.divider()

st.caption(
    "SentinelAI | AI-Powered Predictive Maintenance | Hackathon Prototype"
)

st.markdown("""
<style>
div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #2563EB;
    color: white;
    font-size: 50px;
    font-weight: bold;
    height: 55px;
    border-radius: 12px;
    border: none;
    transition: 0.3s;
}


div[data-testid="stFormSubmitButton"] button:hover {
    background-color: #1D4ED8 !important;
    color: white !important;
}

/* Main dashboard content */
.stMarkdown p {
    font-size: 24px;
}

/* Metric values */
[data-testid="stMetricValue"] {
    font-size: 30px;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    font-size: 16px;
}

/* Subheaders */
.stSubheader {
    font-size: 25px;
}
</style>
""", unsafe_allow_html=True)
