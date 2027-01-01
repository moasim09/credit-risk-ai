
# 3.2 Import Required Libraries and Load Final Model
# Import libraries
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# Configure Project Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import Custom Modules
from src.feature_engineering import engineer_features

from src.predictor import (
    load_model,
    predict_default,
    predict_class,
    classify_risk
)

from src.explainability import (
    explain_prediction,
    verify_shap
)
# Define model directory
model_dir = Path(__file__).resolve().parent.parent / "models"

# Load trained model and configuration
final_model, final_config = load_model(
    model_dir / "final_random_forest.pkl",
    model_dir / "final_model_config.json"
)

# 3.3 Verify Model Configuration and Input Features
model_name = final_config["model_name"]
threshold = final_config["classification_threshold"]
feature_names = final_model.feature_names_in_

# 8.4.1 Create User-Friendly Feature Names
feature_labels = {
    "LIMIT_BAL": "Credit Limit",
    "AGE": "Customer Age",
    "SEX": "Gender",
    "EDUCATION": "Education Level",
    "MARRIAGE": "Marital Status",

    "PAY_0": "September Repayment Status",
    "PAY_2": "August Repayment Status",
    "PAY_3": "July Repayment Status",
    "PAY_4": "June Repayment Status",
    "PAY_5": "May Repayment Status",
    "PAY_6": "April Repayment Status",

    "BILL_AMT1": "September Bill Amount",
    "BILL_AMT2": "August Bill Amount",
    "BILL_AMT3": "July Bill Amount",
    "BILL_AMT4": "June Bill Amount",
    "BILL_AMT5": "May Bill Amount",
    "BILL_AMT6": "April Bill Amount",

    "PAY_AMT1": "September Payment Amount",
    "PAY_AMT2": "August Payment Amount",
    "PAY_AMT3": "July Payment Amount",
    "PAY_AMT4": "June Payment Amount",
    "PAY_AMT5": "May Payment Amount",
    "PAY_AMT6": "April Payment Amount",

    "AVG_BILL_AMT": "Average Bill Amount",
    "AVG_PAY_AMT": "Average Payment Amount",
    "CREDIT_UTILIZATION": "Credit Utilization",
    "DELAY_COUNT": "Number of Delayed Months"
}

# 4.1 Configure Application Layout and Page Settings
st.set_page_config(
    page_title="Credit Risk AI",
    page_icon="🏦",
    layout="wide"
)

# 8.1 Enhance Application Header
st.title("🏦 Credit Risk AI")

st.subheader("Explainable Credit Default Prediction System")

st.markdown(
    "Assess customer credit risk using Machine Learning "
    "and understand individual predictions through SHAP Explainability."
)

st.caption("Random Forest | Explainable AI | Interactive Risk Assessment")

st.divider()

# 8.2 Create Sidebar and Model Information
with st.sidebar:

    st.header("About the Application")

    st.write(
        "An explainable machine learning application "
        "for customer credit default prediction."
    )

    st.divider()

    st.header("Model Information")

    st.write("**Model:**", model_name)

    st.write("**Dataset:** UCI Credit Card Default")

    st.write("**Dataset Size:** 30,000 customers")

    st.write("**Input Features:**", len(feature_names))

    st.write("**Classification Threshold:**", f"{threshold:.2f}")

    st.write("**Explainability:** SHAP")

    st.divider()

    st.header("Risk Categories")

    st.success("Low Risk: Below 30%")

    st.warning("Moderate Risk: 30% to below 70%")

    st.error("High Risk: 70% and above")

    st.divider()

    st.caption("Developed by Mohammad Asim")

# 4.2 Create Customer Information Inputs
st.header("1. Customer Information")
col1, col2, col3 = st.columns(3)
with col1:
    limit_bal = st.number_input(
        "Credit Limit (NT$)",
        min_value=1,
        value=100000,
        step=10000
    )

    age = st.number_input(
        "Age",
        min_value=18,
        value=30
    )

with col2:
    sex = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    education = st.selectbox(
        "Education Level",
        ["Graduate School", "University",
         "High School", "Others"]
    )

with col3:
    marriage = st.selectbox(
        "Marital Status",
        ["Married", "Single", "Others"]
    )

st.divider()

# 4.3 Create Repayment Status Inputs
st.header("2. Repayment History")

col1, col2, col3 = st.columns(3)

with col1:
    pay_0 = st.number_input("September Repayment Status",
                            min_value=-2, max_value=8, value=0)

    pay_2 = st.number_input("August Repayment Status",
                            min_value=-2, max_value=8, value=0)

with col2:
    pay_3 = st.number_input("July Repayment Status",
                            min_value=-2, max_value=8, value=0)

    pay_4 = st.number_input("June Repayment Status",
                            min_value=-2, max_value=8, value=0)

with col3:
    pay_5 = st.number_input("May Repayment Status",
                            min_value=-2, max_value=8, value=0)

    pay_6 = st.number_input("April Repayment Status",
                            min_value=-2, max_value=8, value=0)

st.divider()

# 4.4 Create Monthly Bill Amount Inputs
st.header("3. Monthly Bill Amounts")

col1, col2, col3 = st.columns(3)

with col1:
    bill_amt1 = st.number_input("September Bill (NT$)",
                                value=20000, step=1000)

    bill_amt2 = st.number_input("August Bill (NT$)",
                                value=20000, step=1000)

with col2:
    bill_amt3 = st.number_input("July Bill (NT$)",
                                value=20000, step=1000)

    bill_amt4 = st.number_input("June Bill (NT$)",
                                value=20000, step=1000)

with col3:
    bill_amt5 = st.number_input("May Bill (NT$)",
                                value=20000, step=1000)

    bill_amt6 = st.number_input("April Bill (NT$)",
                                value=20000, step=1000)

st.divider()

# 4.5 Create Monthly Payment Amount Inputs
st.header("4. Monthly Payment Amounts")

col1, col2, col3 = st.columns(3)

with col1:
    pay_amt1 = st.number_input("September Payment (NT$)",
                               min_value=0, value=5000, step=500)

    pay_amt2 = st.number_input("August Payment (NT$)",
                               min_value=0, value=5000, step=500)

with col2:
    pay_amt3 = st.number_input("July Payment (NT$)",
                               min_value=0, value=5000, step=500)

    pay_amt4 = st.number_input("June Payment (NT$)",
                               min_value=0, value=5000, step=500)

with col3:
    pay_amt5 = st.number_input("May Payment (NT$)",
                               min_value=0, value=5000, step=500)

    pay_amt6 = st.number_input("April Payment (NT$)",
                               min_value=0, value=5000, step=500)

st.divider()

# 4.6 Collect and Verify Customer Inputs
# Convert categorical inputs

sex_mapping = {"Male": 1, "Female": 2}

education_mapping = {
    "Graduate School": 1,
    "University": 2,
    "High School": 3,
    "Others": 4
}

marriage_mapping = {
    "Married": 1,
    "Single": 2,
    "Others": 3
}

# Collect customer inputs
customer_data = pd.DataFrame([{
    "LIMIT_BAL": limit_bal,
    "SEX": sex_mapping[sex],
    "EDUCATION": education_mapping[education],
    "MARRIAGE": marriage_mapping[marriage],
    "AGE": age,
    "PAY_0": pay_0,
    "PAY_2": pay_2,
    "PAY_3": pay_3,
    "PAY_4": pay_4,
    "PAY_5": pay_5,
    "PAY_6": pay_6,
    "BILL_AMT1": bill_amt1,
    "BILL_AMT2": bill_amt2,
    "BILL_AMT3": bill_amt3,
    "BILL_AMT4": bill_amt4,
    "BILL_AMT5": bill_amt5,
    "BILL_AMT6": bill_amt6,
    "PAY_AMT1": pay_amt1,
    "PAY_AMT2": pay_amt2,
    "PAY_AMT3": pay_amt3,
    "PAY_AMT4": pay_amt4,
    "PAY_AMT5": pay_amt5,
    "PAY_AMT6": pay_amt6
}])

# 5. Implement Feature Engineering
# 5.1 Generate Engineered Features
customer_data = engineer_features(customer_data)

# 5.5 Verify Final Model Input Data
customer_data = customer_data[feature_names]

# 5.6 Display Engineered Features
st.header("5. Customer Financial Summary")

st.caption("Automatically calculated from customer inputs.")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Average Bill Amount",
        f"NT${customer_data['AVG_BILL_AMT'].iloc[0]:,.2f}"
    )

with col2:
    st.metric(
        "Average Payment Amount",
        f"NT${customer_data['AVG_PAY_AMT'].iloc[0]:,.2f}"
    )

with col3:
    st.metric(
        "Credit Utilization",
        f"{customer_data['CREDIT_UTILIZATION'].iloc[0]:.2%}"
    )

with col4:
    st.metric(
        "Delayed Months",
        f"{customer_data['DELAY_COUNT'].iloc[0]} / 6"
    )

st.divider()

# 6. Implement Credit Risk Prediction
# 6.1 Create Prediction Button

st.header("6. Credit Risk Assessment")

# 6.2 Calculate Default Probability
if st.button("Predict Credit Risk", type="primary"):

    default_probability = predict_default(final_model, customer_data)

    # 6.3 Apply Classification Threshold
    predicted_class = predict_class(default_probability, threshold)

    # 6.4 Categorize Customer Risk
    risk_category = classify_risk(default_probability)

     # 6.5 Display Prediction Results
    non_default_probability = 1 - default_probability

    if predicted_class == 1:
        predicted_outcome = "Default"
    else:
        predicted_outcome = "Non-default"

    st.subheader("Prediction Results")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Default Probability",
                  f"{default_probability:.2%}")

    with col2:
        st.metric("Non-default Probability",
                  f"{non_default_probability:.2%}")

    with col3:
        st.metric("Predicted Outcome", predicted_outcome)

    with col4:
        st.metric("Risk Category", risk_category)

    if risk_category == "Low Risk":
        st.success("The customer is classified as Low Risk.")

    elif risk_category == "Moderate Risk":
        st.warning("The customer is classified as Moderate Risk.")

    else:
        st.error("The customer is classified as High Risk.")

    # 8.3 Visualize Default Probability
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=default_probability * 100,
        number={"suffix": "%", "valueformat": ".2f"},
        title={"text": "Default Probability"},

        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "black"},

            "steps": [
                {"range": [0, 30], "color": "green"},
                {"range": [30, 70], "color": "orange"},
                {"range": [70, 100], "color": "red"}
            ]
        }
    ))

    st.plotly_chart(fig_gauge)

    # 7.3 Calculate Individual SHAP Explanation
    customer_shap, transformed_feature_names = explain_prediction(
        final_model, customer_data
    )

    # 7.6 Generate SHAP Waterfall Plot

    st.divider()
    st.header("7. Explainable AI - SHAP Analysis")
    st.subheader("Individual Prediction Explanation")

    # 8.4.2 Prepare Readable SHAP Features
    readable_names = []
    original_values = []

    for i, feature in enumerate(transformed_feature_names):

        if feature.startswith("num__"):
            name = feature.replace("num__", "")
            readable_names.append(feature_labels.get(name, name))
            original_values.append(customer_data[name].iloc[0])

        else:
            readable_names.append(feature.replace("cat__", ""))
            original_values.append(customer_shap.data[i])

    customer_shap.feature_names = readable_names
    customer_shap.data = np.array(original_values)

    shap.plots.waterfall(
        customer_shap,
        max_display=10,
        show=False
    )
    fig = plt.gcf()
    fig.set_size_inches(6,4)
    st.pyplot(fig, width="content")
    plt.close(fig)

    # 7.7 Display Feature-Level Explanations
    st.subheader("Key Factors Influencing Credit Risk")

    # 8.4.3 Improve Feature-Level Explanation Table
    explanation_df = pd.DataFrame({
        "Feature": readable_names,
        "Actual Value": original_values,
        "SHAP Contribution": customer_shap.values
    })

    # Calculate absolute SHAP contribution
    explanation_df["Absolute Impact"] = explanation_df["SHAP Contribution"].abs()

    # Select top 10 influential features
    top_factors = explanation_df.sort_values(
        "Absolute Impact", ascending=False
    ).head(10).copy()

    # Convert SHAP contributions into percentage points
    top_factors["Impact (pp)"] = (
        top_factors["SHAP Contribution"] * 100
    ).round(2)

    # Identify direction of impact
    top_factors["Direction"] = np.select(
        [
            top_factors["SHAP Contribution"] > 0,
            top_factors["SHAP Contribution"] < 0
        ],
        ["Increases Risk", "Decreases Risk"],
        default="No Impact"
    )

    st.dataframe(
        top_factors[["Feature", "Actual Value", "Impact (pp)", "Direction"]],
        hide_index=True
    )

    # 7.8 Verify SHAP Explainability
    shap_verified = verify_shap(
        customer_shap, default_probability
    )

    st.subheader("SHAP Explanation Verification")

    if shap_verified:
        st.success("SHAP explanation is consistent with the model prediction.")
    else:
        st.error("SHAP explanation verification failed.")

# 8.5 Add Model Limitations and Disclaimer
st.divider()

with st.expander("Model Limitations and Disclaimer"):

    st.markdown("""
    - The model is trained on historical Taiwanese credit card data.
    - Predictions may not generalize to other populations.
    - Predicted probabilities are not calibrated.
    - Risk categories are based on illustrative thresholds.
    - SHAP explains model predictions, not causal relationships.
    - The model has not been validated for fairness across demographic groups.
    - This application is intended for educational and research purposes only.
    - It should not be used for actual lending decisions.
    """)

# 8.6 Finalize Application Layout
st.divider()

st.markdown(
    "<h4 style='text-align: center;'>Credit Risk AI</h4>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>"
    "Developed by Mohammad Asim | Data Science & AI Project"
    "</p>",
    unsafe_allow_html=True
)

   

    




    


