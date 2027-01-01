# Module Testing and Validation

# 1. Import Libraries and Modules

import pandas as pd
import numpy as np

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

print("All modules imported successfully.")

# 2. Create Test Customer Profile

customer = {
    "LIMIT_BAL": 100000,
    "AGE": 35,
    "SEX": 1,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "PAY_0": 3,
    "PAY_2": 3,
    "PAY_3": 2,
    "PAY_4": 2,
    "PAY_5": 2,
    "PAY_6": 1
}

for i in range(1, 7):
    customer[f"BILL_AMT{i}"] = 95000
    customer[f"PAY_AMT{i}"] = 500

customer_data = pd.DataFrame([customer])

# 3. Test Feature Engineering

engineered_data = engineer_features(customer_data)

print("\nFeature Engineering Results:")

print(engineered_data[[
    "AVG_BILL_AMT",
    "AVG_PAY_AMT",
    "CREDIT_UTILIZATION",
    "DELAY_COUNT"
]])

print("Original Shape:", customer_data.shape)
print("Engineered Shape:", engineered_data.shape)

# 4. Test Model Prediction

model, config = load_model(
    "models/final_random_forest.pkl",
    "models/final_model_config.json"
)

threshold = config["classification_threshold"]

probability = predict_default(model, engineered_data)
predicted_class = predict_class(probability, threshold)
risk_category = classify_risk(probability)

print("\nModel Prediction Results:")

print(f"Default Probability: {probability:.2%}")
print("Predicted Class:", predicted_class)
print("Risk Category:", risk_category)

print("Prediction Consistency:",
      round(probability * 100, 2) == 87.31)

# 5. Test SHAP Explainability

customer_shap, feature_names = explain_prediction(
    model, engineered_data[model.feature_names_in_]
)

shap_verified = verify_shap(customer_shap, probability)

print("\nSHAP Explainability Results:")

print("Transformed Features:", len(feature_names))

print(f"Baseline Probability: {customer_shap.base_values:.2%}")

print(f"Total SHAP Contribution: {customer_shap.values.sum() * 100:.2f} pp")

print("SHAP Verified:", shap_verified)

