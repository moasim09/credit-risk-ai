# SHAP Explainability Module

import shap
import numpy as np


# Calculate individual SHAP explanation
def explain_prediction(model, customer_data):

    preprocessor = model.named_steps["preprocessing"]
    rf_classifier = model.named_steps["classifier"]

    # Transform customer data
    customer_transformed = preprocessor.transform(customer_data)

    # Retrieve transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Calculate SHAP values
    explainer = shap.TreeExplainer(rf_classifier)

    shap_values = explainer(customer_transformed)

    # Extract explanation for default class
    customer_shap = shap_values[0, :, 1]

    return customer_shap, feature_names


# Verify SHAP additivity
def verify_shap(customer_shap, probability):

    baseline = customer_shap.base_values

    total_contribution = customer_shap.values.sum()

    reconstructed_probability = baseline + total_contribution

    return np.isclose(reconstructed_probability, probability)