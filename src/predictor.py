# Model Prediction Module

import joblib
import json


# Load trained model and configuration
def load_model(model_path, config_path):

    model = joblib.load(model_path)

    with open(config_path, "r") as file:
        config = json.load(file)

    return model, config


# Predict default probability
def predict_default(model, customer_data):

    customer_data = customer_data[model.feature_names_in_]

    probability = model.predict_proba(customer_data)[0, 1]

    return probability


# Determine predicted class
def predict_class(probability, threshold):

    if probability >= threshold:
        return 1
    else:
        return 0


# Determine risk category
def classify_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.70:
        return "Moderate Risk"

    else:
        return "High Risk"