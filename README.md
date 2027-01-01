# Credit Risk AI: Explainable Credit Default Prediction System

## 1. Project Overview

Credit Risk AI is an end-to-end machine learning project designed to predict the likelihood of credit card payment default and explain the factors influencing individual predictions.

The project uses the UCI Default of Credit Card Clients dataset, which contains financial, demographic, and repayment information for 30,000 customers.

The project covers data preprocessing, exploratory data analysis, feature engineering, model comparison, hyperparameter tuning, model evaluation, and explainable AI.

A Random Forest model is integrated into an interactive Streamlit application that allows users to enter customer information, assess credit risk, and understand model predictions through SHAP explanations.

The application is developed for educational and research purposes.

## 2. Problem Statement

Credit card payment default is a major financial risk for banks and lending institutions. Identifying customers who are likely to default can help financial institutions manage credit risk and reduce potential financial losses.

Machine learning models can predict credit default using customer characteristics, financial information, and repayment history. However, complex models often lack transparency, making it difficult to understand the reasons behind individual predictions.

This project addresses these challenges by developing an explainable machine learning system that predicts credit default risk and identifies the key factors influencing each prediction.

## 3. Project Objectives

- Analyze customer demographics, financial characteristics, and repayment behavior to identify patterns associated with credit default.
- Prepare and transform raw data through data preprocessing and feature engineering.
- Develop and compare multiple machine learning models for credit default prediction.
- Optimize model performance through hyperparameter tuning and evaluate models using appropriate classification metrics.
- Identify important factors influencing credit risk using feature importance and SHAP analysis.
- Explain individual customer predictions to improve model transparency and interpretability.
- Develop an interactive Streamlit application for credit risk assessment and prediction explanation.
- Improve code maintainability and project reproducibility through modular programming and dependency management.

## 4. Dataset Description

The project uses the Default of Credit Card Clients dataset from the UCI Machine Learning Repository. The dataset contains demographic, financial, and repayment information for credit card customers in Taiwan.

### Dataset Attribution and License

- **Dataset:** Default of Credit Card Clients
- **Author:** I-Cheng Yeh
- **Publication Year:** 2009
- **Source:** UCI Machine Learning Repository
- **DOI:** https://doi.org/10.24432/C55S3H
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

The original dataset has been preprocessed and extended
through feature engineering for machine learning analysis,
model evaluation, and explainable AI.

The original dataset remains the intellectual work of its
respective creator.

### 4.1 Dataset Overview

| Attribute | Description |
|---|---|
| Data Source | UCI Machine Learning Repository |
| Country | Taiwan |
| Data Period | April to September 2005 |
| Number of Customers | 30,000 |
| Original Columns | 25 |
| Problem Type | Binary Classification |
| Target Variable | Default Payment Next Month |
| Default Rate | 22.12% |

### 4.2 Feature Categories

- Demographic Information: Age, gender, education level, and marital status.
- Financial Information: Credit limit and monthly bill amounts.
- Repayment Information: Monthly repayment status and payment amounts.

### 4.3 Target Variable

The target variable represents whether a customer defaults on their credit card payment in the following month.

- 0: Non-default
- 1: Default

### 4.4 Engineered Features

Four additional features were created to capture customer financial and repayment behavior:

| Feature | Description |
|---|---|
| AVG_BILL_AMT | Average bill amount over six months |
| AVG_PAY_AMT | Average payment amount over six months |
| CREDIT_UTILIZATION | Ratio of average bill amount to credit limit |
| DELAY_COUNT | Number of months with delayed repayment |

After removing the customer ID and separating the target variable, the final model uses 27 input features.

### 4.5 Dataset Source

[UCI Machine Learning Repository - Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

## 5. Project Methodology

The project follows a structured machine learning workflow, starting with data understanding and ending with model deployment and documentation.

### 5.1 Data Understanding and Quality Assessment

- Examined the dataset structure, variable types, and descriptive statistics.
- Checked missing values, duplicate records, and inconsistent values.
- Analyzed the distribution of the target variable.

### 5.2 Exploratory Data Analysis (EDA)

- Examined customer demographic and financial characteristics.
- Analyzed repayment behavior and credit default patterns.
- Used statistical summaries, distribution plots, and correlation analysis to understand relationships between variables.

### 5.3 Data Preprocessing and Feature Engineering

- Removed the customer identification variable.
- Created four additional financial and repayment features.
- Split the dataset into 80% training and 20% testing sets using stratified sampling.
- Applied standardization to numerical features and one-hot encoding to categorical features using a Scikit-learn pipeline.
- Fitted preprocessing transformations on training data to prevent data leakage.

### 5.4 Model Development and Comparison

Developed and compared the following classification models:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Models were evaluated using cross-validation and classification performance metrics.

### 5.5 Hyperparameter Tuning and Model Selection

- Applied RandomizedSearchCV to optimize Random Forest hyperparameters.
- Compared the original and tuned Random Forest models.
- Retained the original Random Forest model based on the observed evaluation results.

### 5.6 Explainable AI (XAI)

- Analyzed Random Forest feature importance.
- Applied Permutation Feature Importance.
- Used SHAP for global and individual prediction explanations.
- Compared feature importance rankings across different methods.
- Verified the consistency of SHAP explanations with model predictions.

### 5.7 Model Deployment

- Developed an interactive web application using Streamlit.
- Integrated customer inputs, feature engineering, and credit default prediction.
- Displayed risk categories, probability scores, SHAP waterfall plots, and feature-level explanations.

### 5.8 Code Modularization and Reproducibility

- Organized feature engineering, prediction, and explainability into separate Python modules.
- Tested individual modules and their integration with the application.
- Documented required Python packages and their versions in requirements.txt.

## 6. Model Performance and Evaluation

Multiple machine learning models were evaluated to identify a suitable model for credit default prediction. Model comparison was based on cross-validation ROC-AUC scores and classification performance metrics.

### 6.1 Model Comparison

| Model | Mean Cross-Validation ROC-AUC |
|---|---:|
| Logistic Regression | 0.7579 |
| Decision Tree | 0.7690 |
| Random Forest | 0.7844 |
| XGBoost | 0.7820 |

Random Forest achieved the highest mean ROC-AUC among the initial models.

### 6.2 Hyperparameter Tuning Results

| Model | Cross-Validation ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| Original Random Forest | 0.7844 | 0.7772 |
| Tuned Random Forest | 0.7853 | 0.7756 |

Although the tuned model achieved a slightly higher cross-validation score, the original Random Forest achieved a higher test ROC-AUC and was retained for application development.

### 6.3 Final Model Performance

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 76.78% |
| Precision | 48.05% |
| Recall | 61.27% |
| F1-Score | 53.86% |
| ROC-AUC | 0.7772 |
| Classification Threshold | 0.50 |

### 6.4 Confusion Matrix

| Actual Class | Predicted Non-default | Predicted Default |
|---|---:|---:|
| Non-default | 3,794 | 879 |
| Default | 514 | 813 |

### 6.5 Performance Interpretation

The final Random Forest model achieved an accuracy of 76.78% and a ROC-AUC score of 0.7772, indicating its ability to distinguish between defaulting and non-defaulting customers.

The recall score of 61.27% indicates that the model correctly identified approximately 61% of actual defaulting customers. However, the precision score of 48.05% shows that a considerable proportion of predicted defaults were false positives.

The results demonstrate the potential of machine learning for credit risk assessment while highlighting opportunities for further improvement.

Since test-set performance influenced the final model selection, independent validation is required to establish generalizability.
 
## 7. Explainable AI (XAI)

Explainable AI techniques were applied to improve model transparency and understand how customer characteristics influence predicted credit default risk.

### 7.1 Feature Importance Methods

Three feature importance methods were implemented:

- Random Forest Feature Importance: Measures the contribution of features to reducing impurity during model training.
- Permutation Feature Importance: Measures the decrease in model performance when individual features are randomly shuffled.
- SHAP (SHapley Additive exPlanations): Measures the contribution of individual features to model predictions.

### 7.2 Global Explainability

Global SHAP analysis was performed on a sample of 500 test customers to identify the most influential features across multiple predictions.

The five most important features identified through SHAP analysis were:

| Rank | Feature | Description |
|---|---|---|
| 1 | DELAY_COUNT | Number of delayed repayment months |
| 2 | PAY_0 | September repayment status |
| 3 | PAY_2 | August repayment status |
| 4 | CREDIT_UTILIZATION | Credit utilization ratio |
| 5 | LIMIT_BAL | Customer credit limit |

The findings highlight the importance of repayment behavior and credit utilization in the model's credit default predictions.

### 7.3 Local Explainability

Individual SHAP explanations were generated for low-risk, moderate-risk, and high-risk customers.

SHAP waterfall plots were used to demonstrate how individual features increase or decrease the predicted default probability relative to the model's baseline value.

Feature-level explanations were also integrated into the Streamlit application.

### 7.4 Feature Importance Ranking Agreement

Spearman rank correlation was used to examine the agreement between the three feature importance methods.

| Comparison | Spearman Correlation |
|---|---:|
| Random Forest and SHAP | 0.9341 |
| Random Forest and Permutation Importance | 0.8040 |
| Permutation Importance and SHAP | 0.7595 |

Eight features appeared among the top ten important features across all three methods, indicating substantial agreement in their importance rankings.

### 7.5 SHAP Explanation Verification

SHAP additivity was verified by reconstructing the predicted default probability using the baseline value and individual feature contributions.

The reconstructed probabilities were consistent with the model predictions for the evaluated sample.

### 7.6 Explainability Limitations

- SHAP explains model predictions rather than causal relationships.
- Global SHAP analysis was based on a sample of 500 test customers.
- Individual explanations depend on customer characteristics and the trained model.
- Agreement between feature importance methods does not establish causal importance or model accuracy.

## 8. Application Development and Deployment

An interactive web application was developed using Streamlit to demonstrate the practical implementation of the trained Random Forest model and Explainable AI techniques.

The application allows users to enter customer information, generate credit default predictions, and understand the factors influencing individual predictions.

### 8.1 Application Features

- Customer Information: Collects demographic and financial information through an interactive user interface.
- Repayment History: Accepts monthly repayment status, bill amounts, and payment amounts.
- Automated Feature Engineering: Calculates the four engineered features from customer inputs.
- Financial Summary: Displays average bill amount, average payment amount, credit utilization, and delayed repayment months.
- Credit Risk Prediction: Generates estimated default and non-default probabilities.
- Risk Classification: Categorizes customers into low, moderate, and high-risk groups.
- Interactive Visualization: Displays the predicted default probability through a Plotly gauge chart.
- Individual Explainability: Generates SHAP waterfall plots and feature-level explanations.
- Explanation Verification: Checks the consistency of SHAP contributions with the model prediction.

### 8.2 Risk Classification Criteria

| Risk Category | Predicted Default Probability |
|---|---|
| Low Risk | Below 30% |
| Moderate Risk | 30% to below 70% |
| High Risk | 70% and above |

These risk categories are based on illustrative thresholds and are separate from the binary classification threshold of 0.50.

### 8.3 Application Architecture

The application follows a modular architecture that separates the user interface, feature engineering, model prediction, and explainability.

This structure improves code readability, maintainability, and testing.

### 8.4 Application Preview

The application provides an interactive interface for customer credit risk assessment, prediction visualization, and individual model explanations.

#### Application Interface
![Application Interface](Application_interface.png)

#### Customer Financial Summary
![Customer Financial Summary](Customer_financial_summary.png)

#### Credit Risk Prediction
![Credit Risk Prediction](Credit_risk_prediction.png)

#### SHAP Waterfall Plot
![SHAP Waterfall Plot](SHAP_waterfall_plot.png)

#### Feature-Level Explanation
![Feature-Level Explanation](Feature-level_explanation.png)

### 8.5 Deployment Status

The application has been developed and tested locally using Streamlit. It is intended for educational and research purposes rather than real-world lending decisions.

## 9. Technology Stack

The project uses Python and open-source libraries for data analysis, machine learning, model explainability, and application development.

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Statistical Analysis | SciPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Hyperparameter Optimization | RandomizedSearchCV |
| Explainable AI | SHAP, Permutation Feature Importance |
| Model Serialization | Joblib |
| Application Development | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |
| Environment Management | Anaconda |
| Dependency Management | pip, requirements.txt |
| Documentation | Markdown |

## 10. Project Directory Structure

```text
Credit_Risk_Ai/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── final_random_forest.pkl
│   └── final_model_config.json
│
├── notebooks/
│
├── outputs/
│   └── explainability/
│
├── reports/
│
├── results/
│
├── src/
│   ├── __init__.py
│   ├── feature_engineering.py
│   ├── predictor.py
│   └── explainability.py
│
├── test_modules.py
├── requirements.txt
└── README.md
```

### 10.1 Directory and File Description

| Directory or File | Description |
|---|---|
| app/ | Streamlit application and user interface |
| data/ | Raw and processed datasets |
| models/ | Trained machine learning models and configurations |
| notebooks/ | Data analysis, model development, and evaluation notebooks |
| outputs/ | Visualizations and explainability results |
| reports/ | Project reports and analytical documentation |
| results/ | Model evaluation results |
| src/ | Reusable Python modules |
| test_modules.py | Testing script for individual Python modules |
| requirements.txt | Required Python packages and versions |
| README.md | Main project documentation |

## 11. Installation and Usage

### 11.1 Prerequisites

- Python 3.14 (development environment)
- pip package manager
- Git (for cloning the repository)

### 11.2 Download the Project

Download the project repository and open the Credit_Risk_Ai folder in a terminal or command prompt.

### 11.3 Create a Virtual Environment

Creating a separate virtual environment is recommended to avoid dependency conflicts.

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 11.4 Install Required Dependencies

Install the required Python packages using the following command:

```bash
python -m pip install -r requirements.txt
```

### 11.5 Run the Streamlit Application

Execute the following command from the main project directory:

```bash
python -m streamlit run app/app.py
```

Open the local application in a web browser using the URL displayed in the terminal.

### 11.6 Use the Application

1. Enter customer demographic and financial information.
2. Provide monthly repayment status, bill amounts, and payment amounts.
3. Review the automatically generated financial summary.
4. Click Predict Credit Risk.
5. Review the predicted default probability and risk category.
6. Explore the SHAP waterfall plot and feature-level explanations.
7. Check the SHAP explanation verification result.

### 11.7 Run the Analysis Notebooks

Launch Jupyter Notebook using:

```bash
python -m notebook
```

Navigate to the notebooks directory and execute the notebooks in chronological order.

### 11.8 Run Module Tests

Verify the functionality of the feature engineering, prediction, and explainability modules using:

```bash
python test_modules.py
```
## 12. Project Limitations

Despite the promising results, the project has several limitations that should be considered when interpreting model predictions.

### 12.1 Dataset Limitations

- The dataset contains historical credit card information from Taiwan in 2005.
- The findings may not generalize to current financial markets or other geographical regions.
- The dataset contains a limited set of customer characteristics and financial indicators.

### 12.2 Model Limitations

- The dataset is imbalanced, with a smaller proportion of defaulting customers.
- The model does not identify all defaulting customers and generates false-positive predictions.
- Predicted default probabilities have not been calibrated.
- Test-set performance influenced the final model selection. Independent validation is therefore required.

### 12.3 Explainability Limitations

- SHAP explanations describe model behavior rather than causal relationships.
- Global SHAP analysis was conducted on a sample of 500 test customers.
- Agreement between feature importance methods does not guarantee model reliability or predictive accuracy.

### 12.4 Application Limitations

- Risk categories are based on illustrative thresholds rather than established banking standards.
- The model has not been evaluated for fairness across demographic groups.
- The Streamlit application has been tested locally but not in a production environment.
- The application is intended for educational and research purposes and should not be used for actual lending decisions.

## 13. Future Scope and Improvements

The project can be further improved through the following developments:

- Recent and Diverse Data: Evaluate the model using more recent credit datasets from different geographical regions.
- Independent Model Validation: Assess model performance on unseen external datasets to evaluate generalizability.
- Probability Calibration: Apply calibration techniques to improve the reliability of predicted default probabilities.
- Threshold Optimization: Identify suitable classification thresholds based on business requirements and the costs of incorrect predictions.
- Model Fairness: Evaluate potential prediction bias across demographic groups.
- Advanced Model Development: Explore additional machine learning algorithms and optimization techniques.
- Batch Prediction: Extend the application to assess multiple customers through CSV file uploads.
- Cloud Deployment: Deploy the application on a cloud platform to improve accessibility.
- Model Monitoring: Monitor prediction performance and changes in customer data over time.

## 14. Conclusion

This project demonstrates the development of an end-to-end machine learning system for credit default prediction using the UCI Default of Credit Card Clients dataset.

Through data analysis, feature engineering, model comparison, and hyperparameter tuning, Random Forest was selected as the final model. It achieved an accuracy of 76.78%, a recall of 61.27%, and a ROC-AUC score of 0.7772 on the test dataset.

Explainable AI techniques provided insights into the factors influencing credit default predictions. Repayment history, delayed repayment months, credit utilization, and credit limit emerged as important predictive features.

The trained model was integrated into an interactive Streamlit application that combines credit risk assessment, probability visualization, and individual SHAP explanations.

The modular code structure and documented dependencies improve project maintainability and support reproducibility.

Overall, the project demonstrates the practical integration of machine learning, explainable AI, and application development for financial risk analytics. Further independent validation, probability calibration, and fairness assessment are necessary before considering real-world financial applications.

## 15. References and Acknowledgements

### 15.1 Dataset Reference

- UCI Machine Learning Repository. Default of Credit Card Clients Dataset.
  https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

- Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473–2480.

### 15.2 Methodological References

- Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.

- Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems, 30.

### 15.3 Technical Documentation

- Pandas: https://pandas.pydata.org/docs/
- NumPy: https://numpy.org/doc/
- Scikit-learn: https://scikit-learn.org/stable/
- XGBoost: https://xgboost.readthedocs.io/
- SHAP: https://shap.readthedocs.io/
- Streamlit: https://docs.streamlit.io/
- Plotly: https://plotly.com/python/
- SciPy: https://docs.scipy.org/doc/scipy/

### 15.4 Acknowledgements

The UCI Machine Learning Repository and the original dataset contributors are acknowledged for making the credit card default dataset publicly available.

The developers and contributors of the open-source Python libraries are also acknowledged for providing tools that support data analysis, machine learning, model explainability, and application development.

## 16. Author

**Mohammad Asim**

- M.S. Data Science and Artificial Intelligence
- B.Sc.(Hons.) Economics with Minor in Statistics and Mathematics
- Aligarh Muslim University, India

### Areas of Interest

- Data Science and Analytics
- Machine Learning
- Artificial Intelligence
- Explainable AI
- Statistical Modelling
- Financial Risk Analytics

### Professional Profiles

### Professional Profiles

- LinkedIn: [LinkedIn Profile](https://www.linkedin.com/in/moasim09)
- GitHub: [GitHub Profile](https://github.com/moasim09)

## 17. License

The original source code of this project is licensed under the
MIT License.

See the [LICENSE](LICENSE) file for the complete license terms.

The Default of Credit Card Clients dataset is licensed separately
under the Creative Commons Attribution 4.0 International
(CC BY 4.0) License.

Third-party libraries and resources remain subject to their
respective licenses.





