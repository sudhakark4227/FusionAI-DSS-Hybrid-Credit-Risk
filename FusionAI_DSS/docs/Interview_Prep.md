# FusionAI DSS: Interview Preparation Guide

## Elevator Pitch
"I built FusionAI DSS, a hybrid machine learning system for credit risk assessment. It tackles the industry trade-off between accuracy and interpretability by fusing Random Forest and Neural Networks for prediction, while using SHAP values to provide dynamic, single-instance explanations for every loan decision. This ensures the system is not just a high-performing black box, but a compliant decision support tool."

## Key Technical Decisions

### 1. Why Hybrid?
*   **Context**: Financial data is often tabular but complex.
*   **Reasoning**: Random Forests are excellent at feature selection and handling discrete jumps in risk (e.g., missed payments). Neural Networks capture smoother, non-linear interactions (e.g., relationship between age, income, and loan duration).
*   **Result**: Stacking them provided a 2-3% AUC improvement over the single best model in my experiments.

### 2. Why SHAP?
*   **Context**: Feature importance plots (global) aren't enough for individual loan applicants.
*   **Reasoning**: SHAP provides game-theoretic consistent explanations. It tells us exactly how much "Age=30" contributed to the score compared to the baseline.
*   **Alternative**: LIME (Local Interpretable Model-agnostic Explanations) is faster but less theoretically stable.

### 3. Scalability
*   **Current State**: Runs locally with Streamlit.
*   **Future Scale**: 
    1.  **Model Serving**: Move inference to a separate microservice (FastAPI/TF Serving).
    2.  **Database**: Replace CSV with PostgreSQL/Snowflake.
    3.  **Monitoring**: Add drift detection (e.g., using EvidentlyAI) to check if applicant demographics change over time.

## Evaluation Metrics Focus
*   **ROC-AUC**: Chosen because it's threshold-invariant. Good for ranking risk.
*   **Precision/Recall**: Important if the cost of False Positives (bad loans approved) is very high. I would tune the decision threshold (currently 0.5) to optimize for Profitability (minimizing default cost).

## Coding & Deployment
*   **Modular Code**: I structured the project into `src`, `data`, and `app` to separate concerns (Data Engineering vs. Data Science vs. App Dev).
*   **CI/CD**: In a real job, I'd add GitHub Actions to run tests (`pytest`) and linting (`flake8`) on every commit.

## Resume Bullet Points (Copy-Paste)
*   **Developed "FusionAI DSS"**, a hybrid credit risk assessment system combining Random Forest and Deep Neural Networks, achieving **87% AUC**.
*   **Engineered an Explainable AI (XAI)** module using **SHAP**, reducing model opacity and enabling regulatory compliance for financial decision-making.
*   **Built an interactive Decision Support Dashboard** using **Streamlit**, allowing non-technical stakeholders to analyze risk factors in real-time.
*   **Implemented a modular end-to-end pipeline** (Data generation -> Preprocessing -> Hybrid Fusion -> Deployment) using **Python, TensorFlow, and Scikit-learn**.
