import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt

# Add parent directory to path to import src modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import DataPreprocessor
from src.models.ml_model import MLModel
from src.models.dl_model import DLModel
from src.models.fusion import HybridModel
from src.explainability import Explainability

# Page Config
st.set_page_config(page_title="FusionAI DSS", layout="wide")

st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

st.title("FusionAI: Intelligent Credit Risk DSS")
st.write("Hybrid Machine Learning Framework for Decision Support")

# Sidebar
st.sidebar.header("Applicant Profile")

def user_input_features():
    age = st.sidebar.slider("Age", 21, 70, 30)
    annual_income = st.sidebar.number_input("Annual Income ($)", 10000, 200000, 50000)
    credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
    loan_amount = st.sidebar.number_input("Loan Amount ($)", 1000, 50000, 10000)
    loan_duration = st.sidebar.selectbox("Loan Duration (Months)", [12, 24, 36, 48, 60])
    existing_loans = st.sidebar.slider("Existing Loans", 0, 5, 1)
    
    # Calculate DTI roughly (assuming monthly income = annual / 12)
    min_debt = 500 # Assume some base living cost/debt
    monthly_income = annual_income / 12
    # Let user specify DTI or calculated? Let's just ask for DTI or simplify.
    # To match model training, we need DTI_Ratio
    dti_ratio = st.sidebar.slider("Debt-to-Income Ratio (DTI)", 0.0, 1.0, 0.3)
    
    data = {
        'Age': age,
        'Annual_Income': annual_income,
        'Credit_Score': credit_score,
        'Loan_Amount': loan_amount,
        'Loan_Duration_Months': loan_duration,
        'DTI_Ratio': dti_ratio,
        'Existing_Loans': existing_loans
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Load Models
@st.cache_resource
def load_system():
    # Paths
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_dir = os.path.join(base_dir, 'models')
    
    if not os.path.exists(os.path.join(model_dir, 'ml_model.pkl')):
        st.error("Models not found! Please run 'src/main.py' first.")
        return None, None, None, None

    preprocessor = DataPreprocessor()
    preprocessor.load(os.path.join(model_dir, 'preprocessor.pkl'), feature_names=['Age', 'Annual_Income', 'Credit_Score', 'Loan_Amount', 'Loan_Duration_Months', 'DTI_Ratio', 'Existing_Loans'])
    
    ml_model = MLModel()
    ml_model.load(os.path.join(model_dir, 'ml_model.pkl'))
    
    dl_model = DLModel(input_dim=7) # 7 features
    dl_model.load(os.path.join(model_dir, 'dl_model.pkl'))
    
    return preprocessor, ml_model, dl_model

preprocessor, ml_model, dl_model = load_system()

if preprocessor is not None:
    # Preprocess Input
    input_scaled = preprocessor.preprocess_new(input_df)
    
    # Hybrid Prediction
    hybrid = HybridModel(ml_model, dl_model)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        ml_prob = ml_model.predict_proba(input_scaled)[0]
        st.info(f"ML Model Risk: {ml_prob:.2%}")
        
    with col2:
        dl_prob = dl_model.predict_proba(input_scaled)[0]
        st.info(f"DL Model Risk: {dl_prob:.2%}")
        
    with col3:
        final_prob = hybrid.predict_proba(input_scaled)[0]
        st.metric(label="Hybrid Risk Score", value=f"{final_prob:.2%}", delta=None)

    # Decision Logic
    st.subheader("Decision Support Analysis")
    threshold = 0.5
    decision = "REJECT" if final_prob > threshold else "APPROVE"
    color = "red" if decision == "REJECT" else "green"
    
    st.markdown(f"<h2 style='color: {color}; text-align: center;'>Recommendation: {decision}</h2>", unsafe_allow_html=True)
    
    # Explainability
    st.subheader("Why this decision?")
    st.write("Feature Contribution (SHAP values):")
    
    explainer = Explainability(ml_model)
    explainer.fit_explainer(None) # TreeExplainer doesn't need train data necessarily for RF, checks model attributes
    
    # Let's do it directly here using SHAP to be safe and interactive
    import shap
    explainer_shap = shap.TreeExplainer(ml_model.model)
    shap_values = explainer_shap.shap_values(input_scaled)
    
    # Handling binary classification shape
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
        base = explainer_shap.expected_value[1]
    elif len(shap_values.shape) == 3:
        # Shape is (samples, features, classes) -> (1, 7, 2)
        # We want class 1 (Default)
        sv = shap_values[0, :, 1]
        base = explainer_shap.expected_value[1]
    else:
        sv = shap_values[0]
        base = explainer_shap.expected_value
        
    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(shap.Explanation(values=sv, base_values=base, data=input_df.iloc[0], feature_names=input_df.columns), show=False)
    st.pyplot(fig)
    
    st.write("""
    **Interpretation:**
    - **Red bars** push the risk HIGHER (bad factors).
    - **Blue bars** push the risk LOWER (good factors).
    - The magnitude indicates the strength of the factor.
    """)
    
else:
    st.warning("Please train the models first by running `python src/main.py` in the terminal.")
