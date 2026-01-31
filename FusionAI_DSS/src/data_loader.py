import pandas as pd
import numpy as np

def generate_synthetic_data(n_samples=2000, random_state=42):
    """
    Generates a synthetic dataset for Credit Risk Assessment.
    
    Args:
        n_samples (int): Number of samples to generate.
        random_state (int): Random seed for reproducibility.
        
    Returns:
        pd.DataFrame: DataFrame containing features and target variable.
    """
    np.random.seed(random_state)
    
    # Generate features
    age = np.random.randint(21, 70, n_samples)
    annual_income = np.random.normal(50000, 15000, n_samples)
    credit_score = np.random.normal(650, 50, n_samples)
    loan_amount = np.random.uniform(5000, 50000, n_samples)
    loan_duration_months = np.random.choice([12, 24, 36, 48, 60], n_samples)
    dti_ratio = np.random.uniform(0.1, 0.6, n_samples)  # Debt-to-Income Ratio
    existing_loans = np.random.randint(0, 4, n_samples)
    
    # Create DataFrame
    data = pd.DataFrame({
        'Age': age,
        'Annual_Income': annual_income,
        'Credit_Score': credit_score,
        'Loan_Amount': loan_amount,
        'Loan_Duration_Months': loan_duration_months,
        'DTI_Ratio': dti_ratio,
        'Existing_Loans': existing_loans
    })
    
    # Define a complex relationship for the target variable (Risk)
    # High risk probability increases with:
    # Low Income, Low Credit Score, High Loan Amount, High DTI, High Existing Loans
    
    risk_prob = (
        (750 - data['Credit_Score']) / 200 +
        (data['Loan_Amount'] / 50000) * 1.5 +
        (data['DTI_Ratio']) * 2.0 -
        (data['Annual_Income'] / 100000) * 0.5 +
        (data['Existing_Loans'] * 0.2)
    )
    
    # Normalize probabilities roughly to 0-1 range sigmoid-ish
    risk_prob = 1 / (1 + np.exp(-(risk_prob - 2.5))) # Shift and squash
    
    # Assign target based on probability
    data['Default'] = np.random.binomial(1, risk_prob)
    
    # Clean up negatives/unusual values
    data['Annual_Income'] = data['Annual_Income'].clip(lower=10000)
    data['Credit_Score'] = data['Credit_Score'].clip(lower=300, upper=850)
    
    return data

if __name__ == "__main__":
    df = generate_synthetic_data()
    print(df.head())
    print(df['Default'].value_counts())
    df.to_csv("c:/Users/linge/OneDrive/Desktop/AutoMind/FusionAI_DSS/data/credit_risk_dataset.csv", index=False)
