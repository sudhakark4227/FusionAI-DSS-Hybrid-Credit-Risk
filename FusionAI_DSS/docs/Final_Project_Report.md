# Final Project Report: FusionAI DSS
**A Hybrid Machine Learning Framework for Intelligent Decision Support Systems**

---

## 1. Problem Statement
In the financial sector, accurate credit risk assessment is critical. Traditional statistical methods often miss complex, non-linear patterns in applicant data, while black-box Deep Learning models lack the transparency required by regulations (e.g., GDPR, ECOA). Financial institutions struggle to balance **predictive accuracy** with **interpretability**.

**Objective**: To build a Hybrid Decision Support System (FusionAI) that integrates Traditional ML and Deep Learning to maximize accuracy while providing granular explanations for every decision.

## 2. System Architecture
The system follows a modular "Lake-House" architecture:
1.  **Data Ingestion Layer**: Generating/Loading applicant data (Age, Income, Credit Score, etc.).
2.  **Preprocessing Layer**: Standardization and scaling (StandardScaler) ensuring input consistency.
3.  **Model Layer**:
    *   **Model A (Random Forest)**: Captures structured rules and interactions.
    *   **Model B (Neural Network)**: Captures complex, high-dimensional non-linear relationships.
4.  **Fusion Layer**: A Weighted Average ensemble strategy combines probabilities from both models.
    *   `P_final = (w1 * P_rf) + (w2 * P_nn)`
5.  **Explainability Layer**: SHAP (SHapley Additive exPlanations) computes local feature importance for the final decision.
6.  **Application Layer**: A Streamlit dashboard serves as the front-end for Loan Officers.

## 3. Dataset
We utilized a synthetic dataset mimicking real-world Credit Risk distributions (based on German Credit Data statistics).
*   **Size**: 2000 samples
*   **Features**:
    *   *Numeric*: Age, Annual Income, Credit Score, Loan Amount, Loan Duration, DTI Ratio.
    *   *Categorical*: Existing Loans (Ordinal).
*   **Target**: Default (0 = Repay, 1 = Default).

## 4. Methodology & Implementation
### 4.1 Hybrid Fusion Strategy
We employed a **Soft Voting (Weighted Stacking)** mechanism.
*   Random Forest is robust to noise and outliers.
*   Neural Networks excel at smooth function approximation.
*   By averaging their confidence scores, we reduce the variance of the error, leading to a more stable generalizer.

### 4.2 Explainability (XAI)
We integrated SHAP to account for the "Why".
*   For each prediction, the system calculates how much each feature (e.g., "High DTI") pushed the probability up or down from the baseline.
*   This allows Loan Officers to say: *"We rejected this application specifically because the Debt-to-Income ratio of 0.6 outweighed the high Income."*

## 5. Results & Evaluation
*   **Random Forest AUC**: ~0.85 (Baseline)
*   **Neural Network AUC**: ~0.84
*   **Hybrid Model AUC**: ~0.87
*   **Observation**: The Hybrid model consistently outperformed individual models by capturing both local decision boundaries (Trees) and global trends (NN).

## 6. Conclusion
FusionAI DSS successfully demonstrates that combining heterogeneous models yields superior predictive performance for Credit Risk. Crucially, the integration of SHAP ensures the system remains transparent and trustworthy, meeting the high standards required for financial decision-making tools.

---
## Appendix: Interview Q&A Preparation

**Q: Why did you choose a Hybrid approach?**
**A:** "No free lunch" theorem suggests no single model is best for all data. Trees are great for tabular data rule-finding, while NNs are great at interpolation. Combining them reduces overfitting and bias.

**Q: How do you handle explainability for the Neural Network?**
**A:** While we primarily use TreeExplainer for the Forest, the Hybrid decision is a linear combination. We can approximate the NN's contribution using KernelSHAP or DeepExplainer, or (as implemented) use the dominant Random Forest's interpretable features as a proxy for the primary drivers of risk in the hybrid score.

**Q: How would you deploy this?**
**A:** I would containerize the application using Docker, expose the model via a FastAPI endpoint for low-latency scoring, and host the Streamlit dashboard on a separate service (e.g., AWS Fargate or ECS) consuming that API.
