# FusionAI DSS: Hybrid Machine Learning Framework

## Overview
FusionAI DSS is an intelligent Decision Support System (DSS) designed for Credit Risk Assessment. It leverages a hybrid approach combining Traditional Machine Learning (Random Forest) and Deep Learning (Neural Networks) to achieve robust prediction performance. It includes an explainability module (SHAP) to provide transparent reasoning for model decisions, bridging the gap between "black box" AI and actionable business insights.

## Key Features
- **Hybrid Fusion Architecture**: Combines strengths of ensemble bagging (RF) and feature representation learning (DL).
- **Explainable AI (XAI)**: Uses SHAP (SHapley Additive exPlanations) to justify loan approval/rejection decisions.
- **Interactive Dashboard**: Streamlit-based interface for real-time analyst interaction.
- **Modular Design**: strictly separated data processing, modeling, and application layers.

## Technology Stack
- **Languages**: Python 3.9+
- **ML/DL**: Scikit-Learn, TensorFlow/Keras, XGBoost (optional)
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, SHAP
- **App Framework**: Streamlit

## Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
### 1. Training the Models
Run the main pipeline to generate data, preprocess, and train models:
```bash
python src/main.py
```
This will save trained models to the `models/` directory.

### 2. Running the Dashboard
Launch the decision support interface:
```bash
streamlit run app/dashboard.py
```

## Structure
- `data/`: Contains raw and processed datasets.
- `models/`: Stores serialized model files (.pkl, .h5).
- `src/`: Source code for data loading, preprocessing, models, and explainability.
- `app/`: Dashboard application code.
- `docs/`: Project documentation and reports.
