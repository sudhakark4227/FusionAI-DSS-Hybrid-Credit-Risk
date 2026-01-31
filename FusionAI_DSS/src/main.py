import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import generate_synthetic_data
from src.preprocessing import DataPreprocessor
from src.models.ml_model import MLModel
from src.models.dl_model import DLModel
import joblib
import pandas as pd

def main():
    print("Step 1: generating data...")
    data = generate_synthetic_data(n_samples=2000)
    
    # Save raw data
    os.makedirs('data', exist_ok=True)
    data.to_csv('data/credit_risk_dataset.csv', index=False)
    
    print("Step 2: Preprocessing...")
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_train(data)
    
    os.makedirs('models', exist_ok=True)
    preprocessor.save('models/preprocessor.pkl')
    
    print("Step 3: Training ML Model (Random Forest)...")
    ml_model = MLModel()
    ml_model.train(X_train, y_train)
    ml_model.evaluate(X_test, y_test)
    ml_model.save('models/ml_model.pkl')
    
    print("Step 4: Training DL Model (Neural Network)...")
    dl_model = DLModel(input_dim=X_train.shape[1])
    dl_model.train(X_train, y_train, epochs=20, batch_size=32)
    dl_model.evaluate(X_test, y_test)
    dl_model.save('models/dl_model.pkl')
    
    print("Training Complete. Models saved in 'models/' directory.")

if __name__ == "__main__":
    main()
