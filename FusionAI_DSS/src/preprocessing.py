import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def preprocess_train(self, df, target_col='Default', test_size=0.2, random_state=42):
        """
        Preprocesses data, fits scaler, and splits into train/test.
        """
        X = df.drop(columns=[target_col])
        y = df[target_col]
        self.feature_names = X.columns.tolist()
        
        # Split first to avoid data leakage (fit scaler on train only)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame for easier handling later (optional, but good for indices)
        X_train_df = pd.DataFrame(X_train_scaled, columns=self.feature_names)
        X_test_df = pd.DataFrame(X_test_scaled, columns=self.feature_names)
        
        return X_train_df, X_test_df, y_train, y_test
    
    def preprocess_new(self, df):
        """
        Preprocesses new data using the fitted scaler.
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call preprocess_train first.")
        
        # Ensure columns match
        df = df[self.feature_names]
        scaled = self.scaler.transform(df)
        return pd.DataFrame(scaled, columns=self.feature_names)
        
    def save(self, filepath):
        joblib.dump(self.scaler, filepath)
        
    def load(self, filepath, feature_names):
        self.scaler = joblib.load(filepath)
        self.feature_names = feature_names

if __name__ == "__main__":
    from data_loader import generate_synthetic_data
    df = generate_synthetic_data()
    processor = DataPreprocessor()
    X_train, X_test, y_train, y_test = processor.preprocess_train(df)
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
