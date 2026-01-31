import numpy as np
from sklearn.metrics import classification_report, roc_auc_score

class HybridModel:
    def __init__(self, ml_model, dl_model, weights=(0.5, 0.5)):
        self.ml_model = ml_model
        self.dl_model = dl_model
        self.weights = weights # (ml_weight, dl_weight)
        
    def predict_proba(self, X):
        ml_proba = self.ml_model.predict_proba(X)
        dl_proba = self.dl_model.predict_proba(X)
        
        # Weighted Average
        final_proba = (ml_proba * self.weights[0]) + (dl_proba * self.weights[1])
        return final_proba
        
    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        return (proba > threshold).astype(int)
        
    def evaluate(self, X_test, y_test):
        proba = self.predict_proba(X_test)
        preds = (proba > 0.5).astype(int)
        print("Hybrid Model Evaluation:")
        print(classification_report(y_test, preds))
        print("ROC AUC:", roc_auc_score(y_test, proba))
        return roc_auc_score(y_test, proba)
