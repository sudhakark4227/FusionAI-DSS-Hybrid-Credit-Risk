from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

class DLModel:
    def __init__(self, input_dim):
        # MLPClassifier as a lightweight Neural Network alternative
        self.model = MLPClassifier(hidden_layer_sizes=(64, 32, 16),
                                   activation='relu',
                                   solver='adam',
                                   alpha=0.0001,
                                   batch_size='auto',
                                   learning_rate='constant',
                                   max_iter=200,
                                   random_state=42)
        
    def train(self, X_train, y_train, epochs=None, batch_size=None, validation_split=None):
        # epochs and batch_size are arguments kept for API compatibility but handled by max_iter/batch_size in init
        self.model.fit(X_train, y_train)
        
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
    
    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        return (proba > threshold).astype(int)
        
    def evaluate(self, X_test, y_test):
        preds = self.predict(X_test)
        proba = self.predict_proba(X_test)
        print("DL Model (Neural Network - MLP) Evaluation:")
        print(classification_report(y_test, preds))
        print("ROC AUC:", roc_auc_score(y_test, proba))
        return roc_auc_score(y_test, proba)
        
    def save(self, filepath):
        joblib.dump(self.model, filepath)
        
    def load(self, filepath):
        self.model = joblib.load(filepath)
