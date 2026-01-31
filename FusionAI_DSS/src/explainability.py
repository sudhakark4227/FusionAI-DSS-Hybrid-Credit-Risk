import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

class Explainability:
    def __init__(self, model, model_type='tree'):
        self.model = model
        self.model_type = model_type
        self.explainer = None
        
    def fit_explainer(self, X_train):
        if self.model_type == 'tree':
            # For Random Forest / XGBoost
            self.explainer = shap.TreeExplainer(self.model.model)
        else:
            # For DL or generic (slower)
            # using a background sample for kernel explainer if needed, but avoiding for now for simplicity
             # straightforward for sklearn models, complex for others. 
             # We will stick to TreeExplainer as it is most requested for "Explainable AI" in tabular data.
             pass
             
    def plot_summary(self, X_test):
        if self.explainer is None:
            return "Explainer not fitted"
            
        shap_values = self.explainer.shap_values(X_test)
        
        # Handle binary classification case where shap_values might be a list
        if isinstance(shap_values, list):
            shap_values = shap_values[1] # Positive class
            
        plt.figure()
        shap.summary_plot(shap_values, X_test, show=False)
        return plt.gcf()

    def plot_force(self, X_instance):
        """
        Returns a matplotlib figure for force plot of a single instance is tricky in non-interactive backend.
        Usually force_plot is JS. We might skip force_plot for static image, or use waterfall.
        """
        if self.explainer is None:
            return None
            
        shap_values = self.explainer.shap_values(X_instance)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
            
        # Waterfall is better for single prediction explanation
        # Requires shap > 0.36
        try:
             # Need expected value
            explainer_expected_value = self.explainer.expected_value
            if isinstance(explainer_expected_value, list) or isinstance(explainer_expected_value, np.ndarray):
                explainer_expected_value = explainer_expected_value[1]
            
            plt.figure()
            shap.plots.waterfall(shap.Explanation(values=shap_values[0], 
                                                base_values=explainer_expected_value, 
                                                data=X_instance.iloc[0], 
                                                feature_names=X_instance.columns),
                                                show=False)
            return plt.gcf()
        except:
            return None
