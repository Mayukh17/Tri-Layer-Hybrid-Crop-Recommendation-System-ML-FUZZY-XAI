"""
Layer 3 – LIME Explainer

Provides local interpretable model-agnostic explanations for individual
crop predictions, complementing SHAP with a different perspective.
"""

import numpy as np
from lime.lime_tabular import LimeTabularExplainer
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class LIMEExplainer:
    """LIME-based local explanation generator.

    For each prediction, LIME:
    1. Generates perturbed neighbors around the input
    2. Fits a local linear model on the neighbors
    3. Reports feature weights from the local model as explanations
    """

    def __init__(self):
        self.explainer = None
        self.feature_names = None
        self.class_names = None
        self.fitted = False

    def fit(self, X_train, feature_names, class_names):
        """Initialize LIME explainer.

        Args:
            X_train: training data (numpy array or DataFrame)
            feature_names: list of feature names
            class_names: list of class names
        """
        self.feature_names = feature_names
        self.class_names = class_names

        training_data = X_train.values if hasattr(X_train, 'values') else X_train

        self.explainer = LimeTabularExplainer(
            training_data=training_data,
            feature_names=feature_names,
            class_names=class_names,
            mode="classification",
            discretize_continuous=True,
            random_state=config.RANDOM_STATE,
        )

        self.fitted = True
        print("  [LIME] Explainer initialized.")

    def explain_instance(self, sample, predict_fn, predicted_class_idx=None,
                         num_features=None):
        """Generate LIME explanation for a single sample.

        Args:
            sample: 1D array of feature values
            predict_fn: model.predict_proba function
            predicted_class_idx: class to explain
            num_features: number of top features to include

        Returns:
            explanation: dict containing:
                - feature_weights: list of (feature_desc, weight) tuples
                - local_prediction: LIME's local model prediction
                - intercept: local model intercept
                - r_squared: local model fit quality
                - positive_rules: features supporting the prediction
                - negative_rules: features opposing the prediction
        """
        assert self.fitted, "Call fit() first."
        num_features = num_features or config.LIME_NUM_FEATURES

        if hasattr(sample, 'values'):
            sample_arr = sample.values.flatten()
        else:
            sample_arr = np.array(sample).flatten()

        # Generate LIME explanation
        exp = self.explainer.explain_instance(
            sample_arr,
            predict_fn,
            num_features=num_features,
            top_labels=3,
        )

        # Extract explanation for the predicted class
        if predicted_class_idx is not None and predicted_class_idx in exp.available_labels():
            label = predicted_class_idx
        else:
            label = exp.available_labels()[0]

        feature_weights = exp.as_list(label=label)
        local_pred = exp.local_pred[0] if hasattr(exp, 'local_pred') else None

        # Get intercept and R² from local model
        try:
            intercept = float(exp.intercept[label])
            r_squared = float(exp.score) if hasattr(exp, 'score') else None
        except (KeyError, IndexError, AttributeError):
            intercept = None
            r_squared = None

        # Separate positive and negative contributions
        positive_rules = [(f, w) for f, w in feature_weights if w > 0]
        negative_rules = [(f, w) for f, w in feature_weights if w < 0]

        return {
            "feature_weights": feature_weights,
            "local_prediction": local_pred,
            "intercept": intercept,
            "r_squared": r_squared,
            "positive_rules": positive_rules,
            "negative_rules": negative_rules,
            "explained_class": self.class_names[label] if label < len(self.class_names) else str(label),
        }

    def explain_as_text(self, explanation):
        """Convert LIME explanation to farmer-friendly text.

        Args:
            explanation: dict from explain_instance()

        Returns:
            text: human-readable explanation string
        """
        lines = [f"Why {explanation['explained_class']}?"]
        lines.append("")

        if explanation["positive_rules"]:
            lines.append("✅ Supporting factors:")
            for feature_desc, weight in explanation["positive_rules"]:
                lines.append(f"   • {feature_desc} (influence: +{weight:.3f})")

        if explanation["negative_rules"]:
            lines.append("\n⚠️ Opposing factors:")
            for feature_desc, weight in explanation["negative_rules"]:
                lines.append(f"   • {feature_desc} (influence: {weight:.3f})")

        if explanation["r_squared"] is not None:
            lines.append(f"\n📊 Local model fit: R² = {explanation['r_squared']:.3f}")

        return "\n".join(lines)
