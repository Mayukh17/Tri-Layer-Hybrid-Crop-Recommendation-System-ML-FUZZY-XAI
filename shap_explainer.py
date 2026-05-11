"""
Layer 3 – SHAP Explainer

Uses TreeSHAP for efficient computation of Shapley values,
providing both global feature importance and local (per-sample) explanations.
"""

import numpy as np
import shap
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class SHAPExplainer:
    """SHAP-based explainability for the ML ensemble.

    Provides:
    - Global feature importance across all crops
    - Local feature contributions for individual predictions
    - Feature interaction effects
    """

    def __init__(self):
        self.explainer = None
        self.base_values = None
        self.feature_names = None
        self.fitted = False

    def fit(self, model, X_train, feature_names=None):
        """Initialize SHAP explainer with training data background.

        Args:
            model: trained model (must support predict_proba)
            X_train: training data (DataFrame or array)
            feature_names: list of feature names
        """
        self.feature_names = feature_names or list(X_train.columns)

        # Use a sample of training data as background
        n_background = min(config.SHAP_MAX_SAMPLES, len(X_train))
        if hasattr(X_train, 'sample'):
            background = X_train.sample(n_background, random_state=config.RANDOM_STATE)
        else:
            idx = np.random.RandomState(config.RANDOM_STATE).choice(
                len(X_train), n_background, replace=False
            )
            background = X_train[idx]

        # Use TreeExplainer if available (fast), else KernelExplainer
        try:
            self.explainer = shap.TreeExplainer(model)
            print("  [SHAP] Using TreeExplainer (fast)")
        except Exception:
            self.explainer = shap.KernelExplainer(model.predict_proba, background)
            print("  [SHAP] Using KernelExplainer (slower)")

        self.fitted = True

    def explain_instance(self, sample, predicted_class_idx=None):
        """Generate SHAP explanation for a single sample.

        Args:
            sample: 1D array or DataFrame row
            predicted_class_idx: index of predicted class (for multi-class)

        Returns:
            explanation: dict containing:
                - shap_values: SHAP values for the predicted class
                - feature_contributions: sorted (feature, value, contribution) tuples
                - base_value: expected model output
                - positive_features: features pushing toward this prediction
                - negative_features: features pushing away from this prediction
        """
        assert self.fitted, "Call fit() first."

        if hasattr(sample, 'values') and sample.ndim == 1:
            sample_2d = sample.values.reshape(1, -1)
        elif isinstance(sample, np.ndarray) and sample.ndim == 1:
            sample_2d = sample.reshape(1, -1)
        else:
            sample_2d = sample

        shap_values = self.explainer.shap_values(sample_2d)

        # Handle multi-class output format
        if isinstance(shap_values, list):
            # shap_values is list of arrays, one per class
            idx = predicted_class_idx if predicted_class_idx is not None else 0
            sv = shap_values[idx][0]
            base_val = self.explainer.expected_value
            if isinstance(base_val, (list, np.ndarray)):
                base_val = np.asarray(base_val).flat[idx]
        elif hasattr(shap_values, 'values'):
            # SHAP Explanation object
            if shap_values.values.ndim == 3:
                idx = predicted_class_idx or 0
                sv = shap_values.values[0, :, idx]
                bv = shap_values.base_values
                if bv.ndim > 1:
                    base_val = bv[0, idx]
                else:
                    base_val = bv[0]
            else:
                sv = shap_values.values[0]
                bv = shap_values.base_values
                base_val = bv[0] if hasattr(bv, '__len__') else bv
        else:
            sv = shap_values[0]
            base_val = self.explainer.expected_value
            if isinstance(base_val, (list, np.ndarray)):
                base_val = np.asarray(base_val).flat[0]

        # Ensure sv is 1D
        sv = np.asarray(sv).ravel()

        # Build feature contributions
        contributions = []
        for i, fname in enumerate(self.feature_names):
            feat_val = float(sample_2d[0, i])
            shap_val = float(sv[i])
            contributions.append((fname, feat_val, shap_val))

        # Sort by absolute SHAP value
        contributions.sort(key=lambda x: abs(x[2]), reverse=True)

        positive = [(f, v, s) for f, v, s in contributions if s > 0]
        negative = [(f, v, s) for f, v, s in contributions if s < 0]

        return {
            "shap_values": sv,
            "feature_contributions": contributions,
            "base_value": float(np.asarray(base_val).flat[0]),
            "positive_features": positive,
            "negative_features": negative,
        }

    def global_importance(self, X, max_samples=200):
        """Compute global feature importance using mean absolute SHAP values.

        Returns:
            importance: list of (feature_name, mean_abs_shap) sorted desc
        """
        assert self.fitted, "Call fit() first."

        if len(X) > max_samples:
            if hasattr(X, 'sample'):
                X = X.sample(max_samples, random_state=config.RANDOM_STATE)
            else:
                idx = np.random.RandomState(config.RANDOM_STATE).choice(
                    len(X), max_samples, replace=False)
                X = X[idx]

        shap_values = self.explainer.shap_values(X)

        # Average across classes if multi-class
        if isinstance(shap_values, list):
            avg_shap = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        elif hasattr(shap_values, 'values'):
            if shap_values.values.ndim == 3:
                avg_shap = np.mean(np.abs(shap_values.values), axis=(0, 2))
            else:
                avg_shap = np.mean(np.abs(shap_values.values), axis=0)
        else:
            avg_shap = np.mean(np.abs(shap_values), axis=0)

        if avg_shap.ndim > 1:
            avg_shap = np.mean(avg_shap, axis=0)

        importance = [(self.feature_names[i], float(avg_shap[i]))
                      for i in range(len(self.feature_names))]
        importance.sort(key=lambda x: x[1], reverse=True)

        return importance
