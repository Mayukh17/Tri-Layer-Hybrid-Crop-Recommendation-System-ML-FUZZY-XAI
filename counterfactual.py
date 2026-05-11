"""
Layer 3 – Counterfactual Explanations

Novel contribution: Generates "what-if" scenarios showing the minimal
changes needed to get a different crop recommendation.

This is particularly valuable for farmers because it answers questions like:
"What would I need to change to grow Rice instead of Maize?"
"""

import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class CounterfactualExplainer:
    """Generates counterfactual explanations for crop recommendations.

    Uses a gradient-free perturbation-based approach that:
    1. Identifies features with highest influence (from SHAP)
    2. Perturbs them within realistic ranges
    3. Finds minimal changes that flip the prediction
    """

    def __init__(self):
        self.feature_names = None
        self.feature_ranges = None
        self.fitted = False

    def fit(self, X_train, feature_names):
        """Learn realistic feature ranges from training data.

        Args:
            X_train: training data (DataFrame)
            feature_names: list of feature names
        """
        self.feature_names = feature_names
        self.feature_ranges = {}

        for feat in feature_names:
            if feat in X_train.columns:
                values = X_train[feat].values
                self.feature_ranges[feat] = {
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "p10": float(np.percentile(values, 10)),
                    "p90": float(np.percentile(values, 90)),
                }

        self.fitted = True
        print("  [Counterfactual] Explainer initialized with feature ranges.")

    def generate_counterfactuals(self, sample, predict_fn, current_pred,
                                  target_class=None, n_counterfactuals=None,
                                  feature_importance=None):
        """Generate counterfactual examples.

        Args:
            sample: original input (1D array or Series)
            predict_fn: function that takes (n_samples, n_features) → predictions
            current_pred: current predicted class (string)
            target_class: desired alternative class (string, or None for any)
            n_counterfactuals: how many to generate
            feature_importance: list of (feature, importance) to guide search

        Returns:
            counterfactuals: list of dicts, each containing:
                - changed_features: {feature: (old_value, new_value)}
                - new_prediction: the prediction after changes
                - new_confidence: confidence of new prediction
                - n_changes: number of features changed
                - total_change_magnitude: sum of normalized changes
        """
        assert self.fitted, "Call fit() first."
        n_cf = n_counterfactuals or config.COUNTERFACTUAL_COUNT

        if hasattr(sample, 'values'):
            original = sample.values.flatten().copy()
        else:
            original = np.array(sample).flatten().copy()

        # Determine feature search order (most important first)
        if feature_importance:
            search_order = [f for f, _ in feature_importance 
                           if f in self.feature_names]
        else:
            search_order = list(self.feature_names)

        # Map feature names to indices
        feat_to_idx = {f: i for i, f in enumerate(self.feature_names)}

        counterfactuals = []
        n_attempts = 0
        max_attempts = 500

        # Strategy: perturb 1, 2, then 3 features at a time
        for n_changes in range(1, min(4, len(search_order)) + 1):
            if len(counterfactuals) >= n_cf:
                break

            # Try combinations of features to change
            from itertools import combinations
            for feat_combo in combinations(search_order[:7], n_changes):
                if len(counterfactuals) >= n_cf or n_attempts >= max_attempts:
                    break

                # Try different perturbation levels
                for direction in ["increase", "decrease", "extreme_high", "extreme_low"]:
                    if len(counterfactuals) >= n_cf or n_attempts >= max_attempts:
                        break

                    n_attempts += 1
                    candidate = original.copy()
                    changes = {}

                    for feat in feat_combo:
                        idx = feat_to_idx.get(feat)
                        if idx is None:
                            continue

                        frange = self.feature_ranges.get(feat)
                        if frange is None:
                            continue

                        old_val = candidate[idx]
                        if direction == "increase":
                            new_val = old_val + frange["std"]
                        elif direction == "decrease":
                            new_val = old_val - frange["std"]
                        elif direction == "extreme_high":
                            new_val = frange["p90"]
                        elif direction == "extreme_low":
                            new_val = frange["p10"]

                        # Clip to realistic range
                        new_val = np.clip(new_val, frange["min"], frange["max"])
                        candidate[idx] = new_val
                        changes[feat] = (float(old_val), float(new_val))

                    # Check if prediction changed
                    candidate_2d = candidate.reshape(1, -1)
                    try:
                        pred_proba = predict_fn(candidate_2d)
                        new_pred_idx = np.argmax(pred_proba[0])
                        new_conf = float(pred_proba[0][new_pred_idx])

                        # We need a mapping from index to class name
                        # This is handled by the caller
                        pred_changed = new_pred_idx != np.argmax(
                            predict_fn(original.reshape(1, -1))[0]
                        )

                        if pred_changed:
                            # Calculate change magnitude
                            total_change = 0
                            for feat, (old_v, new_v) in changes.items():
                                frange = self.feature_ranges[feat]
                                feat_range = frange["max"] - frange["min"]
                                if feat_range > 0:
                                    total_change += abs(new_v - old_v) / feat_range

                            counterfactuals.append({
                                "changed_features": changes,
                                "new_prediction_idx": int(new_pred_idx),
                                "new_confidence": new_conf,
                                "n_changes": len(changes),
                                "total_change_magnitude": total_change,
                                "candidate_values": candidate.copy(),
                            })
                    except Exception:
                        continue

        # Sort by minimal changes, then by change magnitude
        counterfactuals.sort(key=lambda x: (x["n_changes"], x["total_change_magnitude"]))

        return counterfactuals[:n_cf]

    def explain_as_text(self, counterfactuals, crop_classes):
        """Convert counterfactuals to farmer-friendly text.

        Args:
            counterfactuals: list from generate_counterfactuals()
            crop_classes: list of crop class names

        Returns:
            text: human-readable explanation
        """
        if not counterfactuals:
            return "No alternative scenarios found with minimal changes."

        lines = ["🔄 What-If Scenarios (Alternative Recommendations):", ""]

        for i, cf in enumerate(counterfactuals, 1):
            new_crop = crop_classes[cf["new_prediction_idx"]] \
                if cf["new_prediction_idx"] < len(crop_classes) else "Unknown"
            lines.append(f"  Scenario {i}: → {new_crop} "
                        f"(confidence: {cf['new_confidence']:.1%})")

            for feat, (old_val, new_val) in cf["changed_features"].items():
                direction = "↑" if new_val > old_val else "↓"
                lines.append(f"    • Change {feat}: {old_val:.1f} → {new_val:.1f} {direction}")

            lines.append("")

        return "\n".join(lines)
