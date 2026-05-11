"""
Layer 2 – Confidence-Weighted Fusion

Novel contribution: Dynamically fuses ML predictions with fuzzy inference
using a confidence-weighted scheme that adapts based on:

1. ML prediction confidence (max probability)
2. Base model disagreement (from stacking ensemble)
3. Fuzzy rule activation strength

When ML models are confident and agree → trust ML more (α → 1)
When ML models disagree or are uncertain → trust fuzzy more (α → 0)
"""

import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class ConfidenceFusion:
    """Fuses ML ensemble predictions with fuzzy inference output.

    Fusion formula (per crop c):
        P_fused(c) = α_adaptive × P_ml(c) + (1 - α_adaptive) × S_fuzzy(c)

    Where α_adaptive ∈ [0, 1] is dynamically computed based on:
        α_adaptive = α_base × ml_confidence × (1 - disagreement)
    """

    def __init__(self, alpha_base=None):
        self.alpha_base = alpha_base or config.FUSION_ALPHA

    def fuse(self, ml_result, fuzzy_result, crop_classes):
        """Fuse ML and fuzzy predictions for a single sample.

        Args:
            ml_result: dict from StackingEnsemble.predict_with_details()
                       (single sample, i.e., index 0)
            fuzzy_result: dict from FuzzyInferenceSystem.infer()
            crop_classes: list of crop class names

        Returns:
            fused_result: dict containing:
                - fused_prediction: final crop recommendation
                - fused_probabilities: fused probability per crop
                - fused_confidence: confidence of final prediction
                - alpha_adaptive: the adaptive fusion weight used
                - ml_prediction: what ML said
                - fuzzy_prediction: what fuzzy said
                - agreement: whether ML and fuzzy agreed
        """
        # Extract ML components
        ml_proba = ml_result["probabilities"]   # shape: (n_classes,)
        ml_conf = float(np.max(ml_proba))
        ml_pred_idx = int(np.argmax(ml_proba))
        ml_pred = crop_classes[ml_pred_idx]
        disagreement = float(ml_result.get("disagreement_score", 0.0))

        # Extract fuzzy components
        fuzzy_scores = fuzzy_result["crop_scores"]
        fuzzy_pred = fuzzy_result["fuzzy_prediction"]

        # ── Compute adaptive alpha ──────────────────────────────────────
        # High ML confidence + low disagreement → trust ML more
        alpha_adaptive = self.alpha_base * ml_conf * (1 - disagreement * 0.5)
        alpha_adaptive = np.clip(alpha_adaptive, 0.1, 0.95)

        # ── Fuse probability distributions ──────────────────────────────
        fused_probs = {}
        for i, crop in enumerate(crop_classes):
            p_ml = float(ml_proba[i]) if i < len(ml_proba) else 0.0
            p_fuzzy = fuzzy_scores.get(crop, 0.0)
            fused_probs[crop] = alpha_adaptive * p_ml + (1 - alpha_adaptive) * p_fuzzy

        # Normalize
        total = sum(fused_probs.values())
        if total > 0:
            fused_probs = {k: v / total for k, v in fused_probs.items()}

        # Final prediction
        fused_pred = max(fused_probs, key=fused_probs.get)
        fused_conf = fused_probs[fused_pred]

        return {
            "fused_prediction": fused_pred,
            "fused_probabilities": fused_probs,
            "fused_confidence": fused_conf,
            "alpha_adaptive": alpha_adaptive,
            "ml_prediction": ml_pred,
            "ml_confidence": ml_conf,
            "fuzzy_prediction": fuzzy_pred,
            "fuzzy_confidence": fuzzy_result["fuzzy_confidence"],
            "agreement": ml_pred == fuzzy_pred,
            "disagreement_score": disagreement,
        }

    def fuse_batch(self, ml_results, fuzzy_results, crop_classes):
        """Fuse predictions for a batch of samples.

        Args:
            ml_results: dict from predict_with_details() (batch, indexed)
            fuzzy_results: list of dicts from infer() (one per sample)
            crop_classes: list of crop class names

        Returns:
            fused_predictions: list of crop predictions
            fused_confidences: list of confidence scores
            all_fused_results: list of fused result dicts
        """
        n_samples = len(fuzzy_results)
        predictions = []
        confidences = []
        all_results = []

        for i in range(n_samples):
            # Extract single-sample ML result
            single_ml = {
                "probabilities": ml_results["probabilities"][i],
                "confidence": float(ml_results["confidence"][i]),
                "disagreement_score": float(ml_results["disagreement_score"][i]),
            }

            fused = self.fuse(single_ml, fuzzy_results[i], crop_classes)
            predictions.append(fused["fused_prediction"])
            confidences.append(fused["fused_confidence"])
            all_results.append(fused)

        return predictions, confidences, all_results
