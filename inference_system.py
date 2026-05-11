"""
Layer 2 – Fuzzy Inference System

Combines membership functions and rule engine to perform
complete fuzzy inference: Fuzzification → Rule Evaluation → Defuzzification.
"""

import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from layer2_fuzzy.membership_functions import AdaptiveMembershipFunctions
from layer2_fuzzy.rule_engine import FuzzyRuleEngine


class FuzzyInferenceSystem:
    """Complete fuzzy inference pipeline for crop recommendation.

    Pipeline:
        Raw Input → Fuzzification → Rule Activation → Aggregation → Defuzzification
    """

    def __init__(self):
        self.membership_functions = AdaptiveMembershipFunctions()
        self.rule_engine = FuzzyRuleEngine()
        self.fitted = False

    def fit(self, X_train_raw, y_train, crop_classes):
        """Train the fuzzy inference system.

        1. Learn adaptive membership functions from data
        2. Generate hybrid rule base
        """
        print("\n" + "=" * 60)
        print("  LAYER 2: FUZZY INFERENCE SYSTEM TRAINING")
        print("=" * 60)

        # Learn membership functions from data distribution
        self.membership_functions.fit(X_train_raw, feature_names=config.FEATURE_COLUMNS)

        # Generate rules
        self.rule_engine.generate_rules(
            X_train_raw, y_train,
            self.membership_functions, crop_classes
        )

        self.fitted = True
        print(f"\n  [Fuzzy] ✓ Inference system ready!")

    def infer(self, sample):
        """Perform fuzzy inference for a single sample.

        Args:
            sample: dict or pd.Series with raw (unscaled) feature values

        Returns:
            result: dict containing:
                - fuzzy_values: membership degrees per feature/term
                - dominant_terms: most activated term per feature
                - crop_scores: fuzzy score per crop
                - fuzzy_prediction: crop with highest fuzzy score
                - fuzzy_confidence: highest fuzzy score
                - activated_rules: top activated rules with strengths
                - description: natural-language description
        """
        assert self.fitted, "Call fit() first."

        # Step 1: Fuzzify
        fuzzy_values = self.membership_functions.fuzzify(sample)

        # Step 2: Get dominant terms
        dominant = self.membership_functions.get_dominant_terms(fuzzy_values)

        # Step 3: Evaluate rules & get crop scores
        crop_scores = self.rule_engine.get_crop_scores(fuzzy_values)

        # Step 4: Get activated rules
        activated_rules = self.rule_engine.get_activated_rules(fuzzy_values, top_k=5)

        # Step 5: Determine fuzzy prediction
        if crop_scores:
            fuzzy_pred = max(crop_scores, key=crop_scores.get)
            fuzzy_conf = crop_scores[fuzzy_pred]
        else:
            fuzzy_pred = None
            fuzzy_conf = 0.0

        # Step 6: Natural-language description
        description = self.membership_functions.describe_sample(sample)

        return {
            "fuzzy_values": fuzzy_values,
            "dominant_terms": dominant,
            "crop_scores": crop_scores,
            "fuzzy_prediction": fuzzy_pred,
            "fuzzy_confidence": fuzzy_conf,
            "activated_rules": activated_rules,
            "description": description,
        }

    def infer_batch(self, X_raw):
        """Perform fuzzy inference for multiple samples.

        Args:
            X_raw: DataFrame with raw feature values

        Returns:
            predictions: list of crop predictions
            confidences: list of confidence scores
            all_results: list of full result dicts
        """
        predictions = []
        confidences = []
        all_results = []

        for idx in range(len(X_raw)):
            sample = X_raw.iloc[idx] if hasattr(X_raw, 'iloc') else X_raw[idx]
            result = self.infer(sample)
            predictions.append(result["fuzzy_prediction"])
            confidences.append(result["fuzzy_confidence"])
            all_results.append(result)

        return predictions, confidences, all_results
