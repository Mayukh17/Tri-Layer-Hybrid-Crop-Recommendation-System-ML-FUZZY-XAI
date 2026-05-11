"""
Layer 3 – Unified Explanation Aggregator

Combines explanations from all XAI methods (SHAP, LIME, Counterfactuals,
Fuzzy Rule Trace) into a cohesive, farmer-friendly explanation.

Novel contribution: Multi-method explanation fusion with consistency checking
and an overall explanation fidelity score.
"""

import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from layer3_xai.shap_explainer import SHAPExplainer
from layer3_xai.lime_explainer import LIMEExplainer
from layer3_xai.counterfactual import CounterfactualExplainer
from layer3_xai.fuzzy_rule_trace import FuzzyRuleTrace


class ExplanationAggregator:
    """Unified explanation engine combining all XAI methods.

    Produces a comprehensive, multi-perspective explanation for each
    crop recommendation that is both technically rigorous and
    farmer-friendly.
    """

    def __init__(self):
        self.shap_explainer = SHAPExplainer()
        self.lime_explainer = LIMEExplainer()
        self.counterfactual_explainer = CounterfactualExplainer()
        self.fuzzy_trace = FuzzyRuleTrace()
        self.fitted = False

    def fit(self, model, X_train_scaled, X_train_raw, feature_names, crop_classes):
        """Initialize all XAI components.

        Args:
            model: trained ML model (e.g., RandomForest from ensemble)
            X_train_scaled: scaled training features
            X_train_raw: unscaled training features
            feature_names: list of feature names
            crop_classes: list of crop class names
        """
        print("\n" + "=" * 60)
        print("  LAYER 3: XAI ENGINE INITIALIZATION")
        print("=" * 60)

        self.crop_classes = crop_classes
        self.feature_names = feature_names

        # Initialize SHAP
        print("\n  Initializing SHAP...")
        self.shap_explainer.fit(model, X_train_scaled, feature_names)

        # Initialize LIME
        print("\n  Initializing LIME...")
        self.lime_explainer.fit(X_train_scaled, feature_names, crop_classes)

        # Initialize Counterfactual
        print("\n  Initializing Counterfactual explainer...")
        self.counterfactual_explainer.fit(X_train_raw, feature_names)

        self.fitted = True
        print(f"\n  [XAI] ✓ All explanation engines ready!")

    def explain(self, sample_scaled, sample_raw, predict_fn,
                predicted_class_idx, fuzzy_result=None, fused_result=None):
        """Generate comprehensive multi-method explanation.

        Args:
            sample_scaled: scaled feature values (for ML models)
            sample_raw: raw feature values (for counterfactuals & fuzzy)
            predict_fn: model.predict_proba function
            predicted_class_idx: index of predicted class
            fuzzy_result: result from FuzzyInferenceSystem.infer()
            fused_result: result from ConfidenceFusion.fuse()

        Returns:
            explanation: dict containing all explanation components
        """
        assert self.fitted, "Call fit() first."

        explanation = {
            "predicted_crop": self.crop_classes[predicted_class_idx]
                if predicted_class_idx < len(self.crop_classes) else "Unknown"
        }

        # ── SHAP Explanation ────────────────────────────────────────────
        try:
            explanation["shap"] = self.shap_explainer.explain_instance(
                sample_scaled, predicted_class_idx
            )
        except Exception as e:
            explanation["shap"] = {"error": str(e)}
            print(f"  [XAI] SHAP warning: {e}")

        # ── LIME Explanation ────────────────────────────────────────────
        try:
            explanation["lime"] = self.lime_explainer.explain_instance(
                sample_scaled, predict_fn, predicted_class_idx
            )
        except Exception as e:
            explanation["lime"] = {"error": str(e)}
            print(f"  [XAI] LIME warning: {e}")

        # ── Counterfactual Explanation ──────────────────────────────────
        try:
            # Get SHAP feature importance to guide search
            shap_importance = None
            if "feature_contributions" in explanation.get("shap", {}):
                shap_importance = [
                    (f, abs(s)) for f, _, s in explanation["shap"]["feature_contributions"]
                ]

            explanation["counterfactuals"] = \
                self.counterfactual_explainer.generate_counterfactuals(
                    sample_raw, predict_fn, 
                    explanation["predicted_crop"],
                    feature_importance=shap_importance
                )
        except Exception as e:
            explanation["counterfactuals"] = []
            print(f"  [XAI] Counterfactual warning: {e}")

        # ── Fuzzy Rule Trace ────────────────────────────────────────────
        if fuzzy_result:
            explanation["fuzzy_trace"] = self.fuzzy_trace.generate_trace(
                fuzzy_result, fused_result
            )
        else:
            explanation["fuzzy_trace"] = None

        # ── Explanation Consistency Score ────────────────────────────────
        explanation["consistency"] = self._compute_consistency(explanation)

        # ── Unified Summary ─────────────────────────────────────────────
        explanation["summary"] = self._generate_summary(explanation, fused_result)

        return explanation

    def explain_as_text(self, explanation):
        """Convert full explanation to farmer-friendly text.

        Returns a comprehensive multi-section explanation.
        """
        sections = []

        crop = explanation.get("predicted_crop", "Unknown")
        crop_info = config.CROP_INFO.get(crop, {})
        emoji = crop_info.get("emoji", "🌱")

        sections.append(f"{'='*60}")
        sections.append(f"  {emoji} RECOMMENDATION: {crop.upper()}")
        sections.append(f"{'='*60}")

        if crop_info:
            sections.append(f"\n  Season: {crop_info.get('season', 'N/A')}")
            sections.append(f"  Water Requirement: {crop_info.get('water', 'N/A')}")

        # Summary
        sections.append(f"\n📝 Summary:")
        sections.append(f"  {explanation.get('summary', 'N/A')}")

        # SHAP - Top factors
        shap_data = explanation.get("shap", {})
        if "feature_contributions" in shap_data:
            sections.append(f"\n📊 Key Factors (SHAP Analysis):")
            for feat, val, contrib in shap_data["feature_contributions"][:5]:
                direction = "↑" if contrib > 0 else "↓"
                label = "supports" if contrib > 0 else "opposes"
                sections.append(f"  {direction} {feat} = {val:.2f} "
                              f"({label}, impact: {abs(contrib):.4f})")

        # LIME
        lime_data = explanation.get("lime", {})
        if "feature_weights" in lime_data:
            sections.append(f"\n🔍 Local Analysis (LIME):")
            sections.append(f"  " + self.lime_explainer.explain_as_text(lime_data))

        # Fuzzy trace
        if explanation.get("fuzzy_trace"):
            trace_text = self.fuzzy_trace.trace_as_text(explanation["fuzzy_trace"])
            sections.append(f"\n{trace_text}")

        # Counterfactuals
        cf_data = explanation.get("counterfactuals", [])
        if cf_data:
            cf_text = self.counterfactual_explainer.explain_as_text(
                cf_data, self.crop_classes
            )
            sections.append(f"\n{cf_text}")

        # Consistency
        consistency = explanation.get("consistency", {})
        if consistency:
            score = consistency.get("score", 0)
            sections.append(f"\n✅ Explanation Consistency: {score:.1%}")
            if consistency.get("notes"):
                for note in consistency["notes"]:
                    sections.append(f"   • {note}")

        return "\n".join(sections)

    # ── Private Methods ─────────────────────────────────────────────────────

    def _compute_consistency(self, explanation):
        """Compute consistency score across explanation methods.

        Checks whether SHAP and LIME agree on the most important features.
        High consistency → explanations are reliable.

        Returns:
            consistency: dict with score and notes
        """
        notes = []
        score = 1.0

        shap_data = explanation.get("shap", {})
        lime_data = explanation.get("lime", {})

        if "feature_contributions" in shap_data and "feature_weights" in lime_data:
            # Get top-3 features from SHAP
            shap_top = set()
            for feat, _, _ in shap_data["feature_contributions"][:3]:
                shap_top.add(feat.split()[0])  # first word of feature name

            # Get top-3 features from LIME
            lime_top = set()
            for desc, _ in lime_data["feature_weights"][:3]:
                # LIME descriptions have format "feature > value"
                feat = desc.split()[0]
                lime_top.add(feat)

            overlap = len(shap_top & lime_top)
            if overlap >= 2:
                notes.append("SHAP and LIME agree on key factors ✓")
            elif overlap == 1:
                score -= 0.2
                notes.append("SHAP and LIME partially agree on key factors")
            else:
                score -= 0.4
                notes.append("SHAP and LIME identify different key factors ⚠")

        # Check fuzzy alignment
        fuzzy_trace = explanation.get("fuzzy_trace")
        if fuzzy_trace and fuzzy_trace.get("rule_activations"):
            top_rule = fuzzy_trace["rule_activations"][0]
            if top_rule["consequent"] == explanation.get("predicted_crop"):
                notes.append("Fuzzy rules align with prediction ✓")
            else:
                score -= 0.15
                notes.append("Top fuzzy rule suggests a different crop ⚠")

        score = max(score, 0.0)
        return {"score": score, "notes": notes}

    def _generate_summary(self, explanation, fused_result=None):
        """Generate a one-paragraph farmer-friendly summary."""
        crop = explanation.get("predicted_crop", "this crop")

        # Get top positive factor from SHAP
        top_factor = ""
        shap_data = explanation.get("shap", {})
        if shap_data.get("positive_features"):
            feat, val, _ = shap_data["positive_features"][0]
            top_factor = f"primarily due to {feat} levels"

        # Confidence info
        conf_text = ""
        if fused_result:
            conf = fused_result.get("fused_confidence", 0)
            if conf > 0.8:
                conf_text = "with high confidence"
            elif conf > 0.5:
                conf_text = "with moderate confidence"
            else:
                conf_text = "with some uncertainty"

        summary = (
            f"Based on your soil and climate conditions, {crop} is recommended "
            f"{conf_text} {top_factor}. "
        )

        if fused_result and fused_result.get("agreement"):
            summary += (
                "Both the machine learning model and agronomic rules strongly "
                "support this recommendation."
            )
        else:
            summary += (
                "This recommendation combines data-driven patterns with "
                "established agricultural knowledge."
            )

        return summary
