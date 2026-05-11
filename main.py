"""
Main Pipeline – Tri-Layer Hybrid ML–Fuzzy–XAI Framework

Orchestrates the complete pipeline:
    Data → Layer 1 (ML) → Layer 2 (Fuzzy) → Layer 3 (XAI) → Results

Usage:
    python main.py              # Train and evaluate the full framework
    python main.py --predict    # Interactive prediction mode
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from layer1_ml.preprocessor import CropDataPreprocessor
from layer1_ml.stacking_ensemble import StackingEnsemble
from layer1_ml.model_evaluator import evaluate_model, compare_models
from layer2_fuzzy.inference_system import FuzzyInferenceSystem
from layer2_fuzzy.confidence_fusion import ConfidenceFusion
from layer3_xai.explanation_aggregator import ExplanationAggregator


class TriLayerFramework:
    """Complete Tri-Layer Hybrid ML–Fuzzy–XAI Framework.

    Usage:
        framework = TriLayerFramework()
        framework.train()                     # Train all layers
        result = framework.predict(input)     # Predict with explanations
    """

    def __init__(self):
        self.preprocessor = CropDataPreprocessor()
        self.ensemble = StackingEnsemble()
        self.fuzzy_system = FuzzyInferenceSystem()
        self.fusion = ConfidenceFusion()
        self.xai_engine = ExplanationAggregator()
        self.data = None
        self.trained = False

    def train(self, data_path=None):
        """Train the complete framework.

        Returns:
            results: dict with evaluation metrics for each layer configuration
        """
        print("\n" + "█" * 60)
        print("  TRI-LAYER HYBRID ML–FUZZY–XAI FRAMEWORK")
        print("  Training Pipeline")
        print("█" * 60)

        # ── Data Preparation ────────────────────────────────────────────
        print("\n" + "─" * 60)
        print("  DATA PREPROCESSING")
        print("─" * 60)
        self.data = self.preprocessor.load_and_prepare(data_path)

        # ── Layer 1: ML Ensemble ────────────────────────────────────────
        training_info = self.ensemble.fit(
            self.data["X_train"], self.data["y_train"]
        )

        # Evaluate Layer 1 alone
        ml_preds = self.ensemble.predict(self.data["X_test"])
        layer1_metrics = evaluate_model(
            self.data["y_test"], ml_preds,
            self.data["crop_classes"], "Layer 1 (ML Ensemble)"
        )

        # Get detailed predictions for fusion
        ml_details = self.ensemble.predict_with_details(self.data["X_test"])

        # ── Layer 2: Fuzzy Inference ────────────────────────────────────
        self.fuzzy_system.fit(
            self.data["X_train_raw"],
            self.data["y_train"],
            self.data["crop_classes"]
        )

        # Run fuzzy inference on test set
        print("\n  [Layer 2] Running fuzzy inference on test set...")
        _, _, fuzzy_results = self.fuzzy_system.infer_batch(self.data["X_test_raw"])

        # Fuse ML + Fuzzy predictions
        print("  [Layer 2] Fusing ML and Fuzzy predictions...")
        fused_preds, fused_confs, fused_results = self.fusion.fuse_batch(
            ml_details, fuzzy_results, self.data["crop_classes"]
        )

        # Convert fused predictions to encoded labels for evaluation
        label_encoder = self.preprocessor.label_encoder
        fused_encoded = label_encoder.transform(fused_preds)

        layer12_metrics = evaluate_model(
            self.data["y_test"], fused_encoded,
            self.data["crop_classes"], "Layer 1+2 (ML + Fuzzy)"
        )

        # ── Layer 3: XAI Engine ────────────────────────────────────────
        # Use RandomForest from ensemble for SHAP (tree-based = fast)
        rf_model = self.ensemble.base_models["RandomForest"]
        self.xai_engine.fit(
            rf_model,
            self.data["X_train"],
            self.data["X_train_raw"],
            self.data["feature_names"],
            self.data["crop_classes"]
        )

        # The full framework (ML + Fuzzy + XAI) has the same predictions
        # as ML + Fuzzy, since XAI only adds explanations
        layer123_metrics = layer12_metrics.copy()
        layer123_metrics["model_name"] = "Full Framework (ML + Fuzzy + XAI)"

        # ── Print Comparison ────────────────────────────────────────────
        comparison = compare_models([layer1_metrics, layer12_metrics])

        # ── Individual base model evaluation ────────────────────────────
        print("\n" + "─" * 60)
        print("  INDIVIDUAL BASE MODEL PERFORMANCE")
        print("─" * 60)
        base_metrics = []
        for name, model in self.ensemble.base_models.items():
            preds = model.predict(self.data["X_test"])
            m = evaluate_model(
                self.data["y_test"], preds,
                self.data["crop_classes"], name
            )
            base_metrics.append(m)
        compare_models(base_metrics)

        # ── Compute global feature importance ───────────────────────────
        print("\n  Computing global feature importance (SHAP)...")
        try:
            global_importance = self.xai_engine.shap_explainer.global_importance(
                self.data["X_train"]
            )
            print("\n  Global Feature Importance:")
            for feat, imp in global_importance:
                bar = "█" * int(imp * 100)
                print(f"    {feat:25s} {imp:.4f} {bar}")
        except Exception as e:
            print(f"  [Warning] Could not compute global importance: {e}")

        # Save models
        self._save_models()

        self.trained = True

        print("\n" + "█" * 60)
        print("  ✓ FRAMEWORK TRAINING COMPLETE!")
        print("█" * 60)

        return {
            "layer1": layer1_metrics,
            "layer12": layer12_metrics,
            "layer123": layer123_metrics,
            "base_models": base_metrics,
            "comparison": comparison,
        }

    def predict(self, input_dict):
        """Make a crop recommendation with full explanations.

        Args:
            input_dict: dict with soil/climate values, e.g.:
                {
                    "Nitrogen": 90,
                    "Phosphorus": 42,
                    "Potassium": 43,
                    "Temperature": 20.88,
                    "Humidity": 82.0,
                    "pH_Value": 6.5,
                    "Rainfall": 202.94
                }

        Returns:
            result: comprehensive dict with prediction, confidence,
                    and multi-method explanations
        """
        assert self.trained, "Call train() first."

        # Preprocess
        scaled, raw = self.preprocessor.transform_single(input_dict)

        # Layer 1: ML prediction
        ml_result = self.ensemble.predict_with_details(scaled)
        # Extract single sample
        ml_single = {
            "probabilities": ml_result["probabilities"][0],
            "confidence": float(ml_result["confidence"][0]),
            "disagreement_score": float(ml_result["disagreement_score"][0]),
            "entropy": float(ml_result["entropy"][0]),
            "base_predictions": {k: int(v[0]) for k, v in ml_result["base_predictions"].items()},
        }

        ml_pred_idx = int(np.argmax(ml_single["probabilities"]))
        ml_pred = self.data["crop_classes"][ml_pred_idx]

        # Layer 2: Fuzzy inference + fusion
        fuzzy_result = self.fuzzy_system.infer(raw.iloc[0])
        fused_result = self.fusion.fuse(
            ml_single, fuzzy_result, self.data["crop_classes"]
        )

        # Final prediction
        final_pred = fused_result["fused_prediction"]
        final_pred_idx = self.data["crop_classes"].index(final_pred) \
            if final_pred in self.data["crop_classes"] else ml_pred_idx

        # Layer 3: Explanations
        explanation = self.xai_engine.explain(
            sample_scaled=scaled.iloc[0],
            sample_raw=raw.iloc[0],
            predict_fn=self.ensemble.predict_proba,
            predicted_class_idx=final_pred_idx,
            fuzzy_result=fuzzy_result,
            fused_result=fused_result,
        )

        # Top-3 recommendations
        fused_probs = fused_result["fused_probabilities"]
        top3 = sorted(fused_probs.items(), key=lambda x: x[1], reverse=True)[:3]

        return {
            "recommendation": final_pred,
            "confidence": fused_result["fused_confidence"],
            "top3": top3,
            "ml_prediction": ml_pred,
            "ml_confidence": ml_single["confidence"],
            "fuzzy_prediction": fuzzy_result["fuzzy_prediction"],
            "fuzzy_confidence": fuzzy_result["fuzzy_confidence"],
            "fused_result": fused_result,
            "fuzzy_result": fuzzy_result,
            "explanation": explanation,
            "input": input_dict,
        }

    def predict_text(self, input_dict):
        """Make a prediction and return a formatted text explanation."""
        result = self.predict(input_dict)
        text = self.xai_engine.explain_as_text(result["explanation"])
        return result, text

    def _save_models(self):
        """Save trained models to disk."""
        os.makedirs(config.MODEL_DIR, exist_ok=True)

        joblib.dump(self.preprocessor, os.path.join(config.MODEL_DIR, "preprocessor.pkl"))
        joblib.dump(self.ensemble, os.path.join(config.MODEL_DIR, "ensemble.pkl"))
        joblib.dump(self.fuzzy_system, os.path.join(config.MODEL_DIR, "fuzzy_system.pkl"))
        joblib.dump(self.fusion, os.path.join(config.MODEL_DIR, "fusion.pkl"))
        joblib.dump(self.data["crop_classes"], os.path.join(config.MODEL_DIR, "crop_classes.pkl"))
        joblib.dump(self.data["feature_names"], os.path.join(config.MODEL_DIR, "feature_names.pkl"))

        print(f"\n  [Save] Models saved to {config.MODEL_DIR}/")

    def load_models(self):
        """Load trained models from disk."""
        self.preprocessor = joblib.load(os.path.join(config.MODEL_DIR, "preprocessor.pkl"))
        self.ensemble = joblib.load(os.path.join(config.MODEL_DIR, "ensemble.pkl"))
        self.fuzzy_system = joblib.load(os.path.join(config.MODEL_DIR, "fuzzy_system.pkl"))
        self.fusion = joblib.load(os.path.join(config.MODEL_DIR, "fusion.pkl"))

        crop_classes = joblib.load(os.path.join(config.MODEL_DIR, "crop_classes.pkl"))
        feature_names = joblib.load(os.path.join(config.MODEL_DIR, "feature_names.pkl"))

        self.data = {
            "crop_classes": crop_classes,
            "feature_names": feature_names,
        }

        # Reinitialize XAI engine
        rf_model = self.ensemble.base_models["RandomForest"]
        # We need training data for XAI – reload from CSV
        data = self.preprocessor.load_and_prepare()
        self.data = data

        self.xai_engine.fit(
            rf_model,
            data["X_train"],
            data["X_train_raw"],
            data["feature_names"],
            data["crop_classes"]
        )

        self.trained = True
        print("  [Load] Models loaded successfully!")


def main():
    """Main entry point."""
    framework = TriLayerFramework()

    # Train
    results = framework.train()

    # Demo prediction
    print("\n\n" + "█" * 60)
    print("  DEMO PREDICTION")
    print("█" * 60)

    demo_input = {
        "Nitrogen": 90,
        "Phosphorus": 42,
        "Potassium": 43,
        "Temperature": 20.88,
        "Humidity": 82.0,
        "pH_Value": 6.5,
        "Rainfall": 202.94,
    }

    print(f"\n  Input: {demo_input}")
    result, text = framework.predict_text(demo_input)

    print(f"\n{text}")

    print(f"\n\n  🏆 Top 3 Recommendations:")
    for i, (crop, prob) in enumerate(result["top3"], 1):
        emoji = config.CROP_INFO.get(crop, {}).get("emoji", "🌱")
        print(f"    {i}. {emoji} {crop}: {prob:.1%}")

    return framework


if __name__ == "__main__":
    framework = main()
