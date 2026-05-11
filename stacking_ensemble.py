"""
Layer 1 – Stacking Ensemble with Meta-Learner

Novel contribution: A cross-validated stacking ensemble where base model
probability outputs are combined via a logistic regression meta-learner.
Also computes a *disagreement score* quantifying base-model conflict,
which feeds into Layer 2 for fuzzy-mediated conflict resolution.
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from scipy.stats import entropy
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from layer1_ml.base_models import get_base_models, train_base_models


class StackingEnsemble:
    """Cross-validated stacking ensemble with meta-learner.

    Architecture:
        Base models → Cross-val probability features → Meta-learner → Final prediction

    Attributes:
        base_models: dict of trained base classifiers
        meta_learner: trained LogisticRegression
        n_classes: number of output classes
        disagreement_scores: per-sample conflict between base models
    """

    def __init__(self):
        self.base_models = None
        self.meta_learner = None
        self.n_classes = None
        self.trained = False

    def fit(self, X_train, y_train):
        """Train the full stacking ensemble.

        Steps:
        1. Generate out-of-fold predictions from each base model
        2. Stack them as meta-features
        3. Train a meta-learner on stacked features
        4. Retrain all base models on full training data
        """
        print("\n" + "=" * 60)
        print("  LAYER 1: STACKING ENSEMBLE TRAINING")
        print("=" * 60)

        self.n_classes = len(np.unique(y_train))
        raw_models = get_base_models()

        # ── Step 1: Generate out-of-fold meta-features ──────────────────
        print(f"\n  [Stacking] Generating OOF predictions ({config.CV_FOLDS}-fold CV)...")
        meta_features = np.zeros((X_train.shape[0], len(raw_models) * self.n_classes))
        kf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                             random_state=config.RANDOM_STATE)

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
            print(f"    Fold {fold_idx + 1}/{config.CV_FOLDS}...")
            X_fold_train = X_train.iloc[train_idx] if hasattr(X_train, 'iloc') else X_train[train_idx]
            y_fold_train = y_train[train_idx]
            X_fold_val = X_train.iloc[val_idx] if hasattr(X_train, 'iloc') else X_train[val_idx]

            for model_idx, (name, model_template) in enumerate(raw_models.items()):
                # Clone model for this fold
                from sklearn.base import clone
                model = clone(model_template)
                model.fit(X_fold_train, y_fold_train)

                # Get probability predictions for validation fold
                probas = model.predict_proba(X_fold_val)
                start_col = model_idx * self.n_classes
                end_col = start_col + self.n_classes
                meta_features[val_idx, start_col:end_col] = probas

        # ── Step 2: Train meta-learner ──────────────────────────────────
        print(f"\n  [Stacking] Training meta-learner (Logistic Regression)...")
        self.meta_learner = LogisticRegression(
            max_iter=2000,
            C=1.0,
            solver="lbfgs",
            random_state=config.RANDOM_STATE,
        )
        self.meta_learner.fit(meta_features, y_train)
        meta_acc = self.meta_learner.score(meta_features, y_train)
        print(f"  [Stacking] Meta-learner train accuracy: {meta_acc:.4f}")

        # ── Step 3: Retrain all base models on full training data ───────
        print(f"\n  [Stacking] Retraining base models on full training set...")
        self.base_models, training_info = train_base_models(raw_models, X_train, y_train)

        self.trained = True
        print(f"\n  [Stacking] ✓ Ensemble training complete!")
        return training_info

    def predict(self, X):
        """Get final ensemble predictions."""
        assert self.trained, "Call fit() first."
        meta_features = self._get_meta_features(X)
        return self.meta_learner.predict(meta_features)

    def predict_proba(self, X):
        """Get calibrated probability distribution from the ensemble."""
        assert self.trained, "Call fit() first."
        meta_features = self._get_meta_features(X)
        return self.meta_learner.predict_proba(meta_features)

    def predict_with_details(self, X):
        """Get predictions with full diagnostic information.

        Returns:
            result: dict containing:
                - prediction: ensemble prediction
                - probabilities: calibrated probability vector
                - confidence: max probability (confidence score)
                - base_predictions: predictions from each base model
                - base_probabilities: probability matrices from each base model
                - disagreement_score: how much base models disagree
                - entropy: prediction entropy (uncertainty measure)
        """
        assert self.trained, "Call fit() first."

        base_preds = {}
        base_probas = {}
        for name, model in self.base_models.items():
            base_preds[name] = model.predict(X)
            base_probas[name] = model.predict_proba(X)

        meta_features = self._get_meta_features_from_probas(base_probas)
        ensemble_proba = self.meta_learner.predict_proba(meta_features)
        ensemble_pred = self.meta_learner.predict(meta_features)

        # Compute disagreement between base models
        disagreement = self._compute_disagreement(base_preds, X.shape[0])

        # Compute prediction entropy
        pred_entropy = np.array([entropy(p) for p in ensemble_proba])

        return {
            "prediction": ensemble_pred,
            "probabilities": ensemble_proba,
            "confidence": np.max(ensemble_proba, axis=1),
            "base_predictions": base_preds,
            "base_probabilities": base_probas,
            "disagreement_score": disagreement,
            "entropy": pred_entropy,
        }

    # ── Private helpers ─────────────────────────────────────────────────────

    def _get_meta_features(self, X):
        """Generate meta-features from base model probability outputs."""
        probas = {}
        for name, model in self.base_models.items():
            probas[name] = model.predict_proba(X)
        return self._get_meta_features_from_probas(probas)

    def _get_meta_features_from_probas(self, base_probas):
        """Stack probability vectors into meta-feature matrix."""
        return np.hstack([probas for probas in base_probas.values()])

    def _compute_disagreement(self, base_preds, n_samples):
        """Compute pairwise disagreement rate between base models.

        Disagreement score ∈ [0, 1]:
          0 = all models agree
          1 = all models disagree

        This score is used by Layer 2 (Fuzzy) to decide how much
        to override the ML prediction with fuzzy reasoning.
        """
        model_names = list(base_preds.keys())
        n_models = len(model_names)
        n_pairs = n_models * (n_models - 1) / 2

        disagreements = np.zeros(n_samples)
        for i in range(n_models):
            for j in range(i + 1, n_models):
                pred_i = np.asarray(base_preds[model_names[i]]).ravel()
                pred_j = np.asarray(base_preds[model_names[j]]).ravel()
                disagreements += (pred_i != pred_j).astype(float)

        return disagreements / n_pairs
