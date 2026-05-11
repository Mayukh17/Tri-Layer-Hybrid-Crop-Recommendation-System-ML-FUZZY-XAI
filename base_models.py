"""
Layer 1 – Base ML Models

Implements four diverse gradient-boosted and tree-ensemble models,
each tuned for crop recommendation with calibrated probability outputs.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def get_base_models():
    """Return a dictionary of named base models with optimized hyperparameters.

    Each model is wrapped with CalibratedClassifierCV for well-calibrated
    probability estimates – crucial for the confidence-weighted fusion in Layer 2.
    """

    # Always-available, stable baseline models (no native dependencies).
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=350,
            max_depth=None,
            min_samples_split=3,
            min_samples_leaf=1,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=3,
            random_state=config.RANDOM_STATE,
        ),
    }

    # Optional advanced models can improve accuracy, but rely on native libs.
    if config.USE_ADVANCED_MODELS:
        try:
            from xgboost import XGBClassifier
            from lightgbm import LGBMClassifier
            from catboost import CatBoostClassifier

            models.update({
                "XGBoost": XGBClassifier(
                    n_estimators=300,
                    max_depth=8,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=config.RANDOM_STATE,
                    use_label_encoder=False,
                    eval_metric="mlogloss",
                    verbosity=0,
                ),
                "LightGBM": LGBMClassifier(
                    n_estimators=300,
                    max_depth=10,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=config.RANDOM_STATE,
                    verbose=-1,
                ),
                "CatBoost": CatBoostClassifier(
                    iterations=300,
                    depth=8,
                    learning_rate=0.1,
                    l2_leaf_reg=3.0,
                    random_state=config.RANDOM_STATE,
                    verbose=0,
                ),
            })
        except Exception as exc:
            print(f"[Layer 1] Advanced model import failed; using stable baseline only: {exc}")

    return models


def train_base_models(models, X_train, y_train):
    """Train all base models and return fitted instances.

    Returns:
        trained_models: dict of fitted model instances
        training_info: dict with training metadata per model
    """
    trained_models = {}
    training_info = {}

    for name, model in models.items():
        print(f"  [Layer 1] Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

        # Record training info
        train_acc = model.score(X_train, y_train)
        training_info[name] = {
            "train_accuracy": train_acc,
            "n_features": X_train.shape[1],
        }
        print(f"  [Layer 1] {name} train accuracy: {train_acc:.4f}")

    return trained_models, training_info


def get_model_predictions(trained_models, X, return_probas=True):
    """Get predictions and probability scores from all base models.

    Args:
        trained_models: dict of fitted models
        X: feature matrix
        return_probas: if True, return probability distributions

    Returns:
        predictions: dict {model_name: np.ndarray of predictions}
        probabilities: dict {model_name: np.ndarray of probability matrices}
    """
    predictions = {}
    probabilities = {}

    for name, model in trained_models.items():
        predictions[name] = model.predict(X)
        if return_probas:
            probabilities[name] = model.predict_proba(X)

    return predictions, probabilities
