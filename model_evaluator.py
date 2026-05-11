"""
Layer 1 – Model Evaluation

Comprehensive evaluation metrics including accuracy, F1, Cohen's Kappa,
per-class precision/recall, and confusion matrix visualization.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, cohen_kappa_score,
    classification_report, confusion_matrix
)
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def evaluate_model(y_true, y_pred, crop_classes, model_name="Model"):
    """Compute comprehensive evaluation metrics.

    Returns:
        metrics: dict with all computed metrics
    """
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    kappa = cohen_kappa_score(y_true, y_pred)

    report = classification_report(
        y_true, y_pred,
        target_names=crop_classes,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "model_name": model_name,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "cohen_kappa": kappa,
        "classification_report": report,
        "confusion_matrix": cm,
    }

    print(f"\n  [{model_name}] Evaluation Results:")
    print(f"    Accuracy:      {acc:.4f}")
    print(f"    F1 (macro):    {f1_macro:.4f}")
    print(f"    F1 (weighted): {f1_weighted:.4f}")
    print(f"    Cohen's Kappa: {kappa:.4f}")

    if "Layer 1 (ML Ensemble)" in model_name or "Full Framework" in model_name:
        import matplotlib.pyplot as plt
        import seaborn as sns
        os.makedirs("results", exist_ok=True)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=crop_classes, yticklabels=crop_classes)
        plt.title(f"Confusion Matrix - {model_name}")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(f"results/confusion_matrix_{model_name.replace(' ', '_').replace('+', '_')}.png")
        plt.close()

    return metrics


def compare_models(metrics_list):
    """Create a comparison DataFrame across multiple models/configurations.

    Args:
        metrics_list: list of dicts from evaluate_model()

    Returns:
        comparison_df: DataFrame with model comparison
    """
    rows = []
    for m in metrics_list:
        rows.append({
            "Model": m["model_name"],
            "Accuracy": m["accuracy"],
            "F1 (Macro)": m["f1_macro"],
            "F1 (Weighted)": m["f1_weighted"],
            "Cohen's Kappa": m["cohen_kappa"],
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("Accuracy", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 70)
    print("  MODEL COMPARISON")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70)

    import matplotlib.pyplot as plt
    import seaborn as sns
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/model_comparison.csv", index=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Accuracy", y="Model", data=df, palette="viridis")
    plt.title("Model Accuracy Comparison")
    plt.xlim(0.9, 1.0)
    plt.tight_layout()
    plt.savefig("results/model_comparison.png")
    plt.close()

    return df


def ablation_study_results(layer1_metrics, layer12_metrics, layer123_metrics):
    """Generate ablation study comparison across the three layers.

    Shows improvement from:
      ML only → ML + Fuzzy → ML + Fuzzy + XAI (full framework)
    """
    print("\n" + "=" * 70)
    print("  ABLATION STUDY RESULTS")
    print("=" * 70)

    rows = [
        {
            "Configuration": "Layer 1 Only (ML)",
            "Accuracy": layer1_metrics["accuracy"],
            "F1 (Macro)": layer1_metrics["f1_macro"],
            "Cohen's Kappa": layer1_metrics["cohen_kappa"],
        },
        {
            "Configuration": "Layer 1 + 2 (ML + Fuzzy)",
            "Accuracy": layer12_metrics["accuracy"],
            "F1 (Macro)": layer12_metrics["f1_macro"],
            "Cohen's Kappa": layer12_metrics["cohen_kappa"],
        },
        {
            "Configuration": "Full Framework (ML + Fuzzy + XAI)",
            "Accuracy": layer123_metrics["accuracy"],
            "F1 (Macro)": layer123_metrics["f1_macro"],
            "Cohen's Kappa": layer123_metrics["cohen_kappa"],
        },
    ]

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("=" * 70)

    return df
