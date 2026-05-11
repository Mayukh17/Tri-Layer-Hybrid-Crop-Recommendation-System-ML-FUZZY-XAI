"""
Layer 1 – Data Preprocessing & Feature Engineering

Novel contribution: domain-driven engineered features that capture
agronomic relationships between soil nutrients, climate, and crop viability.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class CropDataPreprocessor:
    """Handles loading, cleaning, feature engineering, and splitting of crop data."""

    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.fitted = False
        self.feature_names = None
        self.crop_classes = None

    # ── Public API ──────────────────────────────────────────────────────────

    def load_and_prepare(self, filepath=None):
        """Full pipeline: load → engineer → encode → split → scale."""
        filepath = filepath or config.DATA_PATH
        df = pd.read_csv(filepath)

        print(f"[Preprocessor] Loaded dataset: {df.shape[0]} samples, {df.shape[1]} columns")
        print(f"[Preprocessor] Crops: {df[config.TARGET_COLUMN].nunique()} classes")
        print(f"[Preprocessor] Class balance (min/max): "
              f"{df[config.TARGET_COLUMN].value_counts().min()}/"
              f"{df[config.TARGET_COLUMN].value_counts().max()}")

        # Engineer features
        df = self._engineer_features(df)

        # Separate features and target
        X = df.drop(columns=[config.TARGET_COLUMN])
        y = df[config.TARGET_COLUMN]

        self.feature_names = list(X.columns)
        self.crop_classes = sorted(y.unique().tolist())

        # Encode target
        y_encoded = self.label_encoder.fit_transform(y)

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y_encoded
        )

        # Store raw versions (for fuzzy layer – needs unscaled data)
        X_train_raw = X_train.copy()
        X_test_raw = X_test.copy()

        # Scale
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=self.feature_names,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=self.feature_names,
            index=X_test.index
        )

        self.fitted = True

        return {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "X_train_raw": X_train_raw,
            "X_test_raw": X_test_raw,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": self.feature_names,
            "crop_classes": self.crop_classes,
        }

    def transform_single(self, input_dict):
        """Transform a single input sample (for inference).

        Args:
            input_dict: dict with keys matching FEATURE_COLUMNS
                        e.g. {"Nitrogen": 90, "Phosphorus": 42, ...}
        Returns:
            scaled: np.ndarray (1, n_features) – scaled for ML
            raw: pd.DataFrame (1, n_features) – raw for fuzzy layer
        """
        assert self.fitted, "Call load_and_prepare() first."

        row = pd.DataFrame([input_dict])
        row = self._engineer_features(row, has_target=False)
        raw = row.copy()

        scaled = pd.DataFrame(
            self.scaler.transform(row),
            columns=self.feature_names
        )
        return scaled, raw

    def decode_label(self, encoded_label):
        """Convert numeric label back to crop name."""
        return self.label_encoder.inverse_transform([encoded_label])[0]

    def decode_labels(self, encoded_labels):
        """Convert array of numeric labels back to crop names."""
        return self.label_encoder.inverse_transform(encoded_labels)

    # ── Feature Engineering ─────────────────────────────────────────────────

    def _engineer_features(self, df, has_target=True):
        """Create domain-specific agronomic features.

        Novel features:
        - Nutrient ratios capture soil nutrient balance
        - NPK index: composite soil fertility indicator
        - Climate severity: combined temp-humidity-rainfall stress
        - Nutrient balance: variance-based uniformity measure
        - Growth potential: multiplicative interaction of favorable conditions
        """
        eps = 1e-8  # avoid division by zero

        # Nutrient ratio features
        df["N_P_ratio"] = df["Nitrogen"] / (df["Phosphorus"] + eps)
        df["N_K_ratio"] = df["Nitrogen"] / (df["Potassium"] + eps)
        df["P_K_ratio"] = df["Phosphorus"] / (df["Potassium"] + eps)

        # Composite soil fertility index (geometric mean of NPK)
        df["NPK_index"] = np.cbrt(
            df["Nitrogen"].clip(lower=0) *
            df["Phosphorus"].clip(lower=0) *
            df["Potassium"].clip(lower=0)
        )

        # Climate severity: normalized combination of temp, humidity, rainfall
        # Higher values → more extreme conditions
        df["Climate_severity"] = (
            np.abs(df["Temperature"] - 25) / 15 +     # deviation from ideal 25°C
            np.abs(df["Humidity"] - 60) / 40 +         # deviation from moderate 60%
            np.abs(df["Rainfall"] - 150) / 150         # deviation from moderate 150mm
        ) / 3

        # Nutrient balance: low variance → well-balanced soil
        nutrient_cols = df[["Nitrogen", "Phosphorus", "Potassium"]]
        df["Nutrient_balance"] = 1.0 / (nutrient_cols.std(axis=1) + eps)

        # Growth potential: interaction of favorable conditions
        # Normalized to [0, 1] range roughly
        df["Growth_potential"] = (
            (df["Temperature"] / 50) *
            (df["Humidity"] / 100) *
            (df["Rainfall"] / 300) *
            (df["pH_Value"] / 14)
        )

        return df
