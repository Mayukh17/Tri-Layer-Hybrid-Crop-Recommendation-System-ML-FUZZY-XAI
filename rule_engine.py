"""
Layer 2 – Fuzzy Rule Engine

Novel contribution: Hybrid rule generation combining:
1. Auto-mined rules extracted from decision tree paths
2. Expert-defined agronomic rules encoding domain knowledge

Rules are represented as (antecedent → consequent) with activation strengths
computed via the product T-norm of individual membership degrees.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class FuzzyRule:
    """A single fuzzy IF-THEN rule.

    Structure: IF (feat1 IS term1) AND (feat2 IS term2) ... THEN crop IS <label>

    Attributes:
        antecedents: list of (feature, term) tuples
        consequent: crop class (string or int)
        weight: rule importance weight (default 1.0)
        source: "mined" or "expert"
    """

    def __init__(self, antecedents, consequent, weight=1.0, source="mined"):
        self.antecedents = antecedents   # [(feature, term), ...]
        self.consequent = consequent
        self.weight = weight
        self.source = source

    def compute_activation(self, fuzzy_values):
        """Compute rule activation strength using product T-norm.

        activation = weight × Π(membership_degree for each antecedent)
        """
        activation = self.weight
        for feature, term in self.antecedents:
            if feature in fuzzy_values and term in fuzzy_values[feature]:
                activation *= fuzzy_values[feature][term]
            else:
                activation *= 0.0  # unmatched antecedent → zero activation
        return activation

    def to_string(self):
        """Human-readable rule representation."""
        conditions = " AND ".join(
            [f"{feat} IS {term.replace('_', ' ')}" for feat, term in self.antecedents]
        )
        return f"IF {conditions} THEN Crop IS {self.consequent} [w={self.weight:.2f}, {self.source}]"


class FuzzyRuleEngine:
    """Manages the fuzzy rule base with hybrid rule generation."""

    def __init__(self):
        self.rules = []
        self.crop_classes = None

    def generate_rules(self, X_train_raw, y_train, membership_functions, crop_classes):
        """Generate the complete rule base.

        Combines auto-mined and expert rules.

        Args:
            X_train_raw: unscaled training features (DataFrame)
            y_train: encoded training labels
            membership_functions: fitted AdaptiveMembershipFunctions
            crop_classes: list of crop class names
        """
        self.crop_classes = crop_classes
        self.rules = []

        print(f"\n  [Fuzzy Rules] Generating hybrid rule base...")

        # Auto-mine rules from decision trees
        mined_rules = self._mine_rules_from_trees(
            X_train_raw, y_train, membership_functions
        )
        self.rules.extend(mined_rules)
        print(f"    Mined rules: {len(mined_rules)}")

        # Add expert agronomic rules
        expert_rules = self._get_expert_rules()
        self.rules.extend(expert_rules)
        print(f"    Expert rules: {len(expert_rules)}")

        print(f"  [Fuzzy Rules] ✓ Total rules: {len(self.rules)}")

    def get_activated_rules(self, fuzzy_values, top_k=5):
        """Get the top-k most activated rules for given fuzzy input.

        Returns:
            activated: list of (rule, activation_strength) tuples, sorted desc
        """
        activations = []
        for rule in self.rules:
            strength = rule.compute_activation(fuzzy_values)
            if strength > 0.01:  # threshold for meaningful activation
                activations.append((rule, strength))

        activations.sort(key=lambda x: x[1], reverse=True)
        return activations[:top_k]

    def get_crop_scores(self, fuzzy_values):
        """Compute fuzzy-weighted score for each crop class.

        For each rule, its activation strength contributes to
        the score of its consequent crop class.

        Returns:
            scores: dict {crop: cumulative_activation}
        """
        scores = {}
        for crop in (self.crop_classes or []):
            scores[crop] = 0.0

        for rule in self.rules:
            strength = rule.compute_activation(fuzzy_values)
            crop = rule.consequent
            if crop in scores:
                scores[crop] += strength

        # Normalize to [0, 1]
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}

        return scores

    # ── Private: Rule Mining ────────────────────────────────────────────────

    def _mine_rules_from_trees(self, X_raw, y, membership_functions, max_depth=5):
        """Extract fuzzy rules from decision tree paths.

        Strategy:
        1. Train multiple shallow decision trees at different depths
        2. Extract each root-to-leaf path from all trees
        3. Convert numeric split thresholds to fuzzy terms
           by finding the closest linguistic term
        """
        # Use only original features for interpretability
        feature_cols = [c for c in config.FEATURE_COLUMNS if c in X_raw.columns]
        X_subset = X_raw[feature_cols]

        all_rules = []

        # Use multiple trees at different depths for diverse rules
        for depth in [3, 4, 5, 6]:
            tree = DecisionTreeClassifier(
                max_depth=depth,
                min_samples_leaf=5,
                random_state=config.RANDOM_STATE + depth
            )
            tree.fit(X_subset, y)

            tree_ = tree.tree_
            feature_names = feature_cols

            def _recurse(node, antecedents):
                if tree_.feature[node] == -2:  # leaf node
                    class_idx = np.argmax(tree_.value[node])
                    if class_idx < len(self.crop_classes):
                        crop = self.crop_classes[class_idx]
                        total = tree_.value[node].sum()
                        purity = tree_.value[node][0][class_idx] / total if total > 0 else 0
                        if len(antecedents) >= 1 and purity > 0.4:
                            all_rules.append(FuzzyRule(
                                antecedents=list(antecedents),
                                consequent=crop,
                                weight=purity,
                                source="mined"
                            ))
                    return

                feat_idx = tree_.feature[node]
                feat_name = feature_names[feat_idx]
                threshold = tree_.threshold[node]

                low_term = self._threshold_to_term(feat_name, threshold, "<=", membership_functions)
                high_term = self._threshold_to_term(feat_name, threshold, ">", membership_functions)

                if low_term:
                    _recurse(tree_.children_left[node], antecedents + [(feat_name, low_term)])
                if high_term:
                    _recurse(tree_.children_right[node], antecedents + [(feat_name, high_term)])

            _recurse(0, [])

        # Deduplicate rules with same antecedents and consequent
        seen = set()
        unique_rules = []
        for rule in all_rules:
            key = (tuple(sorted(rule.antecedents)), rule.consequent)
            if key not in seen:
                seen.add(key)
                unique_rules.append(rule)

        return unique_rules

    def _threshold_to_term(self, feature, threshold, direction, mf):
        """Convert a numeric threshold into the closest fuzzy term.

        For "<=": choose the term with center ≤ threshold that has highest center
        For ">": choose the term with center > threshold that has lowest center
        """
        if feature not in mf.mf_params:
            return None

        terms = mf.mf_params[feature]
        best_term = None
        best_distance = float("inf")

        for term, (center, _) in terms.items():
            if direction == "<=" and center <= threshold:
                dist = threshold - center
                if dist < best_distance:
                    best_distance = dist
                    best_term = term
            elif direction == ">" and center > threshold:
                dist = center - threshold
                if dist < best_distance:
                    best_distance = dist
                    best_term = term

        # Fallback: pick closest term overall
        if best_term is None:
            for term, (center, _) in terms.items():
                dist = abs(center - threshold)
                if dist < best_distance:
                    best_distance = dist
                    best_term = term

        return best_term

    # ── Private: Expert Rules ───────────────────────────────────────────────

    def _get_expert_rules(self):
        """Define expert agronomic rules based on domain knowledge.

        These rules encode well-known agricultural relationships:
        - Rice needs high water and high nitrogen
        - Chickpeas thrive in low humidity, high potassium
        - Coffee needs moderate temperature and medium rainfall
        - etc.
        """
        expert_rules = [
            # Rice rules
            FuzzyRule([("Nitrogen", "very_high"), ("Rainfall", "very_high"), ("Humidity", "very_humid")],
                      "Rice", weight=0.9, source="expert"),
            FuzzyRule([("Nitrogen", "high"), ("Rainfall", "high"), ("Humidity", "humid")],
                      "Rice", weight=0.85, source="expert"),

            # Maize rules
            FuzzyRule([("Nitrogen", "high"), ("Potassium", "very_low"), ("Humidity", "moderate")],
                      "Maize", weight=0.85, source="expert"),
            FuzzyRule([("Nitrogen", "very_high"), ("Rainfall", "moderate"), ("pH_Value", "neutral")],
                      "Maize", weight=0.8, source="expert"),

            # ChickPea rules
            FuzzyRule([("Potassium", "very_high"), ("Humidity", "very_dry"), ("pH_Value", "alkaline")],
                      "ChickPea", weight=0.85, source="expert"),

            # KidneyBeans rules
            FuzzyRule([("Nitrogen", "very_low"), ("Phosphorus", "high"), ("Temperature", "moderate")],
                      "KidneyBeans", weight=0.8, source="expert"),

            # MungBean rules
            FuzzyRule([("Nitrogen", "low"), ("Humidity", "very_humid"), ("Temperature", "warm")],
                      "MungBean", weight=0.8, source="expert"),

            # Cotton rules
            FuzzyRule([("Nitrogen", "high"), ("Temperature", "warm"), ("Humidity", "moderate")],
                      "Cotton", weight=0.8, source="expert"),

            # Coffee rules
            FuzzyRule([("Temperature", "moderate"), ("Rainfall", "moderate"), ("pH_Value", "neutral")],
                      "Coffee", weight=0.75, source="expert"),

            # Coconut rules
            FuzzyRule([("Potassium", "high"), ("Rainfall", "very_high"), ("Humidity", "very_humid")],
                      "Coconut", weight=0.8, source="expert"),

            # Apple rules
            FuzzyRule([("Temperature", "cool"), ("Rainfall", "moderate"), ("Humidity", "moderate")],
                      "Apple", weight=0.85, source="expert"),

            # Watermelon rules
            FuzzyRule([("Temperature", "hot"), ("Humidity", "humid"), ("Rainfall", "low")],
                      "Watermelon", weight=0.8, source="expert"),

            # Banana rules
            FuzzyRule([("Nitrogen", "high"), ("Potassium", "medium"), ("Rainfall", "moderate")],
                      "Banana", weight=0.8, source="expert"),

            # General nutrient-balance rules
            FuzzyRule([("Nitrogen", "medium"), ("Phosphorus", "medium"), ("Potassium", "medium")],
                      "Lentil", weight=0.7, source="expert"),

            FuzzyRule([("Phosphorus", "very_high"), ("Temperature", "cool"), ("Rainfall", "low")],
                      "Grapes", weight=0.75, source="expert"),
        ]

        return expert_rules
