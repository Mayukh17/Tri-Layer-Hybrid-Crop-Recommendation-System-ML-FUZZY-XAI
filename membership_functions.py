"""
Layer 2 – Adaptive Membership Functions

Novel contribution: Gaussian membership functions whose parameters
(mean, sigma) are learned directly from the data distribution of each
feature, rather than being hand-crafted by an expert.

This makes the system data-driven while retaining the interpretability
of fuzzy linguistic terms like "low nitrogen" or "high rainfall".
"""

import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def gaussian_mf(x, mean, sigma):
    """Compute Gaussian membership function value.

    μ(x) = exp(-(x - mean)² / (2σ²))

    Args:
        x: input value(s), scalar or array
        mean: center of the Gaussian
        sigma: spread of the Gaussian

    Returns:
        membership degree(s) in [0, 1]
    """
    return np.exp(-0.5 * ((x - mean) / (sigma + 1e-8)) ** 2)


class AdaptiveMembershipFunctions:
    """Data-driven fuzzy membership function generator.

    For each input feature, learns 5 Gaussian membership functions
    corresponding to linguistic terms (e.g., very_low, low, medium, high, very_high).
    Parameters are derived from the percentile distribution of training data.
    """

    def __init__(self):
        self.mf_params = {}  # {feature: {term: (mean, sigma)}}
        self.feature_ranges = {}  # {feature: (min, max)}
        self.fitted = False

    def fit(self, X_raw, feature_names=None):
        """Learn membership function parameters from training data.

        Strategy:
        - Divide each feature's range into 5 overlapping regions
        - Use percentile-based centers (10th, 30th, 50th, 70th, 90th)
        - Sigma is set to allow ~50% overlap between adjacent terms
        """
        if feature_names is None:
            feature_names = config.FEATURE_COLUMNS

        print(f"\n  [Fuzzy MF] Learning adaptive membership functions...")

        for feat in feature_names:
            if feat not in X_raw.columns:
                continue

            values = X_raw[feat].values
            terms = config.FUZZY_TERMS.get(feat, 
                ["very_low", "low", "medium", "high", "very_high"])

            # Compute percentile-based centers
            percentiles = [10, 30, 50, 70, 90]
            centers = np.percentile(values, percentiles)

            # Sigma: based on distance between adjacent centers
            self.mf_params[feat] = {}
            for i, term in enumerate(terms):
                mean = centers[i]
                if i == 0:
                    sigma = (centers[1] - centers[0]) * 0.6
                elif i == len(terms) - 1:
                    sigma = (centers[-1] - centers[-2]) * 0.6
                else:
                    sigma = (centers[min(i+1, len(centers)-1)] - centers[max(i-1, 0)]) * 0.35
                sigma = max(sigma, 1e-4)  # ensure non-zero
                self.mf_params[feat][term] = (mean, sigma)

            self.feature_ranges[feat] = (float(values.min()), float(values.max()))

            print(f"    {feat}: " + ", ".join(
                [f"{t}=(μ={p[0]:.1f}, σ={p[1]:.1f})" 
                 for t, p in self.mf_params[feat].items()]
            ))

        self.fitted = True
        print(f"  [Fuzzy MF] ✓ {len(self.mf_params)} features fitted.")

    def fuzzify(self, sample, feature_names=None):
        """Convert a crisp input sample to fuzzy membership degrees.

        Args:
            sample: dict or pd.Series with feature values

        Returns:
            fuzzy_values: dict {feature: {term: membership_degree}}
        """
        assert self.fitted, "Call fit() first."
        if feature_names is None:
            feature_names = list(self.mf_params.keys())

        fuzzy_values = {}
        for feat in feature_names:
            if feat not in self.mf_params:
                continue
            val = float(sample[feat]) if hasattr(sample, '__getitem__') else float(sample)
            fuzzy_values[feat] = {}
            for term, (mean, sigma) in self.mf_params[feat].items():
                fuzzy_values[feat][term] = float(gaussian_mf(val, mean, sigma))

        return fuzzy_values

    def get_dominant_terms(self, fuzzy_values):
        """Get the most activated linguistic term for each feature.

        Returns:
            dominant: dict {feature: (term, degree)}
        """
        dominant = {}
        for feat, terms in fuzzy_values.items():
            best_term = max(terms, key=terms.get)
            dominant[feat] = (best_term, terms[best_term])
        return dominant

    def describe_sample(self, sample):
        """Generate a natural-language description of a sample.

        Example:
        "Nitrogen is medium (0.82), Temperature is warm (0.91), ..."
        """
        fuzzy_vals = self.fuzzify(sample)
        dominant = self.get_dominant_terms(fuzzy_vals)

        descriptions = []
        for feat, (term, degree) in dominant.items():
            clean_term = term.replace("_", " ")
            descriptions.append(f"{feat} is {clean_term} ({degree:.2f})")

        return "; ".join(descriptions)
