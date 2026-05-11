"""
Configuration constants for the Tri-Layer Hybrid ML-Fuzzy-XAI Framework.
"""
import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Crop_Recommendation.csv")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Dataset Features ───────────────────────────────────────────────────────
FEATURE_COLUMNS = ["Nitrogen", "Phosphorus", "Potassium",
                    "Temperature", "Humidity", "pH_Value", "Rainfall"]
TARGET_COLUMN = "Crop"

# Engineered feature names (created during preprocessing)
ENGINEERED_FEATURES = [
    "N_P_ratio", "N_K_ratio", "P_K_ratio",
    "NPK_index", "Climate_severity",
    "Nutrient_balance", "Growth_potential"
]

ALL_FEATURES = FEATURE_COLUMNS + ENGINEERED_FEATURES

# ─── Layer 1: ML Configuration ──────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Stacking ensemble configuration
STACKING_META_LEARNER = "logistic_regression"
USE_ADVANCED_MODELS = False

# ─── Layer 2: Fuzzy System Configuration ─────────────────────────────────────
# Fuzzy linguistic term count per variable
FUZZY_TERMS = {
    "Nitrogen":    ["very_low", "low", "medium", "high", "very_high"],
    "Phosphorus":  ["very_low", "low", "medium", "high", "very_high"],
    "Potassium":   ["very_low", "low", "medium", "high", "very_high"],
    "Temperature": ["cold", "cool", "moderate", "warm", "hot"],
    "Humidity":    ["very_dry", "dry", "moderate", "humid", "very_humid"],
    "pH_Value":    ["very_acidic", "acidic", "neutral", "alkaline", "very_alkaline"],
    "Rainfall":    ["very_low", "low", "moderate", "high", "very_high"],
}

# Confidence fusion weight (alpha * ML + (1-alpha) * Fuzzy)
FUSION_ALPHA = 0.65

# ─── Layer 3: XAI Configuration ─────────────────────────────────────────────
SHAP_MAX_SAMPLES = 500        # Max samples for SHAP computation
LIME_NUM_FEATURES = 7         # Number of features in LIME explanation
COUNTERFACTUAL_COUNT = 3      # Number of counterfactual examples to generate
COUNTERFACTUAL_DIVERSITY = 0.5

# ─── Crop Information (for display) ─────────────────────────────────────────
CROP_INFO = {
    "Rice": {"emoji": "🌾", "season": "Kharif", "water": "High"},
    "Maize": {"emoji": "🌽", "season": "Kharif/Rabi", "water": "Medium"},
    "ChickPea": {"emoji": "🫘", "season": "Rabi", "water": "Low"},
    "KidneyBeans": {"emoji": "🫘", "season": "Kharif", "water": "Medium"},
    "PigeonPeas": {"emoji": "🌱", "season": "Kharif", "water": "Low"},
    "MothBeans": {"emoji": "🌱", "season": "Kharif", "water": "Low"},
    "MungBean": {"emoji": "🌱", "season": "Kharif/Summer", "water": "Low"},
    "Blackgram": {"emoji": "🌑", "season": "Kharif", "water": "Low"},
    "Lentil": {"emoji": "🟤", "season": "Rabi", "water": "Low"},
    "Pomegranate": {"emoji": "🍎", "season": "Year-round", "water": "Medium"},
    "Banana": {"emoji": "🍌", "season": "Year-round", "water": "High"},
    "Mango": {"emoji": "🥭", "season": "Summer", "water": "Medium"},
    "Grapes": {"emoji": "🍇", "season": "Winter", "water": "Medium"},
    "Watermelon": {"emoji": "🍉", "season": "Summer", "water": "High"},
    "Muskmelon": {"emoji": "🍈", "season": "Summer", "water": "Medium"},
    "Apple": {"emoji": "🍎", "season": "Winter", "water": "Medium"},
    "Orange": {"emoji": "🍊", "season": "Winter", "water": "Medium"},
    "Papaya": {"emoji": "🍈", "season": "Year-round", "water": "Medium"},
    "Coconut": {"emoji": "🥥", "season": "Year-round", "water": "High"},
    "Cotton": {"emoji": "☁️", "season": "Kharif", "water": "Medium"},
    "Jute": {"emoji": "🧶", "season": "Kharif", "water": "High"},
    "Coffee": {"emoji": "☕", "season": "Year-round", "water": "Medium"},
}
