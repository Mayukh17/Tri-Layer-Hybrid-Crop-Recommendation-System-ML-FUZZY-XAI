# TriCropXAI: Tri-Layer Hybrid ML–Fuzzy–XAI Crop Recommendation

This project implements a three-layer recommendation framework for crop selection:

1. **Layer 1 (ML):** Ensemble-based crop prediction from soil and climate inputs.
2. **Layer 2 (Fuzzy):** Fuzzy reasoning to handle uncertainty and refine predictions.
3. **Layer 3 (XAI):** Transparent explanations using SHAP/LIME and fuzzy rule trace.

The dataset used is the Kaggle Crop Recommendation dataset.

## Quick Start

1. Create and activate a Python environment (recommended Python 3.10+).
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Keep the dataset as:
   - `Crop_Recommendation.csv` in the project root
4. Run training + demo prediction:
   - `python3 main.py`

## Important Stability Note

By default, `config.py` sets:

- `USE_ADVANCED_MODELS = False`

This uses stable scikit-learn models first, which is safer for initial setup and experimentation.  
After your environment is stable, you can enable advanced models (`XGBoost`, `LightGBM`, `CatBoost`) by setting:

- `USE_ADVANCED_MODELS = True`

## Suggested Research Workflow

1. Run baseline pipeline and store metrics from `results/`.
2. Compare:
   - Layer 1 only
   - Layer 1 + Layer 2
   - Full Layer 1 + Layer 2 + Layer 3
3. Add robustness tests (noise/missing input simulations).
4. Run explainability quality checks and user trust survey.
5. Convert outcomes into:
   - problem statement
   - contributions
   - ablation results
   - explainability analysis

## Next Engineering Milestones

- Add a dedicated experiment runner with reproducible seeds and config logs.
- Add ablation script for publication tables.
- Add robustness evaluation script.
- Add Streamlit farmer-facing interface enhancements.

