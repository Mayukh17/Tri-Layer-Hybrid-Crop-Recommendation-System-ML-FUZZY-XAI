"""
Streamlit Web Dashboard – Tri-Layer Hybrid ML–Fuzzy–XAI Framework

A premium, interactive web interface for the crop recommendation system.

Usage:
    streamlit run webapp/app.py
"""

import sys
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import config
from main import TriLayerFramework


# ─── Page Configuration ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="CropXAI – Explainable Crop Recommendation",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --primary: #2D6A4F;
    --primary-light: #40916C;
    --primary-dark: #1B4332;
    --accent: #D4A373;
    --accent-light: #E9C46A;
    --bg-dark: #0A1628;
    --bg-card: #111D33;
    --text-primary: #E8F0E8;
    --text-secondary: #94A3B8;
    --success: #52B788;
    --warning: #F4A261;
    --danger: #E76F51;
    --gradient-1: linear-gradient(135deg, #2D6A4F 0%, #40916C 50%, #52B788 100%);
    --gradient-2: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
}

.stApp {
    font-family: 'Inter', sans-serif;
}

/* Hero Section */
.hero-container {
    background: linear-gradient(135deg, #0d1b2a 0%, #1b2838 50%, #1B4332 100%);
    border-radius: 20px;
    padding: 2.5rem;
    margin-bottom: 2rem;
    border: 1px solid rgba(45, 106, 79, 0.3);
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.4);
    position: relative;
    overflow: hidden;
}

.hero-container::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -30%;
    width: 60%;
    height: 200%;
    background: radial-gradient(ellipse, rgba(82, 183, 136, 0.1) 0%, transparent 70%);
    pointer-events: none;
}

.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #52B788, #E9C46A);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}

.hero-subtitle {
    font-size: 1.1rem;
    color: #94A3B8;
    font-weight: 300;
    letter-spacing: 0.3px;
}

/* Result Cards */
.result-card {
    background: linear-gradient(145deg, #111D33, #0d1b2a);
    border-radius: 16px;
    padding: 1.8rem;
    border: 1px solid rgba(82, 183, 136, 0.2);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    transition: all 0.3s ease;
    margin-bottom: 1rem;
}

.result-card:hover {
    border-color: rgba(82, 183, 136, 0.5);
    box-shadow: 0 12px 40px rgba(82, 183, 136, 0.15);
    transform: translateY(-2px);
}

.crop-name {
    font-size: 2rem;
    font-weight: 700;
    color: #52B788;
    margin: 0.5rem 0;
}

.confidence-badge {
    display: inline-block;
    padding: 0.3rem 1rem;
    border-radius: 20px;
    font-size: 0.9rem;
    font-weight: 600;
    margin: 0.3rem 0;
}

.confidence-high { background: rgba(82, 183, 136, 0.2); color: #52B788; }
.confidence-medium { background: rgba(244, 162, 97, 0.2); color: #F4A261; }
.confidence-low { background: rgba(231, 111, 81, 0.2); color: #E76F51; }

/* Layer badges */
.layer-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 0.2rem;
}

.layer-ml { background: rgba(68, 138, 255, 0.15); color: #448AFF; border: 1px solid rgba(68, 138, 255, 0.3); }
.layer-fuzzy { background: rgba(233, 196, 106, 0.15); color: #E9C46A; border: 1px solid rgba(233, 196, 106, 0.3); }
.layer-xai { background: rgba(82, 183, 136, 0.15); color: #52B788; border: 1px solid rgba(82, 183, 136, 0.3); }

/* Metric cards */
.metric-card {
    background: linear-gradient(145deg, #111D33, #162035);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    border: 1px solid rgba(82, 183, 136, 0.15);
}

.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #52B788;
}

.metric-label {
    font-size: 0.8rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.3rem;
}

/* Explanation sections */
.explanation-section {
    background: rgba(17, 29, 51, 0.6);
    border-radius: 12px;
    padding: 1.2rem;
    border-left: 3px solid #52B788;
    margin: 0.8rem 0;
}

.explanation-section h4 {
    color: #E9C46A;
    margin-bottom: 0.5rem;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0f1a, #0d1524);
}

section[data-testid="stSidebar"] label {
    color: #E8F0E8 !important;
    font-weight: 500;
    font-size: 0.95rem;
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #E8F0E8 !important;
}

/* Hide Streamlit menu */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Slider styling – high contrast */
.stSlider [data-testid="stThumbValue"] {
    color: #FFFFFF !important;
    font-weight: 600;
    font-size: 0.85rem;
}

.stSlider [data-baseweb="slider"] [role="slider"] {
    background-color: #FFFFFF !important;
    border: 3px solid #38BDF8 !important;
    width: 18px !important;
    height: 18px !important;
}

.stSlider [data-baseweb="slider"] > div > div:first-child {
    background-color: rgba(56, 189, 248, 0.25) !important;
}

.stSlider [data-baseweb="slider"] > div > div:nth-child(2) {
    background: linear-gradient(90deg, #38BDF8, #06B6D4) !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    background-color: rgba(17, 29, 51, 0.8);
    border-radius: 10px;
    padding: 10px 20px;
    color: #94A3B8;
    border: 1px solid rgba(82, 183, 136, 0.1);
}

.stTabs [aria-selected="true"] {
    background-color: rgba(82, 183, 136, 0.15);
    color: #52B788;
    border-color: rgba(82, 183, 136, 0.4);
}
</style>
""", unsafe_allow_html=True)


# ─── Session State ───────────────────────────────────────────────────────────
@st.cache_resource
def load_framework():
    """Train the framework once and cache it."""
    framework = TriLayerFramework()
    framework.train()
    return framework


# ─── Helper Functions ────────────────────────────────────────────────────────

def get_confidence_class(conf):
    if conf > 0.7:
        return "confidence-high", "HIGH"
    elif conf > 0.4:
        return "confidence-medium", "MODERATE"
    else:
        return "confidence-low", "LOW"


def create_radar_chart(input_dict):
    """Create a radar chart of input parameters."""
    # Normalize values to 0-1 range for visualization
    ranges = {
        "Nitrogen": (0, 140), "Phosphorus": (0, 145),
        "Potassium": (0, 205), "Temperature": (8, 44),
        "Humidity": (14, 100), "pH_Value": (3.5, 10),
        "Rainfall": (20, 300),
    }
    
    features = list(input_dict.keys())
    values = []
    for f in features:
        mn, mx = ranges.get(f, (0, 100))
        normalized = (input_dict[f] - mn) / (mx - mn + 1e-8)
        values.append(max(0, min(1, normalized)))
    
    values.append(values[0])  # close the polygon
    features.append(features[0])

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=features,
        fill='toself',
        fillcolor='rgba(82, 183, 136, 0.2)',
        line=dict(color='#52B788', width=2),
        marker=dict(size=8, color='#52B788'),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(17, 29, 51, 0.8)',
            radialaxis=dict(
                visible=True, range=[0, 1],
                gridcolor='rgba(148, 163, 184, 0.1)',
                linecolor='rgba(148, 163, 184, 0.1)',
                tickfont=dict(size=9, color='#94A3B8'),
            ),
            angularaxis=dict(
                gridcolor='rgba(148, 163, 184, 0.1)',
                linecolor='rgba(148, 163, 184, 0.2)',
                tickfont=dict(size=11, color='#E8F0E8'),
            ),
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=350,
        margin=dict(l=60, r=60, t=30, b=30),
        showlegend=False,
    )
    return fig


def create_shap_waterfall(shap_data, crop_name):
    """Create a SHAP waterfall chart."""
    if "feature_contributions" not in shap_data:
        return None

    contributions = shap_data["feature_contributions"][:8]
    features = [f"{f} = {v:.1f}" for f, v, s in contributions]
    values = [s for _, _, s in contributions]
    colors = ['#52B788' if v > 0 else '#E76F51' for v in values]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=features,
        x=values,
        orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.4f}" for v in values],
        textposition='auto',
        textfont=dict(size=11, color='white'),
    ))
    fig.update_layout(
        title=dict(
            text=f"Feature Impact on {crop_name} Prediction",
            font=dict(size=14, color='#E8F0E8'),
        ),
        xaxis=dict(
            title="SHAP Value",
            gridcolor='rgba(148, 163, 184, 0.1)',
            zerolinecolor='rgba(148, 163, 184, 0.3)',
            tickfont=dict(color='#94A3B8'),
            title_font=dict(color='#94A3B8'),
        ),
        yaxis=dict(
            tickfont=dict(color='#E8F0E8', size=11),
            autorange='reversed',
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=350,
        margin=dict(l=150, r=30, t=50, b=40),
    )
    return fig


def create_top3_chart(top3):
    """Create a horizontal bar chart for top-3 predictions."""
    crops = [c for c, _ in top3]
    probs = [p * 100 for _, p in top3]
    emojis = [config.CROP_INFO.get(c, {}).get("emoji", "🌱") for c in crops]
    labels = [f"{e} {c}" for e, c in zip(emojis, crops)]

    colors = ['#52B788', '#40916C', '#2D6A4F']

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels,
        x=probs,
        orientation='h',
        marker=dict(
            color=colors[:len(crops)],
            line=dict(width=0),
        ),
        text=[f"{p:.1f}%" for p in probs],
        textposition='inside',
        textfont=dict(size=14, color='white', family='Inter'),
    ))
    fig.update_layout(
        xaxis=dict(
            range=[0, 100],
            title="Confidence (%)",
            gridcolor='rgba(148, 163, 184, 0.1)',
            tickfont=dict(color='#94A3B8'),
            title_font=dict(color='#94A3B8'),
        ),
        yaxis=dict(
            tickfont=dict(color='#E8F0E8', size=14),
            autorange='reversed',
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=200,
        margin=dict(l=130, r=30, t=10, b=40),
    )
    return fig


def create_fusion_gauge(fused_result):
    """Create a gauge showing the ML vs Fuzzy fusion balance."""
    alpha = fused_result.get("alpha_adaptive", 0.5)

    fig = go.Figure()
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=alpha * 100,
        number=dict(suffix="%", font=dict(size=28, color='#E8F0E8')),
        gauge=dict(
            axis=dict(range=[0, 100], dtick=25,
                     tickfont=dict(color='#94A3B8', size=10)),
            bar=dict(color='#52B788', thickness=0.6),
            bgcolor='rgba(17, 29, 51, 0.8)',
            bordercolor='rgba(82, 183, 136, 0.3)',
            steps=[
                dict(range=[0, 40], color='rgba(233, 196, 106, 0.15)'),
                dict(range=[40, 60], color='rgba(148, 163, 184, 0.1)'),
                dict(range=[60, 100], color='rgba(68, 138, 255, 0.15)'),
            ],
            threshold=dict(
                line=dict(color='#E9C46A', width=2),
                thickness=0.8,
                value=50,
            ),
        ),
    ))

    fig.add_annotation(x=0.15, y=-0.15, text="← Fuzzy", showarrow=False,
                       font=dict(size=11, color='#E9C46A'))
    fig.add_annotation(x=0.85, y=-0.15, text="ML →", showarrow=False,
                       font=dict(size=11, color='#448AFF'))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=220,
        margin=dict(l=30, r=30, t=30, b=50),
    )
    return fig


# ─── Main App ───────────────────────────────────────────────────────────────

def main():
    # Hero
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">🌾 CropXAI</div>
        <div class="hero-subtitle">
            Tri-Layer Hybrid ML–Fuzzy–XAI Framework for Explainable Crop Recommendation
        </div>
        <div style="margin-top: 12px;">
            <span class="layer-badge layer-ml">Layer 1: ML Ensemble</span>
            <span class="layer-badge layer-fuzzy">Layer 2: Fuzzy Logic</span>
            <span class="layer-badge layer-xai">Layer 3: Explainable AI</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Load framework
    with st.spinner("🔧 Training the Tri-Layer Framework... This may take a minute."):
        framework = load_framework()

    # ── Sidebar: Input Parameters ────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🌍 Soil & Climate Parameters")
        st.markdown("---")

        nitrogen = st.slider("🧪 Nitrogen (N)", 0, 140, 50,
                            help="Ratio of Nitrogen content in soil")
        phosphorus = st.slider("🧪 Phosphorus (P)", 5, 145, 55,
                              help="Ratio of Phosphorus content in soil")
        potassium = st.slider("🧪 Potassium (K)", 5, 205, 40,
                             help="Ratio of Potassium content in soil")

        st.markdown("---")

        temperature = st.slider("🌡️ Temperature (°C)", 8.0, 44.0, 25.0, 0.1,
                               help="Average temperature in Celsius")
        humidity = st.slider("💧 Humidity (%)", 14.0, 100.0, 70.0, 0.1,
                            help="Relative humidity percentage")
        ph_value = st.slider("⚗️ pH Value", 3.5, 10.0, 6.5, 0.1,
                            help="pH value of the soil")
        rainfall = st.slider("🌧️ Rainfall (mm)", 20.0, 300.0, 150.0, 0.1,
                            help="Rainfall in millimeters")

        st.markdown("---")

        # Quick presets
        st.markdown("### ⚡ Quick Presets")
        preset = st.selectbox("Load preset conditions:", [
            "Custom", "Rice Field", "Maize Farm", "Apple Orchard",
            "Coffee Plantation", "Cotton Field"
        ])

        presets = {
            "Rice Field": {"Nitrogen": 85, "Phosphorus": 50, "Potassium": 40,
                          "Temperature": 23.0, "Humidity": 82.0, "pH_Value": 6.5,
                          "Rainfall": 240.0},
            "Maize Farm": {"Nitrogen": 75, "Phosphorus": 48, "Potassium": 20,
                          "Temperature": 23.0, "Humidity": 64.0, "pH_Value": 6.2,
                          "Rainfall": 85.0},
            "Apple Orchard": {"Nitrogen": 20, "Phosphorus": 130, "Potassium": 200,
                             "Temperature": 23.0, "Humidity": 92.0, "pH_Value": 6.0,
                             "Rainfall": 110.0},
            "Coffee Plantation": {"Nitrogen": 100, "Phosphorus": 20, "Potassium": 30,
                                 "Temperature": 27.0, "Humidity": 58.0, "pH_Value": 6.8,
                                 "Rainfall": 160.0},
            "Cotton Field": {"Nitrogen": 115, "Phosphorus": 45, "Potassium": 20,
                            "Temperature": 24.0, "Humidity": 80.0, "pH_Value": 7.0,
                            "Rainfall": 80.0},
        }

    # Apply preset if selected
    if preset != "Custom" and preset in presets:
        p = presets[preset]
        nitrogen = p["Nitrogen"]
        phosphorus = p["Phosphorus"]
        potassium = p["Potassium"]
        temperature = p["Temperature"]
        humidity = p["Humidity"]
        ph_value = p["pH_Value"]
        rainfall = p["Rainfall"]

    # Build input
    input_dict = {
        "Nitrogen": nitrogen,
        "Phosphorus": phosphorus,
        "Potassium": potassium,
        "Temperature": temperature,
        "Humidity": humidity,
        "pH_Value": ph_value,
        "Rainfall": rainfall,
    }

    # ── Predict Button ───────────────────────────────────────────────────
    predict_btn = st.button("🚀 Get Crop Recommendation", type="primary",
                           use_container_width=True)

    if predict_btn or "last_result" in st.session_state:
        if predict_btn:
            with st.spinner("🔬 Analyzing through all 3 layers..."):
                result = framework.predict(input_dict)
                st.session_state["last_result"] = result
                st.session_state["last_input"] = input_dict
        
        result = st.session_state.get("last_result")
        input_dict = st.session_state.get("last_input", input_dict)

        if result:
            crop = result["recommendation"]
            crop_info = config.CROP_INFO.get(crop, {})
            emoji = crop_info.get("emoji", "🌱")
            conf = result["confidence"]
            conf_class, conf_label = get_confidence_class(conf)

            # ── Primary Result ─────────────────────────────────────
            col1, col2 = st.columns([2, 1])

            with col1:
                st.markdown(f"""
                <div class="result-card">
                    <div style="font-size: 0.9rem; color: #94A3B8; text-transform: uppercase;
                                letter-spacing: 2px; font-weight: 600;">Recommended Crop</div>
                    <div class="crop-name">{emoji} {crop}</div>
                    <span class="confidence-badge {conf_class}">
                        {conf_label} confidence: {conf:.1%}
                    </span>
                    <div style="margin-top: 0.8rem; color: #94A3B8; font-size: 0.9rem;">
                        Season: {crop_info.get('season', 'N/A')} &nbsp;|&nbsp;
                        Water: {crop_info.get('water', 'N/A')}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Top-3 chart
                st.plotly_chart(create_top3_chart(result["top3"]),
                               use_container_width=True)

            with col2:
                # Radar chart
                st.plotly_chart(create_radar_chart(input_dict),
                               use_container_width=True)

            # ── Layer Metrics ──────────────────────────────────────
            st.markdown("### 📊 Layer-by-Layer Analysis")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{result['ml_confidence']:.1%}</div>
                    <div class="metric-label">ML Confidence</div>
                    <span class="layer-badge layer-ml">Layer 1</span>
                </div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{result['fuzzy_confidence']:.1%}</div>
                    <div class="metric-label">Fuzzy Confidence</div>
                    <span class="layer-badge layer-fuzzy">Layer 2</span>
                </div>""", unsafe_allow_html=True)
            with m3:
                agreement = result["fused_result"].get("agreement", False)
                agree_text = "✓ Yes" if agreement else "✗ No"
                agree_color = "#52B788" if agreement else "#F4A261"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="color:{agree_color}">{agree_text}</div>
                    <div class="metric-label">ML-Fuzzy Agreement</div>
                    <span class="layer-badge layer-fuzzy">Fusion</span>
                </div>""", unsafe_allow_html=True)
            with m4:
                consistency = result["explanation"].get("consistency", {})
                con_score = consistency.get("score", 0)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{con_score:.0%}</div>
                    <div class="metric-label">Explanation Consistency</div>
                    <span class="layer-badge layer-xai">Layer 3</span>
                </div>""", unsafe_allow_html=True)

            # ── Detailed Explanations (Tabs) ───────────────────────
            st.markdown("### 🧠 Detailed Explanations")

            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📊 SHAP Analysis", "🔍 LIME Analysis",
                "🧠 Fuzzy Reasoning", "🔄 What-If Scenarios",
                "🔀 Fusion Details"
            ])

            with tab1:
                shap_data = result["explanation"].get("shap", {})
                if "feature_contributions" in shap_data:
                    fig = create_shap_waterfall(shap_data, crop)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                    col_pos, col_neg = st.columns(2)
                    with col_pos:
                        st.markdown("""<div class="explanation-section">
                        <h4>✅ Supporting Factors</h4>""", unsafe_allow_html=True)
                        for feat, val, shap_val in shap_data.get("positive_features", [])[:5]:
                            st.markdown(f"**{feat}** = {val:.2f} → impact: `+{shap_val:.4f}`")
                        st.markdown("</div>", unsafe_allow_html=True)

                    with col_neg:
                        st.markdown("""<div class="explanation-section">
                        <h4>⚠️ Opposing Factors</h4>""", unsafe_allow_html=True)
                        for feat, val, shap_val in shap_data.get("negative_features", [])[:5]:
                            st.markdown(f"**{feat}** = {val:.2f} → impact: `{shap_val:.4f}`")
                        st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("SHAP analysis data not available.")

            with tab2:
                lime_data = result["explanation"].get("lime", {})
                if "feature_weights" in lime_data:
                    st.markdown(f"**Explaining: {lime_data.get('explained_class', crop)}**")

                    features_l = [f for f, _ in lime_data["feature_weights"]]
                    weights_l = [w for _, w in lime_data["feature_weights"]]
                    colors_l = ['#52B788' if w > 0 else '#E76F51' for w in weights_l]

                    fig_lime = go.Figure()
                    fig_lime.add_trace(go.Bar(
                        y=features_l, x=weights_l,
                        orientation='h',
                        marker=dict(color=colors_l),
                        text=[f"{w:+.3f}" for w in weights_l],
                        textposition='auto',
                        textfont=dict(color='white'),
                    ))
                    fig_lime.update_layout(
                        xaxis=dict(title="Feature Weight",
                                  gridcolor='rgba(148,163,184,0.1)',
                                  zerolinecolor='rgba(148,163,184,0.3)',
                                  tickfont=dict(color='#94A3B8'),
                                  title_font=dict(color='#94A3B8')),
                        yaxis=dict(autorange='reversed',
                                  tickfont=dict(color='#E8F0E8', size=10)),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        height=300, margin=dict(l=200, r=30, t=10, b=40),
                    )
                    st.plotly_chart(fig_lime, use_container_width=True)

                    if lime_data.get("r_squared"):
                        st.caption(f"Local model fit: R² = {lime_data['r_squared']:.3f}")
                else:
                    st.info("LIME analysis data not available.")

            with tab3:
                fuzzy_trace = result["explanation"].get("fuzzy_trace")
                if fuzzy_trace:
                    # Condition summary
                    st.markdown("""<div class="explanation-section">
                    <h4>📋 Current Soil & Climate Conditions</h4>""",
                    unsafe_allow_html=True)
                    st.markdown(fuzzy_trace.get("condition_summary", ""))
                    st.markdown("</div>", unsafe_allow_html=True)

                    # Reasoning chain
                    st.markdown("**🔗 Reasoning Chain:**")
                    for step in fuzzy_trace.get("reasoning_chain", []):
                        st.markdown(f"→ {step}")

                    # Activated rules
                    st.markdown("**📜 Top Activated Rules:**")
                    for ra in fuzzy_trace.get("rule_activations", [])[:5]:
                        source_icon = "📊" if ra["source"] == "mined" else "👨‍🌾"
                        st.markdown(
                            f"{source_icon} `{ra['rule_text']}` "
                            f"(activation: **{ra['activation']:.3f}**)"
                        )

                    # Confidence explanation
                    st.info(fuzzy_trace.get("confidence_explanation", ""))
                else:
                    st.info("Fuzzy trace not available.")

            with tab4:
                cf_data = result["explanation"].get("counterfactuals", [])
                if cf_data:
                    st.markdown("**Minimal changes needed for a different recommendation:**")
                    for i, cf in enumerate(cf_data, 1):
                        new_crop_idx = cf.get("new_prediction_idx", 0)
                        new_crop = framework.data["crop_classes"][new_crop_idx] \
                            if new_crop_idx < len(framework.data["crop_classes"]) else "?"
                        new_emoji = config.CROP_INFO.get(new_crop, {}).get("emoji", "🌱")

                        st.markdown(f"""<div class="explanation-section">
                        <h4>Scenario {i}: → {new_emoji} {new_crop} 
                        (confidence: {cf['new_confidence']:.1%})</h4>""",
                        unsafe_allow_html=True)

                        for feat, (old_v, new_v) in cf["changed_features"].items():
                            direction = "⬆️" if new_v > old_v else "⬇️"
                            change = abs(new_v - old_v)
                            st.markdown(
                                f"{direction} **{feat}**: {old_v:.1f} → {new_v:.1f} "
                                f"(change: {change:.1f})"
                            )
                        st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("No counterfactual scenarios found.")

            with tab5:
                fused = result["fused_result"]

                fc1, fc2 = st.columns(2)
                with fc1:
                    st.markdown("**Fusion Weight (α):**")
                    st.plotly_chart(create_fusion_gauge(fused),
                                   use_container_width=True)
                    st.caption("Higher α = More ML influence | Lower α = More Fuzzy influence")

                with fc2:
                    st.markdown("**Prediction Comparison:**")
                    comparison_data = {
                        "Method": ["ML Ensemble", "Fuzzy Logic", "Fused (Final)"],
                        "Prediction": [
                            fused.get("ml_prediction", "?"),
                            fused.get("fuzzy_prediction", "?"),
                            fused.get("fused_prediction", "?")
                        ],
                        "Confidence": [
                            f"{fused.get('ml_confidence', 0):.1%}",
                            f"{fused.get('fuzzy_confidence', 0):.1%}",
                            f"{fused.get('fused_confidence', 0):.1%}",
                        ]
                    }
                    st.table(pd.DataFrame(comparison_data))

                    # Fusion explanation from fuzzy trace
                    if fuzzy_trace and fuzzy_trace.get("fusion_explanation"):
                        st.info(f"🔀 {fuzzy_trace['fusion_explanation']}")

            # ── Summary ────────────────────────────────────────────
            summary = result["explanation"].get("summary", "")
            if summary:
                st.markdown("### 📝 Summary")
                st.success(summary)

    else:
        # Welcome state
        st.markdown("""
        <div style="text-align: center; padding: 3rem;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">🌾</div>
            <h2 style="color: #52B788;">Welcome to CropXAI</h2>
            <p style="color: #94A3B8; font-size: 1.1rem; max-width: 600px; margin: 0 auto;">
                Adjust the soil and climate parameters in the sidebar,
                then click <strong>"Get Crop Recommendation"</strong> to receive
                an AI-powered, fully explainable crop suggestion.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Dataset overview
        st.markdown("### 📈 Dataset Overview")
        df = pd.read_csv(config.DATA_PATH)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Samples", f"{len(df):,}")
        with col2:
            st.metric("Crop Types", df[config.TARGET_COLUMN].nunique())
        with col3:
            st.metric("Features", len(config.FEATURE_COLUMNS))

        # Crop distribution
        fig_dist = px.bar(
            df[config.TARGET_COLUMN].value_counts().reset_index(),
            x="Crop", y="count",
            color="count",
            color_continuous_scale=["#1B4332", "#2D6A4F", "#40916C", "#52B788"],
        )
        fig_dist.update_layout(
            title="Crop Distribution in Dataset",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(gridcolor='rgba(148,163,184,0.1)', tickfont=dict(color='#E8F0E8')),
            yaxis=dict(gridcolor='rgba(148,163,184,0.1)', tickfont=dict(color='#94A3B8'),
                      title="Count"),
            coloraxis_showscale=False,
            height=350,
        )
        st.plotly_chart(fig_dist, use_container_width=True)


if __name__ == "__main__":
    main()
