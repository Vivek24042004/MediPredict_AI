import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import os

try:
    from streamlit_lottie import st_lottie
    HAS_LOTTIE = True
except ImportError:
    HAS_LOTTIE = False

from utils.model_loader import load_models
from utils.predictor import predict_disease
from utils.risk_engine import risk_level
from utils.recommendation_engine import get_recommendation
from utils.report_generator import generate_report
from utils.test_recommendations import get_advanced_tests, get_urgency_color

try:
    from utils.shap_explainer import explain_prediction
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    from utils.chatbot import doctor_chatbot
    HAS_CHATBOT = True
except Exception:
    HAS_CHATBOT = False

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

models, scalers = load_models()

try:
    with open("assets/animation.json") as f:
        animation = json.load(f)
    has_animation = True
except FileNotFoundError:
    has_animation = False

# ─────────────────────────────────────────────────────────────────────────────
#  GLOBAL CSS — Healthcare teal/cyan palette inspired by the dashboard image
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(145deg, #0a1628 0%, #0d2137 40%, #0a1f35 70%, #071520 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071520 0%, #0a1f35 100%);
    border-right: 1px solid #0d4a6b;
}

/* ── HERO TITLE ── */
.hero-title {
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #2dd4bf, #06b6d4, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: .4rem;
}
.hero-sub {
    font-size: 1.05rem;
    color: #7dd3fc;
    font-weight: 400;
}
.hero-check {
    color: #5eead4;
    font-size: .9rem;
    line-height: 2;
}

/* ── Cards ── */
.med-card {
    background: linear-gradient(135deg, rgba(13,33,55,0.9), rgba(15,40,65,0.95));
    border: 1px solid rgba(13,148,136,0.25);
    border-radius: 16px;
    padding: 1.3rem;
    margin-bottom: .8rem;
}

/* ── STAT PILLS ── */
.stat-pill {
    background: rgba(13,148,136,0.12);
    border: 1px solid rgba(13,148,136,0.3);
    border-radius: 50px;
    padding: .3rem 1rem;
    font-size: .8rem;
    color: #2dd4bf;
    display: inline-block;
    margin: .2rem;
}

/* ── RISK BOX ── */
.risk-box {
    padding: 1rem 1.5rem;
    border-radius: 14px;
    font-size: 1rem;
    font-weight: 700;
    text-align: center;
    margin: .8rem 0;
    letter-spacing: .02em;
}

/* ── TEST RECOMMENDATION CARD ── */
.test-card {
    background: linear-gradient(135deg, rgba(15,40,65,0.95), rgba(10,30,52,0.98));
    border: 1px solid rgba(239,68,68,0.35);
    border-radius: 14px;
    padding: 1.2rem;
    margin: .5rem 0;
}
.test-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: .5rem;
}
.test-name {
    font-size: .97rem;
    font-weight: 700;
    color: #f1f5f9;
}
.test-category {
    font-size: .75rem;
    color: #94a3b8;
    margin-bottom: .4rem;
}
.test-why {
    font-size: .83rem;
    color: #cbd5e1;
    line-height: 1.5;
}
.test-normal {
    font-size: .75rem;
    color: #5eead4;
    margin-top: .4rem;
    padding: .3rem .7rem;
    background: rgba(13,148,136,0.1);
    border-radius: 6px;
    border-left: 2px solid #0d9488;
}
.urgency-badge {
    font-size: .7rem;
    font-weight: 700;
    padding: .2rem .6rem;
    border-radius: 20px;
    text-transform: uppercase;
    letter-spacing: .05em;
}
.urgent-badge  { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.35); }
.soon-badge    { background: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }
.routine-badge { background: rgba(6,182,212,0.12);  color: #22d3ee; border: 1px solid rgba(6,182,212,0.3); }

.critical-alert {
    background: linear-gradient(135deg, rgba(127,29,29,0.3), rgba(153,27,27,0.2));
    border: 2px solid rgba(239,68,68,0.5);
    border-radius: 14px;
    padding: 1rem 1.3rem;
    margin: 1rem 0;
}

/* ── Section titles ── */
.section-title {
    font-size: 1rem;
    font-weight: 700;
    color: #2dd4bf;
    border-left: 3px solid #0d9488;
    padding-left: .7rem;
    margin: 1.5rem 0 .7rem;
    text-transform: uppercase;
    letter-spacing: .06em;
}

/* ── Streamlit overrides ── */
.stButton > button {
    background: linear-gradient(135deg, #0d9488, #0891b2);
    color: white;
    border: none;
    height: 50px;
    border-radius: 12px;
    font-size: .95rem;
    font-weight: 600;
    letter-spacing: .02em;
    width: 100%;
    transition: all .2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0f766e, #0e7490);
    box-shadow: 0 0 20px rgba(13,148,136,0.4);
    transform: translateY(-1px);
}

.stTabs [data-baseweb="tab-list"] {
    background: rgba(13,33,55,0.8);
    border-radius: 12px;
    padding: .3rem;
    gap: .3rem;
    border: 1px solid rgba(13,148,136,0.2);
}
.stTabs [data-baseweb="tab"] {
    color: #64748b;
    border-radius: 8px;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: rgba(13,148,136,0.2) !important;
    color: #2dd4bf !important;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background: rgba(10,30,52,0.8) !important;
    color: #e2e8f0 !important;
    border: 1px solid rgba(13,148,136,0.3) !important;
    border-radius: 8px !important;
}
div[data-testid="stSelectbox"] > div {
    background: rgba(10,30,52,0.8) !important;
    border: 1px solid rgba(13,148,136,0.3) !important;
}

div[data-testid="stInfo"]    { background: rgba(13,148,136,0.08); border: 1px solid rgba(13,148,136,0.3); }
div[data-testid="stSuccess"] { background: rgba(34,197,94,0.08);  border: 1px solid rgba(34,197,94,0.3); }
div[data-testid="stWarning"] { background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.3); }
div[data-testid="stError"]   { background: rgba(239,68,68,0.08);  border: 1px solid rgba(239,68,68,0.3); }

.streamlit-expanderHeader { background: rgba(13,33,55,0.8) !important; color: #2dd4bf !important; }
hr { border-color: rgba(13,148,136,0.25) !important; }

/* ── Input section labels ── */
.input-section {
    font-size: .8rem;
    font-weight: 700;
    color: #0d9488;
    text-transform: uppercase;
    letter-spacing: .07em;
    margin: .8rem 0 .4rem;
    padding: .3rem .7rem;
    background: rgba(13,148,136,0.08);
    border-radius: 6px;
    border-left: 2px solid #0d9488;
}

/* ── DISCLAIMER ── */
.disclaimer {
    background: rgba(239,68,68,0.06);
    border: 1px solid rgba(239,68,68,0.2);
    border-radius: 10px;
    padding: .8rem 1.2rem;
    font-size: .78rem;
    color: #fca5a5;
    text-align: center;
    margin-top: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────────────────────────────────────
#  HERO SECTION
# ─────────────────────────────────────────────────────────────────────────────
col_hero, col_anim = st.columns([2, 1])

with col_hero:
    st.markdown('<p class="hero-title">🏥 MediPredict AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Explainable Multi-Disease Risk Prediction System</p>',
        unsafe_allow_html=True
    )
    st.markdown("""
    <div class="hero-check">
        🩸 &nbsp;Diabetes &nbsp;&nbsp;
        🫀 &nbsp;Heart Disease &nbsp;&nbsp;
        🫘 &nbsp;Chronic Kidney Disease
    </div>""", unsafe_allow_html=True)

with col_anim:
    if has_animation and HAS_LOTTIE:
        st_lottie(animation, height=200)
    else:
        st.markdown("""
        <div style='text-align:center; padding:1.5rem;'>
            <div style='font-size:4.5rem; filter:drop-shadow(0 0 20px rgba(13,148,136,0.5));'>🏥</div>
            <div style='color:#2dd4bf; font-size:.9rem; font-weight:600; margin-top:.5rem;'>MediPredict AI</div>
            <div style='color:#475569; font-size:.75rem;'>AI-Powered Healthcare</div>
        </div>""", unsafe_allow_html=True)

# Stat row
c1, c2, c3, c4 = st.columns(4)
for col, icon, val, label in [
    (c1, "🦠", "3 Diseases", "Covered"),
    (c2, "🤖", "3 ML Models", "Per Disease"),
    (c3, "🧠", "XAI", "Explainable"),
    (c4, "⚠️", ">70% Trigger", "Advanced Tests"),
]:
    col.markdown(f"""
    <div class='med-card' style='text-align:center; padding:.9rem;'>
        <div style='font-size:1.8rem;'>{icon}</div>
        <div style='font-size:1rem; font-weight:700; color:#2dd4bf;'>{val}</div>
        <div style='font-size:.72rem; color:#64748b;'>{label}</div>
    </div>""", unsafe_allow_html=True)

st.success("✅ System Ready — Models loaded")
st.divider()


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER — XAI chart with plotly (rendered in Streamlit)
# ─────────────────────────────────────────────────────────────────────────────
def xai_bar_chart(feature_names, importances, disease_label):
    paired = sorted(zip(importances, feature_names), reverse=True)[:10]
    feats  = [p[1] for p in reversed(paired)]
    vals   = [p[0] for p in reversed(paired)]
    fig = px.bar(
        x=vals, y=feats, orientation='h',
        color=vals,
        color_continuous_scale=["#0e4a6e","#0d9488","#2dd4bf"],
        labels={"x": "Importance", "y": ""},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        showlegend=False,
        coloraxis_showscale=False,
        font={"color": "#e2e8f0", "family": "Plus Jakarta Sans"},
        title={"text": f"🧠 Feature Importance — {disease_label}",
               "font": {"size": 13, "color": "#2dd4bf"}},
        xaxis={"gridcolor": "#1e3a5f", "tickfont": {"size": 9}},
        yaxis={"gridcolor": "#1e3a5f", "tickfont": {"size": 9}},
        margin=dict(t=40, b=20, l=10, r=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER — Gauge chart
# ─────────────────────────────────────────────────────────────────────────────
def gauge_chart(prob, risk, disease_label):
    risk = risk.replace(" Risk", "").strip()
    color = "#ef4444" if risk == "High" else "#f59e0b" if risk == "Moderate" else "#22c55e"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 42, "color": color}},
        title={"text": f"{disease_label} Risk Score",
               "font": {"size": 13, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#334155"},
            "bar":  {"color": color, "thickness": 0.22},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  35], "color": "rgba(34,197,94,0.12)"},
                {"range": [35, 70], "color": "rgba(245,158,11,0.12)"},
                {"range": [70,100], "color": "rgba(239,68,68,0.15)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.8, "value": prob * 100,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0", "family": "Plus Jakarta Sans"},
        height=270,
        margin=dict(t=30, b=10, l=20, r=20),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER — Render advanced test cards
# ─────────────────────────────────────────────────────────────────────────────
def render_test_cards(tests: list):
    urgency_order = {"Urgent": 0, "Soon": 1, "Routine": 2}
    tests_sorted  = sorted(tests, key=lambda t: urgency_order.get(t["urgency"], 3))

    badge_class = {"Urgent": "urgent-badge", "Soon": "soon-badge", "Routine": "routine-badge"}

    cols = st.columns(2)
    for i, t in enumerate(tests_sorted):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="test-card">
                <div class="test-card-header">
                    <div class="test-name">{t['icon']} {t['name']}</div>
                    <span class="urgency-badge {badge_class.get(t['urgency'], '')}">
                        {t['urgency']}
                    </span>
                </div>
                <div class="test-category">📁 {t['category']}</div>
                <div class="test-why">{t['why']}</div>
                <div class="test-normal">📊 Normal Range: {t['normal']}</div>
            </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  MASTER render_results
# ─────────────────────────────────────────────────────────────────────────────
def render_results(prob, risk, recommendation, disease_label,
                   model_obj, input_data, feature_names, patient_name):

    # Normalize risk string
    risk = risk.replace(" Risk", "").strip()
    rl = risk.lower()
    if   "high"     in rl: risk = "High"
    elif "moderate" in rl or "medium" in rl: risk = "Moderate"
    else: risk = "Low"

    # ── Gauge + badge ────────────────────────────────────────────────────────
    col_g, col_d = st.columns([1, 1])
    with col_g:
        st.plotly_chart(gauge_chart(prob, risk, disease_label), use_container_width=True)

    with col_d:
        hex_color = {"High": "#ef4444", "Moderate": "#f59e0b", "Low": "#22c55e"}[risk]
        r_c = int(hex_color[1:3], 16)
        g_c = int(hex_color[3:5], 16)
        b_c = int(hex_color[5:7], 16)
        icon = {"High": "🔴", "Moderate": "🟡", "Low": "🟢"}[risk]
        st.markdown(f"""
        <div class='risk-box' style='background:rgba({r_c},{g_c},{b_c},0.12);
             border:2px solid {hex_color}; color:{hex_color};'>
            {icon} &nbsp; {risk} Risk
            <br><span style='font-size:.85rem; font-weight:400; color:#94a3b8;'>
                Probability: {round(prob*100,1)}%
            </span>
        </div>""", unsafe_allow_html=True)

        if risk == "Low":
            st.success("✅ Low risk detected. Maintain healthy habits!")
        elif risk == "Moderate":
            st.warning("⚠️ Moderate risk. Review recommendations below.")
        else:
            st.error("🚨 High risk. Please consult a doctor promptly.")

        st.info(f"💊 **{recommendation}")

    # ── XAI ──────────────────────────────────────────────────────────────────
    shap_df     = None
    importances = None

    st.markdown("<div class='section-title'>🧠 Explainable AI</div>", unsafe_allow_html=True)
    try:
        if HAS_SHAP:
            shap_df = explain_prediction(
                model_obj,
                np.array(input_data).reshape(1, -1),
                feature_names
            )
            importances = shap_df["Importance"].tolist() if "Importance" in shap_df.columns else None
        else:
            # Fallback: use model's built-in feature importance
            if hasattr(model_obj, "feature_importances_"):
                importances = model_obj.feature_importances_.tolist()
            elif hasattr(model_obj, "coef_"):
                importances = np.abs(model_obj.coef_[0]).tolist()

        if importances:
            st.plotly_chart(
                xai_bar_chart(feature_names, importances, disease_label),
                use_container_width=True
            )
            # Top 5 table
            paired = sorted(zip(importances, feature_names), reverse=True)[:5]
            total  = sum(importances) or 1
            st.markdown("**Top Contributing Factors:**")
            for rank, (imp, feat) in enumerate(paired, 1):
                pct = round(imp / total * 100, 1)
                bar_filled = int(pct / 5)
                bar = "█" * bar_filled + "░" * (20 - bar_filled)
                st.markdown(f"""
                <div style='background:rgba(13,148,136,0.08); border:1px solid rgba(13,148,136,0.2);
                     border-radius:8px; padding:.5rem .9rem; margin:.3rem 0; font-size:.85rem;'>
                    <b style='color:#2dd4bf;'>#{rank} {feat}</b>
                    &nbsp;&nbsp;
                    <span style='color:#94a3b8; font-family:monospace; font-size:.78rem;'>{bar[:14]}</span>
                    &nbsp;
                    <span style='color:#5eead4;'>{pct}%</span>
                </div>""", unsafe_allow_html=True)
        else:
            st.info("Feature importance not available for this model type.")
    except Exception as e:
        st.warning(f"XAI unavailable: {e}")

    # ── ADVANCED TEST RECOMMENDATIONS (only if prob > 70%) ────────────────────
    advanced_tests = []
    if prob > 0.70:
        advanced_tests = get_advanced_tests(disease_label)
        st.markdown("<div class='section-title'>⚠️ Advanced Tests Recommended</div>",
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="critical-alert">
            <div style='font-size:1rem; font-weight:700; color:#f87171; margin-bottom:.4rem;'>
                🚨 High Risk Alert — {round(prob*100,1)}% Probability
            </div>
            <div style='font-size:.85rem; color:#fca5a5;'>
                Your risk score exceeds <b>70%</b>. The following advanced diagnostic tests
                are strongly recommended. Please consult your physician as soon as possible
                to schedule these evaluations.
            </div>
        </div>""", unsafe_allow_html=True)
        render_test_cards(advanced_tests)

    # ── REPORT ────────────────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>📄 Medical Report</div>", unsafe_allow_html=True)
    if not patient_name:
        st.warning("⚠️ Enter patient name above to generate a downloadable PDF report.")
    else:
        current_date = pd.Timestamp.now().strftime("%d %B %Y")
        try:
            file = generate_report(
                name=patient_name,
                disease=disease_label,
                probability=prob,
                risk_level=risk,
                date=current_date,
                feature_names=feature_names if importances else None,
                importances=importances,
                advanced_tests=advanced_tests if prob > 0.70 else None,
                recommendation=recommendation,
            )
            with open(file, "rb") as f:
                safe = disease_label.lower().replace(" ", "_")
                st.download_button(
                    label=f"⬇️ Download {disease_label} Report (PDF)",
                    data=f,
                    file_name=f"{patient_name}_{safe}_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            st.markdown("""
            <div style='font-size:.78rem; color:#5eead4; text-align:center; margin-top:.3rem;'>
                📋 Report includes: Risk summary · XAI feature chart ·
                Advanced test recommendations · Reference ranges
            </div>""", unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Report error: {e}")

    # Disclaimer
    st.markdown("""
    <div class='disclaimer'>
        ⚕️ <b>Medical Disclaimer:</b> This AI prediction is for screening and educational purposes only.
        It does <b>not</b> replace professional medical diagnosis. Always consult a qualified doctor.
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🩸 Diabetes",
    "🫀 Heart Disease",
    "🫘 Kidney Disease",
])


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — DIABETES  (8 features)
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### 🩸 Diabetes Risk Prediction")
    st.caption("Pima Indians Diabetes Dataset — 8 clinical features")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="input-section">👤 Demographics</div>', unsafe_allow_html=True)
        pregnancies    = st.number_input("🤰 Pregnancies",           0,  20,  1,   key="dia_preg")
        age            = st.number_input("🎂 Age (years)",           1, 120, 33,   key="dia_age")
        pedigree       = st.number_input("🧬 Diabetes Pedigree",  0.0, 3.0, 0.35, key="dia_ped", step=0.01)
    with col2:
        st.markdown('<div class="input-section">🩸 Blood Markers</div>', unsafe_allow_html=True)
        glucose        = st.number_input("🩸 Glucose (mg/dL)",      0, 300, 110,  key="dia_glc", help="Normal: 70–99")
        insulin        = st.number_input("💉 Insulin (μU/mL)",      0, 900,  30,  key="dia_ins", help="Normal: <140")
        blood_pressure = st.number_input("💓 Blood Pressure (mmHg)",0, 180,  72,  key="dia_bp",  help="Diastolic. Normal: <80")
    with col3:
        st.markdown('<div class="input-section">📏 Body Measurements</div>', unsafe_allow_html=True)
        bmi            = st.number_input("⚖️ BMI",               0.0, 70.0, 26.5, key="dia_bmi", step=0.1, help="Normal: 18.5–24.9")
        skin           = st.number_input("📏 Skin Thickness (mm)", 0, 100,  23,  key="dia_skin")

    name_dia = st.text_input("👤 Patient Name (for report)", key="dia_name",
                              placeholder="Enter patient full name")

    if st.button("🔍 Analyse Diabetes Risk", key="dia_btn"):
        input_data = [pregnancies, glucose, blood_pressure, skin,
                      insulin, bmi, pedigree, age]
        prediction, prob = predict_disease(models["diabetes"], scalers["diabetes"], input_data)
        risk           = risk_level(prob)
        recommendation = get_recommendation("Diabetes", risk)

        st.session_state.history.append({
            "Disease": "Diabetes", "Patient": name_dia or "—",
            "Risk Level": risk, "Probability (%)": round(prob * 100, 1)
        })

        st.divider()
        render_results(prob, risk, recommendation, "Diabetes",
                       models["diabetes"], input_data,
                       ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                        "Insulin","BMI","Pedigree","Age"],
                       name_dia)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — HEART DISEASE  (13 features)
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🫀 Heart Disease Risk Prediction")
    st.caption("Cleveland Heart Disease Dataset — 13 clinical features")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="input-section">👤 Demographics</div>', unsafe_allow_html=True)
        h_age      = st.number_input("🎂 Age",                          1, 120,  55, key="heart_age")
        h_sex      = st.selectbox("⚧️ Sex", [0,1],
                                   format_func=lambda x: "Female" if x==0 else "Male", key="heart_sex")
        h_cp       = st.selectbox("😣 Chest Pain Type", [0,1,2,3],
                                   format_func=lambda x: {0:"Typical Angina",1:"Atypical Angina",
                                                           2:"Non-Anginal",3:"Asymptomatic"}[x], key="heart_cp")
        h_trestbps = st.number_input("🩺 Resting BP (mmHg)",           80, 220, 130, key="heart_bp",   help="Normal: <120")
        h_chol     = st.number_input("🧪 Cholesterol (mg/dL)",        100, 600, 245, key="heart_chol", help="Desirable: <200")
    with col2:
        st.markdown('<div class="input-section">🫀 Cardiac Parameters</div>', unsafe_allow_html=True)
        h_fbs      = st.selectbox("🩸 Fasting BS > 120 mg/dL", [0,1],
                                   format_func=lambda x: "No" if x==0 else "Yes", key="heart_fbs")
        h_restecg  = st.selectbox("📈 Resting ECG", [0,1,2],
                                   format_func=lambda x: {0:"Normal",1:"ST-T Abnormality",2:"LV Hypertrophy"}[x],
                                   key="heart_ecg")
        h_thalach  = st.number_input("💓 Max Heart Rate",              60, 250, 150, key="heart_thal")
        h_exang    = st.selectbox("🏃 Exercise Angina", [0,1],
                                   format_func=lambda x: "No" if x==0 else "Yes", key="heart_exang")
    with col3:
        st.markdown('<div class="input-section">📉 Advanced Cardiac</div>', unsafe_allow_html=True)
        h_oldpeak  = st.number_input("📉 ST Depression",             0.0,10.0, 1.0, key="heart_op", step=0.1)
        h_slope    = st.selectbox("📐 ST Slope", [0,1,2],
                                   format_func=lambda x: {0:"Upsloping",1:"Flat",2:"Downsloping"}[x],
                                   key="heart_slope")
        h_ca       = st.number_input("🔢 Major Vessels (0–4)",         0,   4,   0, key="heart_ca")
        h_thal     = st.selectbox("🧬 Thalassemia", [0,1,2,3],
                                   format_func=lambda x: {0:"Normal",1:"Fixed Defect",
                                                           2:"Reversible Defect",3:"Unknown"}[x],
                                   key="heart_thaltype")

    name_heart = st.text_input("👤 Patient Name (for report)", key="heart_name",
                                placeholder="Enter patient full name")

    if st.button("🔍 Analyse Heart Disease Risk", key="heart_btn"):
        input_data = [h_age, h_sex, h_cp, h_trestbps, h_chol,
                      h_fbs, h_restecg, h_thalach, h_exang,
                      h_oldpeak, h_slope, h_ca, h_thal]
        prediction, prob = predict_disease(models["heart"], scalers["heart"], input_data)
        risk           = risk_level(prob)
        recommendation = get_recommendation("Heart", risk)

        st.session_state.history.append({
            "Disease": "Heart Disease", "Patient": name_heart or "—",
            "Risk Level": risk, "Probability (%)": round(prob * 100, 1)
        })

        st.divider()
        render_results(prob, risk, recommendation, "Heart Disease",
                       models["heart"], input_data,
                       ["Age","Sex","ChestPain","RestingBP","Cholesterol",
                        "FastingBS","RestECG","MaxHR","ExerciseAngina",
                        "OldPeak","Slope","Vessels","Thal"],
                       name_heart)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — CHRONIC KIDNEY DISEASE  (24 features)
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🫘 Chronic Kidney Disease Risk Prediction")
    st.caption("UCI CKD Dataset — 24 clinical features")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="input-section">📋 Urine Parameters</div>', unsafe_allow_html=True)
        k_age  = st.number_input("🎂 Age",                1,   120,  50,    key="kid_age")
        k_bp   = st.number_input("💓 Blood Pressure",    50,   200,  80,    key="kid_bp",  help="Diastolic")
        k_sg   = st.number_input("💧 Specific Gravity", 1.000,1.030,1.015, key="kid_sg",  step=0.001, format="%.3f")
        k_al   = st.number_input("⚗️ Albumin (0–5)",      0,     5,   0,    key="kid_al")
        k_su   = st.number_input("🍬 Sugar (0–5)",        0,     5,   0,    key="kid_su")
        k_rbc  = st.selectbox("🔴 RBC (Urine)",  [0,1], format_func=lambda x: "Normal" if x==0 else "Abnormal", key="kid_rbc")
        k_pc   = st.selectbox("🔬 Pus Cells",    [0,1], format_func=lambda x: "Normal" if x==0 else "Abnormal", key="kid_pc")
        k_pcc  = st.selectbox("🧫 Pus Cell Clumps",[0,1],format_func=lambda x: "Not Present" if x==0 else "Present", key="kid_pcc")
        k_ba   = st.selectbox("🦠 Bacteria",     [0,1], format_func=lambda x: "Not Present" if x==0 else "Present", key="kid_ba")
    with col2:
        st.markdown('<div class="input-section">🧪 Blood Parameters</div>', unsafe_allow_html=True)
        k_bgr  = st.number_input("🩸 Blood Glucose Random", 50, 500, 121,  key="kid_bgr")
        k_bu   = st.number_input("🔬 Blood Urea (mg/dL)",    1, 400,  36,  key="kid_bu",  help="Normal: 7–20")
        k_sc   = st.number_input("🧪 Serum Creatinine",     0.1,20.0, 1.2, key="kid_sc",  step=0.1)
        k_sod  = st.number_input("🧂 Sodium (mEq/L)",      100, 170, 137,  key="kid_sod", help="Normal: 135–145")
        k_pot  = st.number_input("⚡ Potassium (mEq/L)",   2.0,10.0, 4.5,  key="kid_pot", step=0.1)
        k_hemo = st.number_input("🩸 Haemoglobin (g/dL)",  3.0,20.0,14.0,  key="kid_hemo",step=0.1)
        k_pcv  = st.number_input("🔴 Packed Cell Vol (%)", 10,  60,  41,   key="kid_pcv")
        k_wc   = st.number_input("🦠 WBC Count",         2000,25000,8000,  key="kid_wc")
        k_rc   = st.number_input("🔵 RBC Count (M/μL)",   1.0, 8.0, 5.0,  key="kid_rc",  step=0.1)
    with col3:
        st.markdown('<div class="input-section">🏥 Medical History</div>', unsafe_allow_html=True)
        k_htn   = st.selectbox("💊 Hypertension",          [0,1], format_func=lambda x: "No" if x==0 else "Yes", key="kid_htn")
        k_dm    = st.selectbox("🍬 Diabetes Mellitus",     [0,1], format_func=lambda x: "No" if x==0 else "Yes", key="kid_dm")
        k_cad   = st.selectbox("🫀 Coronary Artery Disease",[0,1],format_func=lambda x: "No" if x==0 else "Yes", key="kid_cad")
        k_appet = st.selectbox("🍽️ Appetite",              [0,1], format_func=lambda x: "Poor" if x==0 else "Good", key="kid_appet")
        k_pe    = st.selectbox("🦵 Pedal Oedema",          [0,1], format_func=lambda x: "No" if x==0 else "Yes", key="kid_pe")
        k_ane   = st.selectbox("🩸 Anaemia",               [0,1], format_func=lambda x: "No" if x==0 else "Yes", key="kid_ane")

    name_kidney = st.text_input("👤 Patient Name (for report)", key="kid_name",
                                 placeholder="Enter patient full name")

    if st.button("🔍 Analyse Kidney Disease Risk", key="kid_btn"):
        input_data = [
            k_age, k_bp, k_sg, k_al, k_su,
            k_rbc, k_pc, k_pcc, k_ba,
            k_bgr, k_bu, k_sc, k_sod, k_pot,
            k_hemo, k_pcv, k_wc, k_rc,
            k_htn, k_dm, k_cad, k_appet, k_pe, k_ane
        ]
        prediction, prob = predict_disease(models["kidney"], scalers["kidney"], input_data)
        risk           = risk_level(prob)
        recommendation = get_recommendation("Kidney", risk)

        st.session_state.history.append({
            "Disease": "Kidney Disease", "Patient": name_kidney or "—",
            "Risk Level": risk, "Probability (%)": round(prob * 100, 1)
        })

        st.divider()
        render_results(prob, risk, recommendation, "Chronic Kidney Disease",
                       models["kidney"], input_data,
                       ["Age","BP","SpecificGravity","Albumin","Sugar",
                        "RBC","PusCells","PusCellClumps","Bacteria",
                        "BloodGlucose","BloodUrea","SerumCreatinine",
                        "Sodium","Potassium","Haemoglobin","PackedCellVol",
                        "WBCCount","RBCCount",
                        "Hypertension","Diabetes","CoronaryAD",
                        "Appetite","PedalOedema","Anaemia"],
                       name_kidney)


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICTION HISTORY
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("### 📋 Prediction History")
if st.session_state.history:
    df_hist = pd.DataFrame(st.session_state.history)
    st.dataframe(df_hist, use_container_width=True)
    c1, _ = st.columns([1, 4])
    with c1:
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()
else:
    st.info("No predictions yet. Run an analysis above to see history here.")


# ─────────────────────────────────────────────────────────────────────────────
#  AI DOCTOR CHATBOT
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("### 🤖 AI Doctor Assistant")
st.caption("General health questions only. Not a substitute for professional advice.")

question = st.text_input("💬 Ask a health question",
                          placeholder="e.g. What is HbA1c and why is it important?")
if st.button("🩺 Ask Doctor"):
    if question.strip():
        if HAS_CHATBOT:
            try:
                response = doctor_chatbot(question)
                st.success(response)
            except Exception as e:
                st.error(f"Chatbot error: {e}")
        else:
            st.warning("Chatbot module not available.")
    else:
        st.warning("Please type a question first.")

# Footer
st.divider()
st.markdown("""
<div class='disclaimer'>
    ⚕️ <b>Medical Disclaimer:</b> MediPredict AI is for educational and screening awareness purposes only.
    Predictions are <b>not</b> a substitute for professional medical diagnosis or treatment.
    Always consult a qualified healthcare provider before making any health decisions.
</div>""", unsafe_allow_html=True)