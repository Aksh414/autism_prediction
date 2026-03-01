import streamlit as st
import tempfile
import os
import sys
import json
from PIL import Image
import time
import joblib
import pandas as pd

# allow import from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feature_extraction import process_input

# ============================================================
# CUSTOM CSS STYLING
# ============================================================
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }

    /* Header styling */
    .stTitle {
        color: #ffffff !important;
        text-align: center;
        font-size: 3rem !important;
        font-weight: 700 !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        margin-bottom: 1rem !important;
    }

    /* Warning box styling */
    .stAlert {
        background-color: rgba(255, 255, 255, 0.1) !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 12px 30px !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0,0,0,0.3) !important;
    }

    /* Card styling */
    .card {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.2);
    }

    /* Risk box styling */
    .success-box {
        background: rgba(76, 175, 80, 0.9) !important;
        border: 2px solid #4CAF50 !important;
        border-radius: 15px !important;
        color: white !important;
        text-align: center !important;
        padding: 20px !important;
        margin: 20px 0 !important;
    }

    .warning-box {
        background: rgba(255, 193, 7, 0.9) !important;
        border: 2px solid #FFC107 !important;
        border-radius: 15px !important;
        color: white !important;
        text-align: center !important;
        padding: 20px !important;
        margin: 20px 0 !important;
    }

    .error-box {
        background: rgba(244, 67, 54, 0.9) !important;
        border: 2px solid #F44336 !important;
        border-radius: 15px !important;
        color: white !important;
        text-align: center !important;
        padding: 20px !important;
        margin: 20px 0 !important;
    }

    /* Progress bar styling */
    .progress-container {
        background: rgba(255, 255, 255, 0.2);
        border-radius: 20px;
        padding: 3px;
        margin: 20px 0;
    }

    .progress-bar {
        background: linear-gradient(45deg, #4ECDC4, #44A08D);
        height: 20px;
        border-radius: 17px;
        transition: width 0.5s ease;
    }

    /* Metric styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin: 10px;
    }

    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #333;
    }

    .metric-label {
        font-size: 1rem;
        color: #666;
        margin-top: 5px;
    }

    /* Form styling */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stSelectbox > div > div > select {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 2px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 10px !important;
        color: #333 !important;
        padding: 10px !important;
    }

    /* Success/Warning/Error styling */
    .success-box {
        background: linear-gradient(45deg, #4CAF50, #45a049);
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        text-align: center;
        font-weight: 600;
    }

    .warning-box {
        background: linear-gradient(45deg, #FF9800, #F57C00);
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        text-align: center;
        font-weight: 600;
    }

    .error-box {
        background: linear-gradient(45deg, #F44336, #D32F2F);
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        text-align: center;
        font-weight: 600;
    }

    /* Toggle styling */
    .stToggle > div {
        background: rgba(255, 255, 255, 0.9) !important;
        border-radius: 20px !important;
    }

    /* File uploader styling */
    .stFileUploader > div > div > div > div {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 2px dashed rgba(255, 255, 255, 0.5) !important;
        border-radius: 10px !important;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="ASD Early Screening System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# UTILITY FUNCTIONS
# ============================================================
def show_progress(current_step, total_steps=4):
    """Display progress bar"""
    progress = current_step / total_steps
    st.markdown(f"""
    <div class="progress-container">
        <div class="progress-bar" style="width: {progress*100}%"></div>
    </div>
    <p style="text-align: center; color: white; margin-top: 10px;">
        Step {current_step} of {total_steps}
    </p>
    """, unsafe_allow_html=True)

# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
if "page" not in st.session_state:
    st.session_state.page = 1

if "features" not in st.session_state:
    st.session_state.features = None

if "aq_scores" not in st.session_state:
    st.session_state.aq_scores = [0] * 10  # Default AQ-10 scores

if "age" not in st.session_state:
    st.session_state.age = 6  # Default age

if "gender" not in st.session_state:
    st.session_state.gender = "Male"  # Default gender

# ============================================================
# HEADER
# ============================================================
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.title("🧠 ASD Screening")

st.warning("⚠️ Screening support only - not a medical diagnosis")

show_progress(st.session_state.page)

# ============================================================
# PAGE 1 — CHILD INFORMATION
# ============================================================
if st.session_state.page == 1:
    st.markdown("## 👶 Child Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 1, 18, 6, help="Child's age in years")

    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"])

    st.markdown("---")
    col3 = st.columns([1, 1, 1])[2]
    with col3:
        if st.button("Continue →", use_container_width=True):
            st.session_state.age = age
            st.session_state.gender = gender
            st.session_state.page = 2
            st.rerun()

# ============================================================
# PAGE 2 — AQ-10 QUESTIONNAIRE
# ============================================================
elif st.session_state.page == 2:
    st.markdown("## 📋 AQ-10 Questionnaire")

    questions = [
        "Does your child avoid eye contact?",
        "Does your child not respond when called by name?",
        "Does your child prefer to play alone?",
        "Does your child show repetitive behavior?",
        "Has your child experienced delayed speech?",
        "Does your child have difficulty in social interaction?",
        "Is your child sensitive to sounds or touch?",
        "Does your child avoid social situations?",
        "Does your child have difficulty understanding emotions?",
        "Does your child rarely imitate others?"
    ]

    responses = []

    for i, q in enumerate(questions):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"**{i+1}.** {q}")
        with col2:
            ans = st.toggle(f"Q{i+1}", key=f"q_{i}")
            responses.append(1 if ans else 0)

    st.markdown("---")

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("← Back", use_container_width=True):
            st.session_state.page = 1
            st.rerun()

    with col2:
        if st.button("Continue →", use_container_width=True):
            st.session_state.aq_scores = responses
            st.session_state.page = 3
            st.rerun()

# ============================================================
# PAGE 3 — IMAGE / VIDEO FEATURE EXTRACTION
# ============================================================
elif st.session_state.page == 3:
    st.markdown("## 📷 Visual Analysis")

    uploaded_file = st.file_uploader(
        "Upload image or video",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
    )

    if uploaded_file is not None:
        file_ext = os.path.splitext(uploaded_file.name)[1].lower()

        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        st.success(f"✓ {uploaded_file.name}")

        # Create two main columns: Left for media, Right for features
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### 📸 Uploaded Media")
            if file_ext in [".jpg", ".jpeg", ".png"]:
                st.image(temp_path, use_column_width=True)
            else:
                st.video(temp_path)

            # File info
            st.markdown("**File Information:**")
            st.info(f"**Type:** {'Image' if file_ext in ['.jpg', '.jpeg', '.png'] else 'Video'}")
            st.info(f"**Size:** {len(uploaded_file.getbuffer()) / 1024:.1f} KB")

        with col2:
            st.markdown("### 🔍 Extracted Features")

            # Analysis button
            if st.button("🔍 Analyze Features", use_container_width=True):
                with st.spinner("🧠 Analyzing features..."):
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)

                    try:
                        extracted_features = process_input(temp_path)
                        st.session_state.features = extracted_features

                        os.makedirs("outputs", exist_ok=True)
                        with open("outputs/ui_output.json", "w") as f:
                            json.dump(extracted_features, f, indent=4)

                        st.success("✅ Analysis complete!")

                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        extracted_features = None

            # Display features if available
            if st.session_state.features:
                features_data = st.session_state.features

                if features_data.get("input_type") == "image":
                    landmark_features = features_data.get("landmark_features", {})

                    # Create organized display of features
                    st.markdown("**📊 Key Measurements:**")

                    # Basic image properties (most important only)
                    col1, col2 = st.columns(2)
                    with col1:
                        if 'image_brightness' in landmark_features:
                            st.metric("Brightness", f"{landmark_features['image_brightness']:.1f}")

                    with col2:
                        if 'image_contrast' in landmark_features:
                            st.metric("Contrast", f"{landmark_features['image_contrast']:.1f}")

                    # Facial features (most relevant for autism screening)
                    st.markdown("**👤 Facial Features:**")

                    col1, col2 = st.columns(2)
                    with col1:
                        if 'face_area' in landmark_features:
                            st.metric("Face Size", f"{landmark_features['face_area']} px²")

                    with col2:
                        if 'eye_distance' in landmark_features:
                            st.metric("Eye Distance", f"{landmark_features['eye_distance']:.1f} px")

                    # Lip features (newly improved)
                    if 'lip_width' in landmark_features:
                        st.metric("Lip Width", f"{landmark_features['lip_width']:.1f} px")

                else:  # Video features
                    temporal_features = features_data.get("temporal_features", {})

                    st.markdown("**🎥 Video Analysis:**")

                    col1, col2 = st.columns(2)
                    with col1:
                        if 'frames_processed' in temporal_features:
                            st.metric("Frames", temporal_features['frames_processed'])

                    with col2:
                        if 'avg_face_size' in temporal_features:
                            st.metric("Avg Face Size", f"{temporal_features['avg_face_size']:.1f}")

                # Raw features expander
                with st.expander("🔧 Technical Details", expanded=False):
                    st.json(features_data)

            else:
                st.info("👆 Click 'Analyze Features' to extract and display features from the uploaded media.")

    st.markdown("---")

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("← Back", use_container_width=True):
            st.session_state.page = 2
            st.rerun()

    with col2:
        if st.button("View Results →", use_container_width=True):
            st.session_state.page = 4
            st.rerun()

# ============================================================
# PAGE 4 — FINAL RESULT
# ============================================================
elif st.session_state.page == 4:
    st.markdown("## 📊 Assessment Results")

    # Calculate scores and make final prediction
    if "aq_scores" not in st.session_state or "age" not in st.session_state or "gender" not in st.session_state:
        st.error("❌ Missing required information. Please complete all previous steps.")
        st.stop()

    aq_scores = st.session_state.aq_scores
    aq_total = sum(aq_scores)

    # Use weighted calculation: 70% AQ-10, 30% visual
    aq_prob = aq_total / 10.0
    visual_strength = 1.0 if st.session_state.features else 0.0
    final_prob = (0.7 * aq_prob) + (0.3 * visual_strength)
    final_prediction = 1 if final_prob > 0.5 else 0

    risk_percentage = final_prob * 100

    if final_prob < 0.4:
        risk_level, risk_color, risk_icon = "Low Risk", "success-box", "🟢"
    elif final_prob < 0.7:
        risk_level, risk_color, risk_icon = "Medium Risk", "warning-box", "🟡"
    else:
        risk_level, risk_color, risk_icon = "High Risk", "error-box", "🔴"

    # Main result display
    st.markdown(f"""
    <div class="{risk_color}" style="text-align: center; margin: 20px 0;">
        <h1>{risk_icon} {risk_level}</h1>
        <h2>{risk_percentage:.1f}% Risk</h2>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("AQ-10 Score", f"{aq_total}/10")

    with col2:
        st.metric("Risk Level", risk_level)

    with col3:
        visual = "Yes" if st.session_state.features else "No"
        st.metric("Visual Analysis", visual)

    # Progress bar
    st.progress(float(final_prob))

    # Recommendations
    if risk_level == "Low Risk":
        st.info("✅ Continue regular monitoring")
    elif risk_level == "Medium Risk":
        st.warning("⚠️ Consider professional evaluation")
    else:
        st.error("🚨 Seek immediate professional assessment")

    st.caption("⚠️ This is screening support only, not a medical diagnosis")

    st.markdown("---")

    if st.button("🔄 New Assessment", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
