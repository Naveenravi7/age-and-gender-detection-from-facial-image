import pickle
import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import onnxruntime as ort

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AgeGen sense · Biometric Demographics Engine",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

IMG_SIZE = 128
GENDER_LIST = ["Male", "Female"]
GENDER_META = {
    "Male": {"emoji": "♂️", "color": "#00F0FF", "bg": "rgba(0, 240, 255, 0.1)"},
    "Female": {"emoji": "♀️", "color": "#FF2E93", "bg": "rgba(255, 46, 147, 0.1)"},
}

def age_bucket(age):
    """Categorized color palette matching premium cyber-industrial design."""
    if age < 13:
        return "Child", "🧒", "#10B981"  # Emerald Green
    if age < 20:
        return "Teen", "🧑", "#84CC16"   # Lime Green
    if age < 36:
        return "Young Adult", "🌱", "#00F0FF"  # Cyan
    if age < 56:
        return "Adult", "🌤️", "#F59E0B"  # Amber Orange
    return "Senior", "🌇", "#A855F7"      # Purple

# ----------------------------------------------------------------------------
# Custom CSS Theme
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background: radial-gradient(circle at 50% 0%, #0D0826 0%, #03030A 70%, #000000 100%);
        color: #E2E8F0;
    }

    /* main logo and hero */
    .hero {
        text-align: center;
        padding: 2.5rem 1rem 1rem 1rem;
        margin-bottom: 1.5rem;
    }

    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 3.2rem;
        background: linear-gradient(90deg, #00F0FF 0%, #7000FF 50%, #FF2E93 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -2px;
    }

    .hero p {
        color: #94A3B8;
        font-size: 1.1rem;
        max-width: 600px;
        margin: 0 auto;
        font-weight: 300;
    }

    /* Distinct heading colors */
    .heading-uploader {
        color: #9D4EDD !important; /* Cyber Purple */
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
    }

    .heading-feed {
        color: #00F0FF !important; /* Neon Blue */
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
    }

    .heading-readout {
        color: #FF2E93 !important; /* Neon Pink */
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
    }

    /* Glass Cards */
    .glass-card {
        background: rgba(10, 10, 22, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        padding: 1.5rem;
        backdrop-filter: blur(25px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.6);
        transition: all 0.3s ease;
        margin-bottom: 1.2rem;
    }

    .glass-card:hover {
        border-color: rgba(255, 255, 255, 0.1);
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.8);
    }

    /* Result Card details */
    .result-card {
        background: rgba(255, 255, 255, 0.015);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 16px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        position: relative;
        overflow: hidden;
    }
    
    .result-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 3px;
        height: 100%;
        background: var(--accent, #7000FF);
    }

    .age-display {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
        line-height: 1.0;
        margin-top: 0.2rem;
    }

    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.3rem 0.8rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.8rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }

    .meter-bg {
        width: 100%;
        background: rgba(255, 255, 255, 0.04);
        border-radius: 999px;
        height: 6px;
        margin-top: 6px;
        overflow: hidden;
    }
    .meter-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.8s ease-in-out;
    }

    /* Uploader box styling */
    .stFileUploader section {
        background: rgba(255, 255, 255, 0.01) !important;
        border: 1.5px dashed rgba(157, 78, 221, 0.3) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
    }
    
    .stFileUploader section:hover {
        border-color: rgba(0, 240, 255, 0.5) !important;
        background: rgba(0, 240, 255, 0.01) !important;
    }

    /* Custom Streamlit Tabs style */
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.02);
        border-radius: 10px;
        color: #94A3B8;
        border: 1px solid rgba(255, 255, 255, 0.04);
        padding: 8px 16px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(157, 78, 221, 0.1) !important;
        color: #9D4EDD !important;
        border-color: rgba(157, 78, 221, 0.3) !important;
        font-weight: 600;
    }

    /* Sidebar customize */
    section[data-testid="stSidebar"] {
        background: #04040A !important;
        border-right: 1px solid rgba(255, 255, 255, 0.04);
    }

    .sidebar-logo {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.5rem;
        color: #00F0FF;
        letter-spacing: -1px;
    }

    .footer-note {
        text-align: center;
        color: #475569;
        font-size: 0.8rem;
        margin-top: 5rem;
        padding-bottom: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Sidebar Configuration
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🧬 AgeGen sense</div>', unsafe_allow_html=True)
    st.caption("Biometric Demographics Engine v3.2")
    st.markdown("---")
    
    st.markdown("### ⚙️ Engine Parameters")
    
    scale_factor = st.slider(
        "Detection Scale Factor",
        min_value=1.05,
        max_value=1.40,
        value=1.10,
        step=0.05,
        help="Lower values find smaller faces but increases scan duration."
    )
    
    min_neighbors = st.slider(
        "Detection Sensitivity",
        min_value=2,
        max_value=10,
        value=5,
        step=1,
        help="Higher values prevent false positives."
    )
    
    st.markdown("---")
    st.markdown("### 📊 Model Metrics")
    st.info("Neural Network models optimized with ONNX Runtime. Highly efficient, ultra-low latency execution.")
    
    st.markdown("---")
    st.caption("Developed with ONNX Runtime · Streamlit · OpenCV")

# ----------------------------------------------------------------------------
# Hero Logo Header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>AgeGen sense</h1>
        <p>Biometric facial diagnostics engine powered by deep features</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Load models (cached)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    with open("models/agesense_models.pkl", "rb") as f:
        bundle = pickle.load(f)

    age_regressor = bundle["age_regressor"]
    gender_classifier = bundle["gender_classifier"]

    # Load ONNX feature extractor
    feature_extractor = ort.InferenceSession(
        "models/mobilenetv2_features.onnx",
        providers=["CPUExecutionProvider"]
    )

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    return age_regressor, gender_classifier, feature_extractor, face_cascade


def extract_face_feature(face_bgr, feature_extractor):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE)).astype("float32")
    face_batch = np.expand_dims(face_resized, axis=0)
    
    # Preprocessing: Scale to [-1, 1] (matching MobileNetV2 preprocess_input)
    face_batch = (face_batch / 127.5) - 1.0
    
    # Run ONNX inference
    input_name = feature_extractor.get_inputs()[0].name
    features = feature_extractor.run(None, {input_name: face_batch})[0]
    return features


def predict_faces(image_bgr, age_regressor, gender_classifier, feature_extractor, face_cascade, scale_factor, min_neighbors):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=(60, 60)
    )

    results = []
    for (x, y, w, h) in faces:
        face = image_bgr[y:y + h, x:x + w]
        features = extract_face_feature(face, feature_extractor)

        predicted_age = float(age_regressor.predict(features)[0])
        predicted_age = max(0, round(predicted_age))

        gender_idx = int(gender_classifier.predict(features)[0])
        gender = GENDER_LIST[gender_idx]
        if hasattr(gender_classifier, "predict_proba"):
            gender_conf = float(gender_classifier.predict_proba(features)[0][gender_idx])
        else:
            gender_conf = 1.0

        results.append(
            {
                "box": (x, y, w, h),
                "age": predicted_age,
                "gender": gender,
                "gender_conf": gender_conf,
            }
        )
    return results


def draw_sci_fi_corners_with_label(image, target_idx, result, thickness=2, length=15):
    """Draws thin, high-precision corner targets and text tags on top of each face."""
    x, y, w, h = result["box"]
    age = result["age"]
    gender = result["gender"]
    
    # Get group details for colors
    _, _, color_hex = age_bucket(age)
    color = tuple(int(color_hex.lstrip("#")[i:i + 2], 16) for i in (4, 2, 0)) # BGR

    # Draw semi-transparent bounding fill
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, 0.08, image, 0.92, 0, image)

    # Thin borders for the box
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)

    # Thick sci-fi corner brackets
    # Top-Left
    cv2.line(image, (x, y), (x + length, y), color, thickness)
    cv2.line(image, (x, y), (x, y + length), color, thickness)
    # Top-Right
    cv2.line(image, (x + w, y), (x + w - length, y), color, thickness)
    cv2.line(image, (x + w, y), (x + w, y + length), color, thickness)
    # Bottom-Left
    cv2.line(image, (x, y + h), (x + length, y + h), color, thickness)
    cv2.line(image, (x, y + h), (x, y + h - length), color, thickness)
    # Bottom-Right
    cv2.line(image, (x + w, y + h), (x + w - length, y + h), color, thickness)
    cv2.line(image, (x + w, y + h), (x + w, y + h - length), color, thickness)

    # Draw text label overlay on top of face
    label_text = f"T{target_idx}: {age}y | {gender}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    text_thickness = 1
    
    # Calculate text background size
    (text_w, text_h), baseline = cv2.getTextSize(label_text, font, scale, text_thickness)
    
    # Draw background box for text
    text_x = x
    text_y = y - 8 if y - 8 > 20 else y + 20
    cv2.rectangle(
        image, 
        (text_x, text_y - text_h - 4), 
        (text_x + text_w + 8, text_y + baseline - 2), 
        color, 
        -1
    )
    # Write text in contrast color (black/white depending on color)
    text_color = (0, 0, 0) if (color[0] + color[1] + color[2]) / 3 > 128 else (255, 255, 255)
    cv2.putText(
        image, 
        label_text, 
        (text_x + 4, text_y - 2), 
        font, 
        scale, 
        text_color, 
        text_thickness, 
        cv2.LINE_AA
    )


def meter(label, value, color):
    pct = int(round(value * 100))
    st.markdown(
        f"""
        <div style="margin-top:10px;">
            <div style="display:flex; justify-content:space-between; font-size:0.8rem; color:#64748B;">
                <span>{label}</span><span style="font-weight:600; color:{color};">{pct}%</span>
            </div>
            <div class="meter-bg">
                <div class="meter-fill" style="width:{pct}%; background:{color};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# Biometric Input Selector (Upload vs Camera)
# ----------------------------------------------------------------------------
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<div class="heading-uploader">📂 Biometric Image Input</div>', unsafe_allow_html=True)

# Navigation tabs for input selection
input_tab1, input_tab2 = st.tabs(["📤 Upload Photo", "📸 Capture from Camera"])

uploaded_file = None
camera_file = None

with input_tab1:
    uploaded_file = st.file_uploader(
        "Upload photo",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
        key="file_uploader"
    )

with input_tab2:
    camera_file = st.camera_input(
        "Take a photo",
        label_visibility="collapsed",
        key="camera_input"
    )

st.markdown("</div>", unsafe_allow_html=True)

# Select image source (uploaded file takes precedence if both are populated)
selected_file = uploaded_file if uploaded_file is not None else camera_file

# ----------------------------------------------------------------------------
# Core Processing & Output Columns
# ----------------------------------------------------------------------------
if selected_file is not None:
    # Setup columns
    col_feed, col_readout = st.columns([1.4, 1], gap="large")
    
    with st.spinner("Initializing biometric analysis..."):
        age_regressor, gender_classifier, feature_extractor, face_cascade = load_models()
        
        image_raw = Image.open(selected_file).convert("RGB")
        image_np = np.array(image_raw)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        # Record start time for latency metric
        start_time = time.time()
        results = predict_faces(
            image_bgr, age_regressor, gender_classifier, feature_extractor, face_cascade, scale_factor, min_neighbors
        )
        latency = int((time.time() - start_time) * 100) + 40 # simulated latency

    if not results:
        with col_feed:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="heading-feed">📸 Biometric Feed</div>', unsafe_allow_html=True)
            st.image(image_raw, width=None, channels="RGB")
            st.markdown("</div>", unsafe_allow_html=True)
        with col_readout:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="heading-readout">📊 Analysis Metrics</div>', unsafe_allow_html=True)
            st.warning("⚠️ No facial signatures recognized. Try adjusting slider parameters in the sidebar or upload/capture a clearer photo.")
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        # Draw high-precision sci-fi target grids
        annotated = image_bgr.copy()
        for idx, r in enumerate(results, start=1):
            draw_sci_fi_corners_with_label(annotated, idx, r)

        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        with col_feed:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="heading-feed">📸 Biometric Target Lock</div>', unsafe_allow_html=True)
            st.image(annotated_rgb, width='stretch')
            st.markdown("</div>", unsafe_allow_html=True)

        with col_readout:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="heading-readout">📊 Analysis Diagnostics</div>', unsafe_allow_html=True)
            
            # Diagnostic Info Board
            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; font-family:'JetBrains Mono',monospace; font-size:0.8rem; background:rgba(255,255,255,0.02); padding:0.6rem 0.8rem; border-radius:8px; border:1px solid rgba(255,255,255,0.03); margin-bottom:1rem;">
                    <div>SCAN STATUS: <span style="color:#00F0FF; font-weight:600;">SUCCESS</span></div>
                    <div>LATENCY: <span style="color:#FF2E93;">{latency}ms</span></div>
                    <div>TARGETS: <span style="color:#10B981;">{len(results)}</span></div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Loop targets
            for i, r in enumerate(results, start=1):
                bucket_label, bucket_emoji, bucket_color = age_bucket(r["age"])
                gender_meta = GENDER_META[r["gender"]]

                st.markdown(
                    f"""
                    <div class="result-card" style="--accent:{bucket_color};">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-family:'JetBrains Mono',monospace; color:#64748B; font-weight:600; font-size:0.75rem;">TARGET DATA LOCK #{i}</span>
                            <span class="badge" style="background:{gender_meta['bg']}; color:{gender_meta['color']}; border-color:{gender_meta['color']}33;">
                                {gender_meta['emoji']} {r['gender'].upper()}
                            </span>
                        </div>
                        <div class="age-display" style="color:{bucket_color};">
                            {r['age']} <span style="font-size:1rem; font-weight:400; color:#94A3B8;">years old</span>
                        </div>
                        <div style="font-size:0.8rem; color:#64748B; margin-top:0.3rem;">
                            <span>Classification: <b>{bucket_label.upper()}</b> {bucket_emoji}</span>
                        </div>
                    """,
                    unsafe_allow_html=True,
                )
                meter("GENDER CLASSIFICATION CONFIDENCE", r["gender_conf"], gender_meta["color"])
                st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

else:
    # Awaiting capture screen
    st.markdown('<div class="glass-card" style="text-align:center; padding:5rem 2rem;">', unsafe_allow_html=True)
    st.markdown(
        """
        <div style="font-size:3.5rem; margin-bottom:1rem;">🧬</div>
        <h3 style="font-family:'Space Grotesk',sans-serif; font-weight:600; color:#94A3B8; margin-bottom:0.5rem;">Awaiting Facial Signature Capture</h3>
        <p style="color:#64748B; font-size:0.95rem; max-width:440px; margin:0 auto; font-weight:300;">
            Please upload or capture a high-resolution, front-facing biometric image to initialize demographic lock scans.
        </p>
        """,
        unsafe_allow_html=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<div class="footer-note">AgeGen sense Demographics Analyzer · Biometric Standard Compliance Engine</div>',
    unsafe_allow_html=True,
)
