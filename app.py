import streamlit as st
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import io


# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Data Clustering Studio",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# MODERN CSS STYLING - COMPLETE REDESIGN
# =====================================================
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    
    /* Global Reset & Base Styles */
    * {
        font-family: 'Poppins', sans-serif;
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    /* Hide Streamlit Default Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main App Background - Clean Gradient */
    .stApp {
        background: linear-gradient(180deg, #F0F3FA 0%, #E8EDF7 50%, #D5DEEF 100%);
    }
    
    /* ========================================
       HEADER SECTION - REDESIGNED
    ======================================== */
    .app-header {
        background: white;
        border-radius: 24px;
        padding: 40px 50px;
        margin-bottom: 30px;
        box-shadow: 0 4px 20px rgba(57, 88, 134, 0.08);
        border: 1px solid rgba(98, 140, 203, 0.15);
    }
    
    .app-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 42px;
        font-weight: 700;
        color: #395886;
        margin-bottom: 12px;
        letter-spacing: -0.5px;
    }
    
    .app-subtitle {
        font-size: 16px;
        color: #628ECB;
        font-weight: 400;
        letter-spacing: 0.3px;
    }
    
    /* ========================================
       PROGRESS STEPPER - MODERN DESIGN
    ======================================== */
    .progress-stepper {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 35px 0;
        margin: 25px 0;
        position: relative;
    }
    
    .progress-stepper::before {
        content: '';
        position: absolute;
        top: 50%;
        left: 12%;
        right: 12%;
        height: 3px;
        background: #D5DEEF;
        z-index: 0;
        transform: translateY(-50%);
    }
    
    .step-item {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 15px;
        position: relative;
        z-index: 1;
        flex: 1;
    }
    
    .step-icon-wrapper {
        width: 80px;
        height: 80px;
        border-radius: 20px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 32px;
        background: white;
        border: 3px solid #D5DEEF;
        transition: all 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        position: relative;
    }
    
    .step-icon-wrapper.completed {
        background: #628ECB;
        border-color: #628ECB;
        transform: scale(1.05);
        box-shadow: 0 8px 24px rgba(98, 140, 203, 0.3);
    }
    
    .step-icon-wrapper.current {
        background: white;
        border-color: #395886;
        border-width: 4px;
        transform: scale(1.15);
        box-shadow: 0 12px 32px rgba(57, 88, 134, 0.25);
        animation: pulse-border 2s ease-in-out infinite;
    }
    
    @keyframes pulse-border {
        0%, 100% {
            box-shadow: 0 12px 32px rgba(57, 88, 134, 0.25);
        }
        50% {
            box-shadow: 0 12px 32px rgba(57, 88, 134, 0.45), 0 0 0 8px rgba(57, 88, 134, 0.1);
        }
    }
    
    .step-icon-wrapper.incomplete {
        background: white;
        border-color: #D5DEEF;
    }
    
    .step-label {
        font-size: 13px;
        font-weight: 600;
        color: #628ECB;
        text-align: center;
        letter-spacing: 0.3px;
    }
    
    .step-label.current {
        color: #395886;
        font-weight: 700;
    }
    
    .step-label.completed {
        color: #628ECB;
    }
    .content-card-title {
    font-size: 20px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 12px;
}
    
    /* ========================================
       CONTENT CARDS - REDESIGNED
    ======================================== */
.content-card {
    text-align: center;   /* teks di tengah */
    font-weight: 600;     /* bold sedang */
    background: white;
    border-radius: 20px;
    padding: 20px 24px;   /* sebelumnya 40px, sekarang lebih kecil */
    margin-bottom: 25px;
    box-shadow: 0 2px 16px rgba(57, 88, 134, 0.08);
    border: 1px solid rgba(98, 140, 203, 0.12);
    transition: all 0.3s ease;
}
    
    .content-card:hover {
        box-shadow: 0 8px 28px rgba(57, 88, 134, 0.12);
        border-color: rgba(98, 140, 203, 0.25);
    }
    
    .section-header {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 28px;
        font-weight: 700;
        color: #395886;
        margin-bottom: 25px;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .section-subheader {
        font-size: 20px;
        font-weight: 600;
        color: #395886;
        margin-bottom: 20px;
        margin-top: 15px;
    }
    
    /* ========================================
       UPLOAD ZONE - MODERN DESIGN
    ======================================== */
    .upload-container {
        background: #F8FAFD;
        border: 3px dashed #B1C9EF;
        border-radius: 20px;
        padding: 70px 50px;
        text-align: center;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .upload-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at center, rgba(98, 140, 203, 0.03) 0%, transparent 70%);
    }
    
    .upload-container:hover {
        border-color: #628ECB;
        background: #F0F5FC;
        transform: translateY(-2px);
    }
    
    .upload-icon {
        font-size: 72px;
        margin-bottom: 24px;
        position: relative;
        z-index: 1;
    }
    
    .upload-title {
        font-size: 26px;
        font-weight: 700;
        color: #395886;
        margin-bottom: 12px;
        position: relative;
        z-index: 1;
    }
    
    .upload-description {
        font-size: 15px;
        color: #628ECB;
        margin-bottom: 0;
        position: relative;
        z-index: 1;
    }
    
    /* ========================================
       METRIC CARDS - NEW DESIGN
    ======================================== */
    .metric-box {
        background: white;
        border-radius: 16px;
        padding: 30px 25px;
        text-align: center;
        border: 2px solid #E8EDF7;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .metric-box::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 4px;
        background: #628ECB;
    }
    
    .metric-box:hover {
        border-color: #628ECB;
        transform: translateY(-5px);
        box-shadow: 0 12px 32px rgba(98, 140, 203, 0.15);
    }
    
    .metric-number {
        font-size: 38px;
        font-weight: 800;
        color: #395886;
        margin-bottom: 8px;
        font-family: 'Space Grotesk', sans-serif;
    }
    
    .metric-title {
        font-size: 13px;
        font-weight: 600;
        color: #628ECB;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* ========================================
       FEATURE CARDS
    ======================================== */
    .feature-box {
        background: #F8FAFD;
        border-radius: 16px;
        padding: 28px;
        border: 2px solid #E8EDF7;
        transition: all 0.3s ease;
        height: 100%;
    }
    
    .feature-box:hover {
        border-color: #B1C9EF;
        background: white;
        box-shadow: 0 8px 24px rgba(98, 140, 203, 0.1);
    }
    
    .feature-title {
        font-size: 18px;
        font-weight: 700;
        color: #395886;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .feature-list {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    
    .feature-list li {
        padding: 10px 0;
        color: #628ECB;
        font-size: 14px;
        font-weight: 500;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .feature-list li::before {
        content: '✓';
        display: inline-block;
        width: 20px;
        height: 20px;
        background: #628ECB;
        color: white;
        border-radius: 50%;
        text-align: center;
        line-height: 20px;
        font-size: 12px;
        flex-shrink: 0;
    }
    
    /* ========================================
       BUTTONS - REDESIGNED
    ======================================== */
    .stButton > button {
        background: #395886;
        color: white;
        border: none;
        border-radius: 14px;
        padding: 16px 36px;
        font-weight: 600;
        font-size: 15px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 16px rgba(57, 88, 134, 0.2);
        letter-spacing: 0.3px;
    }
    
    .stButton > button:hover {
        background: #628ECB;
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(98, 140, 203, 0.3);
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* ========================================
       INFO BOXES
    ======================================== */
    .info-panel {
        background: #F0F5FC;
        border-left: 5px solid #628ECB;
        border-radius: 12px;
        padding: 22px 26px;
        margin: 20px 0;
        color: #395886;
        font-size: 14px;
        line-height: 1.8;
    }
    
    .info-panel strong {
        color: #395886;
        font-weight: 700;
    }
    
    /* ========================================
       EXPANDERS
    ======================================== */
    .streamlit-expanderHeader {
        background: #F8FAFD;
        border-radius: 12px;
        font-weight: 600;
        color: #395886;
        border: 1px solid #E8EDF7;
    }
    
    .streamlit-expanderHeader:hover {
        background: #F0F5FC;
        border-color: #B1C9EF;
    }
    
    /* ========================================
       TABS - REDESIGNED
    ======================================== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background: transparent;
        border-bottom: 2px solid #E8EDF7;
        padding-bottom: 0;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 14px 28px;
        font-weight: 600;
        background: transparent;
        transition: all 0.3s ease;
        color: #628ECB;
        border: none;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: #F8FAFD;
        color: #395886;
    }
    
    .stTabs [aria-selected="true"] {
        background: white;
        color: #395886 !important;
        border-bottom: 3px solid #395886;
    }
    
    /* ========================================
       ALERTS & MESSAGES
    ======================================== */
    .stSuccess {
        background: #E8F5E9;
        color: #2E7D32;
        border: 1px solid #4CAF50;
        border-radius: 12px;
        padding: 18px;
        font-weight: 500;
    }
    
    .stWarning {
        background: #FFF3E0;
        color: #E65100;
        border: 1px solid #FF9800;
        border-radius: 12px;
        padding: 18px;
        font-weight: 500;
    }
    
    .stError {
        background: #FFEBEE;
        color: #C62828;
        border: 1px solid #F44336;
        border-radius: 12px;
        padding: 18px;
        font-weight: 500;
    }
    
    .stInfo {
        background: #E3F2FD;
        color: #1565C0;
        border: 1px solid #2196F3;
        border-radius: 12px;
        padding: 18px;
        font-weight: 500;
    }
    
    /* ========================================
       DATAFRAME STYLING
    ======================================== */
    .dataframe {
        border-radius: 12px !important;
        overflow: hidden;
        box-shadow: 0 2px 12px rgba(57, 88, 134, 0.08);
        border: 1px solid #E8EDF7;
    }
    
    /* ========================================
       SIDEBAR STYLING
    ======================================== */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: #395886;
    }
    
    [data-testid="stSidebar"] .element-container {
        color: white;
    }
    
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: white;
    }
    
    /* ========================================
       DIVIDER
    ======================================== */
    hr {
        border: none;
        height: 2px;
        background: #E8EDF7;
        margin: 30px 0;
    }
    
    /* ========================================
       SELECTBOX & INPUT STYLING
    ======================================== */
    .stSelectbox > div > div,
    .stNumberInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #E8EDF7;
        font-weight: 500;
    }
    
    .stSelectbox > div > div:focus-within,
    .stNumberInput > div > div:focus-within {
        border-color: #628ECB;
        box-shadow: 0 0 0 3px rgba(98, 140, 203, 0.1);
    }
    
    /* ========================================
       CHECKBOX & RADIO STYLING
    ======================================== */
    .stCheckbox > label,
    .stRadio > label {
        font-weight: 500;
        color: #395886;
    }
    
    /* ========================================
       FILE UPLOADER
    ======================================== */
    .stFileUploader > div {
        border-radius: 12px;
        border: 2px solid #E8EDF7;
        background: white;
    }
    
    .stFileUploader > div:hover {
        border-color: #B1C9EF;
    }
    
    /* ========================================
       CUSTOM ELEMENTS
    ======================================== */
    .processing-card {
        background: white;
        border-radius: 14px;
        padding: 20px 24px;
        margin: 10px 0;
        border-left: 4px solid #628ECB;
        box-shadow: 0 2px 8px rgba(57, 88, 134, 0.06);
    }
    
    .cluster-stat-box {
        background: #F8FAFD;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        border: 1px solid #E8EDF7;
        transition: all 0.2s ease;
    }
    
    .cluster-stat-box:hover {
        background: white;
        border-color: #B1C9EF;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# INISIALISASI STATE
# =====================================================
if "current_step" not in st.session_state:
    st.session_state.current_step = 1
if "df_raw" not in st.session_state:
    st.session_state.df_raw = None
if "df_preprocessed" not in st.session_state:
    st.session_state.df_preprocessed = None
if "df_clustered" not in st.session_state:
    st.session_state.df_clustered = None
if "pca_cluster" not in st.session_state:
    st.session_state.pca_cluster = None
if "preprocessing_status" not in st.session_state:
    st.session_state.preprocessing_status = False
if "clustering_status" not in st.session_state:
    st.session_state.clustering_status = False

# =====================================================
# FUNGSI UTILITAS (TETAP SAMA)
# =====================================================
@st.cache_data
def load_example_data():
    """Generate contoh data tweet"""
    np.random.seed(42)
    n_samples = 1000
    data = {
        'text': [f'tweet_sample_{i}' for i in range(n_samples)],
        'created_at': pd.date_range('2023-01-01', periods=n_samples, freq='H'),
        'user_followers': np.random.randint(10, 10000, n_samples),
        'user_friends': np.random.randint(5, 2000, n_samples),
        'retweet_count': np.random.poisson(5, n_samples),
        'favorite_count': np.random.poisson(10, n_samples),
        'user_verified': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    }
    return pd.DataFrame(data)

def get_numeric_columns(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()

def get_categorical_columns(df):
    return df.select_dtypes(include=["object"]).columns.tolist()

def apply_imputation(df, strategy="mean"):
    df_out = df.copy()
    num_cols = get_numeric_columns(df_out)
    cat_cols = get_categorical_columns(df_out)

    if num_cols:
        if strategy in ["mean", "median"]:
            imputer_num = SimpleImputer(strategy=strategy)
        else:
            imputer_num = SimpleImputer(strategy="most_frequent")
        df_out[num_cols] = imputer_num.fit_transform(df_out[num_cols])

    if cat_cols:
        imputer_cat = SimpleImputer(strategy="most_frequent")
        df_out[cat_cols] = imputer_cat.fit_transform(df_out[cat_cols])
    return df_out

def apply_scaling(df, method="minmax"):
    df_out = df.copy()
    num_cols = get_numeric_columns(df_out)
    if not num_cols:
        return df_out

    if method == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()
    df_out[num_cols] = scaler.fit_transform(df_out[num_cols])
    return df_out

def encode_categorical(df):
    df_out = df.copy()
    cat_cols = get_categorical_columns(df_out)
    for col in cat_cols:
        le = LabelEncoder()
        df_out[col] = le.fit_transform(df_out[col].astype(str))
    return df_out

def run_kmeans(df, n_clusters, random_state=42):
    num_cols = get_numeric_columns(df)
    if len(num_cols) < 1:
        return None, None, None

    X = df[num_cols].values
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = model.fit_predict(X)

    if X.shape[1] > 2:
        pca = PCA(n_components=2, random_state=random_state)
        comps = pca.fit_transform(X)
        pca_df = pd.DataFrame(comps, columns=["PC1", "PC2"])
        pca_df["cluster"] = labels
    else:
        pca_df = pd.DataFrame(X, columns=num_cols[:2])
        pca_df["cluster"] = labels
    return model, labels, pca_df

# =====================================================
# HEADER DENGAN STATE STEPPER - REDESIGNED
# =====================================================
def render_header():
    step = st.session_state.current_step

    def get_status_class(num):
        if num < step:
            return "completed"
        elif num == step:
            return "current"
        return "incomplete"

    st.markdown("""
    <style>
    .header-card {
        background: linear-gradient(135deg, #F0F7FF 0%, #E0ECFF 100%);
        border-radius: 18px;
        padding: 18px 24px;
        border: 1px solid #B3D9FF;
        box-shadow: 0 6px 14px rgba(37, 99, 235, 0.12);
        margin-bottom: 20px;
    }
    .header-steps {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 24px;
    }
    .step-wrapper {
        flex: 1;
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 6px;
    }
    .step-circle {
        width: 70px;
        height: 70px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 30px;
        border: 3px solid #60A5FA;
        background-color: transparent;
        color: #93C5FD;
        box-shadow: 0 0 0 rgba(0,0,0,0);
        transition: all 0.25s ease;
    }
    .step-label {
        font-size: 13px;
        font-weight: 600;
        color: #BFC7D5;
    }
    .step-circle.current {
        background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%);
        border-color: #2563EB;
        color: #E0F2FE;
        box-shadow: 0 8px 18px rgba(59, 130, 246, 0.4), 0 0 0 4px rgba(59, 130, 246, 0.2);
        transform: scale(1.03);
    }
    .step-circle.completed {
        background: linear-gradient(135deg, #1E40AF 0%, #1E3A8A 100%);
        border-color: #1D4ED8;
        color: #BFDBFE;
        box-shadow: 0 6px 16px rgba(30, 64, 175, 0.3);
    }
    .step-circle.incomplete {
        background: transparent;
        border-color: #93C5FD;
        color: #A5B4FC;
    }
    </style>
    """, unsafe_allow_html=True)

  # Section Judul



    st.markdown("""
<style>
.header-title-section {
    background: linear-gradient(135deg, #1E3A8A 0%, #1E40AF 30%, #2563EB 70%, #3B82F6 100%);
    border-radius: 24px;
    padding: 40px 32px;
    text-align: center;
    margin-bottom: 24px;
    box-shadow: 
        0 20px 40px rgba(30, 58, 138, 0.35),
        0 0 0 1px rgba(59, 130, 246, 0.2),
        inset 0 1px 0 rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.3);
    position: relative;
    overflow: hidden;
}
.header-title-section::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
    animation: shimmer 3s infinite;
}
@keyframes shimmer {
    0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); opacity: 0; }
    50% { opacity: 1; }
    100% { transform: translateX(100%) translateY(100%) rotate(45deg); opacity: 0; }
}
.main-title {
    font-size: 48px;
    font-weight: 900;
    margin: 0 0 12px 0;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #E0F2FE 0%, #BFDBFE 50%, #93C5FD 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-shadow: none;
    position: relative;
    z-index: 2;
}
.subtitle {
    font-size: 22px;
    font-weight: 600;
    margin: 0;
    color: rgba(255, 255, 255, 0.95);
    letter-spacing: 0.02em;
    text-shadow: 0 2px 8px rgba(0,0,0,0.2);
    position: relative;
    z-index: 2;
}
.header-title-section:hover {
    transform: translateY(-2px);
    box-shadow: 
        0 25px 50px rgba(30, 58, 138, 0.45),
        0 0 0 1px rgba(59, 130, 246, 0.3);
    transition: all 0.3s ease;
}
</style>

<div class="header-title-section">
    <h1 class="main-title">Aplikasi klastering Data</h1>
    <p class="subtitle">Platform Analisis Data Menggunakan K-Means</p>
</div>
""", unsafe_allow_html=True)


    st.markdown(f"""
    <div class="header-card">
        <div class="header-steps">
            <div class="step-wrapper">
                <div class="step-circle {get_status_class(1)}">📂</div>
                <div class="step-label">Upload Data</div>
            </div>
            <div class="step-wrapper">
                <div class="step-circle {get_status_class(2)}">🛠️</div>
                <div class="step-label">Preprocessing</div>
            </div>
            <div class="step-wrapper">
                <div class="step-circle {get_status_class(3)}">🎯</div>
                <div class="step-label">Analisis</div>
            </div>
            <div class="step-wrapper">
                <div class="step-circle {get_status_class(4)}">📊</div>
                <div class="step-label">Visualisasi</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    
    st.markdown("</div></div>", unsafe_allow_html=True)


# =====================================================
# FUNGSI NAVIGASI
# =====================================================
def go_to_step(step_num):
    st.session_state.current_step = step_num
    st.rerun()

# =====================================================
# MAIN APP
# =====================================================

# Render header
render_header()

# =====================================================
# STEP 1: UPLOAD DATA - REDESIGNED
# =====================================================
if st.session_state.current_step == 1:
    st.markdown('<div class="content-card">Dataset Upload</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="upload-container">
            <div class="upload-icon">📊</div>
            <div class="upload-title">Upload Your Dataset</div>
            <div class="upload-description">Drag and drop CSV file with numeric and categorical columns</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "📂 Choose CSV file from your computer",
            type=["csv"],
            help="Upload your CSV dataset here"
        )
    
    with col2:
        st.markdown("""
        <div class="feature-box">
            <div class="feature-title">✨ Key Features</div>
            <ul class="feature-list">
                <li>Data Upload & Preview</li>
                <li>Smart Preprocessing</li>
                <li>K-Means Clustering</li>
                <li>Interactive Visualization</li>
                <li>Export Results</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    if uploaded_file is not None:
        st.session_state.df_raw = pd.read_csv(uploaded_file)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_metric1, col_metric2, col_metric3 = st.columns(3)
        
        with col_metric1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-number">{st.session_state.df_raw.shape[0]:,}</div>
                <div class="metric-title">Total Rows</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col_metric2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-number">{st.session_state.df_raw.shape[1]}</div>
                <div class="metric-title">Total Columns</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col_metric3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-number">{st.session_state.df_raw.memory_usage(deep=True).sum() / 1024:.1f} KB</div>
                <div class="metric-title">Data Size</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        with st.expander("👁️ Dataset Preview", expanded=True):
            st.dataframe(st.session_state.df_raw.head(10), use_container_width=True)
    else:
        st.session_state.df_raw = None

    if st.session_state.df_raw is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
        with col_btn2:
            if st.button("Continue to Preprocessing →", key="next_step1", type="primary", use_container_width=True):
                go_to_step(2)

    st.markdown('</div>', unsafe_allow_html=True)




# =====================================================
# STEP 2: PREPROCESSING - REDESIGNED
# =====================================================
elif st.session_state.current_step == 2:
    st.markdown('<div class="content-card">Data Preprocessing</div>', unsafe_allow_html=True)

    if st.session_state.df_raw is None:
        st.error("⚠️ Please upload dataset first.")
        if st.button("← Back to Upload", key="back_step2"):
            go_to_step(1)

    else:
        df_current = st.session_state.df_raw.copy()

        col_back, col_space = st.columns([1, 5])
        with col_back:
            if st.button("← Back", key="back_upload", use_container_width=True):
                go_to_step(1)

        st.markdown("<br>", unsafe_allow_html=True)

        with st.expander("📋 Data Before Preprocessing", expanded=True):
            col_info1, col_info2 = st.columns(2)
            with col_info1:
                st.markdown(f"""
                <div class="info-panel">
                    <strong>Dataset Information:</strong><br>
                    • Missing Values: {df_current.isnull().sum().sum()}<br>
                    • Duplicate Rows: {df_current.duplicated().sum()}<br>
                    • Numeric Columns: {len(get_numeric_columns(df_current))}<br>
                    • Categorical Columns: {len(get_categorical_columns(df_current))}
                </div>
                """, unsafe_allow_html=True)
            
            st.dataframe(df_current.head(10), use_container_width=True)

        st.markdown("---")
        st.markdown('<div class="section-subheader">⚙️ Preprocessing Configuration</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class="feature-box">
                <div class="feature-title">🧹 Data Cleaning</div>
            </div>
            """, unsafe_allow_html=True)
            
            remove_duplicates = st.checkbox("Remove duplicate rows", value=True)
            handle_missing = st.radio(
                "Missing value handling",
                ["Auto imputation", "Remove rows"],
                index=0,
            )
            impute_strategy = st.selectbox(
                "Imputation method",
                ["mean", "median", "most_frequent"],
                index=0,
            )

        with col2:
            st.markdown("""
            <div class="feature-box">
                <div class="feature-title">🔄 Data Transformation</div>
            </div>
            """, unsafe_allow_html=True)
            
            scaling = st.checkbox("Enable normalization/standardization", value=True)
            scale_method = st.selectbox(
                "Scaling method",
                ["minmax", "standard"],
                index=0,
            )
            encoding = st.checkbox("Categorical variable encoding", value=True)
            auto_all = st.checkbox(
                "Run all preprocessing steps automatically",
                value=True,
            )


        st.markdown("---")
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
        with col_btn2:
            run_clicked = st.button("🚀 Run Preprocessing", key="run_preprocess", type="primary", use_container_width=True)

        if run_clicked:
            with st.spinner("⏳ Processing data..."):
                status_msg = []

                if auto_all or remove_duplicates:
                    before = len(df_current)
                    df_current = df_current.drop_duplicates()
                    status_msg.append(f"✅ Duplicates: {before - len(df_current)} rows removed")

                if auto_all or handle_missing == "Auto imputation":
                    df_current = apply_imputation(df_current, impute_strategy)
                    status_msg.append(f"✅ Imputed missing values with method: {impute_strategy}")
                elif handle_missing == "Remove rows":
                    before = len(df_current)
                    df_current = df_current.dropna()
                    status_msg.append(f"✅ Missing values: {before - len(df_current)} rows removed")

                if auto_all or encoding:
                    df_current = encode_categorical(df_current)
                    status_msg.append("✅ Categorical variable encoding applied")

                if auto_all or scaling:
                    df_current = apply_scaling(df_current, scale_method)
                    status_msg.append(f"✅ Feature scaling with method: {scale_method}")

                st.session_state.df_preprocessed = df_current
                st.session_state.preprocessing_status = True

            st.success("🎉 Preprocessing Complete!")
            
            for msg in status_msg:
                st.markdown(f"<div class='processing-card'>{msg}</div>", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown('<div class="section-subheader">📊 Data After Preprocessing</div>', unsafe_allow_html=True)
            
            col_metric1, col_metric2, col_metric3 = st.columns(3)
            with col_metric1:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-number">{len(df_current):,}</div>
                    <div class="metric-title">Total Rows</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_metric2:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-number">{len(df_current.columns)}</div>
                    <div class="metric-title">Total Features</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_metric3:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-number">{len(get_numeric_columns(df_current))}</div>
                    <div class="metric-title">Numeric Features</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.dataframe(df_current.head(10), use_container_width=True)

        if st.session_state.preprocessing_status:
            st.markdown("---")
            col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
            with col_btn2:
                if st.button("Continue to Analysis →", key="next_step2", type="primary", use_container_width=True):
                    go_to_step(3)

    st.markdown('</div>', unsafe_allow_html=True)

 



# =====================================================
# STEP 3: ANALISIS CLUSTERING - REDESIGNED
# =====================================================
elif st.session_state.current_step == 3:
    st.markdown('<div class="content-card">🔍 K-Means Clustering Analysis</div>', unsafe_allow_html=True)
    
    
    col_back, col_space = st.columns([1, 5])
    with col_back:
        if st.button("← Back", key="back_preprocess", use_container_width=True):
            go_to_step(2)
    
    if not st.session_state.preprocessing_status:
        st.warning("⚠️ Please complete preprocessing first!")
    else:
        df_pp = st.session_state.df_preprocessed
        num_cols = get_numeric_columns(df_pp)
        
        if len(num_cols) == 0:
            st.error("❌ No numeric columns available for clustering!")
        else:
            st.markdown(f"""
            <div class="info-panel">
                <strong>📊 Features to be used:</strong><br>
                {', '.join(num_cols)}
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown('<div class="section-subheader">⚙️ Clustering Configuration</div>', unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("""
                <div class="feature-box">
                    <div class="feature-title">🎲 Number of Clusters</div>
                </div>
                """, unsafe_allow_html=True)
                n_clusters = st.slider("Select K value", 2, 10, 3, help="Number of clusters to form")
            
            with col2:
                st.markdown("""
                <div class="feature-box">
                    <div class="feature-title">🔢 Random State</div>
                </div>
                """, unsafe_allow_html=True)
                random_state = st.number_input("Seed for reproducibility", 42, step=1)
            
            with col3:
                st.markdown("""
                <div class="feature-box">
                    <div class="feature-title">📈 Information</div>
                </div>
                """, unsafe_allow_html=True)
                st.info(f"Total features: **{len(num_cols)}**\n\nData points: **{len(df_pp):,}**")
            
            st.markdown("---")
            
            col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
            with col_btn2:
                run_cluster_btn = st.button("🚀 Run Clustering", key="run_cluster", type="primary", use_container_width=True)
            
            if run_cluster_btn:
                with st.spinner("⏳ Performing clustering..."):
                    model, labels, pca_df = run_kmeans(df_pp, n_clusters, random_state)
                
                if model:
                    df_result = df_pp.copy()
                    df_result['cluster'] = labels
                    st.session_state.df_clustered = df_result
                    st.session_state.pca_cluster = pca_df
                    st.session_state.clustering_status = True
                    
                    st.success("🎉 Clustering Completed Successfully!")
                    
                    st.markdown("---")
                    st.markdown('<div class="section-subheader">📊 Clustering Results</div>', unsafe_allow_html=True)
                    
                    col_metric1, col_metric2, col_metric3, col_metric4 = st.columns(4)
                    
                    with col_metric1:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-number">{n_clusters}</div>
                            <div class="metric-title">Clusters</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_metric2:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-number">{model.inertia_:.2f}</div>
                            <div class="metric-title">Inertia</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_metric3:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-number">{model.n_iter_}</div>
                            <div class="metric-title">Iterations</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_metric4:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-number">{len(df_result):,}</div>
                            <div class="metric-title">Total Data</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    col_dist1, col_dist2 = st.columns(2)
                    
                    with col_dist1:
                        st.markdown("#### 📊 Cluster Distribution")
                        cluster_counts = df_result['cluster'].value_counts().sort_index()
                        
                        colors = ['#395886', '#628ECB', '#8AAEE0', '#B1C9EF', '#D5DEEF']
                        
                        fig = go.Figure(data=[
                            go.Bar(
                                x=[f"Cluster {i}" for i in cluster_counts.index],
                                y=cluster_counts.values,
                                marker=dict(
                                    color=[colors[i % len(colors)] for i in range(len(cluster_counts))],
                                ),
                                text=cluster_counts.values,
                                textposition='auto',
                            )
                        ])
                        
                        fig.update_layout(
                            title="Data Count per Cluster",
                            xaxis_title="Cluster",
                            yaxis_title="Count",
                            height=400,
                            template="plotly_white"
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col_dist2:
                        st.markdown("#### 📈 Cluster Proportion")
                        
                        fig = go.Figure(data=[
                            go.Pie(
                                labels=[f"Cluster {i}" for i in cluster_counts.index],
                                values=cluster_counts.values,
                                hole=0.4,
                                marker=dict(colors=colors)
                            )
                        ])
                        
                        fig.update_layout(
                            title="Cluster Distribution Percentage",
                            height=400,
                            template="plotly_white"
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("---")
                    
                    with st.expander("📋 Clustered Data Details", expanded=False):
                        st.dataframe(df_result.head(20), use_container_width=True)
                else:
                    st.error("❌ Clustering failed! Please check your data.")
            
            if st.session_state.clustering_status:
                st.markdown("---")
                col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
                with col_btn2:
                    if st.button("Continue to Visualization →", key="next_step3", type="primary", use_container_width=True):
                        go_to_step(4)
    
    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# STEP 4: VISUALISASI - REDESIGNED
# =====================================================
elif st.session_state.current_step == 4:
    st.markdown('<div class="content-card">📊 Data Visualization & Exploration</div>', unsafe_allow_html=True)
    
    col_back, col_space = st.columns([1, 5])
    with col_back:
        if st.button("← Back", key="back_cluster", use_container_width=True):
            go_to_step(3)
    
    if not st.session_state.clustering_status:
        st.warning("⚠️ Please complete clustering analysis first!")
    else:
        df_pp = st.session_state.df_preprocessed
        df_clustered = st.session_state.df_clustered
        num_cols = get_numeric_columns(df_pp)
        
        st.markdown("""
        <div class="info-panel">
            <strong>💡 Visualization Tips:</strong> Use the tabs below to explore various aspects of your data and clustering results.
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🎨 Cluster Visualization",
            "📈 Distribution Analysis", 
            "🔗 Correlation Matrix",
            "📦 Outlier Detection",
            "📋 Cluster Profiling"
        ])
        
        colors_palette = ['#395886', '#628ECB', '#8AAEE0', '#B1C9EF', '#D5DEEF', '#F0F3FA']
        
        # TAB 1: Cluster Visualization
        with tab1:
            st.markdown('<div class="section-subheader">🎨 Cluster Visualization in PCA Space</div>', unsafe_allow_html=True)
            
            pca_df = st.session_state.pca_cluster
            
            col_viz1, col_viz2 = st.columns([2, 1])
            
            with col_viz1:
                fig = px.scatter(
                    pca_df, 
                    x="PC1", 
                    y="PC2", 
                    color="cluster",
                    title="K-Means Clustering Result (PCA Projection)",
                    color_discrete_sequence=colors_palette,
                    size_max=15
                )
                
                fig.update_traces(marker=dict(size=10, line=dict(width=1, color='white')))
                
                fig.update_layout(
                    height=500,
                    template="plotly_white",
                    xaxis_title="Principal Component 1",
                    yaxis_title="Principal Component 2",
                    font=dict(size=12)
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col_viz2:
                st.markdown("""
                <div class="feature-box">
                    <div class="feature-title">📊 PCA Information</div>
                    <p style="color: #628ECB; line-height: 1.8; font-size: 14px;">
                        <strong>PCA (Principal Component Analysis)</strong> is used to reduce data dimensions to 2D for visualization.<br><br>
                        Each point represents one data point, and colors indicate formed clusters.
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                for cluster_id in sorted(pca_df['cluster'].unique()):
                    cluster_size = len(pca_df[pca_df['cluster'] == cluster_id])
                    st.markdown(f"""
                    <div class="cluster-stat-box">
                        <strong>Cluster {cluster_id}:</strong> {cluster_size} data points
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            if len(num_cols) >= 3:
                st.markdown('<div class="section-subheader">🌐 3D Visualization (Top 3 Features)</div>', unsafe_allow_html=True)
                
                fig_3d = px.scatter_3d(
                    df_clustered,
                    x=num_cols[0],
                    y=num_cols[1],
                    z=num_cols[2],
                    color='cluster',
                    title="3D Cluster Visualization",
                    color_discrete_sequence=colors_palette
                )
                
                fig_3d.update_traces(marker=dict(size=5, line=dict(width=0.5, color='white')))
                fig_3d.update_layout(height=600, template="plotly_white")
                
                st.plotly_chart(fig_3d, use_container_width=True)
        
        # TAB 2: Distribution Analysis
        with tab2:
            st.markdown('<div class="section-subheader">📈 Feature Distribution Analysis</div>', unsafe_allow_html=True)
            
            if num_cols:
                col_select, col_space = st.columns([1, 2])
                with col_select:
                    selected_col = st.selectbox("🔍 Select feature for analysis", num_cols, key="hist_col")
                
                col_hist1, col_hist2 = st.columns(2)
                
                with col_hist1:
                    st.markdown(f"#### 📊 Histogram: {selected_col}")
                    
                    fig = px.histogram(
                        df_pp,
                        x=selected_col,
                        nbins=30,
                        title=f"Distribution of {selected_col}",
                        color_discrete_sequence=["#395886"]
                    )
                    
                    fig.update_layout(
                        height=400,
                        template="plotly_white",
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                with col_hist2:
                    st.markdown(f"#### 📉 Box Plot: {selected_col}")
                    
                    fig = px.box(
                        df_clustered,
                        y=selected_col,
                        x='cluster',
                        title=f"{selected_col} by Cluster",
                        color='cluster',
                        color_discrete_sequence=colors_palette
                    )
                    
                    fig.update_layout(
                        height=400,
                        template="plotly_white"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("---")
                
                st.markdown(f"#### 🎻 Violin Plot: {selected_col} per Cluster")
                
                fig = px.violin(
                    df_clustered,
                    y=selected_col,
                    x='cluster',
                    box=True,
                    points="all",
                    title=f"Violin Plot - {selected_col}",
                    color='cluster',
                    color_discrete_sequence=colors_palette
                )
                
                fig.update_layout(height=450, template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
        
        # TAB 3: Correlation Matrix
        with tab3:
            st.markdown('<div class="section-subheader">🔗 Feature Correlation Matrix</div>', unsafe_allow_html=True)
            
            if len(num_cols) > 1:
                corr = df_pp[num_cols].corr()
                
                col_corr1, col_corr2 = st.columns([2, 1])
                
                with col_corr1:
                    fig = px.imshow(
                        corr,
                        text_auto='.2f',
                        aspect="auto",
                        color_continuous_scale=[[0, '#395886'], [0.5, 'white'], [1, '#628ECB']],
                        title="Correlation Heatmap"
                    )
                    
                    fig.update_layout(
                        height=500,
                        template="plotly_white"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                with col_corr2:
                    st.markdown("""
                    <div class="feature-box">
                        <div class="feature-title">📊 Interpretation</div>
                        <p style="color: #628ECB; line-height: 1.8; font-size: 14px;">
                            <strong>Positive Correlation:</strong> Values close to +1<br><br>
                            <strong>Negative Correlation:</strong> Values close to -1<br><br>
                            <strong>No Correlation:</strong> Values close to 0
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    st.markdown("#### 🔝 Top Correlations")
                    corr_pairs = corr.unstack()
                    corr_pairs = corr_pairs[corr_pairs < 1].abs().sort_values(ascending=False)
                    
                    for i, (pair, value) in enumerate(corr_pairs.head(5).items()):
                        st.markdown(f"""
                        <div class="cluster-stat-box">
                            {i+1}. <strong>{pair[0]}</strong> ↔ <strong>{pair[1]}</strong>: {value:.3f}
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.info("📊 At least 2 numeric features required for correlation analysis.")
        
        # TAB 4: Outlier Detection
        with tab4:
            st.markdown('<div class="section-subheader">📦 Outlier Detection with Box Plot</div>', unsafe_allow_html=True)
            
            if num_cols:
                col_select2, col_space2 = st.columns([1, 2])
                with col_select2:
                    selected_col_box = st.selectbox("🔍 Select feature", num_cols, key="boxplot_col")
                
                col_box1, col_box2 = st.columns([2, 1])
                
                with col_box1:
                    fig = px.box(
                        df_pp,
                        y=selected_col_box,
                        title=f"Box Plot - {selected_col_box}",
                        color_discrete_sequence=["#395886"]
                    )
                    
                    fig.update_layout(
                        height=400,
                        template="plotly_white"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                with col_box2:
                    Q1 = df_pp[selected_col_box].quantile(0.25)
                    Q3 = df_pp[selected_col_box].quantile(0.75)
                    IQR = Q3 - Q1
                    outliers = df_pp[(df_pp[selected_col_box] < Q1 - 1.5*IQR) | 
                                     (df_pp[selected_col_box] > Q3 + 1.5*IQR)]
                    
                    st.markdown(f"""
                    <div class="metric-box">
                        <div class="metric-number">{len(outliers)}</div>
                        <div class="metric-title">Outliers Detected</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    st.markdown(f"""
                    <div class="feature-box">
                        <div class="feature-title">📊 Statistics</div>
                        <p style="color: #628ECB; line-height: 1.6; font-size: 14px;">
                            <strong>Q1:</strong> {Q1:.3f}<br>
                            <strong>Q3:</strong> {Q3:.3f}<br>
                            <strong>IQR:</strong> {IQR:.3f}<br>
                            <strong>Min:</strong> {df_pp[selected_col_box].min():.3f}<br>
                            <strong>Max:</strong> {df_pp[selected_col_box].max():.3f}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                st.markdown("#### 📊 Outlier Summary for All Features")
                
                outlier_summary = []
                for col in num_cols:
                    Q1 = df_pp[col].quantile(0.25)
                    Q3 = df_pp[col].quantile(0.75)
                    IQR = Q3 - Q1
                    outliers_count = len(df_pp[(df_pp[col] < Q1 - 1.5*IQR) | 
                                               (df_pp[col] > Q3 + 1.5*IQR)])
                    outlier_summary.append({
                        'Feature': col,
                        'Outliers': outliers_count,
                        'Percentage': f"{(outliers_count/len(df_pp)*100):.2f}%"
                    })
                
                outlier_df = pd.DataFrame(outlier_summary)
                st.dataframe(outlier_df, use_container_width=True)
        
        # TAB 5: Cluster Profiling
        with tab5:
            st.markdown('<div class="section-subheader">📋 Cluster Characteristics Profile</div>', unsafe_allow_html=True)
            
            cluster_means = df_clustered[num_cols + ['cluster']].groupby('cluster').mean()
            
            st.markdown("#### 📊 Average Features per Cluster")
            st.dataframe(
                cluster_means.style.background_gradient(cmap='Blues', axis=1),
                use_container_width=True
            )
            
            st.markdown("---")
            
            st.markdown("#### 🕸️ Radar Chart - Cluster Comparison")
            
            # pastikan sudah import: from plotly import graph_objs as go
            fig = go.Figure()
            
            for idx, cluster_id in enumerate(sorted(cluster_means.index)):
                fig.add_trace(go.Scatterpolar(
                    r=cluster_means.loc[cluster_id].values,
                    theta=cluster_means.columns,
                    fill='toself',
                    name=f'Cluster {cluster_id}',
                    line_color=colors_palette[idx % len(colors_palette)]
                ))
            
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True)),
                showlegend=True,
                height=500,
                title="Cluster Comparison - Radar Chart",
                template="plotly_white"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            st.markdown("#### 📈 Detailed Statistics per Cluster")
            
            for cluster_id in sorted(df_clustered['cluster'].unique()):
                cluster_data = df_clustered[df_clustered['cluster'] == cluster_id]
                
                with st.expander(f"🎯 Cluster {cluster_id} - {len(cluster_data)} data points", expanded=False):
                    col_stat1, col_stat2, col_stat3 = st.columns(3)
                    
                    with col_stat1:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-number">{len(cluster_data):,}</div>
                            <div class="metric-title">Data Count</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_stat2:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-number">{(len(cluster_data)/len(df_clustered)*100):.1f}%</div>
                            <div class="metric-title">Proportion</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_stat3:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-number">{len(num_cols)}</div>
                            <div class="metric-title">Features</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    cluster_stats = cluster_data[num_cols].describe()
                    st.dataframe(cluster_stats, use_container_width=True)
    
    # tutup content-card
    st.markdown('</div>', unsafe_allow_html=True)
