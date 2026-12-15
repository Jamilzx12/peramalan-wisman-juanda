# Dashboard Peramalan Wisman Juanda - Streamlit
from pathlib import Path
from io import BytesIO
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
st.set_page_config(
    page_title="Peramalan Wisman Juanda",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- KONFIGURASI --------------------
BULAN = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember"
}
MAP_BULAN = {v: k for k, v in BULAN.items()}

st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    [data-testid="stSidebar"] {background: linear-gradient(180deg, #102A43 0%, #183B56 100%);}
    [data-testid="stSidebar"] * {color: #F5F7FA;}
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {background-color: #244B66;}
    .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #102A43 0%, #247BA0 55%, #70C1B3 100%);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin-bottom: .3rem;}
    .hero p {color: #EAF4F4; margin-bottom: 0;}
    div[data-testid="stMetric"] {
        background: #F1F6F9; border: 1px solid #D9E2EC;
        padding: 14px; border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
st.sidebar.markdown("## ✈️ WISMAN JUANDA")
st.sidebar.caption("Dashboard Peramalan • Dekomposisi Multiplikatif")
st.sidebar.divider()

uploaded = st.sidebar.file_uploader(
    "📂 Unggah dataset CSV",
    type=["csv"],
    help="Kolom wajib: Pintu Masuk, Bulan, Tahun, Jumlah Wisatawan."
)

st.sidebar.markdown("### NAVIGASI")
menu = st.sidebar.radio(
    "Pilih halaman",
    [
        "🏠 Dashboard",
        "📁 Dataset",
        "🧹 Preprocessing",
        "📉 Moving Average",
        "📊 Centered Moving Average",
        "📈 Trend",
        "🔄 Cycle",
        "🗓️ Seasonal Index",
        "〰️ Irregular",
        "🔮 Forecast",
        "🎯 Evaluasi Model",
        "📥 Download Hasil"
    ],
    label_visibility="collapsed"
)
st.sidebar.divider()
st.sidebar.caption("Sumber data: Dataset Wisatawan Mancanegara Bandara Juanda")

# -------------------- MEMBACA DATA --------------------
@st.cache_data
def baca_data(data_bytes=None):
    if data_bytes is not None:
        from io import BytesIO
        return pd.read_csv(BytesIO(data_bytes))
    path = Path(__file__).with_name("dataset_wisman_juanda.csv")
    if path.exists():
        return pd.read_csv(path)
    return None

try:
    raw = baca_data(uploaded.getvalue() if uploaded else None)
except Exception as e:
    st.error(f"Dataset gagal dibaca: {e}")
    st.stop()
