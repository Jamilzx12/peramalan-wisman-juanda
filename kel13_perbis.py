# Dashboard Peramalan Wisman Juanda - Streamlit
from pathlib import Path
from io import BytesIO
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Peramalan Wisman Juanda",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BULAN = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}
NAMA_BULAN = {v.lower(): k for k, v in BULAN.items()}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102A43 0%, #183B56 100%);
}
[data-testid="stSidebar"] * {color: #F5F7FA;}
.hero {
    padding: 1.5rem 1.7rem; border-radius: 18px;
    background: linear-gradient(120deg, #102A43 0%, #247BA0 55%, #70C1B3 100%);
    color: white; margin-bottom: 1.2rem;
}
.hero h1 {color: white; margin: 0 0 .35rem 0;}
.hero p {color: #EAF4F4; margin: 0;}
div[data-testid="stMetric"] {
    background: #F1F6F9; border: 1px solid #D9E2EC;
    padding: 13px; border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


def parse_bulan(value):
    """Mengubah nama/angka bulan menjadi angka 1-12."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        n = int(value)
        return n if 1 <= n <= 12 else np.nan
    s = str(value).strip()
    if s.isdigit():
        n = int(s)
        return n if 1 <= n <= 12 else np.nan
    return NAMA_BULAN.get(s.lower(), np.nan)


@st.cache_data(show_spinner=False)
def read_csv_bytes(data_bytes):
    # Mencoba beberapa encoding umum untuk CSV dari Excel.
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(BytesIO(data_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(BytesIO(data_bytes))


def prepare_and_calculate(raw):
    required = ["Bulan", "Tahun", "Jumlah Wisatawan"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + ". Pastikan nama kolom sesuai dataset."
        )

    d = raw.copy()
    d["Bulan_Angka"] = d["Bulan"].apply(parse_bulan)
    d["Tahun"] = pd.to_numeric(d["Tahun"], errors="coerce")
    d["Jumlah Wisatawan"] = pd.to_numeric(
        d["Jumlah Wisatawan"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    d = d.dropna(subset=["Bulan_Angka", "Tahun", "Jumlah Wisatawan"]).copy()
    d["Bulan_Angka"] = d["Bulan_Angka"].astype(int)
    d["Tahun"] = d["Tahun"].astype(int)
    d["Tanggal"] = pd.to_datetime(
        dict(year=d["Tahun"], month=d["Bulan_Angka"], day=1),
        errors="coerce",
    )
    d = d.dropna(subset=["Tanggal"]).sort_values("Tanggal")
    d = d.drop_duplicates(subset=["Tanggal"], keep="last").reset_index(drop=True)

    if "Pintu Masuk" in d.columns:
        d = d[d["Pintu Masuk"].astype(str).str.contains("Juanda", case=False, na=False)].copy()
        d = d.sort_values("Tanggal").reset_index(drop=True)

    if len(d) < 24:
        raise ValueError("Data terlalu sedikit. Diperlukan minimal 24 observasi bulanan.")

    # Lengkapi kalender bulanan agar MA 12 dihitung pada urutan bulan yang benar.
    d = d.set_index("Tanggal").asfreq("MS")
    d["Tahun"] = d.index.year
    d["Bulan_Angka"] = d.index.month
    d["Bulan"] = d["Bulan_Angka"].map(BULAN)
    d["Pintu Masuk"] = d.get("Pintu Masuk", pd.Series(index=d.index, dtype=object)).ffill().bfill()
    d["Jumlah Wisatawan"] = pd.to_numeric(d["Jumlah Wisatawan"], errors="coerce")
    d["Y_Asli"] = d["Jumlah Wisatawan"]

    # Nilai nol diperlakukan sebagai nilai tidak tersedia untuk pemodelan,
    # tetapi nilai asli tetap disimpan pada Y_Asli.
    d["Y_Model"] = d["Jumlah Wisatawan"].mask(d["Jumlah Wisatawan"] <= 0)
    d["Y_Model"] = d["Y_Model"].interpolate(method="linear", limit_direction="both")
    d["Y_Model"] = d["Y_Model"].ffill().bfill()

    # Moving Average 12 bulan dan Centered Moving Average.
    d["MA_12"] = d["Y_Model"].rolling(window=12, min_periods=12).mean()
    d["CMA"] = (d["MA_12"].shift(-5) + d["MA_12"].shift(-6)) / 2

    # Trend linear dihitung berdasarkan titik CMA yang tersedia.
