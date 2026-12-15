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
st.set_page_config(page_title="Peramalan Wisman Juanda", page_icon="✈️", layout="wide")

BULAN = {1:"Januari",2:"Februari",3:"Maret",4:"April",5:"Mei",6:"Juni",
         7:"Juli",8:"Agustus",9:"September",10:"Oktober",11:"November",12:"Desember"}
MAP_BULAN = {v:k for k,v in BULAN.items()}

st.title("✈️ Dashboard Peramalan Wisatawan Mancanegara")
st.subheader("Bandara Internasional Juanda")
st.caption("Metode Dekomposisi Multiplikatif | Moving Average 12 Bulan")

uploaded = st.sidebar.file_uploader("Unggah dataset CSV", type=["csv"])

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

if raw is None:
    st.warning("Dataset belum tersedia. Unggah dataset CSV melalui sidebar.")
    st.stop()

kolom_wajib = ["Pintu Masuk","Bulan","Tahun","Jumlah Wisatawan"]
hilang = [c for c in kolom_wajib if c not in raw.columns]
if hilang:
    st.error("Kolom tidak ditemukan: " + ", ".join(hilang))
    st.stop()

df = raw.copy()
df["Bulan"] = df["Bulan"].astype(str).str.strip()
df["Bulan_Angka"] = df["Bulan"].map(MAP_BULAN)
df["Bulan_Angka"] = df["Bulan_Angka"].fillna(pd.to_numeric(df["Bulan"], errors="coerce"))
df["Tahun"] = pd.to_numeric(df["Tahun"], errors="coerce")
df["Jumlah Wisatawan"] = pd.to_numeric(df["Jumlah Wisatawan"], errors="coerce")
df = df.dropna(subset=["Bulan_Angka","Tahun","Jumlah Wisatawan"]).copy()
df["Bulan_Angka"] = df["Bulan_Angka"].astype(int)
df["Tahun"] = df["Tahun"].astype(int)
if not df["Bulan_Angka"].between(1,12).all():
    st.error("Bulan harus berupa nama bulan Indonesia atau angka 1–12.")
    st.stop()
df["Tanggal"] = pd.to_datetime(dict(year=df["Tahun"], month=df["Bulan_Angka"], day=1))
df = df.sort_values("Tanggal").reset_index(drop=True)
if df.empty or df["Tanggal"].duplicated().any():
    st.error("Dataset kosong atau memiliki tanggal bulanan duplikat.")
    st.stop()
periode = pd.date_range(df["Tanggal"].min(), df["Tanggal"].max(), freq="MS")
if not pd.DatetimeIndex(df["Tanggal"]).equals(periode):
    st.error("Periode bulanan tidak lengkap/berurutan. Periksa dataset.")
    st.stop()
if len(df) < 24:
    st.error("Data kurang dari 24 bulan; belum cukup untuk dekomposisi MA 12.")
    st.stop()

# Nilai nol diinterpolasi hanya pada Y_Model; data aktual tetap dipertahankan.
df["Y_Model"] = df["Jumlah Wisatawan"].astype(float)
df.loc[df["Y_Model"] == 0, "Y_Model"] = np.nan
df["Y_Model"] = df["Y_Model"].interpolate(method="linear")
if df["Y_Model"].isna().any():
    st.error("Ada nilai model kosong yang belum dapat diinterpolasi.")
    st.stop()

# Moving Average 12 dan CMA sesuai notebook sumber.
df["MA_12"] = df["Y_Model"].rolling(window=12).mean()
df["CMA"] = (df["MA_12"].shift(-5) + df["MA_12"].shift(-6)) / 2
df["X"] = np.arange(len(df))
mask = df["CMA"].notna()
if mask.sum() < 2:
    st.error("Data CMA valid tidak cukup untuk menghitung trend.")
    st.stop()
b, a = np.polyfit(df.loc[mask,"X"], df.loc[mask,"CMA"], 1)
df["Trend"] = a + b * df["X"]
df["Cycle"] = df["CMA"] / df["Trend"]
df["Rasio"] = df["Y_Model"] / df["CMA"]
CFA = df.groupby("Bulan_Angka")["Rasio"].mean()

if len(CFA) != 12 or CFA.isna().any():
    st.error(
        "Rasio untuk seluruh 12 bulan tidak tersedia; "
        "Seasonal Index tidak dapat dihitung."
    )
    st.stop()

SI = (CFA / CFA.sum()) * 12
