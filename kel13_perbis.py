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

if raw is None:
    st.info("Silakan unggah file CSV melalui panel sebelah kiri, atau letakkan "
            "`dataset_wisman_juanda.csv` pada repository GitHub bersama file aplikasi.")
    st.stop()

try:
    df, forecast, seasonal_table, trend_params = prepare_and_calculate(raw)
except Exception as e:
    st.error(f"Perhitungan belum dapat dilakukan: {e}")
    st.stop()

# Common chart helpers
def line_chart(data, x, y, title, labels=None):
    fig = px.line(data, x=x, y=y, title=title, markers=False, labels=labels)
    fig.update_layout(hovermode="x unified", legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)


# -------------------- HALAMAN --------------------
if menu == "🏠 Dashboard":
    st.subheader("Ringkasan Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah observasi", f"{len(df):,}")
    c2.metric("Periode awal", df["Tanggal"].min().strftime("%b %Y"))
    c3.metric("Periode akhir", df["Tanggal"].max().strftime("%b %Y"))
    c4.metric("Rata-rata wisatawan", f"{df['Y_Asli'].mean():,.0f}")
    st.markdown("### Perkembangan jumlah wisatawan")
    line_chart(df, "Tanggal", "Y_Asli", "Jumlah Wisatawan Mancanegara")
    st.markdown("### Ringkasan hasil peramalan 12 bulan")
    st.dataframe(forecast[["Tanggal", "Bulan", "Tahun", "Forecast"]].style.format({"Forecast": "{:,.2f}"}), use_container_width=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["Y_Asli"], name="Aktual", mode="lines"))
    fig.add_trace(go.Scatter(x=forecast["Tanggal"], y=forecast["Forecast"], name="Forecast", mode="lines+markers"))
    fig.update_layout(title="Aktual dan Forecast 12 Bulan", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

elif menu == "📁 Dataset":
    st.subheader("Dataset Wisatawan Mancanegara")
    st.write("Data yang digunakan setelah dibaca oleh aplikasi.")
    st.dataframe(raw, use_container_width=True, height=420)
    st.caption(f"Jumlah baris: {len(raw):,} | Jumlah kolom: {len(raw.columns)}")
    st.download_button("Unduh dataset yang dibaca (CSV)", raw.to_csv(index=False).encode("utf-8-sig"),
                       "dataset_wisman_juanda.csv", "text/csv")

elif menu == "🧹 Preprocessing":
    st.subheader("Preprocessing Data")
    st.write("Data diurutkan berdasarkan tanggal, disusun sebagai deret bulanan, dan nilai nol diperlakukan sebagai nilai tidak tersedia untuk pemodelan.")
    pre = df[["Tanggal", "Bulan", "Tahun", "Y_Asli", "Y_Model"]].copy()
    pre = pre.rename(columns={"Y_Asli": "Jumlah Wisatawan Asli", "Y_Model": "Jumlah Wisatawan untuk Model"})
    st.dataframe(pre, use_container_width=True, height=420)
    zero_count = int((df["Y_Asli"] <= 0).sum())
    missing_count = int(df["Y_Asli"].isna().sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Data setelah kalender bulanan", len(df))
    c2.metric("Nilai nol / negatif", zero_count)
    c3.metric("Nilai kosong asli", missing_count)
    st.info("Kolom asli dipertahankan; nilai nol/kosong hanya diinterpolasi pada kolom Y_Model untuk perhitungan.")

elif menu == "📉 Moving Average":
    st.subheader("Moving Average 12 Bulan (MA 12)")
    st.latex(r"MA_t = \\frac{Y_t + Y_{t-1} + \\cdots + Y_{t-11}}{12}")
    st.write("Rata-rata bergerak 12 bulan digunakan untuk menghaluskan fluktuasi data bulanan.")
    st.dataframe(df[["Tanggal", "Y_Model", "MA_12"]], use_container_width=True, height=420)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["Y_Model"], name="Data Model"))
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["MA_12"], name="MA 12"))
    fig.update_layout(title="Data Wisatawan dan Moving Average 12 Bulan", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

elif menu == "📊 Centered Moving Average":
    st.subheader("Centered Moving Average (CMA)")
    st.latex(r"CMA_t = \\frac{MA_{12, kiri} + MA_{12, kanan}}{2}")
    st.write("CMA diperoleh dengan merata-ratakan dua MA 12 yang berdekatan agar posisi rata-rata terpusat.")
    st.dataframe(df[["Tanggal", "MA_12", "CMA"]], use_container_width=True, height=420)
    line_chart(df, "Tanggal", "CMA", "Centered Moving Average")

elif menu == "📈 Trend":
    st.subheader("Komponen Trend")
    a, b = trend_params
    st.write(f"Persamaan trend: **T = {a:,.4f} + ({b:,.4f} × X)**")
    st.latex(r"T_t = a + bX_t")
    st.dataframe(df[["Tanggal", "X", "CMA", "Trend"]], use_container_width=True, height=420)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["CMA"], name="CMA"))
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["Trend"], name="Trend"))
    fig.update_layout(title="CMA dan Garis Trend", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

elif menu == "🔄 Cycle":
    st.subheader("Komponen Cycle")
    st.latex(r"C_t = \\frac{CMA_t}{T_t}")
    st.write("Cycle menunjukkan gerakan siklis setelah komponen trend dipisahkan.")
    st.dataframe(df[["Tanggal", "CMA", "Trend", "Cycle"]], use_container_width=True, height=420)
    line_chart(df, "Tanggal", "Cycle", "Komponen Cycle")

elif menu == "🗓️ Seasonal Index":
    st.subheader("Seasonal Index")
    st.latex(r"SI_m = CFA_m \\times \\frac{12}{\\sum_{m=1}^{12} CFA_m}")
    st.write("CFA dihitung sebagai rata-rata rasio Y/CMA untuk bulan kalender yang sama.")
    st.dataframe(seasonal_table, use_container_width=True,
                 column_config={"CFA": st.column_config.NumberColumn(format="%.5f"),
                                "Seasonal_Index": st.column_config.NumberColumn(format="%.5f")})
    fig = px.bar(seasonal_table, x="Bulan", y="Seasonal_Index", title="Indeks Musiman per Bulan")
    st.plotly_chart(fig, use_container_width=True)
    st.metric("Jumlah Seasonal Index", f"{seasonal_table['Seasonal_Index'].sum():.6f}",
              help="Untuk indeks musiman multiplikatif yang dinormalisasi, jumlahnya 12.")

elif menu == "〰️ Irregular":
    st.subheader("Komponen Irregular")
    st.latex(r"I_t = \\frac{Y_t}{T_t \\times S_t \\times C_t}")
    st.write("Komponen irregular menggambarkan variasi yang tidak dijelaskan oleh trend, musiman, dan siklis.")
    st.dataframe(df[["Tanggal", "Y_Model", "Trend", "Seasonal_Index", "Cycle", "Irregular"]], use_container_width=True, height=420)
    line_chart(df, "Tanggal", "Irregular", "Komponen Irregular")

elif menu == "🔮 Forecast":
    st.subheader("Peramalan 12 Bulan ke Depan")
    st.info("Untuk forecast, komponen Cycle dan Irregular diasumsikan netral (= 1), sedangkan Trend diekstrapolasi dan Seasonal Index mengikuti bulan kalender.")
    st.dataframe(forecast, use_container_width=True,
                 column_config={"Forecast": st.column_config.NumberColumn(format="%,.2f")})
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["Y_Asli"], name="Aktual", mode="lines"))
    fig.add_trace(go.Scatter(x=forecast["Tanggal"], y=forecast["Forecast"], name="Forecast", mode="lines+markers"))
    fig.update_layout(title="Grafik Aktual dan Hasil Peramalan", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.metric("Total forecast 12 bulan", f"{forecast['Forecast'].sum():,.0f}")

elif menu == "🎯 Evaluasi Model":
    st.subheader("Evaluasi Model")
    # Evaluasi dilakukan hanya pada baris dengan nilai aktual positif dan fitted tersedia.
    eval_df = df[(df["Y_Asli"] > 0) & df["Fitted"].notna()].copy()
    if len(eval_df) == 0:
        st.warning("Tidak ada pasangan data aktual dan fitted yang dapat dievaluasi.")
    else:
        mae = mean_absolute_error(eval_df["Y_Asli"], eval_df["Fitted"])
        rmse = np.sqrt(mean_squared_error(eval_df["Y_Asli"], eval_df["Fitted"]))
        mape = (np.abs((eval_df["Y_Asli"] - eval_df["Fitted"]) / eval_df["Y_Asli"]).mean()) * 100
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{mae:,.2f}")
        c2.metric("RMSE", f"{rmse:,.2f}")
        c3.metric("MAPE", f"{mape:,.2f}%")
        st.caption(f"Jumlah observasi evaluasi: {len(eval_df)}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eval_df["Tanggal"], y=eval_df["Y_Asli"], name="Aktual"))
        fig.add_trace(go.Scatter(x=eval_df["Tanggal"], y=eval_df["Fitted"], name="Fitted"))
        fig.update_layout(title="Perbandingan Aktual dan Fitted", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(eval_df[["Tanggal", "Y_Asli", "Fitted"]], use_container_width=True, height=350)

elif menu == "📥 Download Hasil":
    st.subheader("Download Hasil Perhitungan")
    st.write("Unduh seluruh tabel hasil perhitungan dalam satu file Excel.")
    output = BytesIO()
