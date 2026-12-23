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
    background: #F1F6F9 !important;
    border: 1px solid #D9E2EC;
    padding: 13px;
    border-radius: 12px;
    color: #102A43 !important;
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] *,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
    color: #102A43 !important;
    opacity: 1 !important;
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
    valid_cma = d["CMA"].notna()
    x_all = np.arange(1, len(d) + 1, dtype=float)
    if valid_cma.sum() < 2:
        raise ValueError("CMA tidak cukup untuk membentuk persamaan trend.")
    x_valid = x_all[valid_cma.to_numpy()]
    y_valid = d.loc[valid_cma, "CMA"].to_numpy(dtype=float)
    b, a = np.polyfit(x_valid, y_valid, 1)
    d["X"] = x_all
    d["Trend"] = a + b * d["X"]

    # Komponen Cycle, rasio musiman, indeks musiman, dan irregular.
    d["Cycle"] = d["CMA"] / d["Trend"]
    d["Rasio_Musiman"] = d["Y_Model"] / d["CMA"]
    cfa = d.groupby("Bulan_Angka")["Rasio_Musiman"].mean().reindex(range(1, 13))
    if cfa.isna().any():
        # Mengisi bulan yang tidak memiliki rasio valid dengan rerata rasio tersedia.
        cfa = cfa.fillna(cfa.mean())
    if cfa.isna().any() or cfa.sum() == 0:
        raise ValueError("Seasonal Index tidak dapat dihitung dari data yang tersedia.")
    seasonal = cfa * (12 / cfa.sum())
    d["CFA"] = d["Bulan_Angka"].map(cfa.to_dict())
    d["Seasonal_Index"] = d["Bulan_Angka"].map(seasonal.to_dict())
    d["Irregular"] = (d["Y_Model"] / d["CMA"]) / d["Seasonal_Index"]

    # Nilai fitted in-sample memakai Trend x Seasonal Index x Cycle.
    # Untuk periode historis yang CMA/Cycle tidak tersedia, Cycle dinetralkan ke 1.
    d["Cycle_Model"] = d["Cycle"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    d["Fitted"] = d["Trend"] * d["Seasonal_Index"] * d["Cycle_Model"]

    # Forecast 12 bulan ke depan: trend diekstrapolasi, seasonal berulang,
    # sedangkan cycle dan irregular diasumsikan netral (= 1).
    last_date = d.index.max()
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=12, freq="MS")
    future_x = np.arange(len(d) + 1, len(d) + 13, dtype=float)
    future_trend = a + b * future_x
    future_month = future_dates.month
    future_si = np.array([seasonal.loc[m] for m in future_month], dtype=float)
    forecast = pd.DataFrame({
        "Tanggal": future_dates,
        "Tahun": future_dates.year,
        "Bulan_Angka": future_dates.month,
        "Bulan": [BULAN[m] for m in future_dates.month],
        "Trend": future_trend,
        "Seasonal_Index": future_si,
        "Cycle": 1.0,
        "Irregular": 1.0,
        "Forecast": future_trend * future_si,
    })
    forecast["Forecast"] = forecast["Forecast"].clip(lower=0)

    seasonal_table = pd.DataFrame({
        "Bulan_Angka": range(1, 13),
        "Bulan": [BULAN[i] for i in range(1, 13)],
        "CFA": cfa.values,
        "Seasonal_Index": seasonal.values,
    })
    return d.reset_index(), forecast, seasonal_table, (a, b)


# -------------------- SIDEBAR --------------------
st.sidebar.markdown("## ✈️ WISMAN JUANDA")
st.sidebar.caption("Dashboard Peramalan • Dekomposisi Multiplikatif")
st.sidebar.divider()
uploaded = st.sidebar.file_uploader(
    "📂 Unggah dataset CSV",
    type=["csv"],
    help="Kolom wajib: Bulan, Tahun, Jumlah Wisatawan. Pintu Masuk boleh disertakan.",
)
st.sidebar.markdown("### NAVIGASI")
menu = st.sidebar.radio(
    "Pilih halaman",
    [
        "🏠 Dashboard", "📁 Dataset", "🧹 Preprocessing",
        "📉 Moving Average", "📊 Centered Moving Average",
        "📈 Trend", "🔄 Cycle", "🗓️ Seasonal Index",
        "〰️ Irregular", "🔮 Forecast", "🎯 Evaluasi Model",
        "📥 Download Hasil", "ℹ️ Dokumentasi & AI",
    ],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("Bandara Internasional Juanda • Data bulanan")


# -------------------- LOAD DATA --------------------
raw = None
try:
    if uploaded is not None:
        raw = read_csv_bytes(uploaded.getvalue())
    else:
        default_path = Path(__file__).with_name("dataset_wisman_juanda.csv")
        if default_path.exists():
            raw = pd.read_csv(default_path)
except Exception as e:
    st.error(f"Dataset gagal dibaca: {e}")
    st.stop()

st.markdown("""
<div class="hero">
  <h1>✈️ Dashboard Peramalan Wisatawan Mancanegara</h1>
  <p>Bandara Internasional Juanda • Metode Dekomposisi Multiplikatif • Moving Average 12 Bulan</p>
</div>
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


def hitung_metrik(data, aktual_col, prediksi_col):
    """Menghitung MAE, RMSE, dan MAPE pada pasangan aktual-prediksi valid."""
    valid = data[(data[aktual_col] > 0) & data[prediksi_col].notna()].copy()
    if valid.empty:
        return valid, None
    aktual = valid[aktual_col].astype(float)
    prediksi = valid[prediksi_col].astype(float)
    metrik = {
        "MAE": mean_absolute_error(aktual, prediksi),
        "RMSE": np.sqrt(mean_squared_error(aktual, prediksi)),
        "MAPE": np.mean(np.abs((aktual - prediksi) / aktual)) * 100,
    }
    return valid, metrik


def evaluasi_train_test(data, rasio_train=0.80):
    """Evaluasi kronologis: model dibentuk hanya dari 80% data awal."""
    n_train = int(len(data) * rasio_train)
    train = data.iloc[:n_train].copy()
    test = data.iloc[n_train:].copy()
    if len(train) < 24 or test.empty:
        raise ValueError("Data tidak cukup untuk pembagian training-testing.")

    # Bangun ulang dekomposisi hanya dari data training (tanpa melihat testing).
    train_raw = train[["Bulan", "Tahun", "Y_Asli"]].rename(
        columns={"Y_Asli": "Jumlah Wisatawan"}
    )
    train_model, _, train_seasonal, train_params = prepare_and_calculate(train_raw)
    train_eval, train_metrics = hitung_metrik(train_model, "Y_Asli", "Fitted")

    # Prediksi testing: trend diekstrapolasi dari training dan SI berasal dari training.
    a_train, b_train = train_params
    x_test = np.arange(len(train) + 1, len(train) + len(test) + 1, dtype=float)
    si_map = dict(zip(train_seasonal["Bulan_Angka"], train_seasonal["Seasonal_Index"]))
    test_eval = test[["Tanggal", "Bulan", "Tahun", "Bulan_Angka", "Y_Asli"]].copy()
    test_eval["Trend_Prediksi"] = a_train + b_train * x_test
    test_eval["Seasonal_Index_Train"] = test_eval["Bulan_Angka"].map(si_map)
    test_eval["Prediksi"] = test_eval["Trend_Prediksi"] * test_eval["Seasonal_Index_Train"]
    test_eval, test_metrics = hitung_metrik(test_eval, "Y_Asli", "Prediksi")
    return train_eval, train_metrics, test_eval, test_metrics, len(train), len(test)


def evaluasi_moving_average(data, rasio_train=0.80, window=12):
    """MA 12 sebagai pembanding, evaluasi one-step-ahead secara kronologis.
    Setiap prediksi menggunakan 12 aktual bulan sebelumnya; untuk testing,
    aktual bulan testing sebelumnya boleh dipakai sebagai lag pada evaluasi bergulir.
    """
    n_train = int(len(data) * rasio_train)
    d = data[["Tanggal", "Y_Asli"]].copy().reset_index(drop=True)
    d["MA12_Prediksi"] = d["Y_Asli"].shift(1).rolling(window=window, min_periods=window).mean()
    d["Bagian"] = np.where(np.arange(len(d)) < n_train, "Training", "Testing")
    tr, trm = hitung_metrik(d.iloc[:n_train], "Y_Asli", "MA12_Prediksi")
    te, tem = hitung_metrik(d.iloc[n_train:], "Y_Asli", "MA12_Prediksi")
    return tr, trm, te, tem, n_train, len(d)-n_train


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
    # Deteksi outlier dengan aturan IQR; hanya penanda, tidak otomatis dihapus.
    q1, q3 = df["Y_Asli"].quantile([0.25, 0.75])
    iqr = q3 - q1
    batas_bawah, batas_atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier = df[(df["Y_Asli"].notna()) & ((df["Y_Asli"] < batas_bawah) | (df["Y_Asli"] > batas_atas))]
    st.metric("Kandidat outlier (IQR)", len(outlier))
    with st.expander("Lihat kandidat outlier"):
        st.dataframe(outlier[["Tanggal", "Y_Asli"]], use_container_width=True)
    st.info("Kolom asli dipertahankan; nilai nol/kosong hanya diinterpolasi pada kolom Y_Model untuk perhitungan. Kandidat outlier berdasarkan IQR hanya ditandai, tidak otomatis dihapus karena lonjakan/penurunan dapat merupakan kejadian nyata (misalnya pandemi).")
    st.warning("Cantumkan nama instansi, judul publikasi, URL, dan tanggal akses sumber dataset pada laporan. Aplikasi tidak mengarang sumber data; lengkapi berdasarkan file asal yang digunakan kelompok.")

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
    st.markdown("### 1. Evaluasi keseluruhan (in-sample)")
    st.caption("Evaluasi bawaan dashboard: nilai aktual dibandingkan dengan fitted dari dekomposisi seluruh periode data.")
    eval_df, metrik_full = hitung_metrik(df, "Y_Asli", "Fitted")
    if metrik_full is None:
        st.warning("Tidak ada pasangan data aktual dan fitted yang dapat dievaluasi.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{metrik_full['MAE']:,.2f}")
        c2.metric("RMSE", f"{metrik_full['RMSE']:,.2f}")
        c3.metric("MAPE", f"{metrik_full['MAPE']:,.2f}%")
        st.caption(f"Jumlah observasi evaluasi: {len(eval_df)}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eval_df["Tanggal"], y=eval_df["Y_Asli"], name="Aktual"))
        fig.add_trace(go.Scatter(x=eval_df["Tanggal"], y=eval_df["Fitted"], name="Fitted"))
        fig.update_layout(title="Perbandingan Aktual dan Fitted - Seluruh Data", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("Lihat tabel evaluasi keseluruhan"):
            st.dataframe(eval_df[["Tanggal", "Y_Asli", "Fitted"]], use_container_width=True, height=300)

    st.divider()
    st.markdown("### 2. Evaluasi training dan testing (80:20)")
    st.caption("Data dibagi secara kronologis: 80% periode awal untuk membentuk model dan 20% periode akhir untuk menguji peramalan. Data testing tidak digunakan menghitung trend maupun Seasonal Index.")
    try:
        train_eval, train_metrics, test_eval, test_metrics, n_train, n_test = evaluasi_train_test(df, 0.80)
        split_col1, split_col2 = st.columns(2)
        split_col1.metric("Data training", f"{n_train} bulan", f"{train_eval['Tanggal'].min():%b %Y} – {train_eval['Tanggal'].max():%b %Y}")
        split_col2.metric("Data testing", f"{n_test} bulan", f"{test_eval['Tanggal'].min():%b %Y} – {test_eval['Tanggal'].max():%b %Y}")

        st.markdown("**Evaluasi pada data training**")
        if train_metrics is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE Training", f"{train_metrics['MAE']:,.2f}")
            c2.metric("RMSE Training", f"{train_metrics['RMSE']:,.2f}")
            c3.metric("MAPE Training", f"{train_metrics['MAPE']:,.2f}%")
            st.caption(f"Jumlah observasi training yang dievaluasi: {len(train_eval)}")

        st.markdown("**Evaluasi pada data testing**")
        if test_metrics is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE Testing", f"{test_metrics['MAE']:,.2f}")
            c2.metric("RMSE Testing", f"{test_metrics['RMSE']:,.2f}")
            c3.metric("MAPE Testing", f"{test_metrics['MAPE']:,.2f}%")
            st.caption(f"Jumlah observasi testing yang dievaluasi: {len(test_eval)}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=test_eval["Tanggal"], y=test_eval["Y_Asli"], name="Aktual Testing", mode="lines+markers"))
            fig.add_trace(go.Scatter(x=test_eval["Tanggal"], y=test_eval["Prediksi"], name="Prediksi Testing", mode="lines+markers"))
            fig.add_vline(x=test_eval["Tanggal"].min(), line_dash="dash", annotation_text="Awal testing")
            fig.update_layout(title="Aktual vs Prediksi pada Data Testing", xaxis_title="Periode", yaxis_title="Jumlah wisatawan", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)
            with st.expander("Lihat tabel prediksi data testing"):
                st.dataframe(test_eval[["Tanggal", "Y_Asli", "Trend_Prediksi", "Seasonal_Index_Train", "Prediksi"]], use_container_width=True, height=350)
        else:
            st.warning("Tidak ada data testing bernilai aktual positif untuk evaluasi MAPE.")
    except Exception as e:
        st.error(f"Evaluasi training-testing gagal dihitung: {e}")

    st.divider()
    st.markdown("### 3. Perbandingan dua metode pada data training dan testing")
    st.caption("Metode utama: dekomposisi multiplikatif. Metode pembanding: Moving Average 12 bulan. MA menggunakan 12 aktual bulan sebelumnya (evaluasi one-step-ahead bergulir), bukan ramalan 45 langkah tanpa pembaruan aktual.")
    try:
        _, decomp_tr_m, _, decomp_te_m, _, _ = evaluasi_train_test(df, 0.80)
        ma_tr_df, ma_tr_m, ma_te_df, ma_te_m, _, _ = evaluasi_moving_average(df, 0.80, 12)
        comp_rows = []
        for bagian, dm, mm in [("Training", decomp_tr_m, ma_tr_m), ("Testing", decomp_te_m, ma_te_m)]:
            if dm and mm:
                for met in ["MAE", "RMSE", "MAPE"]:
                    comp_rows.append({"Periode": bagian, "Metrik": met, "Dekomposisi Multiplikatif": dm[met], "Moving Average 12": mm[met], "Metode dengan error lebih kecil": "Dekomposisi Multiplikatif" if dm[met] < mm[met] else "Moving Average 12"})
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True, column_config={
            "Dekomposisi Multiplikatif": st.column_config.NumberColumn(format="%.2f"),
            "Moving Average 12": st.column_config.NumberColumn(format="%.2f"),
        })
        if decomp_te_m and ma_te_m:
            wins = sum(decomp_te_m[m] < ma_te_m[m] for m in ["MAE", "RMSE", "MAPE"])
            if wins >= 2:
                st.success("Pada data testing, dekomposisi multiplikatif menghasilkan error lebih rendah pada mayoritas metrik.")
            elif wins <= 1:
                st.info("Pada data testing, Moving Average 12 menghasilkan error lebih rendah pada mayoritas metrik atau hasilnya terbagi. Pilih metode berdasarkan metrik dan tujuan peramalan.")
        st.caption("Gunakan hasil testing sebagai dasar utama pemilihan metode. Training bersifat in-sample untuk dekomposisi dan tidak setara dengan pengujian data baru.")
        with st.expander("Lihat rincian prediksi Moving Average"):
            st.dataframe(pd.concat([ma_tr_df.assign(Bagian="Training"), ma_te_df.assign(Bagian="Testing")], ignore_index=True), use_container_width=True, height=350)
    except Exception as e:
        st.error(f"Perbandingan metode gagal dihitung: {e}")

elif menu == "📥 Download Hasil":
    st.subheader("Download Hasil Perhitungan")
    st.write("Unduh seluruh tabel hasil perhitungan dalam satu file Excel.")
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        raw.to_excel(writer, sheet_name="Dataset_Asli", index=False)
        df.to_excel(writer, sheet_name="Perhitungan_Lengkap", index=False)
        seasonal_table.to_excel(writer, sheet_name="Seasonal_Index", index=False)
        forecast.to_excel(writer, sheet_name="Forecast_12_Bulan", index=False)
        # Sertakan rincian evaluasi dan perbandingan metode pada file unduhan.
        train_eval, train_metrics, test_eval, test_metrics, n_train, n_test = evaluasi_train_test(df, 0.80)
        ma_train, ma_train_metrics, ma_test, ma_test_metrics, _, _ = evaluasi_moving_average(df, 0.80, 12)
        train_eval.to_excel(writer, sheet_name="Evaluasi_Training", index=False)
        test_eval.to_excel(writer, sheet_name="Evaluasi_Testing", index=False)
        ma_train.to_excel(writer, sheet_name="MA12_Training", index=False)
        ma_test.to_excel(writer, sheet_name="MA12_Testing", index=False)
        ringkasan = []
        for bagian, dm, mm in [("Training", train_metrics, ma_train_metrics), ("Testing", test_metrics, ma_test_metrics)]:
            for nama in ["MAE", "RMSE", "MAPE"]:
                ringkasan.append({"Periode": bagian, "Metrik": nama,
                                  "Dekomposisi Multiplikatif": dm[nama] if dm else np.nan,
                                  "Moving Average 12": mm[nama] if mm else np.nan})
        pd.DataFrame(ringkasan).to_excel(writer, sheet_name="Perbandingan_Metode", index=False)
    st.download_button(
        "📥 Download Excel Hasil Peramalan",
        data=output.getvalue(),
        file_name="hasil_peramalan_wisman_juanda.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    st.success("File Excel berisi dataset asli, preprocessing, seluruh komponen dekomposisi, seasonal index, dan forecast.")

