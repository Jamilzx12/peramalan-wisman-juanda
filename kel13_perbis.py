
    freq="MS"
)
forecast_df = pd.DataFrame({"Tanggal": tanggal_forecast})
forecast_df["Bulan_Angka"] = forecast_df["Tanggal"].dt.month
forecast_df["Bulan"] = forecast_df["Bulan_Angka"].map(BULAN)
forecast_df["X"] = np.arange(len(df), len(df) + 12)
forecast_df["Trend"] = a + b * forecast_df["X"]
forecast_df["Seasonal"] = forecast_df["Bulan_Angka"].map(peta_SI)
forecast_df["Cycle"] = 1.0
forecast_df["Irregular"] = 1.0
forecast_df["Forecast"] = (
    forecast_df["Trend"] * forecast_df["Seasonal"] *
    forecast_df["Cycle"] * forecast_df["Irregular"]
).round().astype(int)

# Evaluasi seperti notebook.
data_evaluasi = df.dropna(
    subset=["Y_Model", "CMA", "Seasonal", "Trend"]
).copy()
data_evaluasi = data_evaluasi[data_evaluasi["Jumlah Wisatawan"] > 0]
data_evaluasi["Fitted"] = (
    data_evaluasi["Trend"] * data_evaluasi["Seasonal"] * data_evaluasi["Cycle"]
)
aktual = data_evaluasi["Jumlah Wisatawan"]
prediksi = data_evaluasi["Fitted"]
if len(data_evaluasi):
    mae = mean_absolute_error(aktual, prediksi)
    rmse = np.sqrt(mean_squared_error(aktual, prediksi))
    mape = np.mean(np.abs((aktual - prediksi) / aktual)) * 100
else:
    mae = rmse = mape = np.nan

# -------------------- KOMPONEN GRAFIK --------------------
def grafik_garis(x, y, nama, judul, label_y):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=nama, line=dict(width=2.5)))
    fig.update_layout(
        title=judul, xaxis_title="Periode", yaxis_title=label_y,
        hovermode="x unified", template="plotly_white",
        margin=dict(l=10, r=10, t=60, b=10)
    )
    return fig

def tampilkan_tabel(data, tinggi=420):
    st.dataframe(data, use_container_width=True, hide_index=True, height=tinggi)

# -------------------- HALAMAN NAVIGASI --------------------
if menu == "🏠 Dashboard":
    st.markdown("""
    <div class="hero">
      <h1>Dashboard Peramalan Wisatawan Mancanegara</h1>
      <p>Bandara Internasional Juanda • Metode Dekomposisi Multiplikatif</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### Ringkasan Data")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Observasi", f"{len(df):,}")
    k2.metric("Periode Awal", df["Tanggal"].min().strftime("%b %Y"))
    k3.metric("Periode Akhir", df["Tanggal"].max().strftime("%b %Y"))
    k4.metric("Data Bernilai Nol", f"{int((df['Jumlah Wisatawan'] == 0).sum())}")
    st.plotly_chart(
        grafik_garis(df["Tanggal"], df["Jumlah Wisatawan"],
                     "Wisatawan aktual", "Perkembangan Wisatawan Mancanegara Juanda",
                     "Jumlah wisatawan"),
        use_container_width=True
    )
    st.markdown("### Ringkasan Hasil Peramalan")
    r1, r2, r3 = st.columns(3)
    r1.metric("MAE", f"{mae:,.2f}" if pd.notna(mae) else "—")
    r2.metric("RMSE", f"{rmse:,.2f}" if pd.notna(rmse) else "—")
    r3.metric("MAPE", f"{mape:,.2f}%" if pd.notna(mape) else "—")
    st.info("Gunakan menu navigasi di sebelah kiri untuk membuka dataset, setiap tahapan dekomposisi, grafik, forecast, evaluasi, dan hasil unduhan.")

elif menu == "📁 Dataset":
    st.title("📁 Dataset Wisatawan Mancanegara")
    st.write("Data sumber yang digunakan dalam analisis.")
    st.metric("Jumlah baris", f"{len(raw):,}")
    tampilkan_tabel(raw)
    st.markdown("#### Informasi kolom")
    st.write({"Nama kolom": raw.columns.tolist(), "Jumlah kolom": len(raw.columns)})

elif menu == "🧹 Preprocessing":
    st.title("🧹 Preprocessing Data")
    st.markdown("### Pemetaan Bulan dan Pembentukan Tanggal")
    tampilkan_tabel(df[["Pintu Masuk", "Bulan", "Bulan_Angka", "Tahun", "Tanggal", "Jumlah Wisatawan", "Y_Model"]])
    st.markdown("### Pemeriksaan Kualitas Data")
    kualitas = pd.DataFrame({
        "Pemeriksaan": ["Jumlah data kosong pada sumber", "Tanggal duplikat", "Nilai wisatawan nol", "Nilai wisatawan negatif", "Jumlah periode bulanan"],
        "Hasil": [
            int(raw[["Pintu Masuk","Bulan","Tahun","Jumlah Wisatawan"]].isna().sum().sum()),
            int(df["Tanggal"].duplicated().sum()),
            int((df["Jumlah Wisatawan"] == 0).sum()),
            int((df["Jumlah Wisatawan"] < 0).sum()),
            len(df)
        ]
    })
    tampilkan_tabel(kualitas, tinggi=260)
    st.caption("Nilai nol diubah menjadi NaN hanya pada kolom Y_Model, kemudian diinterpolasi linear. Data aktual asli tidak diubah.")

elif menu == "📉 Moving Average":
    st.title("📉 Moving Average 12 Bulan")
    st.write("Menghitung rata-rata bergerak dengan jendela 12 bulan.")
    tampilkan_tabel(df[["Tanggal", "Jumlah Wisatawan", "Y_Model", "MA_12"]])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["Y_Model"], name="Data model", opacity=.55))
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["MA_12"], name="Moving Average 12", line=dict(width=3)))
    fig.update_layout(title="Grafik Moving Average 12 Bulan", xaxis_title="Periode",
                      yaxis_title="Jumlah wisatawan", template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

elif menu == "📊 Centered Moving Average":
    st.title("📊 Centered Moving Average (CMA)")
    st.write("CMA diperoleh dari rata-rata dua MA 12 bulan yang berurutan dan dipusatkan.")
    tampilkan_tabel(df[["Tanggal", "Y_Model", "MA_12", "CMA"]])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["Y_Model"], name="Data model", opacity=.4))
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["CMA"], name="CMA", line=dict(width=3)))
    fig.update_layout(title="Grafik Centered Moving Average", xaxis_title="Periode",
                      yaxis_title="Jumlah wisatawan", template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.metric("Jumlah CMA tersedia", f"{int(df['CMA'].notna().sum())}")

elif menu == "📈 Trend":
    st.title("📈 Komponen Trend")
    st.write("Trend dihitung menggunakan regresi linear terhadap nilai CMA.")
    st.markdown(f"**Persamaan Trend:** `T = {a:.4f} + ({b:.4f} × X)`")
    tampilkan_tabel(df[["Tanggal", "X", "CMA", "Trend"]])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["CMA"], name="CMA", opacity=.6))
    fig.add_trace(go.Scatter(x=df["Tanggal"], y=df["Trend"], name="Trend", line=dict(width=3)))
    fig.update_layout(title="Grafik Trend", xaxis_title="Periode",
                      yaxis_title="Jumlah wisatawan", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

elif menu == "🔄 Cycle":
    st.title("🔄 Cycle Factor")
    st.write("Cycle dihitung dengan membagi CMA terhadap Trend (C = CMA / Trend).")
    tampilkan_tabel(df[["Tanggal", "CMA", "Trend", "Cycle"]])
    fig = grafik_garis(df["Tanggal"], df["Cycle"], "Cycle", "Grafik Cycle Factor", "Nilai Cycle")
    fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="C = 1")
    st.plotly_chart(fig, use_container_width=True)
    st.write(df["Cycle"].describe())

elif menu == "🗓️ Seasonal Index":
    st.title("🗓️ Seasonal Index")
    st.write("Seasonal Index dihitung dari rata-rata rasio setiap bulan dan dinormalisasi agar jumlah indeks sama dengan 12.")
    tampilkan_tabel(tabel_SI[["Bulan", "Seasonal_Index"]], tinggi=400)
    fig = go.Figure(go.Bar(x=tabel_SI["Bulan"], y=tabel_SI["Seasonal_Index"], name="Seasonal Index"))
    fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="Indeks normal = 1")
    fig.update_layout(title="Grafik Seasonal Index per Bulan", xaxis_title="Bulan",
                      yaxis_title="Seasonal Index", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.metric("Jumlah Seasonal Index", f"{tabel_SI['Seasonal_Index'].sum():.4f}")

elif menu == "〰️ Irregular":
    st.title("〰️ Komponen Irregular")
    st.write("Irregular dihitung dengan rumus I = (Y / CMA) / Seasonal.")
    tampilkan_tabel(df[["Tanggal", "Y_Model", "CMA", "Seasonal", "Irregular"]])
    fig = grafik_garis(df["Tanggal"], df["Irregular"], "Irregular", "Grafik Komponen Irregular", "Nilai Irregular")
    fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="I = 1")
