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
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        raw.to_excel(writer, sheet_name="Dataset_Asli", index=False)
        df.to_excel(writer, sheet_name="Perhitungan_Lengkap", index=False)
        seasonal_table.to_excel(writer, sheet_name="Seasonal_Index", index=False)
        forecast.to_excel(writer, sheet_name="Forecast_12_Bulan", index=False)
    st.download_button(
        "📥 Download Excel Hasil Peramalan",
        data=output.getvalue(),
        file_name="hasil_peramalan_wisman_juanda.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    st.success("File Excel berisi dataset asli, preprocessing, seluruh komponen dekomposisi, seasonal index, dan forecast.")
