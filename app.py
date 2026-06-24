import streamlit as st
import pandas as pd
import xgboost as xgb
import numpy as np

# --- 1. SETUP KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Prediksi Risiko Kartu Kredit", layout="wide", page_icon="💳")

st.title("💳 Sistem Prediksi Gagal Bayar Kartu Kredit")
st.markdown("""
Aplikasi web ini menggunakan algoritma **Optimized XGBoost** untuk memprediksi probabilitas nasabah mengalami gagal bayar (*default*) atau lancar pada bulan berikutnya.
Silakan masukkan profil dan riwayat transaksi nasabah pada panel di bawah ini.
""")
st.divider()

# --- 2. FUNGSI CACHE UNTUK MELATIH MODEL (AGAR TIDAK TRAINING BERULANG) ---
@st.cache_resource
def load_and_train_model():
    # Membaca data
    df = pd.read_csv('dataset/UCI_Credit_Card.csv')
    if 'ID' in df.columns:
        df = df.drop('ID', axis=1)
        
    X = df.drop('default.payment.next.month', axis=1)
    y = df['default.payment.next.month']
    
    # Menghitung rasio untuk menangani Imbalanced Data
    jumlah_lancar = (y == 0).sum()
    jumlah_default = (y == 1).sum()
    rasio_bobot = jumlah_lancar / jumlah_default
    
    # Inisialisasi model terbaik dari hasil hyperparameter tuning kita
    model = xgb.XGBClassifier(
        max_depth=3,
        learning_rate=0.05,
        n_estimators=200,
        subsample=0.6,
        colsample_bytree=0.6,
        scale_pos_weight=rasio_bobot,
        random_state=42,
        eval_metric='logloss'
    )
    
    # Melatih model
    model.fit(X, y)
    return model, X.columns

# Memuat model saat aplikasi pertama kali dijalankan
with st.spinner('Memuat dan melatih model... Mohon tunggu sebentar.'):
    xgb_model, feature_names = load_and_train_model()

# --- 3. ANTARMUKA INPUT PENGGUNA (UI) ---
st.header("📝 Masukkan Data Nasabah")

# Membagi UI menjadi 3 tab agar 23 input tidak memenuhi layar
tab1, tab2, tab3 = st.tabs(["👤 Profil Demografis", "🕒 Riwayat Pembayaran (Status)", "💰 Tagihan & Nominal Bayar"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        limit_bal = st.number_input("Limit Kredit (LIMIT_BAL)", min_value=0, max_value=1000000, value=50000, step=10000)
        sex = st.selectbox("Jenis Kelamin (SEX)", options=[1, 2], format_func=lambda x: "Pria (1)" if x == 1 else "Wanita (2)")
        age = st.slider("Umur (AGE)", min_value=21, max_value=80, value=30)
    with col2:
        education = st.selectbox("Pendidikan (EDUCATION)", options=[1, 2, 3, 4], format_func=lambda x: ["Pascasarjana (1)", "Sarjana (2)", "SMA (3)", "Lainnya (4)"][x-1])
        marriage = st.selectbox("Status Pernikahan (MARRIAGE)", options=[1, 2, 3], format_func=lambda x: ["Menikah (1)", "Lajang (2)", "Lainnya (3)"][x-1])

with tab2:
    st.info("Keterangan Status: -1 = Tepat waktu, 1 = Telat 1 bulan, 2 = Telat 2 bulan, dst.")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    pay_0 = c1.number_input("Status Bln 1 (PAY_0)", -2, 8, 0)
    pay_2 = c2.number_input("Status Bln 2 (PAY_2)", -2, 8, 0)
    pay_3 = c3.number_input("Status Bln 3 (PAY_3)", -2, 8, 0)
    pay_4 = c4.number_input("Status Bln 4 (PAY_4)", -2, 8, 0)
    pay_5 = c5.number_input("Status Bln 5 (PAY_5)", -2, 8, 0)
    pay_6 = c6.number_input("Status Bln 6 (PAY_6)", -2, 8, 0)

with tab3:
    col_tagihan, col_bayar = st.columns(2)
    with col_tagihan:
        st.subheader("Nominal Tagihan (BILL_AMT)")
        bill_amt1 = st.number_input("Tagihan Bulan 1", value=5000)
        bill_amt2 = st.number_input("Tagihan Bulan 2", value=5000)
        bill_amt3 = st.number_input("Tagihan Bulan 3", value=5000)
        bill_amt4 = st.number_input("Tagihan Bulan 4", value=5000)
        bill_amt5 = st.number_input("Tagihan Bulan 5", value=5000)
        bill_amt6 = st.number_input("Tagihan Bulan 6", value=5000)
        
    with col_bayar:
        st.subheader("Nominal Pembayaran (PAY_AMT)")
        pay_amt1 = st.number_input("Pembayaran Bulan 1", value=1000)
        pay_amt2 = st.number_input("Pembayaran Bulan 2", value=1000)
        pay_amt3 = st.number_input("Pembayaran Bulan 3", value=1000)
        pay_amt4 = st.number_input("Pembayaran Bulan 4", value=1000)
        pay_amt5 = st.number_input("Pembayaran Bulan 5", value=1000)
        pay_amt6 = st.number_input("Pembayaran Bulan 6", value=1000)

st.divider()

# --- 4. LOGIKA PREDIKSI ---
# Tombol besar untuk mengeksekusi prediksi
if st.button("🚀 Prediksi Risiko Nasabah", type="primary", use_container_width=True):
    # Mengumpulkan semua input ke dalam satu baris DataFrame agar formatnya sesuai dengan data training
    input_data = pd.DataFrame([[
        limit_bal, sex, education, marriage, age, 
        pay_0, pay_2, pay_3, pay_4, pay_5, pay_6,
        bill_amt1, bill_amt2, bill_amt3, bill_amt4, bill_amt5, bill_amt6,
        pay_amt1, pay_amt2, pay_amt3, pay_amt4, pay_amt5, pay_amt6
    ]], columns=feature_names)
    
    # Melakukan prediksi probabilitas dan kelas akhir
    prediction = xgb_model.predict(input_data)[0]
    probability = xgb_model.predict_proba(input_data)[0]
    
    st.header("🎯 Hasil Prediksi")
    
    if prediction == 1:
        st.error(f"⚠️ **PERINGATAN TINGGI:** Nasabah ini diprediksi **GAGAL BAYAR (Default)**.")
        st.progress(float(probability[1]))
        st.write(f"Tingkat Keyakinan Model: **{probability[1] * 100:.2f}%**")
        st.warning("Rekomendasi: Perketat pemantauan kredit atau hubungi nasabah untuk restrukturisasi tagihan.")
    else:
        st.success(f"✅ **AMAN:** Nasabah ini diprediksi **LANCAR** bulan depan.")
        st.progress(float(probability[0]))
        st.write(f"Tingkat Keyakinan Model: **{probability[0] * 100:.2f}%**")
        st.info("Rekomendasi: Lanjutkan layanan seperti biasa.")