import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# =========================================
# PAGE CONFIG
# =========================================
st.set_page_config(
    page_title="Air Emission Prediction",
    page_icon="🌊",
    layout="wide"
)

# =========================================
# INITIALIZE SESSION STATE FOR HISTORY
# =========================================
if "history_log" not in st.session_state:
    st.session_state.history_log = []

# =========================================
# CUSTOM CSS
# =========================================
st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #021b33, #0f4c75, #3282b8, #0ea5e9);
}

/* GLOBAL TEXT UNTUK ELEMEN UTAMA DENGAN BACKGROUND GELAP */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp p, .stApp label, .stApp span {
    color: white;
}

/* PERBAIKAN WARNA TEKS UNTUK TOOLTIP & POPOVER AGAR TETAP HITAM/GELAP (BISA DIBACA) */
div[data-testid="stTooltipHoverTarget"] * {
    color: white !important;
}
div[data-baseweb="tooltip"] * {
    color: #1e293b !important;
}
div[data-testid="stPopoverBody"] * {
    color: #1e293b !important;
}
div[data-testid="stPopoverBody"] h1, 
div[data-testid="stPopoverBody"] h2, 
div[data-testid="stPopoverBody"] h3, 
div[data-testid="stPopoverBody"] h4, 
div[data-testid="stPopoverBody"] p, 
div[data-testid="stPopoverBody"] li {
    color: #1e293b !important;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #001f3f, #003566);
}
section[data-testid="stSidebar"] * {
    color: white !important;
}
section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
    color: black !important;
}

/* STICKY HEADER */
.sticky-header {
    position: sticky;
    top: 0;
    z-index: 999;
    padding: 30px;
    border-radius: 25px;
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.15);
    margin-bottom: 15px;
}

/* DASHBOARD HERO & CARDS */
.hero-section {
    background: rgba(255, 255, 255, 0.05);
    padding: 30px;
    border-radius: 20px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    margin-bottom: 25px;
}
.feature-card {
    background: rgba(255, 255, 255, 0.06);
    padding: 25px;
    border-radius: 18px;
    border-left: 5px solid #38bdf8;
    height: 100%;
    margin-bottom: 15px;
}

/* INPUT CARD & NUMBER INPUT */
.input-card {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 20px;
    margin-bottom: 20px;
    backdrop-filter: blur(12px);
}
.stNumberInput {
    background: rgba(255,255,255,0.03);
    border-radius: 15px;
    padding: 8px;
}
.stNumberInput label {
    color: white !important;
    font-weight: 600;
}

/* TABS / MENU */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background-color: rgba(255, 255, 255, 0.05);
    padding: 8px;
    border-radius: 16px;
}
.stTabs [data-baseweb="tab"] {
    height: 50px;
    white-space: pre-wrap;
    background-color: transparent;
    border-radius: 12px;
    color: white !important;
    font-weight: 600;
    padding: 0px 20px;
    transition: 0.3s;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(255, 255, 255, 0.1);
}
.stTabs [aria-selected="true"] {
    background-color: #0ea5e9 !important;
    color: white !important;
    box-shadow: 0 4px 12px rgba(14, 165, 233, 0.4);
}

/* BUTTONS */
.stButton>button {
    width: 100%;
    height: 55px;
    border-radius: 16px;
    border: none;
    background: linear-gradient(90deg, #38bdf8, #0ea5e9, #0284c7);
    color: white !important;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}
.stButton>button:hover {
    transform: scale(1.03);
    background: linear-gradient(90deg, #7dd3fc, #38bdf8, #0ea5e9);
}
div[data-testid="stColumn"]:last-child .stButton>button {
    height: 45px !important;
    background: rgba(255, 255, 255, 0.1) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    font-size: 15px !important;
    border-radius: 12px !important;
}
div[data-testid="stColumn"]:last-child .stButton>button:hover {
    background: rgba(255, 255, 255, 0.2) !important;
    border-color: #38bdf8 !important;
}

/* RESULT BOX */
.result-box {
    padding: 35px;
    border-radius: 25px;
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    margin-top: 20px;
    color: white !important;
    backdrop-filter: blur(12px);
}
.low { background: rgba(34,197,94,0.18); border: 2px solid #4ade80; }
.medium { background: rgba(250,204,21,0.18); border: 2px solid #facc15; }
.high { background: rgba(239,68,68,0.18); border: 2px solid #ef4444; }

/* FILE UPLOADER & DATAFRAME */
[data-testid="stFileUploader"] { background: rgba(255,255,255,0.08); padding: 20px; border-radius: 18px; }
[data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,0.08); border: 2px dashed rgba(255,255,255,0.4); border-radius: 18px; }
[data-testid="stFileUploaderDropzone"] * { color: white !important; fill: white !important; }
[data-testid="stDataFrame"] { border-radius: 18px; overflow: hidden; }
.block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# =========================================
# STICKY HEADER
# =========================================
st.markdown("""
<div class="sticky-header">
<h1 style="color:white; font-size:42px; margin-bottom:5px;">
🌊 Air Emission Prediction System
</h1>
<p style="color:#dbeafe; font-size:18px;">
🤖 Smart Air Quality Monitoring using Machine Learning
</p>
</div>
""", unsafe_allow_html=True)

# =========================================
# ACTION BAR (RIWAYAT DI POJOK KANAN ATAS)
# =========================================
col_space, col_btn = st.columns([5, 1])
with col_btn:
    show_history = st.button("📜 Lihat Riwayat", key="toggle_history")

if show_history:
    st.markdown("### 📜 Riwayat Prediksi Terakhir")
    if len(st.session_state.history_log) == 0:
        st.info("Belum ada riwayat prediksi saat ini.")
    else:
        history_df = pd.DataFrame(st.session_state.history_log)
        st.dataframe(history_df.iloc[::-1], use_container_width=True)
        if st.button("🗑️ Bersihkan Riwayat", key="clear_hist"):
            st.session_state.history_log = []
            st.rerun()
    st.markdown("---")

# =========================================
# SIDEBAR
# =========================================
st.sidebar.title("🤖 Machine Learning")
model_option = st.sidebar.selectbox("📌 Pilih Model", ["Decision Tree", "KNN", "SVM"])
st.sidebar.markdown("---")
st.sidebar.success(f"✅ Model Aktif:\n### {model_option}")

# =========================================
# LOAD MODEL & SCALER
# =========================================
if model_option == "Decision Tree":
    model = joblib.load("modelJb_DS-HPO.joblib")
elif model_option == "KNN":
    model = joblib.load("modelJb_KNN-HPO (2).joblib")
else:
    model = joblib.load("modelJb_SVM-HPO_UAV-3.joblib")

scaler = joblib.load("scaler-2.joblib")

# =========================================
# STRUKTUR FITUR DATASET LENGKAP
# =========================================
all_columns_csv = [
    'timestamp', 'latitude', 'longitude', 'altitude_m', 'CO2_ppm', 'PM2.5', 
    'NOx_ppb', 'SO2_ppb', 'O3_ppb', 'temperature_C', 'humidity_%', 'wind_speed_mps', 'rainfall_mm'
]

fitur_training = [
    'altitude_m', 'CO2_ppm', 'PM2.5', 'NOx_ppb', 'SO2_ppb',
    'O3_ppb', 'temperature_C', 'humidity_%', 'wind_speed_mps', 'rainfall_mm'
]

label_map = {0: "High", 1: "Low", 2: "Medium"}

# =========================================
# NAVIGATION MENU (3 TABS)
# =========================================
tab_dash, tab_manual, tab_csv = st.tabs([
    "🏠 Dashboard & Informasi",
    "🛠️ Input Manual", 
    "📂 Upload Dataset CSV"
])

# MENU 1: DASHBOARD & INFORMASI (DIKEMBALIKAN UTUH)
with tab_dash:
    st.markdown("""
    <div class="hero-section">
        <h2 style='margin-top:0;'>✨ Selamat Datang di Intelligent Air Quality Platform</h2>
        <p style='font-size: 16px; line-height: 1.6; color: #e0f2fe;'>
            Sistem cerdas berbasis <b>Machine Learning</b> yang dirancang khusus untuk memproyeksikan, memantau, 
            dan mengklasifikasikan tingkat emisi udara serta polusi lingkungan secara akurat. Dengan memanfaatkan integrasi data sensor 
            multisensoral, platform ini mampu memberikan kalkulasi instan untuk menentukan status kualitas udara di wilayah Anda.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Apa yang Diprediksi Sistem ini?")
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="feature-card">
            <h4>🌫️ Klasifikasi Tingkat Polusi</h4>
            <p style='color: #cbd5e1; font-size: 14px;'>
                Menganalisis kadar gas rumah kaca dan partikel berbahaya (<b style='color:#38bdf8;'>CO2, PM2.5, NOx, SO2, O3</b>) untuk mengelompokkan risiko lingkungan ke dalam 3 kategori utama: <b>Low, Medium, atau High Emission</b>.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    with c2:
        st.markdown("""
        <div class="feature-card">
            <h4>🌍 Korelasi Parameter Iklim</h4>
            <p style='color: #cbd5e1; font-size: 14px;'>
                Memperhitungkan faktor meteorologi makro seperti <b style='color:#38bdf8;'>suhu atmosfer, kelembapan udara, kecepatan angin, curah hujan</b>, serta pengaruh ketinggian (<b style='color:#38bdf8;'>altitude</b>) terhadap densitas polutan.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    with c3:
        st.markdown("""
        <div class="feature-card">
            <h4>⚡ Fleksibilitas Analisis</h4>
            <p style='color: #cbd5e1; font-size: 14px;'>
                Menyediakan dua jalur integrasi data: pengujian instan via <b>Input Manual Sensor</b> untuk kebutuhan inspeksi cepat, atau optimasi batch via <b>Upload File CSV</b> untuk analisis data skala besar.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧭 Cara Menggunakan Platform")
    step_col1, step_col2 = st.columns(2)
    with step_col1:
        st.info("""
        **Langkah 1: Tentukan Model AI**
        Pilih arsitektur model terbaik yang ingin digunakan melalui panel sebelah kiri (**Decision Tree, KNN, atau SVM**).
        """)
    with step_col2:
        st.info("""
        **Langkah 2: Pilih Mode Operasi**
        Gunakan Tab **Input Manual** untuk memeriksa satu titik lokasi, atau beralih ke Tab **Upload Dataset CSV** untuk memproses riwayat sensor masal.
        """)

# MENU 2: INPUT MANUAL
with tab_manual:
    st.markdown("## 🧪 Input Data Sensor Manual")
    st.caption("Arahkan kursor atau klik tanda tanya (❔) di sebelah kanan label untuk melihat penjelasan parameter.")
    
    col1, col2 = st.columns(2)
    with col1:
        altitude_m = st.number_input(
            "🏔️ Altitude (m)", value=None, key="manual_alt",
            help="Ketinggian posisi terbang drone (UAV) dari permukaan laut saat mengukur sampel udara."
        )
        CO2_ppm = st.number_input(
            "🌫️ CO2 ppm", value=None, key="manual_co2",
            help="Kadar Karbon Dioksida dalam satuan part-per-million. Gas rumah kaca utama pemicu pemanasan global."
        )
        PM25 = st.number_input(
            "💨 PM2.5", value=None, key="manual_pm25",
            help="Konsentrasi partikel udara halus berukuran kurang dari 2.5 mikrometer. Sangat berbahaya bagi pernapasan jika tinggi."
        )
        NOx_ppb = st.number_input(
            "🧪 NOx ppb", value=None, key="manual_nox",
            help="Kadar Nitrogen Oksida (satuan part-per-billion), biasanya berasal dari gas buang emisi kendaraan dan industri."
        )
        SO2_ppb = st.number_input(
            "☣️ SO2 ppb", value=None, key="manual_so2",
            help="Kadar Sulfur Dioksida (satuan part-per-billion). Gas berbau tajam hasil pembakaran komoditas fosil/batu bara."
        )
        
    with col2:
        O3_ppb = st.number_input(
            "☁️ O3 ppb", value=None, key="manual_o3",
            help="Kadar Ozon permukaan (satuan part-per-billion). Polutan sekunder beracun jika berada dekat dengan permukaan tanah."
        )
        temperature_C = st.number_input(
            "🌡️ Temperature (C)", value=None, key="manual_temp",
            help="Kondisi suhu termal lingkungan sekitar lokasi pengukuran dalam satuan Celsius."
        )
        humidity = st.number_input(
            "💧 Humidity (%)", value=None, key="manual_hum",
            help="Tingkat kelembapan udara relatif, menunjukkan persentase kandungan uap air di atmosfer sekitar."
        )
        wind_speed = st.number_input(
            "🌬️ Wind Speed (m/s)", value=None, key="manual_wind",
            help="Kecepatan pergerakan angin dalam meter per detik. Berdampak pada pola penyebaran polutan udara."
        )
        rainfall = st.number_input(
            "🌧️ Rainfall (mm)", value=None, key="manual_rain",
            help="Curah hujan lokal dalam milimeter. Hujan intensitas tinggi dapat membantu melarutkan sebagian polutan di udara."
        )

    if st.button("🚀 Prediksi Sekarang", key="btn_manual"):
        data = pd.DataFrame({
            'altitude_m': [altitude_m], 'CO2_ppm': [CO2_ppm], 'PM2.5': [PM25], 'NOx_ppb': [NOx_ppb], 'SO2_ppb': [SO2_ppb],
            'O3_ppb': [O3_ppb], 'temperature_C': [temperature_C], 'humidity_%': [humidity], 'wind_speed_mps': [wind_speed], 'rainfall_mm': [rainfall]
        })

        if model_option in ["KNN", "SVM"]:
            data_scaled = scaler.transform(data)
            hasil = model.predict(data_scaled)
        else:
            hasil = model.predict(data)

        kategori = label_map[int(hasil[0])]

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.history_log.append({
            "Waktu": now, "Mode": "Input Manual", "Model": model_option, "Hasil Prediksi": kategori
        })

        st.markdown("---")
        st.markdown("## 📊 Hasil Analisis Prediksi")
        res_col1, res_col2 = st.columns([2, 1])
        with res_col1:
            st.markdown("#### 📋 Nilai Sensor Diinput:")
            st.dataframe(data, use_container_width=True, hide_index=True)
        with res_col2:
            st.markdown("#### 🎯 Status `emission_level`:")
            if kategori == "Low":
                st.markdown('<div class="result-box low">🟢 LOW EMISSION</div>', unsafe_allow_html=True)
            elif kategori == "Medium":
                st.markdown('<div class="result-box medium">🟡 MEDIUM EMISSION</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-box high">🔴 HIGH EMISSION</div>', unsafe_allow_html=True)

# MENU 3: UPLOAD DATASET
with tab_csv:
    st.markdown("## 📂 Upload Dataset CSV")
    
    with st.popover("📖 Klik untuk melihat Panduan Keterangan Kolom CSV"):
        st.markdown("""
        ### 📄 Struktur Format Kolom Dataset
        Pastikan file CSV yang Anda unggah memuat nama kolom berikut (huruf besar & kecil berpengaruh):
        * **timestamp**: Waktu pengambilan data sensor oleh sistem.
        * **latitude & longitude**: Titik koordinat garis lintang dan bujur lokasi pengukuran.
        * **altitude_m**: Ketinggian terbang UAV drone dalam satuan meter (m).
        * **CO2_ppm**: Kadar karbon dioksida (part-per-million).
        * **PM2.5**: Konsentrasi partikel debu halus mikro di udara.
        * **NOx_ppb**: Kadar nitrogen oksida (part-per-billion).
        * **SO2_ppb**: Kadar sulfur dioksida (part-per-billion).
        * **O3_ppb**: Kadar ozon permukaan tanah (part-per-billion).
        * **temperature_C**: Suhu udara aktual (°C).
        * **humidity_%**: Tingkat kelembapan relatif udara (%).
        * **wind_speed_mps**: Kecepatan embusan angin (m/s).
        * **rainfall_mm**: Intensitas curah hujan (mm).
        """)

    uploaded_file = st.file_uploader("📁 Drag & Drop file CSV di sini", type=["csv"], key="uploader_csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, sep=None, engine="python")
        
        st.success("✅ Dataset berhasil diupload")
        st.subheader("📄 Preview Dataset")
        st.dataframe(df.head())

        if st.button("🚀 Prediksi Dataset", key="btn_csv"):
            df_model = df.copy()
            
            for col in all_columns_csv:
                if col not in df_model.columns:
                    df_model[col] = 0
            
            df_predict = df_model[fitur_training].apply(pd.to_numeric, errors='coerce').fillna(0)

            if model_option in ["KNN", "SVM"]:
                df_scaled = scaler.transform(df_predict)
                hasil = model.predict(df_scaled)
            else:
                hasil = model.predict(df_predict)

            hasil_label = []
            for x in hasil:
                if int(x) == 0:
                    hasil_label.append("High")
                elif int(x) == 1:
                    hasil_label.append("Low")
                else:
                    hasil_label.append("Medium")

            df["emission_level"] = hasil_label

            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.history_log.append({
                "Waktu": now, "Mode": "Upload CSV", "Model": model_option, "Hasil Prediksi": f"Sukses Memproses {len(df)} baris data"
            })

            st.markdown("---")
            st.subheader("📊 Hasil Prediksi Dataset")
            
            csv_col1, csv_col2 = st.columns([3, 1])
            with csv_col1:
                st.markdown("#### 📋 Data Fitur Lengkap (Metadata + Sensor):")
                st.dataframe(df[all_columns_csv], use_container_width=True)
            with csv_col2:
                st.markdown("#### 🎯 Hasil Prediksi (`emission_level`):")
                st.dataframe(df[["emission_level"]], use_container_width=True)

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Hasil Prediksi Lengkap (.CSV)",
                data=csv,
                file_name="hasil_prediksi_emisi.csv",
                mime="text/csv",
                key="btn_download"
            )