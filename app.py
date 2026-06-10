import streamlit as st
import pandas as pd
import joblib

# =========================================
# PAGE CONFIG
# =========================================
st.set_page_config(
    page_title="Air Emission Prediction",
    page_icon="🌊",
    layout="wide"
)

# =========================================
# CUSTOM CSS
# =========================================
st.markdown("""
<style>

/* ===================================== */
/* MAIN BACKGROUND */
/* ===================================== */

.stApp {

    background: linear-gradient(
        135deg,
        #021b33,
        #0f4c75,
        #3282b8,
        #0ea5e9
    );
}

/* ===================================== */
/* GLOBAL TEXT */
/* ===================================== */

html,
body,
p,
span,
label,
h1,
h2,
h3,
h4,
h5,
h6 {

    color: white !important;
}

/* ===================================== */
/* SIDEBAR */
/* ===================================== */

section[data-testid="stSidebar"] {

    background: linear-gradient(
        180deg,
        #001f3f,
        #003566
    );
}

/* TEXT SIDEBAR */

section[data-testid="stSidebar"] * {

    color: white !important;
}

/* SELECTBOX */

section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {

    color: black !important;
}

/* ===================================== */
/* STICKY HEADER */
/* ===================================== */

.sticky-header {

    position: sticky;

    top: 0;

    z-index: 999;

    padding: 30px;

    border-radius: 25px;

    background: rgba(255,255,255,0.08);

    backdrop-filter: blur(16px);

    border: 1px solid rgba(255,255,255,0.15);

    margin-bottom: 30px;
}

/* ===================================== */
/* INPUT CARD */
/* ===================================== */

.input-card {

    background: rgba(255,255,255,0.08);

    padding: 20px;

    border-radius: 20px;

    margin-bottom: 20px;

    backdrop-filter: blur(12px);
}

/* ===================================== */
/* NUMBER INPUT */
/* ===================================== */

.stNumberInput {

    background: rgba(255,255,255,0.03);

    border-radius: 15px;

    padding: 8px;
}

.stNumberInput label {

    color: white !important;

    font-weight: 600;
}

/* ===================================== */
/* RADIO */
/* ===================================== */

.stRadio label {

    color: white !important;

    font-weight: 600;
}

/* ===================================== */
/* BUTTON */
/* ===================================== */

.stButton>button {

    width: 100%;

    height: 55px;

    border-radius: 16px;

    border: none;

    background: linear-gradient(
        90deg,
        #38bdf8,
        #0ea5e9,
        #0284c7
    );

    color: white !important;

    font-size: 18px;

    font-weight: bold;

    transition: 0.3s;
}

.stButton>button:hover {

    transform: scale(1.03);

    background: linear-gradient(
        90deg,
        #7dd3fc,
        #38bdf8,
        #0ea5e9
    );
}

/* ===================================== */
/* RESULT CARD */
/* ===================================== */

.result-box {

    padding: 35px;

    border-radius: 25px;

    text-align: center;

    font-size: 36px;

    font-weight: bold;

    margin-top: 20px;

    color: white;

    backdrop-filter: blur(12px);
}

.low {

    background: rgba(34,197,94,0.18);

    border: 2px solid #4ade80;
}

.medium {

    background: rgba(250,204,21,0.18);

    border: 2px solid #facc15;
}

.high {

    background: rgba(239,68,68,0.18);

    border: 2px solid #ef4444;
}

/* ===================================== */
/* FILE UPLOADER */
/* ===================================== */

[data-testid="stFileUploader"] {

    background: rgba(255,255,255,0.08);

    padding: 20px;

    border-radius: 18px;
}

/* DROPZONE */

[data-testid="stFileUploaderDropzone"] {

    background: rgba(255,255,255,0.08);

    border: 2px dashed rgba(255,255,255,0.4);

    border-radius: 18px;
}

/* UPLOAD TEXT */

[data-testid="stFileUploaderDropzone"] * {

    color: white !important;

    fill: white !important;
}

/* FILE NAME */

[data-testid="stFileUploaderFileName"] {

    color: white !important;

    font-weight: 700 !important;
}

/* DRAG TEXT */

[data-testid="stFileUploaderDropzoneInstructions"] span {

    color: white !important;

    font-size: 16px !important;

    font-weight: 600 !important;
}

/* BROWSE BUTTON */

[data-testid="stBaseButton-secondary"] {

    background: #0284c7 !important;

    color: white !important;

    border-radius: 12px !important;

    border: none !important;
}

/* ===================================== */
/* DATAFRAME */
/* ===================================== */

[data-testid="stDataFrame"] {

    border-radius: 18px;

    overflow: hidden;
}

/* ===================================== */
/* BLOCK */
/* ===================================== */

.block-container {

    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# STICKY HEADER
# =========================================
st.markdown("""
<div class="sticky-header">

<h1 style="
    color:white;
    font-size:42px;
    margin-bottom:5px;
">
🌊 Air Emission Prediction System
</h1>

<p style="
    color:#dbeafe;
    font-size:18px;
">
🤖 Smart Air Quality Monitoring using Machine Learning
</p>

</div>
""", unsafe_allow_html=True)

# =========================================
# SIDEBAR
# =========================================
st.sidebar.title("🤖 Machine Learning")

model_option = st.sidebar.selectbox(
    "📌 Pilih Model",
    [
        "Decision Tree",
        "KNN",
        "SVM"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success(
    f"""
✅ Model Aktif:

### {model_option}
"""
)

# =========================================
# LOAD MODEL
# =========================================
if model_option == "Decision Tree":

    model = joblib.load(
        "modelJb_DS-HPO.joblib"
    )

elif model_option == "KNN":

    model = joblib.load(
        "modelJb_KNN-HPO (2).joblib"
    )

else:

    model = joblib.load(
        "modelJb_SVM-HPO_UAV-3.joblib"
    )

# =========================================
# LOAD SCALER
# =========================================
scaler = joblib.load(
    "scaler-2.joblib"
)

# =========================================
# FITUR MODEL
# =========================================
fitur_model = [
    'altitude_m',
    'CO2_ppm',
    'PM2.5',
    'NOx_ppb',
    'SO2_ppb',
    'O3_ppb',
    'temperature_C',
    'humidity_%',
    'wind_speed_mps',
    'rainfall_mm'
]

# =========================================
# LABEL MAP
# =========================================
label_map = {
    0: "High",
    1: "Medium",
    2: "Low"
}

# =========================================
# MODE
# =========================================
mode = st.radio(
    "🛠️ Pilih Mode Prediksi",
    [
        "Input Manual",
        "Upload Dataset CSV"
    ]
)

# =========================================
# INPUT MANUAL
# =========================================
if mode == "Input Manual":

    st.markdown("## 🧪 Input Data Sensor")

    col1, col2 = st.columns(2)

    with col1:

        altitude_m = st.number_input("🏔️ Altitude (m)", value=None)
        CO2_ppm = st.number_input("🌫️ CO2 ppm", value=None)
        PM25 = st.number_input("💨 PM2.5", value=None)
        NOx_ppb = st.number_input("🧪 NOx ppb", value=None)
        SO2_ppb = st.number_input("☣️ SO2 ppb", value=None)

    with col2:

        O3_ppb = st.number_input("☁️ O3 ppb", value=None)
        temperature_C = st.number_input("🌡️ Temperature (C)", value=None)
        humidity = st.number_input("💧 Humidity (%)", value=None)
        wind_speed = st.number_input("🌬️ Wind Speed (m/s)", value=None)
        rainfall = st.number_input("🌧️ Rainfall (mm)", value=None)

    # =====================================
    # BUTTON
    # =====================================
    if st.button("🚀 Prediksi Sekarang"):

        data = pd.DataFrame({
            'altitude_m': [altitude_m],
            'CO2_ppm': [CO2_ppm],
            'PM2.5': [PM25],
            'NOx_ppb': [NOx_ppb],
            'SO2_ppb': [SO2_ppb],
            'O3_ppb': [O3_ppb],
            'temperature_C': [temperature_C],
            'humidity_%': [humidity],
            'wind_speed_mps': [wind_speed],
            'rainfall_mm': [rainfall]
        })

        if model_option in ["KNN", "SVM"]:

            data_scaled = scaler.transform(data)

            hasil = model.predict(data_scaled)

        else:

            hasil = model.predict(data)

        kategori = label_map[int(hasil[0])]

        st.markdown("---")

        st.markdown("## 📊 Prediction Result")

        if kategori == "Low":

            st.markdown("""
            <div class="result-box low">
            🟢 LOW EMISSION
            </div>
            """, unsafe_allow_html=True)

        elif kategori == "Medium":

            st.markdown("""
            <div class="result-box medium">
            🟡 MEDIUM EMISSION
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-box high">
            🔴 HIGH EMISSION
            </div>
            """, unsafe_allow_html=True)

# =========================================
# UPLOAD DATASET
# =========================================
else:

    st.markdown("## 📂 Upload Dataset CSV")

    uploaded_file = st.file_uploader(
        "📁 Drag & Drop file CSV di sini",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python"
        )

        st.success("✅ Dataset berhasil diupload")

        st.subheader("📄 Preview Dataset")

        st.dataframe(df.head())

        df_model = df[fitur_model]

        if st.button("🚀 Prediksi Dataset"):

            if model_option in ["KNN", "SVM"]:

                df_scaled = scaler.transform(df_model)

                hasil = model.predict(df_scaled)

            else:

                hasil = model.predict(df_model)

            hasil_label = []

            for x in hasil:

                if int(x) == 0:

                    hasil_label.append("High")

                elif int(x) == 1:

                    hasil_label.append("Medium")

                else:

                    hasil_label.append("Low")

            df["Hasil_Prediksi"] = hasil_label

            st.subheader("📊 Hasil Prediksi Dataset")

            st.dataframe(
                df[["Hasil_Prediksi"]]
            )

            csv = df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="⬇️ Download Hasil Prediksi",
                data=csv,
                file_name="hasil_prediksi.csv",
                mime="text/csv"
            )