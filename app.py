
import streamlit as st
import numpy as np
import tensorflow as tf
import os
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Konfigurasi halaman
st.set_page_config(
    page_title="Rock Paper Scissors Classifier",
    page_icon="✊",
    layout="wide"
)

# CSS untuk mempercantik tampilan
st.markdown("""
<style>
    .stApp {
        background-color: #f5f8fc;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .header {
        background: linear-gradient(135deg, #2563eb, #60a5fa);
        padding: 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 30px;
    }

    .header h1 {
        color: white;
        font-size: 36px;
        margin-bottom: 10px;
    }

    .header p {
        color: #eff6ff;
        font-size: 16px;
        margin-bottom: 0;
    }

    .section-title {
        color: #1e293b;
        font-size: 23px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    .result-card {
        background-color: white;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #e2e8f0;
        margin-top: 15px;
        margin-bottom: 20px;
    }

    .prediction-label {
        color: #64748b;
        font-size: 14px;
        margin-bottom: 5px;
    }

    .prediction-value {
        color: #2563eb;
        font-size: 32px;
        font-weight: bold;
    }

    .stButton > button {
        background-color: #2563eb;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 12px;
        font-weight: 600;
        width: 100%;
    }

    .stButton > button:hover {
        background-color: #1d4ed8;
        color: white;
    }

    h2, h3 {
        color: #1e293b;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# Header aplikasi
st.markdown("""
<div class="header">
    <h1>✊ Rock Paper Scissors Classifier</h1>
    <p>
        Aplikasi klasifikasi gambar tangan menggunakan
        Deep Learning dengan model MobileNetV2.
    </p>
</div>
""", unsafe_allow_html=True)


# Memuat model
@st.cache_resource
def load_prediction_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(
        base_dir,
        "models",
        "mobilenetv2_tuning_best.keras"
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


model = load_prediction_model()

# Nama kelas sesuai urutan generator training
class_names = ["paper", "rock", "scissors"]


# Bagian upload dan preview
left_col, right_col = st.columns(2, gap="large")

with left_col:
    st.markdown(
        '<p class="section-title">📤 Upload Gambar</p>',
        unsafe_allow_html=True
    )

    st.write("Pilih gambar tangan yang ingin diklasifikasikan.")

    uploaded_file = st.file_uploader(
        "Upload gambar tangan",
        type=["jpg", "jpeg", "png"]
    )

with right_col:
    st.markdown(
        '<p class="section-title">🖼️ Preview Gambar</p>',
        unsafe_allow_html=True
    )

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")

        st.image(
            img,
            caption="Gambar yang akan diprediksi",
            width="stretch"
        )
    else:
        st.info("Belum ada gambar yang diupload.")


# Menghapus hasil lama jika gambar berubah
if uploaded_file is not None:

    current_file_key = (uploaded_file.name, uploaded_file.size)

    if st.session_state.get("image_key") != current_file_key:
        st.session_state.pop("prediction_result", None)
        st.session_state["image_key"] = current_file_key

    st.divider()

    # Tombol prediksi
    if st.button("🔍 Mulai Prediksi", type="primary"):

        with st.spinner("Sedang melakukan prediksi..."):

            # Preprocessing gambar
            img_resized = img.resize((224, 224))
            img_array = np.array(img_resized)

            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            # Prediksi
            prediction = model.predict(img_array, verbose=0)

            predicted_class = np.argmax(prediction[0])
            predicted_name = class_names[predicted_class]
            confidence = prediction[0][predicted_class]

            # Simpan hasil prediksi
            st.session_state["prediction_result"] = {
                "name": predicted_name,
                "confidence": float(confidence),
                "probabilities": prediction[0].tolist()
            }


# Menampilkan hasil prediksi
if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    st.markdown("---")

    st.markdown(
        '<p class="section-title">📊 Hasil Prediksi</p>',
        unsafe_allow_html=True
    )

    # Kartu hasil
    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.markdown(f"""
        <div class="result-card">
            <p class="prediction-label">Hasil Klasifikasi</p>
            <p class="prediction-value">
                {result["name"].upper()}
            </p>
        </div>
        """, unsafe_allow_html=True)

    with result_col2:
        st.markdown(f"""
        <div class="result-card">
            <p class="prediction-label">Confidence</p>
            <p class="prediction-value">
                {result["confidence"] * 100:.2f}%
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Probabilitas setiap kelas
    st.markdown(
        '<p class="section-title">📈 Probabilitas Setiap Kelas</p>',
        unsafe_allow_html=True
    )

    for i, class_name in enumerate(class_names):

        probability = result["probabilities"][i]

        st.write(
            f"**{class_name.upper()}** — {probability * 100:.2f}%"
        )

        st.progress(float(probability))

    st.success("Prediksi gambar berhasil dilakukan!")

    st.caption(
        "Model yang digunakan: MobileNetV2"
    )

else:
    st.info(
        "Silakan upload gambar terlebih dahulu, "
        "kemudian klik tombol Mulai Prediksi."
    )


# Footer
st.markdown("---")

st.markdown(
    "<center style='color: #64748b;'>"
    "Rock Paper Scissors Classifier | "
    "Deep Learning - MobileNetV2"
    "</center>",
    unsafe_allow_html=True
)
