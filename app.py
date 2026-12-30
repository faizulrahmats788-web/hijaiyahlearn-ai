
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import io
from PIL import Image

# =====================================
# KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="HijaiyahLearn AI",
    page_icon="📖",
    layout="centered"
)

# =====================================
# MEMUAT LABEL
# =====================================

with open("labels.json", "r", encoding="utf-8") as file:
    labels = json.load(file)

nama_huruf = labels["nama_huruf"]
huruf_arab = labels["huruf_arab"]

# =====================================
# MEMUAT MODEL
# =====================================

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model(
        "models/custom_cnn_hijaiyah.keras",
        compile=False
    )

    mobilenet = tf.keras.models.load_model(
        "models/mobilenetv2_terbaik.keras",
        compile=False
    )

    return cnn, mobilenet


cnn_model, mobilenet_model = load_models()

# =====================================
# FUNGSI PREPROCESSING
# =====================================

def preprocess_image(image):
    image = image.convert("L")

    image = image.resize(
        (32, 32),
        Image.Resampling.LANCZOS
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    input_image = image_array.reshape(
        1, 32, 32, 1
    )

    return input_image, image_array


# =====================================
# FUNGSI PREDIKSI
# =====================================

def predict_model(model, input_image):
    predictions = model.predict(
        input_image,
        verbose=0
    )[0]

    predicted_class = int(np.argmax(predictions))

    top_indices = np.argsort(
        predictions
    )[-5:][::-1]

    return predictions, predicted_class, top_indices


# =====================================
# HEADER APLIKASI
# =====================================

st.title("📖 HijaiyahLearn AI")

st.subheader(
    "Pengenalan Huruf Hijaiyah Tulisan Tangan"
)

st.write(
    "Aplikasi pembelajaran interaktif untuk "
    "mengenali 28 huruf Hijaiyah menggunakan "
    "Convolutional Neural Network (CNN) "
    "dan MobileNetV2."
)

st.success("CNN dan MobileNetV2 berhasil dimuat.")

st.divider()

# =====================================
# INFORMASI MODEL
# =====================================

st.header("Informasi Model")

col1, col2 = st.columns(2)

with col1:
    st.metric("Jumlah Model", "2")
    st.write("CNN")

with col2:
    st.metric("Jumlah Kelas", "28")
    st.write("MobileNetV2")

st.info(
    "Custom CNN digunakan sebagai model utama "
    "dengan akurasi evaluasi eksternal 84,64%. "
    "MobileNetV2 digunakan sebagai model pembanding "
    "dengan akurasi evaluasi eksternal 62,14%."
)

st.divider()

# =====================================
# UPLOAD GAMBAR
# =====================================

st.header("Unggah Gambar Huruf Hijaiyah")

uploaded_file = st.file_uploader(
    "Pilih gambar tulisan tangan Hijaiyah",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image_original = Image.open(
            io.BytesIO(uploaded_file.getvalue())
        )

        image_original.load()

    except Exception:
        st.error("Gambar tidak dapat dibaca.")
        st.stop()

    # ---------------------------------
    # GAMBAR ASLI
    # ---------------------------------

    st.subheader("1. Gambar Asli")

    st.image(
        image_original,
        caption="Gambar yang diunggah",
        width=250
    )

    # ---------------------------------
    # PREPROCESSING
    # ---------------------------------

    input_image, image_array = preprocess_image(
        image_original
    )

    st.subheader("2. Preprocessing Gambar")

    st.image(
        image_array.astype(np.uint8),
        caption="Grayscale 32 × 32 piksel",
        width=200
    )

    st.write("Ukuran input:", input_image.shape)
    st.write(
        "Rentang piksel:",
        int(image_array.min()),
        "-",
        int(image_array.max())
    )

    # ---------------------------------
    # PREDIKSI CNN
    # ---------------------------------

    prediksi_cnn, kelas_cnn, top_cnn = predict_model(
        cnn_model,
        input_image
    )

    # ---------------------------------
    # PREDIKSI MOBILENETV2
    # ---------------------------------

    prediksi_mobilenet, kelas_mobilenet, top_mobilenet = (
        predict_model(
            mobilenet_model,
            input_image
        )
    )

    # =================================
    # HASIL UTAMA
    # =================================

    st.divider()
    st.header("3. Hasil Pengenalan Huruf")

    st.success("Prediksi utama Custom CNN")

    st.markdown(
        f"<h1 style='text-align:center;"
        f"font-size:100px;'>{huruf_arab[kelas_cnn]}</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"<h3 style='text-align:center;'>"
        f"{nama_huruf[kelas_cnn]}</h3>",
        unsafe_allow_html=True
    )

    st.metric(
        "Skor keluaran Custom CNN",
        f"{prediksi_cnn[kelas_cnn] * 100:.2f}%"
    )

    st.markdown(
        f"<h1 style='text-align:center;"
        f"font-size:100px;'>{huruf_arab[kelas_mobilenet]}</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"<h3 style='text-align:center;'>"
        f"{nama_huruf[kelas_mobilenet]}</h3>",
        unsafe_allow_html=True
    )

    st.metric(
        "Skor keluaran model",
        f"{prediksi_mobilenet[kelas_mobilenet] * 100:.2f}%"
    )

    # =================================
    # PERBANDINGAN MODEL
    # =================================

    st.divider()
    st.header("4. Perbandingan Prediksi Model")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("CNN")
        st.write(
            f"**Prediksi:** {huruf_arab[kelas_cnn]} "
            f"({nama_huruf[kelas_cnn]})"
        )

        st.write(
            f"**Skor:** {prediksi_cnn[kelas_cnn] * 100:.2f}%"
        )

    with col2:
        st.subheader("MobileNetV2")
        st.write(
            f"**Prediksi:** {huruf_arab[kelas_mobilenet]} "
            f"({nama_huruf[kelas_mobilenet]})"
        )

        st.write(
            f"**Skor:** "
            f"{prediksi_mobilenet[kelas_mobilenet] * 100:.2f}%"
        )

    # =================================
    # TOP 5 CNN
    # =================================

    st.divider()
    st.subheader("5 Prediksi Teratas CNN")

    for indeks in top_cnn:
        st.write(
            f"{huruf_arab[indeks]} - {nama_huruf[indeks]}: "
            f"{prediksi_cnn[indeks] * 100:.2f}%"
        )

    # =================================
    # TOP 5 MOBILENETV2
    # =================================

    st.subheader("5 Prediksi Teratas MobileNetV2")

    for indeks in top_mobilenet:
        st.write(
            f"{huruf_arab[indeks]} - {nama_huruf[indeks]}: "
            f"{prediksi_mobilenet[indeks] * 100:.2f}%"
        )

    # =================================
    # INTERPRETASI
    # =================================

    st.divider()
    st.subheader("6. Interpretasi")

    if kelas_cnn == kelas_mobilenet:
        st.success(
            "Kedua model memberikan prediksi huruf "
            "yang sama."
        )
    else:
        st.warning(
            "CNN dan MobileNetV2 memberikan hasil "
            "prediksi yang berbeda. Periksa bentuk "
            "huruf dan lima prediksi teratas."
        )

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "HijaiyahLearn AI | CNN & MobileNetV2 "
    "| Sistem Pengenalan Huruf Hijaiyah"
)
