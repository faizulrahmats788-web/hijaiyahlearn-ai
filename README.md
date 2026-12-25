# HijaiyahLearn AI

**Sistem Pengenalan Huruf Hijaiyah Tulisan Tangan Menggunakan Deep Learning**

HijaiyahLearn AI merupakan aplikasi berbasis web yang dikembangkan menggunakan Streamlit untuk mengenali 28 huruf Hijaiyah dari gambar tulisan tangan. Aplikasi ini menerapkan dua model Deep Learning, yaitu Custom Convolutional Neural Network (CNN) dan MobileNetV2, untuk melakukan prediksi secara otomatis dan membandingkan hasil pengenalan kedua model.

## Tujuan Proyek

Proyek ini bertujuan untuk mengembangkan sistem pengenalan huruf Hijaiyah tulisan tangan sebagai salah satu bentuk penerapan kecerdasan buatan dalam mendukung pembelajaran Al-Qur'an secara interaktif.

## Fitur Utama

- Mengunggah gambar tulisan tangan huruf Hijaiyah.
- Melakukan preprocessing gambar secara otomatis.
- Mengubah gambar menjadi grayscale dengan ukuran 32 × 32 piksel.
- Melakukan prediksi menggunakan Custom CNN.
- Melakukan prediksi menggunakan MobileNetV2.
- Menampilkan hasil prediksi dari kedua model.
- Membandingkan hasil pengenalan kedua model.

## Model Deep Learning

Aplikasi menggunakan dua model:

### 1. Custom CNN

Model Convolutional Neural Network yang dirancang dan dilatih secara khusus untuk mengenali pola tulisan tangan huruf Hijaiyah.

### 2. MobileNetV2

Model berbasis arsitektur MobileNetV2 yang digunakan sebagai model pembanding dalam pengenalan huruf Hijaiyah.

Kedua model dijalankan secara otomatis ketika pengguna mengunggah gambar. Pengguna tidak perlu memilih model secara manual.

## Hasil Evaluasi Model

Berdasarkan pengujian menggunakan dataset pembanding yang terdiri dari 560 gambar, diperoleh hasil berikut:

| Model | Akurasi |
|---|---:|
| Custom CNN | 84,64% |
| MobileNetV2 | 62,14% |

Berdasarkan hasil tersebut, Custom CNN memperoleh akurasi lebih tinggi dibandingkan MobileNetV2 pada dataset pengujian yang digunakan.

*Catatan: Hasil di atas merupakan hasil evaluasi pada dataset pengujian, bukan akurasi training.*

## Dataset

Proyek ini menggunakan dataset tulisan tangan huruf Hijaiyah, antara lain:

- **AHCD (Arabic Handwritten Characters Dataset):** digunakan sebagai salah satu sumber data tulisan tangan.
- **Hijja2:** digunakan sebagai sumber tambahan data tulisan tangan huruf Hijaiyah.

Dataset diolah menjadi 28 kelas huruf Hijaiyah untuk kebutuhan pelatihan dan pengujian model.

## Teknologi yang Digunakan

- Python 3.13
- TensorFlow
- NumPy
- Pillow
- Streamlit
- Convolutional Neural Network (CNN)
- MobileNetV2

## Struktur Proyek

```text
HijaiyahLearn-AI/
├── app.py
├── labels.json
├── requirements.txt
├── pyproject.toml
├── models/
│   └── custom_cnn_hijaiyah.keras
├── mobilenetv2_terbaik.keras
├── datasets/
│   ├── AHCD/
│   ├── Hijja2_preprocessed/
│   └── ...
├── dataset_pengujian/
├── penelitian/
├── Hijja2-master/
└── README.md


