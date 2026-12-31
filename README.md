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

Proyek ini menggunakan dataset gambar tulisan tangan huruf Hijaiyah dengan 28 kelas.

### AHCD (Arabic Handwritten Characters Dataset)

Dataset AHCD telah melalui proses pengolahan menjadi gambar grayscale berukuran 32 × 32 piksel.

File `data_olahan.npz` berisi:
- 11.424 gambar training.
- 2.016 gambar validasi.
- 3.360 gambar pengujian.

Total terdapat 16.800 gambar.

### Dataset Tambahan

Proyek juga memiliki file `dataset_final.npz` yang berisi:
- 44.900 gambar training.
- 14.266 gambar validasi.

Total terdapat 59.166 gambar.

File tersebut disimpan sebagai dataset hasil pengolahan untuk kebutuhan eksperimen. Penggunaan spesifiknya dalam pelatihan model final belum dipastikan.

## Teknologi yang Digunakan

- Python 3.13
- TensorFlow
- Keras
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
├── train_augmented.py
├── models/
│   ├── custom_cnn_hijaiyah.keras
│   ├── mobilenetv2_terbaik.keras
│   ├── custom_cnn_augmented.keras
│   └── mobilenetv2_augmented.keras
├── datasets/
│   ├── AHCD/
│   │   ├── data_olahan.npz
│   │   └── labels.json
│   ├── dataset_final.npz
│   └── ...
├── penelitian/
│   └── hasil_evaluasi/
│       ├── confusion_matrix_CNN.csv
│       └── confusion_matrix_MobileNetV2.csv
└── README.md
```

## Cara Menjalankan Aplikasi

1. Clone repository:

```bash
git clone https://github.com/faizulrahmats788-web/hijaiyahlearn-ai.git
```

2. Masuk ke folder proyek:

```bash
cd hijaiyahlearn-ai
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Jalankan aplikasi:

```bash
streamlit run app.py
```

## Kesimpulan

HijaiyahLearn AI dikembangkan untuk membantu pengenalan huruf Hijaiyah tulisan tangan menggunakan teknologi Deep Learning. Dengan menerapkan Custom CNN dan MobileNetV2, aplikasi dapat memberikan hasil prediksi serta perbandingan kemampuan kedua model dalam mengenali huruf Hijaiyah.