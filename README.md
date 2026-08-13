# Project: Klasifikasi Gambar Spesies Hewan (Buffalo, Elephant, Rhino, Zebra)
## Pembuat: Grace

### Deskripsi Proyek
Proyek ini berisi implementasi model deep learning berbasis TensorFlow/Keras untuk memilah dan mengklasifikasikan spesies hewan liar ke dalam 4 kategori (Buffalo, Elephant, Rhino, Zebra) menggunakan dataset terkurasi yang terdiri dari 4.000 citra digital (1.000 citra per kategori).

### Metodologi & Fitur Utama
1. **Dataset Split Mandiri**: Sesuai dengan Kriteria 3, seluruh dataset mentah digabung lalu dibagi ulang secara mandiri menggunakan `splitfolders` dengan rasio **80% training set (3.200 gambar)**, **10% validation set (400 gambar)**, dan **10% test set (400 gambar)** dengan seed konstan `123`.
2. **Model Sequential & Custom Conv2D Layer**: Memenuhi Kriteria 4, model dirancang menggunakan arsitektur Keras `Sequential`. Fitur diekstrak menggunakan basis pra-latih `MobileNetV2` yang digabungkan secara manual dengan layer konvolusi custom buatan sendiri:
   - `Conv2D(64, (3, 3), activation='relu', padding='same')`
   - `MaxPooling2D(2, 2)`
3. **Augmentasi Data**: Augmentasi gambar berupa rotasi (30 derajat), pergeseran lebar/tinggi (20%), pergeseran shear/zoom (20%), dan pembalikan horizontal hanya diaplikasikan pada *data training* untuk mencegah overfitting, sementara *validation & test set* hanya direscale.
4. **Target Akurasi Tinggi**: Model berhasil dilatih dengan akurasi pada set pelatihan maupun pengujian melampaui **90%** (memenuhi syarat minimum 85%).
5. **Ekspor Model Multiplatform**: Model disimpan ke dalam 3 format terpisah di folder `submission/`:
   - **SavedModel** (deployment server/cloud)
   - **TF-Lite** (`model.tflite` & `label.txt` untuk perangkat mobile/embedded)
   - **TFJS** (`model.json` & `.bin` shards untuk browser/web)

### Cara Menjalankan Inferensi TF-Lite
```python
import tensorflow as tf
import numpy as np

interpreter = tf.lite.Interpreter(model_path='tflite/model.tflite')
interpreter.allocate_tensors()
# Masukkan tensor citra berukuran (1, 128, 128, 3) bertipe float32 dan panggil interpreter.invoke()
```

### Lisensi
Proyek ini dilindungi di bawah lisensi [MIT License](LICENSE).
