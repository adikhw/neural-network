# Gerbang XOR

Tahap kedua: jaringan kecil dengan satu hidden layer yang belajar gerbang XOR. Ini tahap pertama yang butuh **backpropagation**, karena XOR tidak bisa dipecahkan oleh satu neuron.

![Hasil training XOR](XOR_visualization.png)

Kiri: peta warna yang menunjukkan tebakan jaringan di setiap titik bidang (merah = kelas 1, biru = kelas 0), dengan empat titik data di atasnya. Kanan: grafik loss selama training.

## Apa itu XOR

XOR bernilai 1 kalau kedua input **berbeda**, dan 0 kalau sama.

| x1 | x2 | XOR |
|----|----|-----|
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

## Kenapa satu neuron tidak cukup

Satu neuron hanya bisa menggambar **satu garis lurus** sebagai pemisah. Di AND dan OR itu cukup, karena kelas 1 bisa dipisah dari kelas 0 dengan satu garis.

Di XOR, titik kelas 1 ada di (0, 1) dan (1, 0), yaitu di sudut yang berseberangan. Titik kelas 0 ada di (0, 0) dan (1, 1), juga berseberangan. Tidak ada satu garis lurus pun yang bisa memisahkan keduanya.

Ini juga alasan fungsi aktivasi non-linear itu perlu. Tanpa aktivasi, sebanyak apa pun layer ditumpuk, hasilnya tetap setara satu garis lurus.

## Arsitektur

```
Input (2)  ->  Hidden (4, tanh)  ->  Output (2, softmax)
```

| Bagian | Nilai |
|---|---|
| Ukuran layer | `[2, 4, 2]` |
| Aktivasi hidden | tanh |
| Aktivasi output | softmax (dua output: peluang kelas 0 dan kelas 1) |
| Loss | cross-entropy |
| Learning rate | 0.5 |
| Epoch | 2000 |
| Batch | 4 (semua data, jadi satu update per epoch) |
| Inisialisasi | acak normal dikali akar(1 / n_in), bias nol |
| Seed | 0 (supaya hasil bisa diulang) |

Total ada 22 parameter: bobot 2x4 + 4x2 = 16, bias 4 + 2 = 6.

Idenya, tiap neuron di hidden layer menggambar satu garisnya sendiri, lalu layer output menggabungkan keempat garis itu. Gabungan garis-garis inilah yang membuat batas yang melengkung di peta warna, dan memisahkan sudut (0, 1) dan (1, 0) dari dua sudut lainnya.

## Cara kerja

### 1. Forward

Data masuk layer demi layer. Di tiap layer:

```
z = a_sebelumnya @ W + b
a = aktivasi(z)
```

Hidden layer memakai tanh, layer terakhir memakai softmax yang mengubah dua angka menjadi dua peluang yang jumlahnya 1. Prediksi adalah kelas dengan peluang terbesar.

Semua output tiap layer disimpan di `layer_outputs`, karena dibutuhkan lagi saat backward.

### 2. Loss

Cross-entropy mengukur seberapa salah tebakan jaringan. Label diubah dulu menjadi one-hot: kelas 0 menjadi `[1, 0]`, kelas 1 menjadi `[0, 1]`. Loss kecil kalau peluang kelas yang benar tinggi.

Di awal training, jaringan menebak hampir 50:50, jadi loss mulai di sekitar 0.69 (itu ln 2). Angka ini terlihat di ujung kiri grafik loss.

### 3. Backward

Backpropagation menghitung seberapa besar andil tiap bobot terhadap kesalahan, dari layer terakhir mundur ke layer pertama.

Di output, kombinasi softmax dan cross-entropy menyederhanakan error menjadi:

```
delta = (prediksi - jawaban_benar) / N
```

Lalu di tiap layer, mundur:

```
gradien W = a_sebelumnya.T @ delta
gradien b = jumlah delta sepanjang sampel
delta layer sebelumnya = (delta @ W.T) * turunan_aktivasi
```

Untuk tanh, turunannya dihitung dari outputnya sendiri: `1 - a^2`. Aturan praktisnya, shape gradien selalu sama dengan shape parameternya.

### 4. Update

Tiap parameter digeser berlawanan arah gradien:

```
W = W - lr * gradien W
b = b - lr * gradien b
```

Satu siklus forward, backward, update ini diulang 2000 epoch.

## Hasil

Grafik loss turun tajam di sekitar 300 epoch pertama, lalu melandai mendekati 0. Peta warna terbelah jadi dua daerah merah dan dua daerah biru, dan keempat titik berada di daerah warna yang benar.

Prediksi akhir untuk `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`:

```
[0 1 1 0]
```

## Membuktikan backprop benar: gradient check

Bug di backprop itu licik, karena kodenya tidak error dan loss tetap turun walau rumus gradiennya salah sedikit. Untuk memastikan, ada **gradient check** (`nn/gradcheck.py`).

Caranya: tiap bobot digeser sedikit ke atas dan ke bawah, lalu dilihat loss berubah berapa. Kemiringan hasil geseran ini dibandingkan dengan gradien dari `backward`:

```
gradien numerik = (loss(w + eps) - loss(w - eps)) / (2 * eps)
```

Kalau selisih relatifnya di bawah `1e-5`, backprop dianggap benar. Karena lambat (dua kali forward untuk setiap bobot), gradient check hanya dipakai di tes pada jaringan mini, bukan saat training.

## Menjalankan

```bash
uv run python main.py        # pilih menu 2 untuk XOR
uv run python -m pytest -v   # menjalankan tes, termasuk gradient check
```

Saat menu 2 dipilih, peta warna dan grafik loss diperbarui tiap 50 epoch, jadi garis pemisahnya terlihat membentuk perlahan.

## Kalau hasilnya tidak sesuai

| Gejala | Kemungkinan penyebab |
|---|---|
| Loss diam di sekitar 0.69 | Bobot awal kurang beruntung, atau `update` tidak dipanggil. Coba ganti seed atau perbesar hidden layer |
| Loss naik terus | Tanda gradien terbalik, atau learning rate terlalu besar |
| Error `shapes not aligned` | Lupa `.T` atau urutan `@` terbalik |
| Gradient check gagal | Lupa bagi `N`, salah transpose, atau lupa turunan aktivasi |