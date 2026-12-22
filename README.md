# Neural Network from Scratch

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=matplotlib&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)

Project belajar membangun neural network dari nol menggunakan NumPy, tanpa PyTorch, TensorFlow, atau scikit-learn. Forward pass, loss, backpropagation, dan gradient descent ditulis sendiri, lalu dipakai untuk mempelajari gerbang logika AND, OR, XOR, hingga mengenali angka tulisan tangan (MNIST) dengan akurasi **97.65%** pada data uji.

Tujuannya memahami apa yang sebenarnya terjadi di dalam neural network, bukan membuat model untuk dipakai produksi. Semuanya berjalan lokal.

## Isi project

- [Gerbang AND dan OR](#gerbang-and-dan-or) dengan satu neuron
- [Gerbang XOR](#gerbang-xor) dengan satu hidden layer
- [Pengenal angka MNIST](#angka-tulisan-tangan-mnist)
- [Kanvas angka](#kanvas-angka) untuk mencoba model dengan tulisan sendiri
- [Visualisasi model](#visualisasi-model): bobot, confusion matrix, dan tebakan yang salah

## Menjalankan

Project ini memakai [uv](https://docs.astral.sh/uv/).

```bash
uv run python main.py
```

| Menu | Fungsi |
|---|---|
| `1` | Melatih AND/OR (ketik `and` atau `or`) |
| `2` | Melatih XOR dengan peta warna dan grafik loss |
| `3` | Melatih MNIST. Data diunduh otomatis saat pertama kali, lalu tutup jendela sampel untuk mulai training. Model disimpan ke `models/mnist.npz` |
| `4` | Membuka kanvas angka (perlu model dari menu `3`) |
| `5` | Melihat visualisasi model (perlu model dari menu `3`) |
| `0` | Keluar |

Menjalankan tes:

```bash
uv run python -m pytest -v
```

## Gerbang AND dan OR

Tahap pertama memakai satu neuron untuk belajar gerbang logika AND dan OR. Neuron dilatih selama 500 langkah, dan tiap 20 langkah garis pemisahnya digambar ulang secara langsung, jadi kita bisa melihat neuron "belajar" menggeser garisnya.

![Garis pemisah gerbang AND](docs/AND_visualization.png)

Titik merah adalah output 1 dan titik biru adalah output 0. Setelah dilatih, garis memisahkan titik (1, 1) dari tiga titik lainnya.

Penjelasan lengkap:

- [Gerbang AND](docs/AND.md)
- [Gerbang OR](docs/OR.md)

## Gerbang XOR

XOR tidak bisa dipisah dengan satu garis lurus, jadi satu neuron tidak cukup. Tahap kedua memakai jaringan `[2, 4, 2]` dengan satu hidden layer (tanh), output softmax, dan loss cross-entropy. Tahap ini sudah memakai backpropagation yang ditulis sendiri.

![Hasil training XOR](docs/XOR_visualization.png)

Kiri: peta warna tebakan jaringan, merah untuk kelas 1 dan biru untuk kelas 0. Daerahnya terbelah melengkung sehingga titik (0, 1) dan (1, 0) terpisah dari (0, 0) dan (1, 1). Kanan: grafik loss yang turun dari sekitar 0.69 mendekati 0 selama 2000 epoch.

Backpropagation diverifikasi dengan gradient check, yaitu membandingkan gradien hasil `backward` dengan gradien numerik, lewat tes otomatis.

Penjelasan lengkap: [Gerbang XOR](docs/XOR.md)

## Angka tulisan tangan (MNIST)

Tahap ketiga melatih jaringan `[784, 128, 10]` untuk mengenali angka 0 sampai 9 dari gambar 28x28 piksel. Akurasi pada data uji mencapai **97.65%** setelah 10 epoch.

![Sampel data MNIST](docs/SAMPLES.png)

![Loss dan akurasi training MNIST](docs/MNIST_visualization.png)

Penjelasan lengkap:

- [Sampel data](docs/SAMPLES.md)
- [Training MNIST](docs/MNIST.md)

## Backpropagation singkat

Forward pass menghitung output tiap layer sampai softmax. Loss cross-entropy lalu dihitung dari peluang kelas yang benar. Saat backward, error awal adalah selisih output dan target one-hot, dibagi jumlah sampel. Error itu diubah menjadi gradien bobot dan bias tiap layer lewat perkalian matriks, lalu diteruskan ke layer sebelumnya sambil dikalikan turunan aktivasi (ReLU atau tanh). Semua gradien diverifikasi dengan gradient check numerik sebelum training MNIST.

## Kanvas angka

Menu `4` memuat model yang sudah dilatih, lalu membuka kanvas 420x420. Gambar angka dengan mouse dan tebakan model berubah langsung selama menggambar.

![Kanvas pengenal angka](docs/CANVAS.png)

Layar juga menampilkan jaringan yang menyala, grafik keyakinan, peta piksel yang mendukung tebakan, dan bobot neuron yang bisa dilihat dengan mengarahkan mouse. Penjelasan: [Kanvas angka](docs/CANVAS.md)

## Visualisasi model

Menu `5` menampilkan tiga jendela dari model MNIST.

### Bobot layer pertama

![Filter bobot layer pertama](docs/WEIGHTS_visualization.png)

25 filter dari hidden layer, masing-masing disusun menjadi gambar 28x28. Gumpalan merah dan biru menunjukkan area piksel yang paling memengaruhi neuron. Penjelasan: [Bobot layer pertama](docs/WEIGHTS.md)

### Confusion matrix

![Confusion matrix data uji](docs/CONFUSION_MATRIX.png)

Dari 10.000 data uji, 9.765 ditebak benar. Kesalahan yang paling sering adalah 3 ditebak 5 dan 9 ditebak 4. Penjelasan: [Confusion matrix](docs/CONFUSION_MATRIX.md)

### Tebakan yang salah

![Galeri tebakan yang salah](docs/MISCLASSIFIED.png)

25 contoh kesalahan dengan format `asli -> tebakan`. Banyak di antaranya ditulis dengan bentuk yang tidak biasa. Penjelasan: [Tebakan yang salah](docs/MISCLASSIFIED.md)