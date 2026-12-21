# Neural Network from Scratch

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=matplotlib&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)

![Status](https://img.shields.io/badge/status-Work%20in%20progress-orange?style=flat-square)

Neural network buatan sendiri yang jalan lokal, ditulis dari nol di atas NumPy tanpa PyTorch, TensorFlow, atau scikit-learn. Semua matematikanya (forward, loss, backpropagation, gradient descent) ditulis manual, dan setiap tahap punya visual.

Project ini dibuat untuk belajar, bukan untuk dipakai produksi.

## Tahapan

1. Satu neuron yang belajar gerbang AND dan OR ✅ ([AND](docs/AND.md), [OR](docs/OR.md))
2. Jaringan kecil yang memecahkan XOR ✅ ([XOR](docs/XOR.md))
3. Model pengenal angka tulisan tangan (MNIST) ✅ ([MNIST](docs/MNIST.md), [sampel data](docs/SAMPLES.md))
4. Kanvas untuk menggambar angka dan melihat tebakan model
5. Visualisasi bobot, confusion matrix, dan tebakan yang salah

## Gerbang AND dan OR

Tahap pertama memakai satu neuron untuk belajar gerbang logika AND dan OR. Neuron dilatih selama 500 langkah, dan tiap 20 langkah garis pemisahnya digambar ulang secara langsung, jadi kita bisa melihat neuron "belajar" menggeser garisnya.

![Garis pemisah gerbang AND](docs/AND_visualization.png)

Titik merah adalah output 1 dan titik biru adalah output 0. Setelah dilatih, garis memisahkan titik (1, 1) dari tiga titik lainnya.

Penjelasan lengkap:

- [Gerbang AND](docs/AND.md)
- [Gerbang OR](docs/OR.md)

## Gerbang XOR

XOR tidak bisa dipisah dengan satu garis lurus, jadi satu neuron tidak cukup. Tahap kedua memakai jaringan `[2, 4, 2]` dengan satu hidden layer (tanh), output softmax, dan loss cross-entropy. Di sini backpropagation ditulis sendiri untuk pertama kalinya.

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

## Status

🚧 **Work in progress.** Tahap 1 sampai 3 selesai, tahap 4 dan 5 belum dikerjakan.

## Menjalankan

```bash
uv run python main.py
uv run python -m pytest -v
```

Menu yang tersedia saat ini:

- `1` untuk AND/OR, lalu ketik `and` atau `or`
- `2` untuk XOR, peta warna dan grafik loss tampil dan diperbarui selama training
- `3` untuk training MNIST. Data diunduh otomatis saat pertama kali, 25 sampel ditampilkan (tutup jendelanya untuk mulai training), lalu grafik diperbarui tiap epoch. Model disimpan ke `models/mnist.npz`