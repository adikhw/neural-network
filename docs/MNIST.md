# Mengenali Angka Tulisan Tangan (MNIST)

Jaringan dilatih untuk menebak angka 0 sampai 9 dari gambar 28x28 piksel. Semuanya ditulis sendiri di atas NumPy.

## Susunan jaringan

| Bagian | Isi |
| --- | --- |
| Input | 784 (satu per piksel) |
| Hidden layer | 128 neuron, aktivasi ReLU |
| Output | 10 neuron, softmax (satu per angka) |
| Loss | cross-entropy |

## Pengaturan training

- 10 epoch
- learning rate 0.1
- batch size 64

## Hasil

![Loss dan akurasi selama training](MNIST_visualization.png)

Akurasi pada data uji mencapai **97.65%**.

- **Loss** (kiri) turun dari sekitar 0.36 ke 0.06.
- **Akurasi** (kanan) naik untuk data training maupun data uji. Data uji tidak dipakai untuk melatih model.
- Akurasi training sekitar 98.5%, hanya sedikit di atas akurasi uji, jadi overfitting-nya masih kecil.

Sumbu x dimulai dari 0, sehingga angka 0 berarti epoch pertama. Akurasi training dihitung dari 10.000 gambar pertama data training.

## Menyimpan model

Setelah training selesai, bobot dan bias disimpan ke `models/mnist.npz` agar bisa dipakai lagi tanpa training ulang.

Kembali ke [README](../README.md) atau lihat [sampel data](SAMPLES.md).