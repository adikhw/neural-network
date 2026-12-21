# Sampel Data MNIST

MNIST adalah kumpulan gambar angka tulisan tangan 0 sampai 9. Isinya 60.000 gambar untuk training dan 10.000 gambar untuk pengujian.

![25 sampel acak MNIST beserta labelnya](SAMPLES.png)

Gambar di atas adalah 25 sampel yang diambil acak dari data training. Angka di atas tiap kotak adalah labelnya, yaitu jawaban yang benar.

## Bentuk data

- Tiap gambar berukuran 28x28 piksel grayscale.
- Gambar diratakan menjadi 784 angka sebelum masuk ke jaringan.
- Nilai piksel dibagi 255, sehingga rentangnya 0 sampai 1.

## Kenapa ditampilkan

Untuk memastikan data terbaca dengan benar dan setiap gambar cocok dengan labelnya sebelum training dimulai. Terlihat juga bahwa bentuk tulisan untuk angka yang sama bisa cukup berbeda.

Kembali ke [README](../README.md) atau lanjut ke [Training MNIST](MNIST.md).