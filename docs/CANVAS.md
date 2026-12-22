# Kanvas Angka

![Kanvas pengenal angka](CANVAS.png)

Kanvas ini dipakai untuk menguji model MNIST dengan tulisan sendiri. Jalankan `uv run python main.py`, lalu pilih menu `4` (model harus sudah dilatih lewat menu `3`).

## Bagian layar

- **Area gambar** (kiri atas): tempat menggambar angka dengan mouse.
- **Prediction** (kanan): angka tebakan, tingkat keyakinan, dan peluang tiap angka 0 sampai 9.
- **Model input 28x28** (kiri bawah): gambar setelah preprocessing, persis yang dilihat model.
- **128 hidden neurons**: aktivasi hidden layer. Makin terang kotaknya, makin aktif neuronnya dibanding neuron lain pada gambar itu.

## Preprocessing

Gambar dipotong ke area tulisan, diperkecil hingga sisi terpanjangnya 20 piksel, lalu diletakkan di kanvas 28x28 berdasarkan titik beratnya. Tujuannya agar mirip data MNIST.

## Kontrol

| Tombol | Fungsi |
|---|---|
| Klik kiri + geser | Menggambar |
| `C` atau klik kanan | Menghapus kanvas |
| `Esc` | Menutup jendela |

Persentase keyakinan adalah output softmax, bukan jaminan tebakan itu benar. Coretan acak pun bisa mendapat angka yang tinggi.

[Kembali ke README](../README.md)
