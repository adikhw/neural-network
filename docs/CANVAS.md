# Kanvas Angka

![Kanvas pengenal angka](CANVAS.png)

Kanvas ini dipakai untuk menguji model MNIST dengan tulisan sendiri. Jalankan `uv run python main.py`, lalu pilih menu `4` (model harus sudah dilatih lewat menu `3`).

## Bagian layar

- **Area gambar** (kiri atas): tempat menggambar angka dengan mouse.
- **Jaringan** (kanan atas): gambar input, 128 neuron hidden, dan 10 output beserta peluangnya. Garis menunjukkan maksimal 12 neuron yang paling mendukung angka tebakan. Ujung garis di sisi input berada di piksel yang paling memperkuat neuron tersebut.
- **Confidence per stroke** (kiri bawah): deretan angka menandai pergantian tebakan selama menggambar. Garisnya menunjukkan peluang angka yang saat ini ditebak, dari awal goresan sampai sekarang.
- **Model input**: gambar 28x28 setelah preprocessing, persis yang dilihat model.
- **Why this digit?**: pengaruh tiap piksel goresan terhadap tebakan. Terang berarti mendukung, gelap berarti melawan.
- **Neuron weights**: arahkan mouse ke salah satu neuron hidden untuk melihat bobotnya. Terang berarti positif, gelap berarti negatif, abu-abu tengah mendekati nol.

## Why this digit

Nilai tiap piksel dihitung dengan cara gradient x input: gradien skor angka tebakan ditarik mundur sampai ke piksel, lalu dikalikan nilai pikselnya. Ini perkiraan sederhana, bukan penjelasan lengkap tentang cara model memutuskan.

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