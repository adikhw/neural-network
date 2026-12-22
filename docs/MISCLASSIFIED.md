# Tebakan yang Salah

![Galeri tebakan yang salah](MISCLASSIFIED.png)

Galeri ini menampilkan 25 gambar data uji yang salah ditebak. Judul tiap gambar berformat `asli -> tebakan`, misalnya `9 -> 8` berarti angka aslinya 9 tetapi ditebak 8.

## Pengamatan

- Sebagian gambar memang ambigu, bahkan untuk manusia, misalnya 6 yang bentuknya hampir seperti huruf C atau 4 dengan goresan yang tidak biasa.
- Goresan yang tebal atau menyatu bisa menipu model, contohnya 1 tebal yang ditebak 8.
- Sebagian lain masih mudah dibaca manusia tetapi tetap salah. Salah satu kemungkinan penyebabnya, jaringan fully connected melihat piksel sebagai deretan angka tanpa memahami posisi yang berdekatan, sehingga peka terhadap kemiringan, pergeseran, dan gaya tulis. CNN biasanya lebih kuat untuk hal ini.

[Kembali ke README](../README.md)
