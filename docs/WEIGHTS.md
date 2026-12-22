# Bobot Layer Pertama

![Filter bobot layer pertama](WEIGHTS_visualization.png)

Gambar ini menampilkan 25 dari 128 neuron di hidden layer. Tiap neuron punya 784 bobot, satu untuk setiap piksel input, sehingga bobotnya bisa disusun kembali menjadi gambar 28x28.

## Cara membaca

- Merah dan biru adalah bobot dengan tanda yang berlawanan (positif dan negatif). Di satu sisi, piksel yang menyala menaikkan output neuron, di sisi lain menurunkannya.
- Warna mendekati putih berarti bobotnya mendekati nol.
- Makin pekat warnanya, makin besar pengaruh piksel itu.

## Yang terlihat

- Banyak filter punya gumpalan merah dan biru di bagian tengah, tempat goresan angka biasanya berada. Neuron ini peka terhadap pola goresan tertentu.
- Polanya tidak berbentuk angka utuh. Tebakan dibuat dari gabungan banyak neuron, bukan satu neuron per angka.
- Bagian pinggir terlihat berbintik. Piksel pinggir MNIST hampir selalu hitam (bernilai 0), jadi gradiennya nol atau sangat kecil dan bobotnya hampir tidak berubah dari nilai acak awal.

[Kembali ke README](../README.md)
