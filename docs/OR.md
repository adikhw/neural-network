# Gerbang OR

Gerbang OR mengeluarkan 1 kalau **setidaknya satu input bernilai 1**. Outputnya 0 hanya kalau kedua input 0.

| x1 | x2 | y |
|----|----|---|
| 0  | 0  | 0 |
| 0  | 1  | 1 |
| 1  | 0  | 1 |
| 1  | 1  | 1 |

![Garis pemisah gerbang OR](OR_visualization.png)

## Cara satu neuron belajar OR

Neuron dan proses trainingnya sama persis dengan AND. Yang berbeda hanya label `y`.

```
z = w1 * x1 + w2 * x2 + b
tebakan = sigmoid(z)
```

Loss dihitung dengan *binary cross entropy*, lalu bobot dan bias digeser dengan gradient descent (learning rate `1.0`, 500 langkah). Detail tiap langkah ada di [penjelasan AND](AND.md#cara-satu-neuron-belajar-and).

## Membaca gambar

- Titik **merah** adalah input dengan output 1, titik **biru** output 0.
- Garis biru adalah batas keputusan, tempat `z = 0`.
- Kebalikan dari AND, di sini hanya titik (0, 0) yang ada di sisi "0". Tiga titik lainnya ada di sisi "1", jadi garisnya berakhir memotong di antara (0, 0) dan tiga titik itu.

## Hasil

Setelah training, prediksi neuron untuk keempat input adalah `0, 1, 1, 1`, sama dengan tabel kebenaran di atas.

## Perbandingan dengan AND

| | AND | OR |
|---|---|---|
| Output 1 | hanya (1, 1) | (0, 1), (1, 0), (1, 1) |
| Output 0 | tiga titik lain | hanya (0, 0) |
| Bisa dipisah satu garis | ya | ya |

Keduanya bisa dipisahkan dengan satu garis lurus, jadi satu neuron cukup. Bedanya cuma posisi garis, dan bobot yang dipelajari neuron menyesuaikan itu.

Lihat juga: [Gerbang AND](AND.md).