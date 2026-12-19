# Gerbang AND

Gerbang AND mengeluarkan 1 hanya kalau **kedua input bernilai 1**. Selain itu outputnya 0.

| x1 | x2 | y |
|----|----|---|
| 0  | 0  | 0 |
| 0  | 1  | 0 |
| 1  | 0  | 0 |
| 1  | 1  | 1 |

![Garis pemisah gerbang AND](AND_visualization.png)

## Cara satu neuron belajar AND

Neuron di `nn/neuron.py` bekerja dalam tiga langkah.

**1. Forward: menebak.** Neuron punya dua bobot (`w1`, `w2`) dan satu bias (`b`). Tiap input dikalikan bobotnya, dijumlah, lalu ditambah bias:

```
z = w1 * x1 + w2 * x2 + b
```

Hasil `z` dimasukkan ke fungsi sigmoid supaya menjadi angka di antara 0 dan 1, yang bisa dibaca sebagai "seberapa yakin neuron bahwa outputnya 1". Kalau angkanya di atas 0.5, tebakannya 1. Kalau tidak, 0.

**2. Loss: mengukur seberapa salah.** Dipakai *binary cross entropy*. Loss kecil kalau neuron yakin dan benar, dan besar kalau neuron yakin tapi salah.

**3. Update: memperbaiki.** Dari selisih antara tebakan dan jawaban benar, dihitung arah geser bobot yang membuat loss turun (gradient descent), lalu bobot digeser sebesar *learning rate* (di sini `1.0`). Langkah ini diulang 500 kali.

Awalnya bobot kecil dan acak, jadi tebakan neuron ngawur. Seiring training, loss turun dan tebakan makin tepat. Pada jalannya training, loss berakhir di sekitar 0.04.

## Membaca gambar

Gambar di atas menunjukkan keadaan neuron di akhir training.

- Titik **merah** adalah input dengan output 1, titik **biru** output 0.
- Garis biru adalah **batas keputusan**, yaitu semua titik tempat `z = 0`. Dari persamaan `w1 * x1 + w2 * x2 + b = 0` didapat `x2 = -(w1 * x1 + b) / w2`, dan itu yang digambar.
- Titik di satu sisi garis ditebak 1, di sisi lainnya ditebak 0.

Untuk AND, hanya titik (1, 1) yang ada di sisi "1", jadi garisnya berakhir memotong di antara (1, 1) dan tiga titik lainnya.

## Hasil

Setelah 500 langkah, prediksi neuron untuk keempat input adalah `0, 0, 0, 1`, sama dengan tabel kebenaran di atas.

## Kenapa ini bisa

AND bisa dipisahkan dengan **satu garis lurus**. Itu sebabnya satu neuron cukup. Gerbang yang tidak bisa dipisah dengan satu garis (misalnya XOR) butuh lebih dari satu neuron, dan itu dibahas di tahap 2.

Lihat juga: [Gerbang OR](OR.md).