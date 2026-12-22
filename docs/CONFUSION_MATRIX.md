# Confusion Matrix

![Confusion matrix data uji](CONFUSION_MATRIX.png)

Confusion matrix membandingkan label asli dengan tebakan model pada 10.000 gambar data uji. Baris adalah label asli (`actual`), kolom adalah tebakan (`predicted`). Angka di diagonal adalah tebakan benar, angka di luar diagonal adalah kesalahan.

Total benar 9.765 dari 10.000 (**97.65%**), jadi ada 235 kesalahan.

## Akurasi per angka

| Angka | Benar / Total | Akurasi |
|---|---|---|
| 0 | 969 / 980 | 98.88% |
| 1 | 1119 / 1135 | 98.59% |
| 2 | 1010 / 1032 | 97.87% |
| 3 | 978 / 1010 | 96.83% |
| 4 | 957 / 982 | 97.45% |
| 5 | 875 / 892 | 98.09% |
| 6 | 937 / 958 | 97.81% |
| 7 | 997 / 1028 | 96.98% |
| 8 | 954 / 974 | 97.95% |
| 9 | 969 / 1009 | 96.04% |

## Kesalahan paling sering

| Asli | Ditebak | Jumlah |
|---|---|---|
| 3 | 5 | 12 |
| 9 | 4 | 12 |
| 4 | 9 | 11 |
| 2 | 8 | 10 |
| 7 | 2 | 10 |

- Angka 9 paling sulit dikenali (96.04%).
- Pasangan 4 dan 9 sering tertukar dua arah, kemungkinan karena bentuknya mirip saat ditulis tangan.
- Angka 8 paling sering jadi tebakan yang salah (41 kali).

[Kembali ke README](../README.md)
