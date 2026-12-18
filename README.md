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

1. Satu neuron yang belajar gerbang AND dan OR
2. Jaringan kecil yang memecahkan XOR
3. Model pengenal angka tulisan tangan (MNIST)
4. Kanvas untuk menggambar angka dan melihat tebakan model
5. Visualisasi bobot, confusion matrix, dan tebakan yang salah

## Status

🚧 **Work in progress.**

## Menjalankan

```bash
uv run python main.py
uv run python -m pytest -v
```