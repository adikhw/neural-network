import gzip
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np


BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"]


def download_mnist(data_dir):
    Path(data_dir).mkdir(exist_ok=True)
    for name in FILES:
        destination = Path(data_dir) / name
        if not destination.exists():
            print(f"Downloading {name}")
            urlretrieve(BASE_URL + name, destination)


def load_images(path):
    with gzip.open(path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
        return raw.reshape(-1, 784) / 255.0

def load_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)

def load_mnist(data_dir="data"):
    download_mnist(data_dir)
    X_train = load_images(Path(data_dir) / FILES[0])
    y_train = load_labels(Path(data_dir) / FILES[1])
    X_test = load_images(Path(data_dir) / FILES[2])
    y_test = load_labels(Path(data_dir) / FILES[3])
    return X_train, y_train, X_test, y_test