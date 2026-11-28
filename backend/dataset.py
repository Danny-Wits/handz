"""
MNIST Dataset Loader & Canvas Preprocessing
=========================================
Loads the MNIST handwritten digit dataset via scikit-learn (`fetch_openml`),
applies lightweight affine jitter for handwriting generalization, and
normalizes live browser canvas drawings to MNIST's centered 28x28 format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import center_of_mass, gaussian_filter, rotate, shift
from sklearn.datasets import fetch_openml

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fetch MNIST (70,000 digits, 28x28) using scikit-learn's OpenML loader
    and split into the canonical 60,000 train / 10,000 test sets scaled to [0, 1].
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mnist = fetch_openml(
        "mnist_784",
        version=1,
        as_frame=False,
        parser="liac-arff",
        data_home=str(DATA_DIR),
    )
    X = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(np.int64)
    return X[:60000], y[:60000], X[60000:], y[60000:]


def augment_images(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Apply mild random rotation (+-8 deg) and translation (+-1.5 px) to half of
    the training images so the classifier generalizes well to mouse/touch strokes.
    """
    imgs = images.reshape(-1, 28, 28).copy()
    angles = rng.uniform(-8.0, 8.0, size=len(imgs))
    dx = rng.uniform(-1.5, 1.5, size=len(imgs))
    dy = rng.uniform(-1.5, 1.5, size=len(imgs))

    for i in range(0, len(imgs), 2):
        img = rotate(imgs[i], angles[i], reshape=False, order=1, mode="constant", cval=0.0)
        img = shift(img, (dy[i], dx[i]), order=1, mode="constant", cval=0.0)
        imgs[i] = np.clip(img, 0.0, 1.0)

    return imgs.reshape(-1, 784)


def preprocess_canvas_grid(grid: np.ndarray) -> np.ndarray:
    """
    Normalize a raw 2D canvas drawing into a centered 28x28 MNIST image:
      1. Crop tight bounding box around active ink.
      2. Resize proportionally so the longest side is 20px.
      3. Place in a 28x28 frame and align center of mass to (13.5, 13.5).
    """
    arr = np.clip(np.asarray(grid, dtype=np.float32), 0.0, 1.0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grid, got shape {arr.shape}")
    if arr.max() < 0.05:
        return np.zeros((28, 28), dtype=np.float32)

    ys, xs = np.where(arr > 0.05)
    cropped = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]

    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))

    pil_resized = Image.fromarray((cropped * 255.0).astype(np.uint8), mode="L").resize(
        (new_w, new_h), Image.Resampling.BICUBIC
    )
    resized = np.asarray(pil_resized, dtype=np.float32) / 255.0

    canvas = np.zeros((28, 28), dtype=np.float32)
    pad_y, pad_x = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    if canvas.sum() > 1e-5:
        cy, cx = center_of_mass(canvas)
        canvas = shift(canvas, (13.5 - float(cy), 13.5 - float(cx)), order=1, mode="constant", cval=0.0)

    canvas = gaussian_filter(canvas, sigma=0.45)
    peak = float(canvas.max())
    if peak > 0.1:
        canvas = np.clip(canvas / max(peak, 0.65), 0.0, 1.0)

    return canvas.astype(np.float32)
