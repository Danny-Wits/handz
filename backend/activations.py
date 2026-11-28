"""
Shared Neural Activation Helper
===============================
Extracts Hidden-1 (ReLU), Hidden-2 (ReLU), and raw output logits directly
from a fitted scikit-learn `MLPClassifier` (`coefs_` and `intercepts_`).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.neural_network import MLPClassifier


def hidden_activations(
    clf: MLPClassifier, x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute layer-by-layer Hidden-1, Hidden-2, and logit vectors for input batch x."""
    W1, W2, W3 = clf.coefs_
    b1, b2, b3 = clf.intercepts_

    a1 = np.maximum(0.0, x @ W1 + b1)
    a2 = np.maximum(0.0, a1 @ W2 + b2)
    logits = a2 @ W3 + b3
    return a1, a2, logits
