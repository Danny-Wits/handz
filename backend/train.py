"""
MNIST Training Script (scikit-learn MLPClassifier + joblib)
===========================================================
Trains a 3-layer MLP (784 -> 128 -> 64 -> 10) using scikit-learn's
`MLPClassifier` with Adam optimization, logs per-epoch train/test accuracy and
cross-entropy loss, snapshots learned Hidden-1 weights for the frontend's
educational replay, and persists the fitted model with `joblib`.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.neural_network import MLPClassifier

from activations import hidden_activations
from dataset import augment_images, load_mnist

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "mnist_mlp.joblib"
HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
SAMPLES_PATH = ARTIFACTS_DIR / "sample_digits.json"

SNAPSHOT_EPOCHS = {0, 1, 3, 7, 12, 16}


def _select_showcase_neurons(clf: MLPClassifier, x_test: np.ndarray, y_test: np.ndarray) -> Tuple[List[int], List[int]]:
    """Select 16 Hidden-1 and 12 Hidden-2 neurons covering digits 0..9."""
    a1, a2, _ = hidden_activations(clf, x_test[:2000])
    y_sub = y_test[:2000]

    def pick_diverse(acts: np.ndarray, count: int) -> List[int]:
        chosen: List[int] = []
        for digit in range(10):
            mean_act = acts[y_sub == digit].mean(axis=0)
            for idx in np.argsort(-mean_act):
                idx_int = int(idx)
                if idx_int not in chosen:
                    chosen.append(idx_int)
                    break
        if len(chosen) < count:
            for idx in np.argsort(-acts.std(axis=0)):
                idx_int = int(idx)
                if idx_int not in chosen:
                    chosen.append(idx_int)
                    if len(chosen) == count:
                        break
        return chosen[:count]

    return pick_diverse(a1, 16), pick_diverse(a2, 12)


def _extract_misclassified(clf: MLPClassifier, x_test: np.ndarray, y_test: np.ndarray, limit: int = 8) -> List[Dict]:
    """Collect diverse real MNIST test mistakes so the UI can inspect edge cases."""
    probs = clf.predict_proba(x_test)
    preds = probs.argmax(axis=1)
    wrong_indices = np.where(preds != y_test)[0]

    examples: List[Dict] = []
    seen_pairs = set()
    for idx in wrong_indices:
        actual = int(y_test[idx])
        pred = int(preds[idx])
        pair = (actual, pred)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        examples.append(
            {
                "index": int(idx),
                "actual": actual,
                "predicted": pred,
                "pred_conf": round(float(probs[idx, pred]), 4),
                "actual_prob": round(float(probs[idx, actual]), 4),
                "pixels": np.round(x_test[idx], 4).tolist(),
            }
        )
        if len(examples) >= limit:
            break
    return examples


def _extract_sample_digits(x_test: np.ndarray, y_test: np.ndarray) -> List[Dict]:
    """Pick one clean MNIST test image per digit 0..9."""
    samples = []
    for digit in range(10):
        chosen = int(np.where(y_test == digit)[0][2])
        samples.append({"digit": digit, "pixels": np.round(x_test[chosen], 4).tolist()})
    return samples


def train(epochs: int = 16, seed: int = 42) -> None:
    """Train scikit-learn MLPClassifier epoch-by-epoch and export artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    print("[train] Loading MNIST dataset via scikit-learn...")
    x_train, y_train, x_test, y_test = load_mnist()
    print(f"[train] Loaded {len(x_train):,} train and {len(x_test):,} test images.")

    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=1.2e-3,
        max_iter=1,
        warm_start=True,
        shuffle=True,
        random_state=seed,
    )

    # Suppress per-epoch max_iter=1 ConvergenceWarning since we step manually
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # Initialize weights at Epoch 0 using one sample per digit class 0..9
    init_idx = [int(np.where(y_train == d)[0][0]) for d in range(10)]
    clf.partial_fit(x_train[init_idx], y_train[init_idx], classes=np.arange(10))

    def eval_split(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        probs = clf.predict_proba(x)
        return float(log_loss(y, probs, labels=np.arange(10))), float(accuracy_score(y, probs.argmax(axis=1)))

    init_train_loss, init_train_acc = eval_split(x_train[:5000], y_train[:5000])
    init_test_loss, init_test_acc = eval_split(x_test, y_test)
    history_epochs: List[Dict] = [
        {
            "epoch": 0,
            "train_loss": round(init_train_loss, 4),
            "train_acc": round(init_train_acc, 4),
            "test_loss": round(init_test_loss, 4),
            "test_acc": round(init_test_acc, 4),
        }
    ]
    raw_snapshots: Dict[str, np.ndarray] = {"0": clf.coefs_[0].copy()}

    best_test_acc = init_test_acc
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        # Train one epoch on lightly augmented MNIST digits using warm_start=True
        x_aug = augment_images(x_train, rng) if epoch <= epochs - 2 else x_train
        clf.fit(x_aug, y_train)

        train_loss, train_acc = eval_split(x_train[:10000], y_train[:10000])
        test_loss, test_acc = eval_split(x_test, y_test)

        history_epochs.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "test_loss": round(test_loss, 4),
                "test_acc": round(test_acc, 4),
            }
        )

        if epoch in SNAPSHOT_EPOCHS:
            raw_snapshots[str(epoch)] = clf.coefs_[0].copy()

        if test_acc >= best_test_acc:
            best_test_acc = test_acc
            joblib.dump(clf, MODEL_PATH, compress=3)

        elapsed = time.perf_counter() - start_time
        print(
            f"Epoch {epoch:2d}/{epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc*100:.2f}% | "
            f"test_loss={test_loss:.4f} acc={test_acc*100:.2f}% | "
            f"{elapsed:.1f}s"
        )

    best_clf: MLPClassifier = joblib.load(MODEL_PATH)
    h1_showcase, h2_showcase = _select_showcase_neurons(best_clf, x_test, y_test)
    y_pred = best_clf.predict(x_test)
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(10))
    per_digit_acc = [round(float(cm[d, d] / max(1, cm[d].sum())), 4) for d in range(10)]

    total_params = sum(w.size for w in best_clf.coefs_) + sum(b.size for b in best_clf.intercepts_)
    metadata = {
        "architecture": {
            "input": 784,
            "hidden1": 128,
            "hidden2": 64,
            "output": 10,
            "activation": "ReLU + Softmax",
            "optimizer": "Adam (scikit-learn MLPClassifier)",
            "total_parameters": int(total_params),
        },
        "best_test_acc": round(best_test_acc, 4),
        "h1_showcase_indices": h1_showcase,
        "h2_showcase_indices": h2_showcase,
        "h1_receptive_fields": [
            np.round(best_clf.coefs_[0][:, idx], 4).tolist() for idx in h1_showcase
        ],
        "h1_biases": [round(float(best_clf.intercepts_[0][idx]), 4) for idx in h1_showcase],
        "confusion_matrix": cm.tolist(),
        "per_digit_accuracy": per_digit_acc,
        "misclassified_examples": _extract_misclassified(best_clf, x_test, y_test, limit=8),
        "epochs": history_epochs,
        "weight_snapshots": {
            ep: [np.round(w_mat[:, idx], 4).tolist() for idx in h1_showcase[:4]]
            for ep, w_mat in raw_snapshots.items()
        },
    }
    HISTORY_PATH.write_text(json.dumps(metadata), encoding="utf-8")
    SAMPLES_PATH.write_text(json.dumps(_extract_sample_digits(x_test, y_test)), encoding="utf-8")

    print(f"\n[train] Done! Best test accuracy: {best_test_acc*100:.2f}%")
    print(f"[train] Saved scikit-learn model -> {MODEL_PATH}")


if __name__ == "__main__":
    train()
