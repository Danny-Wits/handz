"""
FastAPI Inference & Neural Telemetry Server
===========================================
Loads the trained scikit-learn `MLPClassifier` (`mnist_mlp.joblib`) and
exposes endpoints for live digit prediction, layer activations, and training
history telemetry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.neural_network import MLPClassifier

from activations import hidden_activations
from dataset import preprocess_canvas_grid

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "mnist_mlp.joblib"
HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
SAMPLES_PATH = ARTIFACTS_DIR / "sample_digits.json"

app = FastAPI(
    title="Handz MNIST Classifier API",
    description="scikit-learn MLPClassifier inference and activation telemetry.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    grid: Optional[List[List[float]]] = Field(default=None, description="2D canvas intensity grid in [0, 1]")
    pixels: Optional[List[float]] = Field(default=None, description="Flat 784-element 28x28 vector in [0, 1]")
    already_normalized: bool = Field(default=False)


class NetworkState:
    def __init__(self) -> None:
        if not MODEL_PATH.exists() or not HISTORY_PATH.exists():
            raise RuntimeError("Trained model artifacts not found. Run `python train.py` first.")
        self.clf: MLPClassifier = joblib.load(MODEL_PATH)
        self.history_mtime: float = HISTORY_PATH.stat().st_mtime
        self.history: Dict[str, Any] = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        self.samples: List[Dict[str, Any]] = (
            json.loads(SAMPLES_PATH.read_text(encoding="utf-8")) if SAMPLES_PATH.exists() else []
        )
        self.h1_indices: List[int] = self.history["h1_showcase_indices"]
        self.h2_indices: List[int] = self.history["h2_showcase_indices"]


state: Optional[NetworkState] = None


def get_state() -> NetworkState:
    global state
    if state is None:
        state = NetworkState()
    elif HISTORY_PATH.exists() and HISTORY_PATH.stat().st_mtime != state.history_mtime:
        state = NetworkState()
    return state


@app.on_event("startup")
def startup_event() -> None:
    get_state()


def _normalize_activations(arr: np.ndarray) -> List[float]:
    peak = float(np.max(arr))
    if peak <= 1e-6:
        return [0.0] * len(arr)
    return [round(float(v / peak), 4) for v in arr]


def _top_edges(src_acts: np.ndarray, weights_sub: np.ndarray, max_edges: int = 32) -> List[Dict[str, Any]]:
    """Compute strongest active weighted pathways (activation * weight) between two layers."""
    contrib = src_acts[:, None] * weights_sub
    flat_abs = np.abs(contrib).ravel()
    top_k = min(max_edges, flat_abs.size)
    top_flat = np.argpartition(-flat_abs, top_k - 1)[:top_k]
    top_flat = top_flat[np.argsort(-flat_abs[top_flat])]

    peak = float(flat_abs[top_flat[0]]) if top_k > 0 and flat_abs[top_flat[0]] > 1e-6 else 1.0
    n_dst = weights_sub.shape[1]
    edges: List[Dict[str, Any]] = []
    for flat_i in top_flat:
        val = float(contrib.ravel()[flat_i])
        if abs(val) < 1e-5:
            continue
        edges.append(
            {
                "src": int(flat_i // n_dst),
                "dst": int(flat_i % n_dst),
                "strength": round(abs(val) / peak, 4),
                "positive": val >= 0.0,
            }
        )
    return edges


@app.get("/api/health")
def health() -> Dict[str, Any]:
    net = get_state()
    return {
        "status": "ok",
        "backend": "scikit-learn MLPClassifier",
        "test_accuracy": net.history["best_test_acc"],
        "parameters": net.history["architecture"]["total_parameters"],
    }


@app.get("/api/model-info")
def model_info() -> Dict[str, Any]:
    return get_state().history


@app.get("/api/sample-digits")
def sample_digits() -> List[Dict[str, Any]]:
    return get_state().samples


@app.post("/api/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    net = get_state()

    if req.grid is not None:
        raw_grid = np.asarray(req.grid, dtype=np.float32)
        img_28 = raw_grid if req.already_normalized and raw_grid.shape == (28, 28) else preprocess_canvas_grid(raw_grid)
    elif req.pixels is not None:
        if len(req.pixels) != 784:
            raise HTTPException(status_code=400, detail="pixels must have length 784")
        raw_grid = np.asarray(req.pixels, dtype=np.float32).reshape(28, 28)
        img_28 = raw_grid if req.already_normalized else preprocess_canvas_grid(raw_grid)
    else:
        raise HTTPException(status_code=400, detail="Provide either 'grid' or 'pixels'")

    if float(img_28.max()) < 0.05:
        return {
            "empty": True,
            "predicted_digit": None,
            "confidence": 0.0,
            "normalized_image": [0.0] * 784,
            "probabilities": [0.0] * 10,
            "logits": [0.0] * 10,
            "h1_activations": [0.0] * len(net.h1_indices),
            "h1_raw": [0.0] * len(net.h1_indices),
            "h2_activations": [0.0] * len(net.h2_indices),
            "h2_raw": [0.0] * len(net.h2_indices),
            "edges_in_h1": [],
            "edges_h1_h2": [],
            "edges_h2_out": [],
        }

    x = img_28.reshape(1, 784)
    probs = net.clf.predict_proba(x)[0]
    a1_batch, a2_batch, logits_batch = hidden_activations(net.clf, x)
    a1, a2, logits = a1_batch[0], a2_batch[0], logits_batch[0]

    pred_digit = int(np.argmax(probs))
    confidence = float(probs[pred_digit])

    h1_sub = a1[net.h1_indices]
    h2_sub = a2[net.h2_indices]

    W1, W2, W3 = net.clf.coefs_
    sectors_4x4 = img_28.reshape(4, 7, 4, 7).mean(axis=(1, 3)).ravel()
    w1_sectors = (
        W1[:, net.h1_indices]
        .reshape(4, 7, 4, 7, len(net.h1_indices))
        .mean(axis=(1, 3))
        .reshape(16, len(net.h1_indices))
    )
    w2_sub = W2[np.ix_(net.h1_indices, net.h2_indices)]
    w3_sub = W3[net.h2_indices, :]

    return {
        "empty": False,
        "predicted_digit": pred_digit,
        "confidence": round(confidence, 4),
        "normalized_image": np.round(img_28.ravel(), 4).tolist(),
        "probabilities": [round(float(p), 4) for p in probs],
        "logits": [round(float(l), 3) for l in logits],
        "h1_activations": _normalize_activations(h1_sub),
        "h1_raw": [round(float(v), 3) for v in h1_sub],
        "h2_activations": _normalize_activations(h2_sub),
        "h2_raw": [round(float(v), 3) for v in h2_sub],
        "edges_in_h1": _top_edges(sectors_4x4, w1_sectors, max_edges=28),
        "edges_h1_h2": _top_edges(h1_sub, w2_sub, max_edges=32),
        "edges_h2_out": _top_edges(h2_sub, w3_sub, max_edges=28),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, ws="none")
