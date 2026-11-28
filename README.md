# Handz — Handwritten Digit Classifier & Neural Observatory

**Handz** is a full-stack machine learning web application and educational visualizer for handwritten digit recognition (`0–9`). Designed in a crisp **Chess Light Mode** editorial interface (**White `#FFFFFF`**, **Jet Black `#09090B`**, **Lime `#84CC16` / `#A3E635`** for excitatory signals, and **Cobalt Blue `#2563EB`** for inhibitory signals), it lets users draw digits on an interactive 8×8 chessboard canvas and watch pixel normalization, hidden-layer activations, weighted signal orbs, and class probabilities unfold in real time—alongside a 6-step visual walkthrough, filter atlas, confusion matrix, and real error gallery.

---

## Table of Contents
1. [Problem Statement & Goals](#problem-statement--goals)
2. [Complete Libraries Reference (What Each Library Does & Why)](#complete-libraries-reference-what-each-library-does--why)
3. [System Architecture & End-to-End Flow](#system-architecture--end-to-end-flow)
4. [Neural Network Theory & Math Used](#neural-network-theory--math-used)
5. [Image Preprocessing Pipeline (Why Mouse Drawings Need Normalization)](#image-preprocessing-pipeline-why-mouse-drawings-need-normalization)
6. [Training Pipeline & Verified Results](#training-pipeline--verified-results)
7. [Frontend Visualizers & Interactive Lessons](#frontend-visualizers--interactive-lessons)
8. [REST API Reference](#rest-api-reference)
9. [Project Structure & Setup](#project-structure--setup)
10. [Viva Preparation — Frequently Asked Questions & Answers](#viva-preparation--frequently-asked-questions--answers)

---

## Problem Statement & Goals

Neural networks often act like opaque "black boxes": a user draws a digit, receives a prediction, and sees nothing of *how* pixels became numbers, *which* internal neurons activated, or *how* weights changed during training.

**Handz** solves this with two tightly integrated halves:
1. **Clean Python ML Backend**: Trains a Multi-Layer Perceptron (`784 → 128 → 64 → 10`) on the 70,000-image MNIST dataset using `scikit-learn`, persists the trained model with `joblib`, and serves real-time inference, internal neuron telemetry, receptive fields, and confusion metrics via `FastAPI`.
2. **Interactive Chess Light Mode Frontend**: Provides an 8×8 chessboard drawing surface with Pen/Eraser tools and multi-stroke wave debouncing, a live animated SVG forward-pass network (with `<animateMotion>` traveling signal orbs), a **6-step Learning Studio** featuring an animated **28×28 Neuron Filter Scanline Inspector**, a **16-neuron Hidden-1 Filter Atlas**, a **10×10 Confusion Matrix**, a **Hardest Mistakes Gallery**, and a **Tech Stack Dossier**.

---

## Complete Libraries Reference (What Each Library Does & Why)

### Backend Libraries (`backend/requirements.txt`)

| Library | Specific APIs / Symbols Used | Exact Role in This Project | Why Chosen |
| :--- | :--- | :--- | :--- |
| **`scikit-learn`** | `MLPClassifier`, `fetch_openml`, `accuracy_score`, `log_loss`, `confusion_matrix`, `ConvergenceWarning` | **Core ML engine**: downloads MNIST (`mnist_784`), trains the `784 → 128 → 64 → 10` neural network with Adam & ReLU (`warm_start=True` for epoch-by-epoch stepping), computes predictions (`predict_proba`), and evaluates cross-entropy loss, confusion matrix, and per-digit accuracy. | Industry-standard Python ML library; provides a battle-tested, readable `MLPClassifier` while exposing `clf.coefs_` and `clf.intercepts_` for layer-by-layer inspection. |
| **`joblib`** | `joblib.dump(..., compress=3)`, `joblib.load(...)` | **Model persistence**: serializes the trained `MLPClassifier` (`mnist_mlp.joblib`) after training and deserializes it into memory when FastAPI starts. | Official persistence tool recommended by `scikit-learn`; handles large NumPy weight arrays faster and more compactly than standard `pickle`. |
| **`numpy`** | `np.ndarray`, `@` (matrix multiply), `np.maximum`, `np.clip`, `np.argsort`, `np.argpartition`, `np.random.default_rng` | **Numerical & tensor math**: reshapes `28×28` images, computes hidden-layer ReLU activations (`np.maximum(0, x @ W + b)`) and logits from `clf.coefs_`, pools `4×4` spatial sectors, and finds top weighted edges via `argpartition`. | Vectorized C-backed array operations keep inference latency under a few milliseconds. |
| **`scipy`** | `scipy.ndimage.center_of_mass`, `gaussian_filter`, `rotate`, `shift` | **Image geometry & augmentation**: centers user-drawn digits by ink center-of-mass (`(13.5, 13.5)`), smooths canvas strokes (`sigma=0.45`) to match MNIST anti-aliasing, and applies `±8°` rotations / `±1.5px` shifts during training. | Provides precise sub-pixel affine interpolation and center-of-mass calculation without needing OpenCV. |
| **`pillow` (`PIL`)** | `Image.fromarray`, `Image.Resampling.BICUBIC` | **Proportional resizing**: scales the tightly cropped drawing bounding box so its longest dimension equals `20px` while preserving aspect ratio. | High-quality bicubic downsampling produces clean anti-aliased strokes matching MNIST formatting. |
| **`fastapi`** | `FastAPI`, `HTTPException`, `CORSMiddleware` | **REST API framework**: defines `/api/health`, `/api/model-info`, `/api/sample-digits`, and `/api/predict`, handles JSON serialization, input validation, and automatic artifact reloading on `training_history.json` modification. | Fast, automatic OpenAPI docs (`/docs`), clean type-checked endpoints. |
| **`pydantic`** | `BaseModel`, `Field` | **Request schema validation**: validates incoming `PredictRequest` payloads (`grid`, `pixels`, `already_normalized`). | Integrates natively with FastAPI to reject malformed inputs with clear `422`/`400` errors. |
| **`uvicorn`** | `uvicorn.run(..., ws="none")` | **ASGI web server**: runs the FastAPI application on `127.0.0.1:8000` (`--ws none` disables unused WebSocket protocol loading). | Lightweight, high-performance production ASGI server for FastAPI. |

### Frontend Libraries (`frontend/package.json`)

| Library | Specific APIs / Features Used | Exact Role in This Project | Why Chosen |
| :--- | :--- | :--- | :--- |
| **`react` & `react-dom`** | `useState`, `useEffect`, `useRef`, `useMemo`, `useCallback` | **UI state & rendering**: manages canvas pointer strokes, live & settled inference requests, SVG layer coordinates, epoch playback timers, scanline animations, and interactive lesson sliders. | Declarative component model keeps canvas refs, SVG animations, and API state cleanly separated. |
| **`typescript`** | Static interfaces (`PredictionResult`, `ModelInfo`, `EdgeSignal`, `MisclassifiedExample`, `SampleDigit`) | **Type safety**: verifies API contracts between FastAPI JSON responses and React components at compile time (`tsc -b`). | Catches payload mismatches and null-state edge cases before runtime. |
| **`vite` & `@vitejs/plugin-react`** | `defineConfig`, `server.proxy`, HMR, production bundler | **Build tool & dev proxy**: serves the frontend on port `5173`, proxies `/api/*` requests to FastAPI on port `8000` (eliminating CORS issues), and bundles optimized production assets. | Instant Hot Module Replacement during development and fast Rollup production builds. |
| **`lucide-react`** | `Pen`, `Eraser`, `Trash2`, `Undo2`, `Play`, `Pause`, `RotateCcw`, `Sparkles`, `ArrowLeft`, `ArrowRight` | **Vector iconography**: crisp, accessible UI icons for board drawing tools, cascade replay, scanline player, and guided walkthrough navigation. | Lightweight tree-shakable SVG icons that match clean editorial line weights. |
| **Native Web Platform APIs** | HTML5 `<canvas>` (`getImageData`, `putImageData`, `PointerEvent`), SVG `<animateMotion>`, CSS Grid & Custom Properties | **Drawing & 60fps animation**: renders an 8×8 chessboard ink surface, paints `28×28` receptive-field canvases, runs the live dot-product scanline animator, and animates traveling signal orbs along Bezier curves. | Zero extra charting/animation library bloat; smooth GPU-accelerated motion and `prefers-reduced-motion` support. |

---

## System Architecture & End-to-End Flow

```text
┌────────────────────────────────────┐       POST /api/predict        ┌──────────────────────────────────────┐
│        React + Vite Frontend       │ ─────────────────────────────▶ │        FastAPI Backend (server.py)   │
│        (Chess Light Mode UI)       │                                │                                      │
│                                    │ ◀───────────────────────────── │ 1. preprocess_canvas_grid()          │
│ • DigitBoard (8×8 Board, Pen/Erase)│  predicted_digit, confidence,  │    crop → 20×20 scale → COM shift    │
│ • NetworkVisualizer (SVG + Orbs)   │  28×28 image, probs, logits,   │ 2. clf.predict_proba(x)              │
│ • LearningStudio (6-Step Guide)    │  h1, h2, top weighted edges    │ 3. hidden_activations(clf, x)        │
│ • FilterAtlas / Confusion / Errors │                                │    via activations.py (coefs_/b)     │
└────────────────────────────────────┘                                └──────────────────────────────────────┘
                                                                                        ▲
                                                                                        │ joblib.load()
                                                                      ┌──────────────────────────────────────┐
                                                                      │        Saved Artifacts (artifacts/)  │
                                                                      │ • mnist_mlp.joblib (trained model)   │
                                                                      │ • training_history.json (+ CM/biases)│
                                                                      │ • sample_digits.json                 │
                                                                      └──────────────────────────────────────┘
```

### Request Lifecycle (When You Draw a Digit)
1. **Pointer Capture & Ink Mask (`DigitBoard.tsx`)**: Drawing on the `280×280` canvas over the 8×8 chessboard grid updates ink pixels via **Pen** or **Eraser**, and `extractGrid()` downsamples the alpha channel into a `56×56` floating-point matrix (`[0.0, 1.0]`).
2. **Live Prediction & Settle Wave Debounce (`DigitBoard.tsx` + `App.tsx`)**: While dragging, React streams throttled (`65ms`) `POST /api/predict` requests so verdict numbers update continuously. When all strokes settle for `450ms` (or immediately on MNIST sample selection), `fromStrokeEnd=true` fires the full 4-stage wave cascade without cutting off multi-stroke digits (`4`, `5`, `7`, `8`).
3. **MNIST Normalization (`dataset.py`)**: FastAPI calls `preprocess_canvas_grid()`, converting the `56×56` drawing into a centered, Gaussian-smoothed `28×28` image matching MNIST's distribution.
4. **Inference & Telemetry (`server.py` + `activations.py`)**:
   - `net.clf.predict_proba(x)` computes Softmax probabilities for digits `0–9`.
   - `hidden_activations(net.clf, x)` uses `clf.coefs_` (`W1, W2, W3`) and `clf.intercepts_` (`b1, b2, b3`) to compute exact Hidden-1 (`128`), Hidden-2 (`64`), and raw logit (`10`) vectors.
   - `_top_edges()` ranks the strongest active pathways (`source_activation × weight`) so the SVG diagram animates real signal flow rather than arbitrary lines.
5. **Animated Rendering (`NetworkVisualizer.tsx`)**: React renders the `28×28` centered preview, triggers the 4-stage cascade, animates traveling `<animateMotion>` orbs (`#65A30D` lime excitatory, `#2563EB` cobalt inhibitory) along top pathways, and updates the 10 output confidence bars.

---

## Neural Network Theory & Math Used

Our model is a **4-layer Multi-Layer Perceptron (MLP)** with **109,386 trainable parameters**:

| Layer | Shape | Formula / Activation | Parameters (`W + b`) | Purpose |
| :--- | :---: | :--- | :---: | :--- |
| **Input (`x`)** | `784` (`28×28`) | Normalized pixel intensity ∈ `[0, 1]` | `0` | Raw spatial ink values |
| **Hidden 1 (`a₁`)** | `128` | `a₁ = ReLU(x · W₁ + b₁)` | `784×128 + 128 = 100,480` | Detects local edges, arcs, bars, diagonals |
| **Hidden 2 (`a₂`)** | `64` | `a₂ = ReLU(a₁ · W₂ + b₂)` | `128×64 + 64 = 8,256` | Combines strokes into loops, stems, corners |
| **Output (`p`)** | `10` (`0–9`) | `p = Softmax(a₂ · W₃ + b₃)` | `64×10 + 10 = 650` | Converts raw logits into probabilities summing to `1.0` |
| **Total** | — | — | **`109,386`** | Full classifier |

### Key Concepts
- **ReLU (`max(0, z)`)**: Prevents vanishing gradients and introduces non-linearity; neurons with negative weighted sums output `0` (stay silenced).
- **Softmax (`exp(zᵢ) / Σⱼ exp(zⱼ)`)**: Exponentiates raw output scores (`logits`) and normalizes them into a clean probability distribution across digits `0–9`.
- **Cross-Entropy Loss (`log_loss`)**: Penalizes confident wrong guesses heavily (`-log(p_true)`), driving gradients during backpropagation.
- **L2 Regularization (`alpha=1e-4`)**: Adds a small penalty on large weights so individual noisy pixels cannot dominate and cause overfitting.
- **Adam Optimizer (`solver="adam"`)**: Maintains adaptive per-weight momentum and scaling estimates (`learning_rate_init=1.2e-3`, `batch_size=128`) for fast, stable convergence.

---

## Image Preprocessing Pipeline (Why Mouse Drawings Need Normalization)

In the MNIST dataset, digits are **not** drawn randomly inside a `28×28` box—every glyph is scaled into a `20×20` box and centered by its **center of mass** within `28×28`. Without matching that preprocessing, an off-center or small mouse drawing would drop sharply in accuracy.

`preprocess_canvas_grid()` in [dataset.py](file:///home/dannywits/Projects/handz/backend/dataset.py) performs four steps:
1. **Bounding-Box Crop**: Finds pixels with ink `> 0.05` and crops tightly around the digit.
2. **Proportional `20×20` Resize**: Scales the crop with Pillow `BICUBIC` resampling so `max(height, width) = 20`.
3. **Center-of-Mass Shift**: Computes `(cy, cx) = scipy.ndimage.center_of_mass(canvas)` and shifts the image so the ink center of mass lands at `(13.5, 13.5)` in the `28×28` frame.
4. **Gaussian Anti-Aliasing**: Applies `gaussian_filter(canvas, sigma=0.45)` and contrast normalization so crisp canvas strokes resemble scanned MNIST handwriting.

---

## Training Pipeline & Verified Results

[train.py](file:///home/dannywits/Projects/handz/backend/train.py) runs a 16-epoch training loop using `MLPClassifier(..., warm_start=True, max_iter=1)`:
- **Dataset**: MNIST (`mnist_784` via `fetch_openml`), split into **60,000 training** and **10,000 unseen test** images.
- **Data Augmentation**: `augment_images()` applies random rotations (`±8°`) and shifts (`±1.5px`) to half of the training images per epoch (`epochs 1–14`) so the classifier tolerates real-world mouse tilt and wobble.
- **Showcase Neuron Selection**: `_select_showcase_neurons()` selects 16 Hidden-1 and 12 Hidden-2 neurons with high class-specific responses across digits `0–9`, ensuring the frontend graph lights up expressively for every digit.
- **Evaluation Telemetry Export**: Computes the full `10×10` test confusion matrix, per-digit accuracies (`0–9`), Hidden-1 biases (`h1_biases`), and 8 diverse misclassified MNIST test examples (`_extract_misclassified()`).

### Recorded Metrics (`backend/artifacts/training_history.json`)
| Checkpoint | Train Accuracy | Test Accuracy | Test Log-Loss |
| :--- | :---: | :---: | :---: |
| **Epoch 0** (untrained baseline) | 12.38% | 12.45% | 2.3303 |
| **Epoch 1** | 95.88% | 95.60% | 0.1408 |
| **Epoch 7** | 98.73% | 98.10% | 0.0566 |
| **Epoch 13** (best test accuracy) | 99.14% | **98.45%** | **0.0474** |
| **Epoch 16** (final) | 99.55% | 98.44% | 0.0554 |

Top test-set confusion pairs on the 10,000-image benchmark: `5 → 3` (12), `9 → 7` (8), `5 → 8` (6), `4 → 9` (6), and `2 → 0` (6).

---

## Frontend Visualizers & Interactive Lessons

1. **Top Masthead, Hero Spec Strip & Commentary Bar (`App.tsx`)**:
   - Sticky navigation linking **Live Board**, **How It Learns**, **Filter Atlas**, **Confusion Matrix**, **Mistakes**, and **Dossier**.
   - Hero spec strip showing **`60,000`** training digits, **`10,000`** unseen test digits, **`109,386`** trained weights, and **`98.45%`** test accuracy.
   - Commentary bar translates predictions into chess status pills (**Opening Position**, **Decisive Move** ≥ 90%, **Sharp Position** < 90%) paired with a live confidence bar.
2. **Digit Board (`DigitBoard.tsx`)**:
   - True **8×8 chessboard grid** (`a–h` / `1–8` coordinates) with **Pen** and **Eraser** tools, **Undo**, **Clear**, adjustable **Pen/Eraser Size** slider, MNIST Test Samples (`0–9`), live `28×28` centered preview, and a `450ms` settle timer so multi-stroke digits animate smoothly.
3. **Live Forward-Pass Network (`NetworkVisualizer.tsx`)**:
   - Aligned `Replay Wave` trigger + `784 → 128 → 64 → 10` SVG layout with sorted Bezier edges and `<animateMotion>` traveling signal orbs (**Lime `#65A30D`** for excitatory positive signals, **Cobalt Blue `#2563EB`** for inhibitory negative signals).
   - Hovering any **Hidden-1** node renders its real `28×28` learned weight template in the inspector strip and isolates its active connections; hovering/clicking any **Output (`0–9`)** digit isolates its supporting Hidden-2 pathways.
4. **Learning Studio (`LearningStudio.tsx` + `NeuronFilterAnimator.tsx`) — 6-Step Guided Walkthrough**:
   - **Step 01 · Pixels → Numbers**: Hoverable `14×14` numerical pixel matrix synced live to your drawing.
   - **Step 02 · Neuron Equation**: Interactive sliders for `x₁, w₁, x₂, w₂, b` with SVG computation and `GATE OPEN` / `SILENCED` ReLU gate feedback.
   - **Step 03 · Neuron as Filter**: 3-canvas **28×28 scanline animator** displaying `(1) Input Digit (x)`, `(2) Neuron Filter (w + b₁)`, and `(3) Overlap Match (x · w)` row-by-row with running dot-product readout and ReLU result.
   - **Step 04 · Softmax & Odds**: Temperature (`T`) slider + Top-2 advantage bar driven by live output logits.
   - **Step 05 · How It Learns**: Interactive `Epoch 0 → 16` player combining real accuracy/log-loss curves, an animated gradient-descent valley ball, and 4 evolving Hidden-1 receptive-field snapshots.
   - **Step 06 · System Architecture**: Interactive 4-module pipeline explorer (`DigitBoard & NetworkVisualizer`, `server.py`, `dataset.py`, `train.py → mnist_mlp.joblib`).
5. **Hidden-1 Filter Atlas (`FilterAtlasSection.tsx`)**:
   - Displays all 16 showcase `28×28` Hidden-1 weight templates (Lime excitatory ink patterns vs Cobalt inhibitory regions) alongside live activation intensities.
6. **Confusion Matrix & Error Analysis (`ConfusionMatrixSection.tsx`)**:
   - Full `10×10` test confusion matrix, Per-Digit Test Accuracy bars (`0–9`), and most common misclassification counts.
7. **Hardest Mistakes Gallery (`HardestMistakesSection.tsx`)**:
   - Showcases 8 real misclassified MNIST test digits with true label vs predicted probability; clicking any card loads that image directly onto the live `DigitBoard` to inspect why the network hesitated.
8. **Model & Tech Stack Dossier (`TechDossierSection.tsx`)**:
   - Compact layer specification table (`Input 784`, `Hidden 1 128`, `Hidden 2 64`, `Output 10`) paired with library responsibilities.

---

## REST API Reference

Base URL (proxied by Vite at `/api`): `http://127.0.0.1:8000`

- **`GET /api/health`** — Returns backend status, model type (`scikit-learn MLPClassifier`), test accuracy, and parameter count.
- **`GET /api/model-info`** — Returns architecture metadata, 17 epoch history points (`0..16`), `h1_receptive_fields` (`16 × 784`), `h1_biases`, `confusion_matrix`, `per_digit_accuracy`, `misclassified_examples`, and `weight_snapshots`.
- **`GET /api/sample-digits`** — Returns 10 MNIST test-set samples (`0–9`) with 784-length pixel arrays.
- **`POST /api/predict`** — Accepts `{ "grid": number[][], "already_normalized": false }` or `{ "pixels": number[784], "already_normalized": true }`. Returns `predicted_digit`, `confidence`, `normalized_image`, `probabilities`, `logits`, `h1_activations`, `h1_raw`, `h2_activations`, `h2_raw`, `edges_in_h1`, `edges_h1_h2`, and `edges_h2_out`.

---

## Project Structure & Setup

```text
handz/
├── README.md
├── doc.pdf                               # Practical viva record filled for Handz
├── start.sh                              # One-command launcher (venv + train if needed + API + UI)
├── .gitignore
├── backend/
│   ├── requirements.txt
│   ├── activations.py                    # Shared ReLU + logit layer extraction helper
│   ├── dataset.py                        # fetch_openml loader, augmentation, center-of-mass preprocessing
│   ├── train.py                          # MLPClassifier trainer + joblib/JSON artifact & CM exporter
│   ├── server.py                         # FastAPI inference & neural telemetry server
│   ├── data/                             # Cached OpenML dataset (gitignored)
│   └── artifacts/
│       ├── mnist_mlp.joblib              # Saved scikit-learn MLPClassifier
│       ├── training_history.json         # Epoch metrics, filters, biases, CM & mistakes
│       └── sample_digits.json            # 10 MNIST test samples
└── frontend/
    ├── index.html
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    └── src/
        ├── App.tsx
        ├── main.tsx
        ├── types/network.ts
        ├── styles/theme.css
        └── components/
            ├── DigitBoard.tsx
            ├── NetworkVisualizer.tsx
            ├── LearningStudio.tsx
            ├── NeuronFilterAnimator.tsx
            ├── FilterAtlasSection.tsx
            ├── ConfusionMatrixSection.tsx
            ├── HardestMistakesSection.tsx
            └── TechDossierSection.tsx
```

### Quick Start
```bash
chmod +x start.sh
./start.sh
```
Open **`http://localhost:5173`**.

### Manual Commands
```bash
# Backend
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py
.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8000 --ws none

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```

---

## Viva Preparation — Frequently Asked Questions & Answers

**1. What problem does Handz solve?**
It solves handwritten digit classification (`0–9`) while making the neural network's internal computations—pixel normalization, hidden-layer activations, learned stroke templates, and softmax confidence—visible and intuitive in real time.

**2. Why did you choose an MLP (`784 → 128 → 64 → 10`) with `scikit-learn` instead of a deep CNN?**
- An MLP achieves **98.45%** accuracy on MNIST with only **109,386** parameters and runs inference in milliseconds on CPU without requiring heavy deep-learning GPU dependencies.
- Crucially for visualization, every Hidden-1 neuron connects directly to all `784` (`28×28`) pixels, meaning its learned weight column (`clf.coefs_[0][:, i]`) can be reshaped directly into a human-readable `28×28` stroke template.

**3. Why does preprocessing matter so much for hand-drawn digits?**
MNIST digits are centered by center-of-mass inside a `20×20` box within `28×28`. If a user draws a small or off-center digit on a `280×280` canvas without cropping and centering it, the wrong input neurons receive the ink. `preprocess_canvas_grid()` replicates MNIST's exact geometric alignment.

**4. How do you extract hidden layer activations from `scikit-learn`'s `MLPClassifier`?**
`MLPClassifier` exposes its learned weight matrices in `clf.coefs_` (`[W1, W2, W3]`) and bias vectors in `clf.intercepts_` (`[b1, b2, b3]`). In [activations.py](file:///home/dannywits/Projects/handz/backend/activations.py), `hidden_activations()` computes `a1 = np.maximum(0, x @ W1 + b1)`, `a2 = np.maximum(0, a1 @ W2 + b2)`, and `logits = a2 @ W3 + b3`, while `clf.predict_proba(x)` provides the final Softmax probabilities.

**5. Why did you use `warm_start=True` and `max_iter=1` in `train.py`?**
By default, `MLPClassifier.fit()` runs all epochs internally and only exposes final weights at the end. Setting `warm_start=True, max_iter=1` lets us step through **one epoch at a time**, apply fresh affine augmentation each epoch, record real per-epoch `log_loss` and `accuracy_score`, and capture weight snapshots (`Epoch 0, 1, 3, 7, 12, 16`) for the frontend's learning animation.

**6. How does the model learn during training?**
At Epoch 0, weights are barely initialized (12.45% test accuracy). On each mini-batch of 128 images, the network computes predictions, measures error using **cross-entropy loss**, computes error gradients backwards through each layer (**backpropagation**), and updates all 109,386 parameters using the **Adam** optimizer to minimize loss.

**7. Why use `joblib` instead of `pickle` or JSON for the model?**
`joblib.dump` is optimized for Python objects containing large contiguous NumPy arrays (`coefs_`, `intercepts_`) and supports fast compression (`compress=3`), whereas JSON would be huge and slow to parse.

**8. Why does `uvicorn` run with `--ws none`?**
This application only uses standard HTTP REST endpoints (`GET`/`POST`), not WebSockets. Passing `--ws none` prevents Uvicorn from loading unused WebSocket protocol dependencies that can conflict with older system-installed packages.

**9. How does the frontend handle multi-stroke digits without cutting off mid-draw?**
`DigitBoard.tsx` separates fast prediction polling (`65ms` throttle during strokes so probabilities stay responsive) from the animated wave trigger: a `450ms` settle timer (`cancelPendingWave`) waits until the user finishes multiple strokes (such as crossing a `4`, `5`, or `7`) before launching the forward-pass signal wave.

**10. How are the animated edges in the network graph chosen?**
Drawing all `784×128 + 128×64 + 64×10` connections would be an unreadable hairball. Instead, `server.py` selects 16 diverse Hidden-1 neurons and 12 Hidden-2 neurons, pools the `28×28` board into 16 (`4×4`) spatial sectors, and ranks `source_activation × weight` to animate the strongest excitatory (Lime) and inhibitory (Cobalt) pathways.
