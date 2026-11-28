import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Pause, Play, RotateCcw } from 'lucide-react';
import { NeuronFilterAnimator } from './NeuronFilterAnimator';
import type { ModelInfo, PredictionResult } from '../types/network';

interface LearningStudioProps {
  modelInfo: ModelInfo | null;
  prediction: PredictionResult | null;
}

const STEPS = [
  {
    id: 0,
    num: '01',
    short: 'Pixels → Numbers',
    nextLabel: 'Neuron Equation',
  },
  {
    id: 1,
    num: '02',
    short: 'Neuron Equation',
    nextLabel: 'Neuron as Filter',
  },
  {
    id: 2,
    num: '03',
    short: 'Neuron as Filter',
    nextLabel: 'Softmax & Odds',
  },
  {
    id: 3,
    num: '04',
    short: 'Softmax & Odds',
    nextLabel: 'How It Learns',
  },
  {
    id: 4,
    num: '05',
    short: 'How It Learns',
    nextLabel: 'System Architecture',
  },
  {
    id: 5,
    num: '06',
    short: 'System Architecture',
    nextLabel: 'Restart Guide',
  },
];

const ARCH_MODULES = [
  {
    id: 'react',
    badge: 'Frontend · React + TypeScript',
    title: 'DigitBoard & NetworkVisualizer',
    detail:
      'Captures pointer strokes at 280×280, downsamples to a 56×56 ink grid, and streams debounced POST /api/predict requests while animating layer activations and SVG signal orbs.',
  },
  {
    id: 'fastapi',
    badge: 'API · FastAPI + Uvicorn',
    title: 'server.py (/api/predict)',
    detail:
      'Validates incoming grids with Pydantic, calls center-of-mass preprocessing, runs inference on the loaded scikit-learn model, and ranks top active weighted edges.',
  },
  {
    id: 'scipy',
    badge: 'Preprocessing · SciPy + Pillow',
    title: 'dataset.py (preprocess_canvas_grid)',
    detail:
      'Crops tight ink bounds, resizes proportionally to 20×20 with bicubic filtering, centers ink mass at (13.5, 13.5) inside 28×28, and smooths strokes to match MNIST.',
  },
  {
    id: 'sklearn',
    badge: 'ML Engine · scikit-learn + joblib',
    title: 'train.py → mnist_mlp.joblib',
    detail:
      'MLPClassifier (784 → 128 → 64 → 10) trained for 16 epochs on 60,000 augmented MNIST digits using Adam & ReLU, achieving 98.45% test accuracy across 109,386 weights.',
  },
];

const DEFAULT_14X14 = [
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0.2, 0.7, 0.95, 0.95, 0.95, 0.95, 0.95, 0.9, 0.5, 0, 0, 0,
  0, 0, 0.1, 0.4, 0.6, 0.6, 0.6, 0.7, 0.95, 0.95, 0.7, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0.2, 0.85, 0.9, 0.3, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0.6, 0.95, 0.5, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0.4, 0.95, 0.6, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0.2, 0.9, 0.8, 0.1, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0.7, 0.95, 0.4, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0.4, 0.95, 0.6, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0.2, 0.9, 0.85, 0.2, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0.5, 0.95, 0.5, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0.2, 0.6, 0.2, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

export const LearningStudio: React.FC<LearningStudioProps> = ({ modelInfo, prediction }) => {
  const [step, setStep] = useState(0);

  // Step 1
  const [showNumbers, setShowNumbers] = useState(true);
  const [hoveredCell, setHoveredCell] = useState<number | null>(null);

  // Step 2: Interactive neuron equation sliders
  const [x1, setX1] = useState(0.85);
  const [w1, setW1] = useState(1.2);
  const [x2, setX2] = useState(0.6);
  const [w2, setW2] = useState(-0.7);
  const [bias, setBias] = useState(-0.2);

  // Step 4
  const [temperature, setTemperature] = useState(1.0);

  // Step 4
  const epochs = modelInfo?.epochs ?? [];
  const maxEpoch = epochs.length > 0 ? epochs[epochs.length - 1].epoch : 16;
  const [epochCursor, setEpochCursor] = useState(maxEpoch);
  const [isPlayingEpochs, setIsPlayingEpochs] = useState(false);

  // Step 5
  const [selectedModule, setSelectedModule] = useState<string>('react');

  const snapshotCanvasRefs = useRef<(HTMLCanvasElement | null)[]>([null, null, null, null]);

  useEffect(() => {
    setEpochCursor(maxEpoch);
  }, [maxEpoch]);

  useEffect(() => {
    if (!isPlayingEpochs || epochs.length === 0) return;
    const timer = window.setInterval(() => {
      setEpochCursor((prev) => {
        if (prev >= maxEpoch) {
          setIsPlayingEpochs(false);
          return maxEpoch;
        }
        return prev + 1;
      });
    }, 450);
    return () => window.clearInterval(timer);
  }, [isPlayingEpochs, epochs.length, maxEpoch]);

  const grid14x14 = useMemo(() => {
    if (!prediction || prediction.empty) return DEFAULT_14X14;
    const src = prediction.normalized_image;
    const out: number[] = [];
    for (let y = 0; y < 14; y++) {
      for (let x = 0; x < 14; x++) {
        const avg =
          (src[y * 2 * 28 + x * 2] +
            src[y * 2 * 28 + x * 2 + 1] +
            src[(y * 2 + 1) * 28 + x * 2] +
            src[(y * 2 + 1) * 28 + x * 2 + 1]) /
          4;
        out.push(avg);
      }
    }
    return out;
  }, [prediction]);

  const nearestSnapshotKey = useMemo(() => {
    const snapshots = modelInfo?.weight_snapshots;
    if (!snapshots) return null;
    const keys = Object.keys(snapshots)
      .map(Number)
      .sort((a, b) => a - b);
    let best = keys[0];
    for (const k of keys) {
      if (k <= epochCursor) best = k;
    }
    return String(best);
  }, [modelInfo, epochCursor]);

  useEffect(() => {
    if (step !== 4 || !modelInfo?.weight_snapshots || !nearestSnapshotKey) return;
    const maps = modelInfo.weight_snapshots[nearestSnapshotKey];
    if (!maps) return;

    maps.forEach((weights, idx) => {
      const canvas = snapshotCanvasRefs.current[idx];
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx) return;

      const maxAbs = Math.max(...weights.map((w) => Math.abs(w)), 0.05);
      const img = ctx.createImageData(28, 28);
      for (let i = 0; i < 784; i++) {
        const norm = weights[i] / maxAbs;
        let r = 255;
        let g = 255;
        let b = 255;
        if (norm > 0) {
          r = Math.round(255 * (1 - norm) + 101 * norm);
          g = Math.round(255 * (1 - norm) + 163 * norm);
          b = Math.round(255 * (1 - norm) + 13 * norm);
        } else {
          const neg = -norm;
          r = Math.round(255 * (1 - neg) + 37 * neg);
          g = Math.round(255 * (1 - neg) + 99 * neg);
          b = Math.round(255 * (1 - neg) + 235 * neg);
        }
        img.data[i * 4 + 0] = r;
        img.data[i * 4 + 1] = g;
        img.data[i * 4 + 2] = b;
        img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    });
  }, [step, modelInfo, nearestSnapshotKey]);

  const weightedSum = x1 * w1 + x2 * w2 + bias;
  const reluOut = Math.max(0, weightedSum);

  const baseLogits =
    prediction && !prediction.empty
      ? prediction.logits
      : [-2.1, -1.8, 0.9, 5.8, -3.2, 2.4, -4.0, 1.1, 1.5, 0.2];
  const tempProbs = useMemo(() => {
    const scaled = baseLogits.map((z) => z / temperature);
    const maxZ = Math.max(...scaled);
    const exps = scaled.map((z) => Math.exp(z - maxZ));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  }, [baseLogits, temperature]);

  const rankedTemp = useMemo(
    () => tempProbs.map((p, d) => ({ d, p })).sort((a, b) => b.p - a.p),
    [tempProbs]
  );

  const currentEpochData =
    epochs.find((e) => e.epoch === epochCursor) ?? epochs[epochs.length - 1];

  const valleyProgress = maxEpoch > 0 ? epochCursor / maxEpoch : 1;
  const ballX = 24 + valleyProgress * 92;
  const normErr = (ballX - 120) / 96;
  const ballY = 128 - normErr * normErr * 98;

  const activeStepMeta = STEPS[step];
  const activeModule = ARCH_MODULES.find((m) => m.id === selectedModule) ?? ARCH_MODULES[0];

  const handleNext = () => {
    setStep((s) => (s >= STEPS.length - 1 ? 0 : s + 1));
  };

  const handlePrev = () => {
    setStep((s) => Math.max(0, s - 1));
  };

  return (
    <section className="panel learn-section" aria-label="Interactive walkthrough">
      <div className="panel-header">
        <div>
          <div className="panel-eyebrow">Guided Walkthrough · Step {step + 1} of {STEPS.length}</div>
          <h2 className="panel-title">From Your Stroke to a Prediction — &amp; How It Learned</h2>
        </div>

        <div className="walkthrough-nav">
          <button
            type="button"
            className="btn"
            onClick={handlePrev}
            disabled={step === 0}
          >
            <ArrowLeft size={14} />
            Back
          </button>
          <button type="button" className="btn btn-primary" onClick={handleNext}>
            {step === STEPS.length - 1 ? 'Restart Guide' : `Next: ${activeStepMeta.nextLabel}`}
            <ArrowRight size={14} />
          </button>
        </div>
      </div>

      {/* Unified 5-Step Progress Rail */}
      <div className="stepper-rail" role="tablist" aria-label="Walkthrough steps">
        {STEPS.map((item) => {
          const isCurrent = step === item.id;
          const isCompleted = item.id < step;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={isCurrent}
              className={`stepper-node ${isCurrent ? 'active' : ''} ${isCompleted ? 'done' : ''}`}
              onClick={() => setStep(item.id)}
            >
              <span className="stepper-num">{item.num}</span>
              <span className="stepper-label">{item.short}</span>
            </button>
          );
        })}
      </div>

      {/* STEP 1: PIXELS TO NUMBERS */}
      {step === 0 && (
        <div key="step-0" className="learn-stage step-animate">
          <div className="learn-visual-box">
            <div className="visual-bar-top">
              <span className="panel-eyebrow">
                {hoveredCell !== null
                  ? `Square (row ${Math.floor(hoveredCell / 14) + 1}, col ${(hoveredCell % 14) + 1}) = ${grid14x14[hoveredCell].toFixed(2)}`
                  : prediction && !prediction.empty
                    ? 'Your centered drawing (14×14 view)'
                    : 'Sample "7" (hover any square)'}
              </span>
              <button type="button" className="btn" onClick={() => setShowNumbers((v) => !v)}>
                {showNumbers ? 'Hide Numbers' : 'Show Numbers'}
              </button>
            </div>

            <div className="pixel-inspect-grid" onMouseLeave={() => setHoveredCell(null)}>
              {grid14x14.map((val, idx) => {
                const bg = `rgba(9, 9, 11, ${val.toFixed(2)})`;
                const textColor = val > 0.45 ? '#FFFFFF' : '#52525B';
                return (
                  <div
                    key={idx}
                    className="pixel-inspect-cell"
                    style={{
                      backgroundColor: val > 0.02 ? bg : '#FFFFFF',
                      color: textColor,
                    }}
                    onMouseEnter={() => setHoveredCell(idx)}
                  >
                    {showNumbers ? (val > 0.04 ? val.toFixed(1).replace('0.', '.') : '0') : ''}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="learn-copy-box">
            <h3>Step 1: Ink Turns Into 784 Numbers</h3>
            <p>
              A neural network reads grids of numbers, not brushstrokes. Python crops tightly around
              your drawing, scales it to 20×20, and shifts its <strong>center of mass</strong> to the
              middle of a <strong>28×28</strong> board.
            </p>
            <div className="formula-card">
              28 rows × 28 columns = 784 input values in [0.00, 1.00]
            </div>
            <ul className="takeaway-list">
              <li>
                <strong>0.00</strong> = blank square, <strong>1.00</strong> = solid ink.
              </li>
              <li>
                Centering ensures an off-center stroke still aligns with the digits the model
                studied during training.
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* STEP 2: NEURON EQUATION SLIDERS */}
      {step === 1 && (
        <div key="step-1" className="learn-stage step-animate">
          <div className="learn-visual-box">
            <svg viewBox="0 0 520 225" style={{ width: '100%', height: 'auto', display: 'block' }}>
              <path
                d="M 85 55 C 160 55, 180 110, 245 110"
                fill="none"
                stroke={w1 >= 0 ? '#65A30D' : '#2563EB'}
                strokeWidth={Math.max(1.2, Math.abs(w1) * 3)}
                className="edge-pulse"
              />
              <path
                d="M 85 165 C 160 165, 180 110, 245 110"
                fill="none"
                stroke={w2 >= 0 ? '#65A30D' : '#2563EB'}
                strokeWidth={Math.max(1.2, Math.abs(w2) * 3)}
                className="edge-pulse"
              />
              <path
                d="M 312 110 L 415 110"
                fill="none"
                stroke={reluOut > 0 ? '#84CC16' : '#A1A1AA'}
                strokeWidth={reluOut > 0 ? 3.5 : 1.5}
                className={reluOut > 0 ? 'edge-pulse' : ''}
              />

              <circle cx={65} cy={55} r={24} fill="#FFFFFF" stroke="#09090B" strokeWidth={1.6} />
              <text x={65} y={52} textAnchor="middle" fontSize="9.5" fill="#52525B">
                Top Bar
              </text>
              <text x={65} y={66} textAnchor="middle" fontSize="11.5" fontFamily="JetBrains Mono">
                x₁={x1.toFixed(1)}
              </text>

              <circle cx={65} cy={165} r={24} fill="#FFFFFF" stroke="#09090B" strokeWidth={1.6} />
              <text x={65} y={162} textAnchor="middle" fontSize="9.5" fill="#52525B">
                Low Loop
              </text>
              <text x={65} y={176} textAnchor="middle" fontSize="11.5" fontFamily="JetBrains Mono">
                x₂={x2.toFixed(1)}
              </text>

              <text x={156} y={60} fontSize="11" fontFamily="JetBrains Mono" fill="#4D7C0F">
                w₁={w1.toFixed(1)}
              </text>
              <text x={156} y={166} fontSize="11" fontFamily="JetBrains Mono" fill="#2563EB">
                w₂={w2.toFixed(1)}
              </text>

              <circle
                cx={278}
                cy={110}
                r={34}
                fill={reluOut > 0 ? '#ECFCCB' : '#F4F4F5'}
                stroke={reluOut > 0 ? '#65A30D' : '#A1A1AA'}
                strokeWidth={2.2}
              />
              <text x={278} y={104} textAnchor="middle" fontSize="11" fontWeight="700">
                Σ + b
              </text>
              <text x={278} y={122} textAnchor="middle" fontSize="12" fontFamily="JetBrains Mono">
                z={weightedSum.toFixed(2)}
              </text>

              <rect
                x={415}
                y={80}
                width={88}
                height={60}
                rx={10}
                fill={reluOut > 0 ? '#09090B' : '#FFFFFF'}
                stroke="#09090B"
                strokeWidth={1.6}
              />
              <text
                x={459}
                y={102}
                textAnchor="middle"
                fontSize="10.5"
                fill={reluOut > 0 ? '#FFFFFF' : '#52525B'}
                fontFamily="JetBrains Mono"
              >
                {reluOut > 0 ? 'GATE OPEN' : 'SILENCED'}
              </text>
              <text
                x={459}
                y={124}
                textAnchor="middle"
                fontSize="15"
                fontWeight="700"
                fill={reluOut > 0 ? '#FFFFFF' : '#09090B'}
                fontFamily="JetBrains Mono"
              >
                {reluOut.toFixed(2)}
              </text>
            </svg>

            <div className="neuron-sim-sliders">
              <div className="sim-row">
                <span>Top Bar Ink (x₁)</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={x1}
                  onChange={(e) => setX1(Number(e.target.value))}
                />
                <span className="sim-mono">{x1.toFixed(2)}</span>
              </div>
              <div className="sim-row">
                <span>Weight w₁</span>
                <input
                  type="range"
                  min={-2}
                  max={2}
                  step={0.1}
                  value={w1}
                  onChange={(e) => setW1(Number(e.target.value))}
                />
                <span className="sim-mono">{w1.toFixed(1)}</span>
              </div>
              <div className="sim-row">
                <span>Low Loop Ink (x₂)</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={x2}
                  onChange={(e) => setX2(Number(e.target.value))}
                />
                <span className="sim-mono">{x2.toFixed(2)}</span>
              </div>
              <div className="sim-row">
                <span>Weight w₂</span>
                <input
                  type="range"
                  min={-2}
                  max={2}
                  step={0.1}
                  value={w2}
                  onChange={(e) => setW2(Number(e.target.value))}
                />
                <span className="sim-mono">{w2.toFixed(1)}</span>
              </div>
              <div className="sim-row">
                <span>Bias Threshold (b)</span>
                <input
                  type="range"
                  min={-1.5}
                  max={1.5}
                  step={0.1}
                  value={bias}
                  onChange={(e) => setBias(Number(e.target.value))}
                />
                <span className="sim-mono">{bias.toFixed(1)}</span>
              </div>
            </div>
          </div>

          <div className="learn-copy-box">
            <h3>Step 2: The Single-Neuron Equation</h3>
            <p>
              Before scaling up to all 784 pixels, look at how one neuron works on just two inputs:
              multiply each input by its <strong>weight</strong>, add a <strong>bias</strong>{' '}
              threshold, and pass the total through <strong>ReLU</strong>.
            </p>
            <div className="formula-card">
              z = ({x1.toFixed(2)}×{w1.toFixed(1)}) + ({x2.toFixed(2)}×{w2.toFixed(1)}) + (
              {bias.toFixed(1)}) = {weightedSum.toFixed(2)} → ReLU = {reluOut.toFixed(2)}
            </div>
            <ul className="takeaway-list">
              <li>
                <strong>Positive weights</strong> reward matching ink; <strong>negative weights</strong>{' '}
                penalize unwanted ink.
              </li>
              <li>
                <strong>ReLU</strong> outputs <code>0</code> whenever <code>z ≤ 0</code>, silencing
                neurons that don&rsquo;t match.
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* STEP 3: NEURON FILTER OVERLAY ANIMATION */}
      {step === 2 && (
        <div key="step-2" className="learn-stage step-animate">
          <div className="learn-visual-box">
            <NeuronFilterAnimator modelInfo={modelInfo} prediction={prediction} />
          </div>

          <div className="learn-copy-box">
            <h3>Step 3: Scaling That Equation Into a 28×28 Filter</h3>
            <p>
              Now apply that exact equation across all 784 pixels at once. Every neuron in Hidden
              Layer 1 stores a learned <strong>28×28 weight map</strong> that acts as a spatial
              filter over your image:
            </p>
            <div className="formula-card">
              score = Σ (pixel[r, c] × weight[r, c]) → ReLU = max(0, score)
            </div>
            <ul className="takeaway-list">
              <li>
                <strong style={{ color: '#4D7C0F' }}>Lime patches</strong> in Panel 3 occur where
                your ink lands on positive weights—pushing the neuron&rsquo;s score up.
              </li>
              <li>
                <strong style={{ color: '#2563EB' }}>Cobalt patches</strong> occur where ink hits
                negative weights—penalizing a mismatch.
              </li>
              <li>
                Switch between the <code>+</code> and <code>−</code> neurons above to watch one
                detector fire while another is silenced by ReLU!
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* STEP 4: SOFTMAX & ODDS */}
      {step === 3 && (
        <div key="step-3" className="learn-stage step-animate">
          <div className="learn-visual-box">
            <div className="advantage-card">
              <div className="advantage-labels">
                <span style={{ color: '#4D7C0F', fontWeight: 700 }}>
                  #{rankedTemp[0].d}: {(rankedTemp[0].p * 100).toFixed(1)}%
                </span>
                <span style={{ color: '#52525B' }}>
                  Runner-up #{rankedTemp[1].d}: {(rankedTemp[1].p * 100).toFixed(1)}%
                </span>
              </div>
              <div className="eval-meter-track">
                <div
                  className="eval-meter-fill"
                  style={{ width: `${Math.round(rankedTemp[0].p * 100)}%` }}
                />
              </div>
            </div>

            <div className="brush-row" style={{ marginTop: 0, marginBottom: 14 }}>
              <span>Softmax Temperature (T)</span>
              <input
                type="range"
                min={0.4}
                max={3.0}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
              />
              <span className="sim-mono">T={temperature.toFixed(1)}</span>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
              {tempProbs.map((p, digit) => {
                const logit = baseLogits[digit];
                const isTop = digit === rankedTemp[0].d;
                return (
                  <div key={digit} className="softmax-row">
                    <span className="sim-mono" style={{ textAlign: 'left' }}>
                      #{digit}
                    </span>
                    <span className="sim-mono" style={{ color: '#52525B', fontSize: '0.73rem' }}>
                      z={logit.toFixed(1)}
                    </span>
                    <div className="softmax-track">
                      <div
                        className="softmax-fill"
                        style={{
                          width: `${Math.round(p * 100)}%`,
                          background: isTop ? '#84CC16' : '#09090B',
                        }}
                      />
                    </div>
                    <span
                      className="sim-mono"
                      style={{ color: isTop ? '#4D7C0F' : '#52525B', fontSize: '0.76rem' }}
                    >
                      {(p * 100).toFixed(1)}%
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="learn-copy-box">
            <h3>Step 4: From Raw Logits to Confidence Odds</h3>
            <p>
              Hidden Layer 2 (`64` neurons) combines simple strokes into digit parts and outputs 10
              raw scores called <strong>logits</strong>. <strong>Softmax</strong> exponentiates and
              normalizes those logits into probabilities summing to 100%.
            </p>
            <div className="formula-card">
              P(digit i) = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)
            </div>
            <ul className="takeaway-list">
              <li>
                Exponentiating amplifies small score leads into clear winners.
              </li>
              <li>
                Slide <strong>Temperature (T)</strong> to see how sharp vs. uncertain predictions
                behave on {prediction && !prediction.empty ? 'your live drawing.' : 'a sample digit.'}
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* STEP 5: HOW IT LEARNS (EPOCHS + LOSS VALLEY) */}
      {step === 4 && (
        <div key="step-4" className="learn-stage step-animate">
          <div className="learn-visual-box">
            <div className="epoch-controls">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  if (epochCursor >= maxEpoch) setEpochCursor(0);
                  setIsPlayingEpochs((p) => !p);
                }}
              >
                {isPlayingEpochs ? <Pause size={14} /> : <Play size={14} />}
                {isPlayingEpochs ? 'Pause' : 'Play Training'}
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setIsPlayingEpochs(false);
                  setEpochCursor(0);
                }}
              >
                <RotateCcw size={14} />
                Epoch 0
              </button>
              <input
                type="range"
                min={0}
                max={maxEpoch}
                value={epochCursor}
                onChange={(e) => {
                  setIsPlayingEpochs(false);
                  setEpochCursor(Number(e.target.value));
                }}
                aria-label="Training epoch slider"
              />
              <span className="sim-mono">Epoch {epochCursor}/{maxEpoch}</span>
            </div>

            <div className="charts-split">
              <svg viewBox="0 0 380 175" style={{ width: '100%', height: 'auto', display: 'block' }}>
                <rect x={36} y={14} width={332} height={128} fill="#FFFFFF" stroke="#D4D4D8" />
                <line x1={36} y1={78} x2={368} y2={78} stroke="#E4E4E7" strokeDasharray="4 4" />
                <text x={30} y={24} textAnchor="end" fontSize="9.5" fill="#71717A" fontFamily="JetBrains Mono">
                  100%
                </text>
                <text x={30} y={142} textAnchor="end" fontSize="9.5" fill="#71717A" fontFamily="JetBrains Mono">
                  0%
                </text>

                {epochs.length > 1 && (
                  <>
                    <polyline
                      fill="none"
                      stroke="#65A30D"
                      strokeWidth={2.5}
                      points={epochs
                        .filter((e) => e.epoch <= epochCursor)
                        .map((e) => {
                          const px = 36 + (e.epoch / maxEpoch) * 332;
                          const py = 142 - e.test_acc * 128;
                          return `${px},${py}`;
                        })
                        .join(' ')}
                    />
                    <polyline
                      fill="none"
                      stroke="#09090B"
                      strokeWidth={2}
                      strokeDasharray="5 3"
                      points={epochs
                        .filter((e) => e.epoch <= epochCursor)
                        .map((e) => {
                          const px = 36 + (e.epoch / maxEpoch) * 332;
                          const normLoss = Math.min(1, e.test_loss / 2.5);
                          const py = 142 - normLoss * 128;
                          return `${px},${py}`;
                        })
                        .join(' ')}
                    />
                    {currentEpochData && (
                      <circle
                        cx={36 + (currentEpochData.epoch / maxEpoch) * 332}
                        cy={142 - currentEpochData.test_acc * 128}
                        r={5}
                        fill="#84CC16"
                        stroke="#09090B"
                        strokeWidth={1.5}
                      />
                    )}
                  </>
                )}
                <text x={38} y={163} fontSize="10" fill="#4D7C0F" fontFamily="JetBrains Mono">
                  Acc: {currentEpochData ? `${(currentEpochData.test_acc * 100).toFixed(2)}%` : '—'}
                </text>
                <text x={180} y={163} fontSize="10" fill="#09090B" fontFamily="JetBrains Mono">
                  Loss: {currentEpochData ? currentEpochData.test_loss.toFixed(3) : '—'}
                </text>
              </svg>

              <svg viewBox="0 0 180 175" style={{ width: '100%', height: 'auto', display: 'block' }}>
                <rect x={8} y={14} width={164} height={128} fill="#FFFFFF" stroke="#D4D4D8" />
                <text x={90} y={30} textAnchor="middle" fontSize="9.5" fill="#52525B" fontFamily="JetBrains Mono">
                  GRADIENT DESCENT
                </text>
                <path
                  d="M 22 44 Q 116 202 160 88"
                  fill="none"
                  stroke="#A1A1AA"
                  strokeWidth={2.2}
                />
                <circle
                  cx={ballX}
                  cy={ballY}
                  r={7}
                  fill="#A3E635"
                  stroke="#09090B"
                  strokeWidth={1.8}
                  style={{ transition: 'cx 260ms ease, cy 260ms ease' }}
                />
                <text x={90} y={163} textAnchor="middle" fontSize="9.5" fill="#52525B" fontFamily="JetBrains Mono">
                  {epochCursor === 0 ? 'Random weights' : 'Rolling downhill ↓'}
                </text>
              </svg>
            </div>

            <div className="rf-evolution-row">
              {[0, 1, 2, 3].map((idx) => (
                <div key={idx} className="rf-card">
                  <canvas
                    ref={(el) => {
                      snapshotCanvasRefs.current[idx] = el;
                    }}
                    width={28}
                    height={28}
                  />
                  <span>
                    Filter #{modelInfo?.h1_showcase_indices[idx] ?? idx} (ep {nearestSnapshotKey ?? 0})
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="learn-copy-box">
            <h3>Step 5: Learning by Correcting Mistakes</h3>
            <p>
              At <strong>Epoch 0</strong>, all 109,386 weights are random static (~12% accuracy).
              Over 16 passes through 60,000 MNIST images, <strong>backpropagation</strong> measures
              how each weight contributed to an error and nudges it downhill.
            </p>
            <div className="formula-card">
              W_new = W_old − step_size × (∂Loss / ∂W)
            </div>
            <ul className="takeaway-list">
              <li>
                <strong>Adam</strong> adapts step sizes automatically so training converges smoothly
                to <strong>98.45%</strong> test accuracy.
              </li>
              <li>
                Press <strong>Play Training</strong> to watch real Hidden-1 neuron templates sharpen
                from static into arcs and strokes.
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* STEP 6: FULL SYSTEM ARCHITECTURE */}
      {step === 5 && (
        <div key="step-5" className="learn-stage step-animate">
          <div className="learn-visual-box">
            <div className="arch-flow-grid">
              {ARCH_MODULES.map((mod, idx) => (
                <button
                  key={mod.id}
                  type="button"
                  className={`arch-node ${selectedModule === mod.id ? 'active' : ''}`}
                  onClick={() => setSelectedModule(mod.id)}
                >
                  <span className="arch-index">0{idx + 1}</span>
                  <div>
                    <span className="arch-badge">{mod.badge}</span>
                    <strong className="arch-title">{mod.title}</strong>
                  </div>
                </button>
              ))}
            </div>
          </div>

          <div className="learn-copy-box">
            <h3>Step 6: {activeModule.title}</h3>
            <p>{activeModule.detail}</p>
            <div className="formula-card">{activeModule.badge}</div>
            <ul className="takeaway-list">
              <li>Click any module on the left to inspect its exact role in the pipeline.</li>
              <li>
                Vite proxies <code>/api/*</code> seamlessly to FastAPI so the React UI and Python ML
                engine operate as one app.
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* Bottom Step Footer */}
      <div className="walkthrough-footer">
        <div className="walkthrough-progress-track">
          <div
            className="walkthrough-progress-fill"
            style={{ width: `${((step + 1) / STEPS.length) * 100}%` }}
          />
        </div>
        <div className="walkthrough-nav">
          <button type="button" className="btn" onClick={handlePrev} disabled={step === 0}>
            <ArrowLeft size={14} />
            Previous
          </button>
          <button type="button" className="btn btn-primary" onClick={handleNext}>
            {step === STEPS.length - 1 ? 'Back to Step 1' : `Next: ${activeStepMeta.nextLabel}`}
            <ArrowRight size={14} />
          </button>
        </div>
      </div>
    </section>
  );
};
