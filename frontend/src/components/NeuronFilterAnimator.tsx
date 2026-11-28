import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import type { ModelInfo, PredictionResult } from '../types/network';

interface NeuronFilterAnimatorProps {
  modelInfo: ModelInfo | null;
  prediction: PredictionResult | null;
}

// Crisp 28x28 sample "7" used when the user hasn't drawn on the board yet
function buildDefault28x28(): number[] {
  const small14 = [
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
  const out = new Array(784).fill(0);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      out[y * 28 + x] = small14[Math.floor(y / 2) * 14 + Math.floor(x / 2)];
    }
  }
  return out;
}

const DEFAULT_28X28 = buildDefault28x28();

export const NeuronFilterAnimator: React.FC<NeuronFilterAnimatorProps> = ({
  modelInfo,
  prediction,
}) => {
  const inputCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const filterCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const matchCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [scanRow, setScanRow] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);

  const imagePixels = useMemo(() => {
    if (prediction && !prediction.empty && prediction.normalized_image.length === 784) {
      return prediction.normalized_image;
    }
    return DEFAULT_28X28;
  }, [prediction]);

  const neuronFields = modelInfo?.h1_receptive_fields ?? [];
  const neuronBiases = modelInfo?.h1_biases ?? [];
  const showcaseIds = modelInfo?.h1_showcase_indices ?? [];

  // Rank the 8 showcase neurons by ReLU score (including bias) on the current image
  const neuronChoices = useMemo(() => {
    return neuronFields.slice(0, 8).map((weights, idx) => {
      let sum = neuronBiases[idx] ?? 0;
      for (let i = 0; i < 784; i++) {
        sum += imagePixels[i] * weights[i];
      }
      return {
        idx,
        neuronId: showcaseIds[idx] ?? idx,
        totalDot: sum,
      };
    });
  }, [neuronFields, neuronBiases, showcaseIds, imagePixels]);

  // Default to the strongest matching neuron among the 8 shown when image changes
  useEffect(() => {
    if (neuronChoices.length === 0) return;
    let bestIdx = 0;
    let bestScore = -Infinity;
    for (const c of neuronChoices) {
      if (c.totalDot > bestScore) {
        bestScore = c.totalDot;
        bestIdx = c.idx;
      }
    }
    setSelectedIdx(bestIdx);
    setScanRow(0);
    setIsPlaying(true);
  }, [imagePixels]); // eslint-disable-line react-hooks/exhaustive-deps

  const activeWeights = neuronFields[selectedIdx] ?? null;

  // Smooth top-to-bottom scanline animation
  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) {
      setScanRow(28);
      setIsPlaying(false);
      return;
    }
    if (!isPlaying) return;

    const timer = window.setInterval(() => {
      setScanRow((prev) => {
        if (prev >= 28) {
          setIsPlaying(false);
          return 28;
        }
        return prev + 1;
      });
    }, 75);

    return () => window.clearInterval(timer);
  }, [isPlaying]);

  const activeBias = neuronBiases[selectedIdx] ?? 0;

  // Compute running dot product + bias up to scanRow
  const { runningSum, totalSum } = useMemo(() => {
    if (!activeWeights) return { runningSum: 0, totalSum: 0 };
    let running = activeBias;
    let total = activeBias;
    const limit = scanRow * 28;
    for (let i = 0; i < 784; i++) {
      const prod = imagePixels[i] * activeWeights[i];
      total += prod;
      if (i < limit) running += prod;
    }
    return { runningSum: running, totalSum: total };
  }, [imagePixels, activeWeights, activeBias, scanRow]);

  // Paint all three 28x28 canvases synchronized with scanRow
  useEffect(() => {
    const inCtx = inputCanvasRef.current?.getContext('2d');
    const fCtx = filterCanvasRef.current?.getContext('2d');
    const mCtx = matchCanvasRef.current?.getContext('2d');
    if (!inCtx || !fCtx || !mCtx || !activeWeights) return;

    const maxW = Math.max(...activeWeights.map((w) => Math.abs(w)), 0.05);
    const maxProd = Math.max(
      ...imagePixels.map((p, i) => Math.abs(p * activeWeights[i])),
      0.03
    );

    const inImg = inCtx.createImageData(28, 28);
    const fImg = fCtx.createImageData(28, 28);
    const mImg = mCtx.createImageData(28, 28);

    for (let i = 0; i < 784; i++) {
      const row = Math.floor(i / 28);
      const scanned = row < scanRow;
      const isCurrentRow = row === scanRow && scanRow < 28;
      const px = imagePixels[i];
      const wNorm = activeWeights[i] / maxW;

      // 1. Input image canvas
      const inR = Math.round(255 * (1 - px) + 9 * px);
      const inG = Math.round(255 * (1 - px) + 9 * px);
      const inB = Math.round(255 * (1 - px) + 11 * px);
      inImg.data[i * 4 + 0] = isCurrentRow ? Math.max(0, inR - 45) : inR;
      inImg.data[i * 4 + 1] = isCurrentRow ? Math.min(255, inG + 20) : inG;
      inImg.data[i * 4 + 2] = isCurrentRow ? Math.max(0, inB - 60) : inB;
      inImg.data[i * 4 + 3] = 255;

      // 2. Neuron weight filter canvas
      let fR = 255;
      let fG = 255;
      let fB = 255;
      if (wNorm > 0) {
        fR = Math.round(255 * (1 - wNorm) + 101 * wNorm);
        fG = Math.round(255 * (1 - wNorm) + 163 * wNorm);
        fB = Math.round(255 * (1 - wNorm) + 13 * wNorm);
      } else {
        const neg = -wNorm;
        fR = Math.round(255 * (1 - neg) + 37 * neg);
        fG = Math.round(255 * (1 - neg) + 99 * neg);
        fB = Math.round(255 * (1 - neg) + 235 * neg);
      }
      fImg.data[i * 4 + 0] = fR;
      fImg.data[i * 4 + 1] = fG;
      fImg.data[i * 4 + 2] = fB;
      fImg.data[i * 4 + 3] = 255;

      // 3. Live pixel-by-pixel match canvas (x * W)
      if (!scanned) {
        mImg.data[i * 4 + 0] = Math.round(244 * (1 - px * 0.25) + 190 * px * 0.25);
        mImg.data[i * 4 + 1] = Math.round(244 * (1 - px * 0.25) + 190 * px * 0.25);
        mImg.data[i * 4 + 2] = Math.round(245 * (1 - px * 0.25) + 195 * px * 0.25);
        mImg.data[i * 4 + 3] = 255;
      } else {
        const prod = px * activeWeights[i];
        const pNorm = Math.min(1, Math.abs(prod) / maxProd);
        if (Math.abs(prod) < 1e-4) {
          mImg.data[i * 4 + 0] = 255;
          mImg.data[i * 4 + 1] = 255;
          mImg.data[i * 4 + 2] = 255;
        } else if (prod > 0) {
          mImg.data[i * 4 + 0] = Math.round(255 * (1 - pNorm) + 132 * pNorm);
          mImg.data[i * 4 + 1] = Math.round(255 * (1 - pNorm) + 204 * pNorm);
          mImg.data[i * 4 + 2] = Math.round(255 * (1 - pNorm) + 22 * pNorm);
        } else {
          mImg.data[i * 4 + 0] = Math.round(255 * (1 - pNorm) + 37 * pNorm);
          mImg.data[i * 4 + 1] = Math.round(255 * (1 - pNorm) + 99 * pNorm);
          mImg.data[i * 4 + 2] = Math.round(255 * (1 - pNorm) + 235 * pNorm);
        }
        mImg.data[i * 4 + 3] = 255;
      }
    }

    inCtx.putImageData(inImg, 0, 0);
    fCtx.putImageData(fImg, 0, 0);
    mCtx.putImageData(mImg, 0, 0);
  }, [imagePixels, activeWeights, scanRow]);

  const handleSelectNeuron = (idx: number) => {
    setSelectedIdx(idx);
    setScanRow(0);
    setIsPlaying(true);
  };

  const scanPct = (scanRow / 28) * 100;
  const reluActive = runningSum > 0;

  return (
    <div>
      {/* Neuron Filter Selector */}
      <div className="filter-picker-row">
        <span className="panel-eyebrow">Pick a Hidden-1 Neuron Filter:</span>
        <div className="filter-pills">
          {neuronChoices.map((c) => {
            const isSelected = c.idx === selectedIdx;
            const fires = c.totalDot > 0;
            return (
              <button
                key={c.idx}
                type="button"
                className={`filter-pill ${isSelected ? 'active' : ''}`}
                onClick={() => handleSelectNeuron(c.idx)}
                title={`Neuron #${c.neuronId} (score: ${c.totalDot.toFixed(2)})`}
              >
                <span>#{c.neuronId}</span>
                <small style={{ color: isSelected ? '#09090B' : fires ? '#4D7C0F' : '#2563EB' }}>
                  {fires ? '+' : '−'}
                </small>
              </button>
            );
          })}
        </div>
      </div>

      {/* 3-Canvas Overlay Stage: Image × Filter = Match */}
      <div className="filter-trio">
        <div className="filter-panel">
          <div className="filter-canvas-box">
            <canvas ref={inputCanvasRef} width={28} height={28} />
            {scanRow < 28 && <div className="scan-beam" style={{ top: `${scanPct}%` }} />}
          </div>
          <span className="filter-caption">1. Input Image (x)</span>
        </div>

        <div className="filter-op" aria-hidden="true">
          ×
        </div>

        <div className="filter-panel">
          <div className="filter-canvas-box">
            <canvas ref={filterCanvasRef} width={28} height={28} />
            {scanRow < 28 && <div className="scan-beam" style={{ top: `${scanPct}%` }} />}
          </div>
          <span className="filter-caption">
            2. Neuron #{showcaseIds[selectedIdx] ?? selectedIdx} Weights (W)
          </span>
        </div>

        <div className="filter-op" aria-hidden="true">
          =
        </div>

        <div className="filter-panel">
          <div className="filter-canvas-box">
            <canvas ref={matchCanvasRef} width={28} height={28} />
            {scanRow < 28 && <div className="scan-beam" style={{ top: `${scanPct}%` }} />}
          </div>
          <span className="filter-caption">3. Pixel Match (x · W)</span>
        </div>
      </div>

      {/* Scan Controls */}
      <div className="epoch-controls" style={{ marginTop: 12, marginBottom: 10 }}>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => {
            if (scanRow >= 28) setScanRow(0);
            setIsPlaying((p) => !p);
          }}
        >
          {isPlaying ? <Pause size={14} /> : <Play size={14} />}
          {isPlaying ? 'Pause' : scanRow >= 28 ? 'Replay Scan' : 'Play Scan'}
        </button>
        <button
          type="button"
          className="btn"
          onClick={() => {
            setIsPlaying(false);
            setScanRow(0);
          }}
        >
          <RotateCcw size={14} />
          Reset
        </button>
        <input
          type="range"
          min={0}
          max={28}
          value={scanRow}
          onChange={(e) => {
            setIsPlaying(false);
            setScanRow(Number(e.target.value));
          }}
          aria-label="Scan row progress"
        />
        <span className="sim-mono">Row {scanRow}/28</span>
      </div>

      {/* Running Sum & ReLU Gate Readout */}
      <div className="filter-verdict-bar">
        <div>
          <span className="filter-verdict-label">Running Dot Product Σ(xᵢ · wᵢ)</span>
          <strong
            className="sim-mono"
            style={{ color: runningSum >= 0 ? '#4D7C0F' : '#2563EB', fontSize: '0.96rem' }}
          >
            {runningSum >= 0 ? '+' : ''}
            {runningSum.toFixed(2)}
            <span style={{ color: '#7A7F8C', fontWeight: 400, fontSize: '0.75rem' }}>
              {' '}
              (final: {totalSum >= 0 ? '+' : ''}
              {totalSum.toFixed(2)})
            </span>
          </strong>
        </div>

        <div className={`relu-pill ${reluActive ? 'open' : 'closed'}`}>
          {reluActive ? `ReLU FIRES (+${runningSum.toFixed(2)})` : 'ReLU SILENCED (0.00)'}
        </div>
      </div>
    </div>
  );
};
