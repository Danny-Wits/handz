import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Eraser, Pen, Trash2, Undo2 } from 'lucide-react';
import type { PredictionResult, SampleDigit } from '../types/network';

interface DigitBoardProps {
  prediction: PredictionResult | null;
  samples: SampleDigit[];
  externalPixels?: { pixels: number[]; key: number } | null;
  onPredictGrid: (grid: number[][], alreadyNormalized: boolean, fromStrokeEnd?: boolean) => void;
  onTriggerWave: () => void;
  onClear: () => void;
}

const CANVAS_SIZE = 280;
const GRID_SAMPLE_SIZE = 56;

export const DigitBoard: React.FC<DigitBoardProps> = ({
  prediction,
  samples,
  externalPixels,
  onPredictGrid,
  onTriggerWave,
  onClear,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const miniCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const isDrawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const historyRef = useRef<ImageData[]>([]);
  const debounceTimerRef = useRef<number | null>(null);
  const waveTimerRef = useRef<number | null>(null);

  const [tool, setTool] = useState<'pen' | 'eraser'>('pen');
  const [brushSize, setBrushSize] = useState(18);
  const [hasInk, setHasInk] = useState(false);
  const [isPointerDown, setIsPointerDown] = useState(false);
  const [canUndo, setCanUndo] = useState(false);
  const [activeSampleDigit, setActiveSampleDigit] = useState<number | null>(null);

  const extractGrid = useCallback((): number[][] => {
    const canvas = canvasRef.current;
    if (!canvas) return [];
    const offscreen = document.createElement('canvas');
    offscreen.width = GRID_SAMPLE_SIZE;
    offscreen.height = GRID_SAMPLE_SIZE;
    const octx = offscreen.getContext('2d');
    if (!octx) return [];
    octx.drawImage(canvas, 0, 0, GRID_SAMPLE_SIZE, GRID_SAMPLE_SIZE);
    const imgData = octx.getImageData(0, 0, GRID_SAMPLE_SIZE, GRID_SAMPLE_SIZE).data;

    const grid: number[][] = [];
    for (let y = 0; y < GRID_SAMPLE_SIZE; y++) {
      const row: number[] = [];
      for (let x = 0; x < GRID_SAMPLE_SIZE; x++) {
        const alpha = imgData[(y * GRID_SAMPLE_SIZE + x) * 4 + 3];
        row.push(alpha / 255);
      }
      grid.push(row);
    }
    return grid;
  }, []);

  const cancelPendingWave = useCallback(() => {
    if (waveTimerRef.current !== null) {
      window.clearTimeout(waveTimerRef.current);
      waveTimerRef.current = null;
    }
  }, []);

  const triggerPrediction = useCallback(
    (immediate = false, scheduleSettleWave = false) => {
      if (debounceTimerRef.current !== null) {
        window.clearTimeout(debounceTimerRef.current);
      }
      if (immediate) {
        onPredictGrid(extractGrid(), false, false);
        if (scheduleSettleWave) {
          cancelPendingWave();
          // Settle 450ms after pointerUp so multi-stroke digits (4, 5, 7) finish cleanly
          waveTimerRef.current = window.setTimeout(() => {
            onTriggerWave();
          }, 450);
        }
      } else {
        debounceTimerRef.current = window.setTimeout(() => {
          onPredictGrid(extractGrid(), false, false);
        }, 65);
      }
    },
    [cancelPendingWave, extractGrid, onPredictGrid, onTriggerWave]
  );

  useEffect(() => {
    return () => {
      if (debounceTimerRef.current !== null) window.clearTimeout(debounceTimerRef.current);
      if (waveTimerRef.current !== null) window.clearTimeout(waveTimerRef.current);
    };
  }, []);

  const saveSnapshot = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    historyRef.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (historyRef.current.length > 20) {
      historyRef.current.shift();
    }
    setCanUndo(historyRef.current.length > 0);
  }, []);

  const getPointerPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * CANVAS_SIZE,
      y: ((e.clientY - rect.top) / rect.height) * CANVAS_SIZE,
    };
  };

  const drawSegment = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    if (tool === 'eraser') {
      ctx.globalCompositeOperation = 'destination-out';
      ctx.strokeStyle = 'rgba(0, 0, 0, 1)';
      ctx.lineWidth = Math.round(brushSize * 1.35);
    } else {
      ctx.globalCompositeOperation = 'source-over';
      ctx.strokeStyle = '#181A1F';
      ctx.lineWidth = brushSize;
    }
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    cancelPendingWave();
    saveSnapshot();
    isDrawingRef.current = true;
    setIsPointerDown(true);
    setActiveSampleDigit(null);
    const pt = getPointerPos(e);
    lastPointRef.current = pt;
    drawSegment(pt, { x: pt.x + 0.01, y: pt.y + 0.01 });
    if (tool === 'pen') setHasInk(true);
    triggerPrediction(false);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || !lastPointRef.current) return;
    const pt = getPointerPos(e);
    drawSegment(lastPointRef.current, pt);
    lastPointRef.current = pt;
    triggerPrediction(false);
  };

  const handlePointerUp = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    setIsPointerDown(false);
    lastPointRef.current = null;
    const anyInk = extractGrid().some((row) => row.some((v) => v > 0.05));
    setHasInk(anyInk);
    if (anyInk) {
      triggerPrediction(true, true);
    } else {
      cancelPendingWave();
      onClear();
    }
  };

  const handleClear = () => {
    cancelPendingWave();
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (canvas && ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
    historyRef.current = [];
    setHasInk(false);
    setCanUndo(false);
    setActiveSampleDigit(null);
    onClear();
  };

  const handleUndo = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    const prev = historyRef.current.pop();
    if (!canvas || !ctx || !prev) return;
    ctx.putImageData(prev, 0, 0);
    setCanUndo(historyRef.current.length > 0);
    setActiveSampleDigit(null);
    const grid = extractGrid();
    const anyInk = grid.some((row) => row.some((v) => v > 0.05));
    setHasInk(anyInk);
    if (anyInk) {
      onPredictGrid(grid, false, true);
    } else {
      onClear();
    }
  };

  const paintNormalizedPixels = useCallback(
    (pixels: number[], sampleDigit: number | null) => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx) return;

      cancelPendingWave();
      saveSnapshot();
      ctx.globalCompositeOperation = 'source-over';
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const tmp = document.createElement('canvas');
      tmp.width = 28;
      tmp.height = 28;
      const tctx = tmp.getContext('2d');
      if (tctx) {
        const img = tctx.createImageData(28, 28);
        for (let i = 0; i < 784; i++) {
          const v = pixels[i] ?? 0;
          img.data[i * 4 + 0] = 24;
          img.data[i * 4 + 1] = 26;
          img.data[i * 4 + 2] = 31;
          img.data[i * 4 + 3] = Math.round(v * 255);
        }
        tctx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(tmp, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
      }

      setHasInk(true);
      setTool('pen');
      setActiveSampleDigit(sampleDigit);
      const grid28: number[][] = [];
      for (let y = 0; y < 28; y++) {
        grid28.push(pixels.slice(y * 28, (y + 1) * 28));
      }
      onPredictGrid(grid28, true, true);
    },
    [cancelPendingWave, onPredictGrid, saveSnapshot]
  );

  const paintSampleOnBoard = useCallback(
    (sample: SampleDigit) => {
      paintNormalizedPixels(sample.pixels, sample.digit);
    },
    [paintNormalizedPixels]
  );

  useEffect(() => {
    if (externalPixels && externalPixels.pixels.length === 784) {
      paintNormalizedPixels(externalPixels.pixels, null);
    }
  }, [externalPixels, paintNormalizedPixels]);

  useEffect(() => {
    const mini = miniCanvasRef.current;
    const ctx = mini?.getContext('2d');
    if (!mini || !ctx) return;

    ctx.clearRect(0, 0, 28, 28);
    const pixels = prediction?.normalized_image;
    if (!pixels || pixels.length !== 784) return;

    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const val = pixels[i];
      const x = i % 28;
      const y = Math.floor(i / 28);
      const isDarkSquare = (x + y) % 2 === 1;
      const baseR = isDarkSquare ? 228 : 255;
      const baseG = isDarkSquare ? 228 : 255;
      const baseB = isDarkSquare ? 231 : 255;

      img.data[i * 4 + 0] = Math.round(baseR * (1 - val) + 9 * val);
      img.data[i * 4 + 1] = Math.round(baseG * (1 - val) + 9 * val);
      img.data[i * 4 + 2] = Math.round(baseB * (1 - val) + 11 * val);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [prediction]);

  const predictedDigit = prediction && !prediction.empty ? prediction.predicted_digit : null;
  const confidencePct =
    prediction && !prediction.empty ? Math.round(prediction.confidence * 1000) / 10 : null;

  return (
    <section className="panel" aria-label="Interactive digit drawing board">
      <div className="panel-header">
        <div>
          <div className="panel-eyebrow">Board 01 · Input Canvas</div>
          <h2 className="panel-title">Draw a Digit (0–9)</h2>
        </div>
      </div>

      <div
        className={`canvas-wrapper ${isPointerDown ? 'drawing-active' : ''} ${
          tool === 'eraser' ? 'eraser-mode' : ''
        }`}
      >
        <div className="chess-grid" aria-hidden="true">
          {Array.from({ length: 64 }, (_, idx) => {
            const isDark = (Math.floor(idx / 8) + (idx % 8)) % 2 === 1;
            return <span key={idx} className={`chess-square ${isDark ? 'dark' : 'light'}`} />;
          })}
        </div>
        <canvas
          ref={canvasRef}
          width={CANVAS_SIZE}
          height={CANVAS_SIZE}
          className="draw-canvas"
          aria-label="Handwritten digit drawing board"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        />
      </div>

      <div className="board-controls">
        <button
          type="button"
          className={`btn ${tool === 'pen' ? 'btn-primary' : ''}`}
          onClick={() => setTool('pen')}
          aria-pressed={tool === 'pen'}
        >
          <Pen size={15} />
          Pen
        </button>
        <button
          type="button"
          className={`btn ${tool === 'eraser' ? 'btn-primary' : ''}`}
          onClick={() => setTool('eraser')}
          aria-pressed={tool === 'eraser'}
        >
          <Eraser size={15} />
          Eraser
        </button>
        <button type="button" className="btn" onClick={handleUndo} disabled={!canUndo}>
          <Undo2 size={15} />
          Undo
        </button>
        <button type="button" className="btn" onClick={handleClear} disabled={!hasInk}>
          <Trash2 size={15} />
          Clear
        </button>
      </div>

      <div className="brush-row">
        <span>{tool === 'eraser' ? 'Eraser Size' : 'Pen Size'}</span>
        <input
          type="range"
          min={10}
          max={28}
          value={brushSize}
          onChange={(e) => setBrushSize(Number(e.target.value))}
          aria-label="Brush stroke width"
        />
        <span className="sim-mono">{brushSize}px</span>
      </div>

      {samples.length > 0 && (
        <div className="sample-strip">
          <div className="sample-label">
            <span>MNIST Test Samples</span>
          </div>
          <div className="sample-buttons">
            {samples.map((s) => (
              <button
                key={s.digit}
                type="button"
                className={`sample-btn ${activeSampleDigit === s.digit ? 'active' : ''}`}
                onClick={() => paintSampleOnBoard(s)}
                title={`Load real MNIST test digit ${s.digit}`}
              >
                {s.digit}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="verdict-row">
        <div className="mini-grid-box">
          <canvas
            ref={miniCanvasRef}
            width={28}
            height={28}
            className="mini-grid-canvas"
            aria-label="Centered 28 by 28 normalized input"
          />
          <span className="mini-grid-caption">28×28 centered</span>
        </div>

        <div className="verdict-readout">
          <div className="panel-eyebrow">Model Verdict</div>
          {predictedDigit !== null ? (
            <div className="verdict-digit-row">
              <div className="verdict-tile active">
                <span key={predictedDigit} className="verdict-digit pop">
                  {predictedDigit}
                </span>
              </div>
              <span className="verdict-confidence">{confidencePct}% sure</span>
            </div>
          ) : (
            <div className="verdict-digit-row">
              <div className="verdict-tile">
                <span className="verdict-digit">—</span>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
};
