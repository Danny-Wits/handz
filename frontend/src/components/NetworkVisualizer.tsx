import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Play } from 'lucide-react';
import type { ModelInfo, PredictionResult } from '../types/network';

interface NetworkVisualizerProps {
  prediction: PredictionResult | null;
  modelInfo: ModelInfo | null;
  waveTriggerKey: number;
}

const SVG_W = 860;
const SVG_H = 465;

const X_INPUT = 92;
const X_H1 = 335;
const X_H2 = 555;
const X_OUT = 762;

const STAGE_LABELS = [
  '',
  'Stage 1/4 · Input (784 px)',
  'Stage 2/4 · Hidden 1 (ReLU)',
  'Stage 3/4 · Hidden 2 (ReLU)',
  'Stage 4/4 · Output (Softmax)',
];

function lerpY(index: number, total: number, top = 58, bottom = 428): number {
  if (total <= 1) return (top + bottom) / 2;
  return top + (index / (total - 1)) * (bottom - top);
}

function bezierPath(x1: number, y1: number, x2: number, y2: number): string {
  const mx = (x1 + x2) / 2;
  return `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;
}

export const NetworkVisualizer: React.FC<NetworkVisualizerProps> = ({
  prediction,
  modelInfo,
  waveTriggerKey,
}) => {
  const [replayStage, setReplayStage] = useState<number>(0);
  const [hoveredH1, setHoveredH1] = useState<number | null>(null);
  const [focusedDigit, setFocusedDigit] = useState<number | null>(null);
  const rfCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const isActive = Boolean(prediction && !prediction.empty);
  const h1Count = prediction?.h1_activations.length ?? 16;
  const h2Count = prediction?.h2_activations.length ?? 12;

  // Automatically play a quick forward-pass cascade when a stroke ends or sample loads
  useEffect(() => {
    if (waveTriggerKey > 0 && isActive) {
      setReplayStage(1);
    }
  }, [waveTriggerKey, isActive]);

  const handleReplay = () => {
    if (!isActive) return;
    setReplayStage(1);
  };

  useEffect(() => {
    if (replayStage === 0) return;
    const timer = window.setTimeout(() => {
      setReplayStage((prev) => (prev >= 4 ? 0 : prev + 1));
    }, 420);
    return () => window.clearTimeout(timer);
  }, [replayStage]);

  const coords = useMemo(() => {
    const inputNodes = Array.from({ length: 16 }, (_, i) => ({
      x: X_INPUT,
      y: lerpY(i, 16, 66, 422),
    }));
    const h1Nodes = Array.from({ length: h1Count }, (_, i) => ({
      x: X_H1,
      y: lerpY(i, h1Count, 58, 430),
    }));
    const h2Nodes = Array.from({ length: h2Count }, (_, i) => ({
      x: X_H2,
      y: lerpY(i, h2Count, 76, 412),
    }));
    const outNodes = Array.from({ length: 10 }, (_, i) => ({
      x: X_OUT,
      y: lerpY(i, 10, 74, 414),
    }));
    return { inputNodes, h1Nodes, h2Nodes, outNodes };
  }, [h1Count, h2Count]);

  const sectorValues = useMemo(() => {
    if (!prediction || prediction.empty) return new Array(16).fill(0);
    const pixels = prediction.normalized_image;
    const vals: number[] = [];
    for (let sy = 0; sy < 4; sy++) {
      for (let sx = 0; sx < 4; sx++) {
        let sum = 0;
        for (let dy = 0; dy < 7; dy++) {
          for (let dx = 0; dx < 7; dx++) {
            sum += pixels[(sy * 7 + dy) * 28 + (sx * 7 + dx)] ?? 0;
          }
        }
        vals.push(Math.min(1, (sum / 49) * 2.2));
      }
    }
    return vals;
  }, [prediction]);

  const inspectIndex = hoveredH1 ?? 0;
  useEffect(() => {
    const canvas = rfCanvasRef.current;
    const ctx = canvas?.getContext('2d');
    const fields = modelInfo?.h1_receptive_fields;
    if (!canvas || !ctx || !fields || !fields[inspectIndex]) return;

    const weights = fields[inspectIndex];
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
  }, [inspectIndex, modelInfo]);

  const showStage1 = !isActive ? false : replayStage === 0 || replayStage >= 1;
  const showStage2 = !isActive ? false : replayStage === 0 || replayStage >= 2;
  const showStage3 = !isActive ? false : replayStage === 0 || replayStage >= 3;
  const showStage4 = !isActive ? false : replayStage === 0 || replayStage >= 4;

  const probs = prediction && !prediction.empty ? prediction.probabilities : new Array(10).fill(0);
  const winner = prediction && !prediction.empty ? prediction.predicted_digit : null;

  // Compute dynamic plain-English narration for the current prediction
  const narrationText = useMemo(() => {
    if (!isActive || !prediction || winner === null) {
      return 'Sketch any digit on the board — signal packets will pulse from your pixels through both hidden layers to the winning digit.';
    }
    const activeH1 = prediction.h1_activations.filter((v) => v > 0.25).length;
    const ranked = probs
      .map((p, d) => ({ d, p }))
      .sort((a, b) => b.p - a.p);
    const top = ranked[0];
    const second = ranked[1];
    return `Your centered 28×28 ink fires ${activeH1}/${h1Count} showcase stroke detectors in Hidden 1, combining in Hidden 2 to predict Digit ${top.d} (${(top.p * 100).toFixed(1)}%), ahead of runner-up ${second.d} (${(second.p * 100).toFixed(1)}%).`;
  }, [isActive, prediction, winner, probs, h1Count]);

  return (
    <section className="panel network-panel" aria-label="Animated neural network architecture">
      <div className="panel-header">
        <div>
          <div className="panel-eyebrow">Neural Engine · 784 → 128 → 64 → 10</div>
          <h2 className="panel-title">Live Forward-Pass Network</h2>
        </div>

        <div className="network-toolbar">
          {replayStage > 0 && (
            <span className="stage-badge active">{STAGE_LABELS[replayStage]}</span>
          )}
          <button
            type="button"
            className="btn btn-brass"
            onClick={handleReplay}
            disabled={!isActive}
            title="Animate signal wave step-by-step from Input to Prediction"
          >
            <Play size={14} />
            Replay Wave
          </button>
        </div>
      </div>

      <div className="network-stage-wrap">
        <svg
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="network-svg"
          role="img"
          aria-label="Four-layer neural network visualization"
        >
          <defs>
            <radialGradient id="stage-glow" cx="50%" cy="50%" r="55%">
              <stop offset="0%" stopColor="#FFFFFF" stopOpacity="1" />
              <stop offset="100%" stopColor="#F4F4F5" stopOpacity="0.65" />
            </radialGradient>
            <filter id="orb-glow" x="-60%" y="-60%" width="220%" height="220%">
              <feGaussianBlur stdDeviation="2.2" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          <rect x={0} y={0} width={SVG_W} height={SVG_H} fill="url(#stage-glow)" />

          {[
            { x: X_INPUT, title: 'INPUT', sub: '784 px (4×4 sectors)' },
            { x: X_H1, title: 'HIDDEN 1', sub: '128 ReLU (16 shown)' },
            { x: X_H2, title: 'HIDDEN 2', sub: '64 ReLU (12 shown)' },
            { x: X_OUT, title: 'OUTPUT', sub: '10 Digits (Softmax)' },
          ].map((col) => (
            <g key={col.title}>
              <text
                x={col.x}
                y={22}
                textAnchor="middle"
                fill="#4D7C0F"
                fontSize="10.5"
                fontWeight="700"
                fontFamily="JetBrains Mono, monospace"
                letterSpacing="1.2"
              >
                {col.title}
              </text>
              <text
                x={col.x}
                y={36}
                textAnchor="middle"
                fill="#52525B"
                fontSize="10"
                fontFamily="Plus Jakarta Sans, sans-serif"
              >
                {col.sub}
              </text>
            </g>
          ))}

          {/* Base architectural lattice */}
          <g opacity={isActive ? 0.16 : 0.35}>
            {coords.inputNodes.map((src, si) =>
              coords.h1Nodes
                .filter((_, di) => (si + di) % 4 === 0)
                .map((dst, k) => (
                  <path
                    key={`bg0-${si}-${k}`}
                    d={bezierPath(src.x, src.y, dst.x, dst.y)}
                    fill="none"
                    stroke="#D4D4D8"
                    strokeWidth="0.9"
                  />
                ))
            )}
            {coords.h1Nodes.map((src, si) =>
              coords.h2Nodes
                .filter((_, di) => (si + di) % 3 === 0)
                .map((dst, k) => (
                  <path
                    key={`bg1-${si}-${k}`}
                    d={bezierPath(src.x, src.y, dst.x, dst.y)}
                    fill="none"
                    stroke="#D4D4D8"
                    strokeWidth="0.9"
                  />
                ))
            )}
            {coords.h2Nodes.map((src, si) =>
              coords.outNodes
                .filter((_, di) => (si + di) % 2 === 0)
                .map((dst, k) => (
                  <path
                    key={`bg2-${si}-${k}`}
                    d={bezierPath(src.x, src.y, dst.x, dst.y)}
                    fill="none"
                    stroke="#D4D4D8"
                    strokeWidth="0.9"
                  />
                ))
            )}
          </g>

          {/* Active Edges: Negative (cobalt) underneath -> Positive (vivid lime) on top */}
          {[
            {
              show: showStage2,
              edges: prediction?.edges_in_h1 ?? [],
              srcNodes: coords.inputNodes,
              dstNodes: coords.h1Nodes,
              isHighlighted: (e: { src: number; dst: number }) =>
                hoveredH1 === null || hoveredH1 === e.dst,
              keyPrefix: 'e1',
              maxOrbs: 10,
              baseDur: 1.35,
            },
            {
              show: showStage3,
              edges: prediction?.edges_h1_h2 ?? [],
              srcNodes: coords.h1Nodes,
              dstNodes: coords.h2Nodes,
              isHighlighted: (e: { src: number; dst: number }) =>
                hoveredH1 === null || hoveredH1 === e.src,
              keyPrefix: 'e2',
              maxOrbs: 12,
              baseDur: 1.2,
            },
            {
              show: showStage4,
              edges: prediction?.edges_h2_out ?? [],
              srcNodes: coords.h2Nodes,
              dstNodes: coords.outNodes,
              isHighlighted: (e: { src: number; dst: number }) =>
                focusedDigit === null || focusedDigit === e.dst,
              keyPrefix: 'e3',
              maxOrbs: 10,
              baseDur: 1.1,
            },
          ].map(
            (layer) =>
              layer.show &&
              [...layer.edges]
                .sort((a, b) => Number(a.positive) - Number(b.positive))
                .map((edge, idx) => {
                  const src = layer.srcNodes[edge.src];
                  const dst = layer.dstNodes[edge.dst];
                  if (!src || !dst) return null;
                  const highlighted = layer.isHighlighted(edge);
                  const d = bezierPath(src.x, src.y, dst.x, dst.y);
                  return (
                    <g key={`${layer.keyPrefix}-${idx}`} opacity={highlighted ? 1 : 0.14}>
                      <path
                        d={d}
                        fill="none"
                        stroke={edge.positive ? '#65A30D' : '#2563EB'}
                        strokeOpacity={
                          edge.positive ? 0.36 + edge.strength * 0.56 : 0.22 + edge.strength * 0.42
                        }
                        strokeWidth={
                          edge.positive ? 1.1 + edge.strength * 2.5 : 0.8 + edge.strength * 1.8
                        }
                      />
                      {edge.strength > 0.42 && idx < layer.maxOrbs && (
                        <circle
                          r={edge.positive ? 3.5 : 2.9}
                          fill={edge.positive ? '#84CC16' : '#2563EB'}
                          filter="url(#orb-glow)"
                        >
                          <animateMotion
                            dur={`${layer.baseDur + (idx % 4) * 0.2}s`}
                            repeatCount="indefinite"
                            path={d}
                          />
                        </circle>
                      )}
                    </g>
                  );
                })
          )}

          {/* Input Layer Nodes */}
          {coords.inputNodes.map((node, i) => {
            const act = showStage1 ? sectorValues[i] : 0;
            return (
              <rect
                key={`in-${i}`}
                x={node.x - 8}
                y={node.y - 8}
                width={16}
                height={16}
                rx={3}
                fill={act > 0.05 ? `rgba(9, 9, 11, ${0.15 + act * 0.85})` : '#F4F4F5'}
                stroke={act > 0.25 ? '#09090B' : '#A1A1AA'}
                strokeWidth={1.2}
              />
            );
          })}

          {/* Hidden Layer 1 Nodes (Hoverable to inspect filter & trace edges) */}
          {coords.h1Nodes.map((node, i) => {
            const act = showStage2 ? (prediction?.h1_activations[i] ?? 0) : 0;
            const isHovered = hoveredH1 === i;
            return (
              <g
                key={`h1-${i}`}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoveredH1(i)}
                onMouseLeave={() => setHoveredH1(null)}
                onClick={() => setHoveredH1((prev) => (prev === i ? null : i))}
              >
                <circle
                  cx={node.x}
                  cy={node.y}
                  r={isHovered ? 11.5 : 9.5}
                  fill={act > 0.04 ? `rgba(132, 204, 22, ${0.18 + act * 0.82})` : '#FFFFFF'}
                  stroke={isHovered ? '#09090B' : act > 0.2 ? '#4D7C0F' : '#A1A1AA'}
                  strokeWidth={isHovered ? 2.4 : 1.4}
                />
              </g>
            );
          })}

          {/* Hidden Layer 2 Nodes */}
          {coords.h2Nodes.map((node, i) => {
            const act = showStage3 ? (prediction?.h2_activations[i] ?? 0) : 0;
            return (
              <circle
                key={`h2-${i}`}
                cx={node.x}
                cy={node.y}
                r={10.5}
                fill={act > 0.04 ? `rgba(163, 230, 53, ${0.22 + act * 0.78})` : '#FFFFFF'}
                stroke={act > 0.2 ? '#09090B' : '#A1A1AA'}
                strokeWidth={1.4}
              />
            );
          })}

          {/* Output Layer Nodes (Click/hover any digit to trace its supporting edges!) */}
          {coords.outNodes.map((node, digit) => {
            const p = showStage4 ? (probs[digit] ?? 0) : 0;
            const isWinner = showStage4 && winner === digit;
            const isFocused = focusedDigit === digit;
            return (
              <g
                key={`out-${digit}`}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setFocusedDigit(digit)}
                onMouseLeave={() => setFocusedDigit(null)}
                onClick={() => setFocusedDigit((prev) => (prev === digit ? null : digit))}
              >
                {isWinner && (
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={16}
                    fill="none"
                    stroke="#84CC16"
                    strokeWidth={2.2}
                    className="winner-ripple"
                  />
                )}
                <circle
                  cx={node.x}
                  cy={node.y}
                  r={isWinner ? 15 : isFocused ? 14 : 12.5}
                  fill={
                    isWinner
                      ? '#A3E635'
                      : p > 0.05
                        ? `rgba(163, 230, 53, ${0.22 + p * 0.72})`
                        : '#FFFFFF'
                  }
                  stroke={isFocused ? '#65A30D' : isWinner ? '#09090B' : '#A1A1AA'}
                  strokeWidth={isWinner || isFocused ? 2.4 : 1.3}
                />
                <text
                  x={node.x}
                  y={node.y + 4.5}
                  textAnchor="middle"
                  fill="#09090B"
                  fontSize="12"
                  fontWeight="700"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {digit}
                </text>
                <text
                  x={node.x + 25}
                  y={node.y + 4}
                  textAnchor="start"
                  fill={isWinner ? '#4D7C0F' : '#52525B'}
                  fontSize="11"
                  fontWeight={isWinner ? '700' : '500'}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {showStage4 ? `${(p * 100).toFixed(1)}%` : '0.0%'}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Plain-English Live Narration */}
      <div className="network-narration">
        <span className="narration-copy">{narrationText}</span>
        <span className={`stage-badge trace-badge ${focusedDigit !== null ? 'active' : ''}`}>
          {focusedDigit !== null ? `Tracing Digit ${focusedDigit}` : 'All Paths Active'}
        </span>
      </div>

      {/* Learned Receptive Field Inspector */}
      <div className="inspector-strip">
        <div className="inspector-left">
          <canvas
            ref={rfCanvasRef}
            width={28}
            height={28}
            className="inspector-rf-canvas"
            aria-label="Learned 28 by 28 weight pattern for inspected neuron"
          />
          <div className="inspector-text">
            <h4>
              Hidden-1 Neuron #{modelInfo?.h1_showcase_indices[inspectIndex] ?? inspectIndex} · Learned
              Stroke Template
            </h4>
            <p>
              <strong style={{ color: '#4D7C0F' }}>Lime</strong> = expects ink ·{' '}
              <strong style={{ color: '#2563EB' }}>Cobalt</strong> = prefers blank space.
              {isActive && prediction
                ? ` ReLU output: ${(prediction.h1_raw[inspectIndex] ?? 0).toFixed(2)}.`
                : ''}
            </p>
          </div>
        </div>
      </div>

      {/* Tournament Evaluation Bar Strip (0-9 Probabilities) */}
      <div className="prob-strip" aria-label="Digit class probabilities">
        {probs.map((p, digit) => {
          const isWinner = isActive && winner === digit;
          const isFocused = focusedDigit === digit;
          return (
            <button
              key={digit}
              type="button"
              className={`prob-cell ${isWinner ? 'winner' : ''} ${isFocused ? 'focused' : ''}`}
              onMouseEnter={() => setFocusedDigit(digit)}
              onMouseLeave={() => setFocusedDigit(null)}
              onClick={() => setFocusedDigit((prev) => (prev === digit ? null : digit))}
              title={`Click to trace pathways for digit ${digit}`}
            >
              <div className="prob-bar-track">
                <div
                  className="prob-bar-fill"
                  style={{ height: `${Math.max(2, Math.round(p * 100))}%` }}
                />
              </div>
              <span className="prob-digit">{digit}</span>
              <span className="prob-pct">{Math.round(p * 100)}%</span>
            </button>
          );
        })}
      </div>
    </section>
  );
};
