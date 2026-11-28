import React, { useEffect, useRef, useState } from 'react';
import type { ModelInfo, PredictionResult } from '../types/network';

interface FilterAtlasSectionProps {
  modelInfo: ModelInfo | null;
  prediction: PredictionResult | null;
}

const FilterTile: React.FC<{
  weights: number[];
  neuronId: number;
  bias: number | undefined;
  activation: number | null;
  rawActivation: number | null;
}> = ({ weights, neuronId, bias, activation, rawActivation }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx || weights.length !== 784) return;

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
  }, [weights]);

  const isFiring = activation !== null && activation > 0.12;

  return (
    <div className={`atlas-tile ${isFiring ? 'firing' : ''}`}>
      <div className="atlas-canvas-wrap">
        <canvas ref={canvasRef} width={28} height={28} />
      </div>
      <div className="atlas-meta">
        <div className="atlas-top-row">
          <span className="sim-mono" style={{ fontSize: '0.76rem' }}>
            #{neuronId}
          </span>
          {rawActivation !== null ? (
            <span
              className="sim-mono"
              style={{
                fontSize: '0.7rem',
                color: rawActivation > 0 ? '#4D7C0F' : '#71717A',
              }}
            >
              {rawActivation.toFixed(2)}
            </span>
          ) : (
            bias !== undefined && (
              <span className="sim-mono" style={{ fontSize: '0.68rem', color: '#71717A' }}>
                b={bias.toFixed(2)}
              </span>
            )
          )}
        </div>
        <div className="atlas-bar-track">
          <div
            className="atlas-bar-fill"
            style={{ width: `${activation !== null ? Math.round(activation * 100) : 0}%` }}
          />
        </div>
      </div>
    </div>
  );
};

export const FilterAtlasSection: React.FC<FilterAtlasSectionProps> = ({
  modelInfo,
  prediction,
}) => {
  const [onlyFiring, setOnlyFiring] = useState(false);

  const fields = modelInfo?.h1_receptive_fields ?? [];
  const indices = modelInfo?.h1_showcase_indices ?? [];
  const biases = modelInfo?.h1_biases ?? [];
  const hasLive = Boolean(prediction && !prediction.empty);

  if (fields.length === 0) return null;

  const items = fields.map((weights, i) => ({
    idx: i,
    neuronId: indices[i] ?? i,
    weights,
    bias: biases[i],
    activation: hasLive ? (prediction?.h1_activations[i] ?? 0) : null,
    rawActivation: hasLive ? (prediction?.h1_raw[i] ?? 0) : null,
  }));

  const visibleItems =
    onlyFiring && hasLive ? items.filter((it) => (it.rawActivation ?? 0) > 0) : items;

  return (
    <section id="atlas" className="panel atlas-section" aria-label="Hidden-1 Filter Atlas">
      <div className="panel-header">
        <div>
          <div className="panel-eyebrow">Learned Receptive Fields · 16 of 128 Hidden-1 Neurons</div>
          <h2 className="panel-title">Hidden-1 Filter Atlas</h2>
        </div>

        <div className="atlas-controls">
          <button
            type="button"
            className={`btn ${!onlyFiring ? 'btn-primary' : ''}`}
            onClick={() => setOnlyFiring(false)}
          >
            All 16 Filters
          </button>
          <button
            type="button"
            className={`btn ${onlyFiring ? 'btn-primary' : ''}`}
            onClick={() => setOnlyFiring(true)}
            disabled={!hasLive}
          >
            Currently Firing
          </button>
        </div>
      </div>

      <p className="section-lead">
        Each tile below is a real <code>28×28</code> weight column from Hidden Layer 1.{' '}
        <strong style={{ color: '#4D7C0F' }}>Lime</strong> regions expect ink;{' '}
        <strong style={{ color: '#2563EB' }}>cobalt</strong> regions penalize ink. Draw a digit on
        the board above to see which stroke detectors fire in real time.
      </p>

      <div className="atlas-grid">
        {visibleItems.map((item) => (
          <FilterTile
            key={item.neuronId}
            weights={item.weights}
            neuronId={item.neuronId}
            bias={item.bias}
            activation={item.activation}
            rawActivation={item.rawActivation}
          />
        ))}
      </div>
    </section>
  );
};
