import React, { useEffect, useRef } from 'react';
import { ArrowUpRight } from 'lucide-react';
import type { MisclassifiedExample, ModelInfo } from '../types/network';

interface HardestMistakesSectionProps {
  modelInfo: ModelInfo | null;
  onInspectMistake: (pixels: number[]) => void;
}

const MistakeTile: React.FC<{
  item: MisclassifiedExample;
  onSelect: (pixels: number[]) => void;
}> = ({ item, onSelect }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx || item.pixels.length !== 784) return;

    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const val = item.pixels[i];
      const x = i % 28;
      const y = Math.floor(i / 28);
      const isDark = (x + y) % 2 === 1;
      const baseR = isDark ? 228 : 255;
      const baseG = isDark ? 228 : 255;
      const baseB = isDark ? 231 : 255;

      img.data[i * 4 + 0] = Math.round(baseR * (1 - val) + 9 * val);
      img.data[i * 4 + 1] = Math.round(baseG * (1 - val) + 9 * val);
      img.data[i * 4 + 2] = Math.round(baseB * (1 - val) + 11 * val);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [item.pixels]);

  return (
    <button
      type="button"
      className="mistake-card"
      onClick={() => onSelect(item.pixels)}
      title="Load this digit onto the drawing board to trace its activations"
    >
      <div className="mistake-canvas-wrap">
        <canvas ref={canvasRef} width={28} height={28} />
      </div>

      <div className="mistake-info">
        <div className="mistake-head">
          <span className="mistake-actual">True: {item.actual}</span>
          <span className="mistake-pred">Guessed: {item.predicted}</span>
        </div>
        <div className="mistake-probs">
          <span>
            Guessed {item.predicted}: <strong>{(item.pred_conf * 100).toFixed(1)}%</strong>
          </span>
          <span>
            True {item.actual}: <strong>{(item.actual_prob * 100).toFixed(1)}%</strong>
          </span>
        </div>
        <span className="mistake-action">
          Load on Board <ArrowUpRight size={13} />
        </span>
      </div>
    </button>
  );
};

export const HardestMistakesSection: React.FC<HardestMistakesSectionProps> = ({
  modelInfo,
  onInspectMistake,
}) => {
  const examples = modelInfo?.misclassified_examples ?? [];
  if (examples.length === 0) return null;

  return (
    <section id="mistakes" className="panel mistakes-section" aria-label="Hardest MNIST test mistakes">
      <div className="panel-header">
        <div>
          <div className="panel-eyebrow">Error Analysis · Real Cases from the 1.55% Test Error</div>
          <h2 className="panel-title">Hardest Mistakes Gallery</h2>
        </div>
      </div>

      <p className="section-lead">
        Even at 98.45% test accuracy, ambiguous handwriting still challenges the network. Click any
        real MNIST test-set mistake below to load it onto the board and trace which neurons pushed
        the wrong prediction.
      </p>

      <div className="mistakes-grid">
        {examples.map((item) => (
          <MistakeTile key={item.index} item={item} onSelect={onInspectMistake} />
        ))}
      </div>
    </section>
  );
};
