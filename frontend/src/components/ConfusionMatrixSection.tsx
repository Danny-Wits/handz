import React, { useMemo, useState } from 'react';
import type { ModelInfo } from '../types/network';

interface ConfusionMatrixSectionProps {
  modelInfo: ModelInfo | null;
}

export const ConfusionMatrixSection: React.FC<ConfusionMatrixSectionProps> = ({ modelInfo }) => {
  const [hoveredCell, setHoveredCell] = useState<{ actual: number; pred: number } | null>(null);

  const matrix = modelInfo?.confusion_matrix;
  const perDigitAcc = modelInfo?.per_digit_accuracy;

  const { rowTotals, topConfusions, totalCorrect, totalSamples } = useMemo(() => {
    if (!matrix || matrix.length !== 10) {
      return { rowTotals: [], topConfusions: [], totalCorrect: 0, totalSamples: 0 };
    }
    const totals = matrix.map((row) => row.reduce((a, b) => a + b, 0));
    let correct = 0;
    let total = 0;
    const pairs: { actual: number; pred: number; count: number; pct: number }[] = [];

    for (let r = 0; r < 10; r++) {
      for (let c = 0; c < 10; c++) {
        const val = matrix[r][c];
        total += val;
        if (r === c) {
          correct += val;
        } else if (val > 0) {
          pairs.push({
            actual: r,
            pred: c,
            count: val,
            pct: totals[r] > 0 ? (val / totals[r]) * 100 : 0,
          });
        }
      }
    }
    pairs.sort((a, b) => b.count - a.count);
    return {
      rowTotals: totals,
      topConfusions: pairs.slice(0, 4),
      totalCorrect: correct,
      totalSamples: total,
    };
  }, [matrix]);

  if (!matrix || matrix.length !== 10) {
    return (
      <section
        id="evaluation"
        className="panel eval-section"
        aria-label="Model evaluation and confusion matrix"
      >
        <div className="panel-header">
          <div>
            <div className="panel-eyebrow">Model Evaluation · 10,000 Unseen MNIST Test Digits</div>
            <h2 className="panel-title">Where the Classifier Excels — &amp; Where It Hesitates</h2>
          </div>
        </div>
        <div className="cm-card">
          <p className="insight-desc" style={{ margin: 0 }}>
            Confusion matrix data is ready in <code>backend/artifacts/training_history.json</code>,
            but your running Python backend process started before it was generated. Restart{' '}
            <code>./start.sh</code> (Ctrl+C then run <code>./start.sh</code>) and refresh to load
            the 10×10 confusion matrix.
          </p>
        </div>
      </section>
    );
  }

  const inspected = hoveredCell
    ? {
        actual: hoveredCell.actual,
        pred: hoveredCell.pred,
        count: matrix[hoveredCell.actual][hoveredCell.pred],
        total: rowTotals[hoveredCell.actual],
      }
    : null;

  return (
    <section id="evaluation" className="panel eval-section" aria-label="Model evaluation and confusion matrix">
      <div className="panel-header">
        <div>
          <div className="panel-eyebrow">Model Evaluation · 10,000 Unseen MNIST Test Digits</div>
          <h2 className="panel-title">Where the Classifier Excels — &amp; Where It Hesitates</h2>
        </div>

        <div className="stat-pill">
          <span>Verified Test Split</span>
          <strong>
            {totalCorrect.toLocaleString()} / {totalSamples.toLocaleString()} correct
          </strong>
        </div>
      </div>

      <div className="eval-grid">
        {/* 10x10 Confusion Matrix */}
        <div className="cm-card">
          <div className="cm-top-bar">
            <span className="panel-eyebrow">
              {inspected
                ? inspected.actual === inspected.pred
                  ? `Exact Match · Digit ${inspected.actual}: ${inspected.count}/${inspected.total} (${((inspected.count / inspected.total) * 100).toFixed(1)}%)`
                  : `Confusion · Actual ${inspected.actual} predicted as ${inspected.pred}: ${inspected.count} times (${((inspected.count / inspected.total) * 100).toFixed(2)}%)`
                : 'Rows = Actual Digit · Columns = Model Prediction (hover any square)'}
            </span>
          </div>

          <div className="cm-grid-wrap" onMouseLeave={() => setHoveredCell(null)}>
            <div className="cm-header-row">
              <span className="cm-corner">A\P</span>
              {Array.from({ length: 10 }, (_, c) => (
                <span key={c} className="cm-axis-label">
                  {c}
                </span>
              ))}
            </div>

            {matrix.map((row, r) => {
              const rowSum = Math.max(1, rowTotals[r]);
              return (
                <div key={r} className="cm-row">
                  <span className="cm-axis-label">{r}</span>
                  {row.map((val, c) => {
                    const isDiag = r === c;
                    const ratio = val / rowSum;
                    const bg = isDiag
                      ? `rgba(163, 230, 53, ${Math.min(0.98, 0.3 + ratio * 0.68).toFixed(2)})`
                      : val === 0
                        ? '#FFFFFF'
                        : `rgba(37, 99, 235, ${Math.min(0.86, 0.14 + (val / 25) * 0.72).toFixed(2)})`;
                    const textColor = !isDiag && val >= 14 ? '#FFFFFF' : '#09090B';
                    const isHovered = hoveredCell?.actual === r && hoveredCell?.pred === c;
                    return (
                      <div
                        key={c}
                        className={`cm-cell ${isHovered ? 'hovered' : ''}`}
                        style={{ backgroundColor: bg, color: textColor }}
                        onMouseEnter={() => setHoveredCell({ actual: r, pred: c })}
                      >
                        {val}
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>

        {/* Per-Digit Accuracy & Top Confused Pairs */}
        <div className="eval-insights">
          <div className="insight-block">
            <h3>Per-Digit Test Accuracy</h3>
            <p className="insight-desc">
              Every digit from 0 to 9 clears 97% accuracy on unseen handwriting, with clean strokes
              like <strong>0</strong> and <strong>1</strong> leading the pack.
            </p>
            {perDigitAcc && (
              <div className="digit-acc-grid">
                {perDigitAcc.map((acc, d) => (
                  <div key={d} className="digit-acc-item">
                    <span className="sim-mono" style={{ textAlign: 'left' }}>
                      #{d}
                    </span>
                    <div className="softmax-track">
                      <div
                        className="softmax-fill"
                        style={{
                          width: `${Math.round(acc * 100)}%`,
                          background: acc >= 0.985 ? '#84CC16' : '#09090B',
                        }}
                      />
                    </div>
                    <span className="sim-mono" style={{ fontSize: '0.75rem' }}>
                      {(acc * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="insight-block">
            <h3>Most Common Misclassifications</h3>
            <p className="insight-desc">
              Even human readers occasionally hesitate on hurried loops or open tops. Across all
              10,000 test images, the top confusions are:
            </p>
            <div className="confusion-pairs">
              {topConfusions.map((pair) => (
                <div key={`${pair.actual}-${pair.pred}`} className="confusion-pair-row">
                  <span className="pair-badge">
                    {pair.actual} → {pair.pred}
                  </span>
                  <span className="pair-detail">
                    <strong>{pair.count}</strong> images ({pair.pct.toFixed(2)}% of {pair.actual}s)
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
