import React from 'react';
import type { ModelInfo } from '../types/network';

interface TechDossierSectionProps {
  modelInfo: ModelInfo | null;
}

const LAYER_SPECS = [
  { layer: 'Input', shape: '784 (28×28)', activation: 'Normalized [0, 1]', params: '—' },
  { layer: 'Hidden 1', shape: '128 units', activation: 'ReLU', params: '784 × 128 + 128 = 100,480' },
  { layer: 'Hidden 2', shape: '64 units', activation: 'ReLU', params: '128 × 64 + 64 = 8,256' },
  { layer: 'Output', shape: '10 classes (0–9)', activation: 'Softmax', params: '64 × 10 + 10 = 650' },
];

const STACK_LIBS = [
  { name: 'scikit-learn', role: 'MLPClassifier (Adam + L2), fetch_openml, log_loss, confusion_matrix' },
  { name: 'joblib', role: 'Compressed serialization & fast startup loading of mnist_mlp.joblib' },
  { name: 'SciPy + Pillow', role: 'Center-of-mass shift, 20×20 bicubic crop scaling, Gaussian smoothing' },
  { name: 'FastAPI + Uvicorn', role: 'Typed REST endpoints (/api/predict, /api/model-info, /api/sample-digits)' },
  { name: 'React 18 + TypeScript', role: 'Interactive Canvas drawing, SVG signal-orb visualizer, 6-step guide' },
  { name: 'Vite 5', role: 'Development proxy (/api → :8000) and optimized production bundling' },
];

export const TechDossierSection: React.FC<TechDossierSectionProps> = ({ modelInfo }) => {
  const totalParams = modelInfo?.architecture.total_parameters ?? 109386;
  const testAcc = modelInfo ? `${(modelInfo.best_test_acc * 100).toFixed(2)}%` : '98.45%';

  return (
    <section id="dossier" className="panel dossier-section" aria-label="Model and tech stack dossier">
      <div className="panel-header">
        <div>
          <div className="panel-eyebrow">Technical Specification · Architecture &amp; Stack</div>
          <h2 className="panel-title">Model &amp; Tech Stack Dossier</h2>
        </div>
      </div>

      <div className="dossier-grid">
        {/* Layer Architecture Table */}
        <div className="dossier-card">
          <h3>Network Layer Specification</h3>
          <p className="insight-desc">
            Trained for 16 epochs on 60,000 augmented MNIST digits with Adam (<code>lr=1.2e-3</code>
            , batch size <code>128</code>, L2 <code>alpha=1e-4</code>), reaching{' '}
            <strong>{testAcc}</strong> across <strong>{totalParams.toLocaleString()}</strong> total
            parameters.
          </p>

          <div className="dossier-table-wrap">
            <table className="dossier-table">
              <thead>
                <tr>
                  <th>Layer</th>
                  <th>Size</th>
                  <th>Activation</th>
                  <th>Parameters</th>
                </tr>
              </thead>
              <tbody>
                {LAYER_SPECS.map((row) => (
                  <tr key={row.layer}>
                    <td>
                      <strong>{row.layer}</strong>
                    </td>
                    <td className="mono-cell">{row.shape}</td>
                    <td>{row.activation}</td>
                    <td className="mono-cell">{row.params}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Libraries & Responsibilities */}
        <div className="dossier-card">
          <h3>Libraries &amp; Responsibilities</h3>
          <div className="stack-list">
            {STACK_LIBS.map((lib) => (
              <div key={lib.name} className="stack-row">
                <span className="stack-name">{lib.name}</span>
                <span className="stack-role">{lib.role}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
};
