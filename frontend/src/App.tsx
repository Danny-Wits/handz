import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { DigitBoard } from './components/DigitBoard';
import { NetworkVisualizer } from './components/NetworkVisualizer';
import { LearningStudio } from './components/LearningStudio';
import { FilterAtlasSection } from './components/FilterAtlasSection';
import { ConfusionMatrixSection } from './components/ConfusionMatrixSection';
import { HardestMistakesSection } from './components/HardestMistakesSection';
import { TechDossierSection } from './components/TechDossierSection';
import type { ModelInfo, PredictionResult, SampleDigit } from './types/network';

export const App: React.FC = () => {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [samples, setSamples] = useState<SampleDigit[]>([]);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean>(true);
  const [waveTriggerKey, setWaveTriggerKey] = useState<number>(0);
  const [externalPixels, setExternalPixels] = useState<{ pixels: number[]; key: number } | null>(
    null
  );

  useEffect(() => {
    const loadMeta = async () => {
      try {
        const [infoRes, samplesRes] = await Promise.all([
          fetch('/api/model-info'),
          fetch('/api/sample-digits'),
        ]);
        if (!infoRes.ok) throw new Error('Model info unavailable');
        const infoData: ModelInfo = await infoRes.json();
        setModelInfo(infoData);

        if (samplesRes.ok) {
          const sampleData: SampleDigit[] = await samplesRes.json();
          setSamples(sampleData);
        }
        setBackendOnline(true);
      } catch {
        setBackendOnline(false);
      }
    };
    loadMeta();
  }, []);

  const handlePredictGrid = useCallback(
    async (grid: number[][], alreadyNormalized: boolean, fromStrokeEnd = false) => {
      try {
        const res = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ grid, already_normalized: alreadyNormalized }),
        });
        if (!res.ok) throw new Error('Prediction failed');
        const data: PredictionResult = await res.json();
        setPrediction(data);
        setBackendOnline(true);
        if (fromStrokeEnd && !data.empty) {
          setWaveTriggerKey((k) => k + 1);
        }
      } catch {
        setBackendOnline(false);
      }
    },
    []
  );

  const handleTriggerWave = useCallback(() => {
    setWaveTriggerKey((k) => k + 1);
  }, []);

  const handleClear = useCallback(() => {
    setPrediction(null);
    setExternalPixels(null);
  }, []);

  const handleInspectMistake = useCallback((pixels: number[]) => {
    setExternalPixels({ pixels, key: Date.now() });
    document.getElementById('board')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, []);

  const commentary = useMemo(() => {
    if (!prediction || prediction.empty || prediction.predicted_digit === null) {
      return {
        tag: 'Opening Position',
        isSplit: false,
        text: 'Board ready — sketch any digit (0–9) or pick an MNIST sample below.',
        evalPct: 0,
      };
    }
    const ranked = prediction.probabilities
      .map((p, d) => ({ d, p }))
      .sort((a, b) => b.p - a.p);
    const top = ranked[0];
    const second = ranked[1];
    const confPct = (top.p * 100).toFixed(1);

    if (top.p >= 0.9) {
      return {
        tag: 'Decisive Move',
        isSplit: false,
        text: `Clear classification: Digit ${top.d} leads at ${confPct}% confidence.`,
        evalPct: Math.round(top.p * 100),
      };
    }
    return {
      tag: 'Sharp Position',
      isSplit: true,
      text: `Close tactical contest: Digit ${top.d} (${confPct}%) vs Digit ${second.d} (${(second.p * 100).toFixed(1)}%).`,
      evalPct: Math.round(top.p * 100),
    };
  }, [prediction]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-crest" aria-hidden="true">
            <span />
            <span />
            <span />
            <span />
          </div>
          <div>
            <h1 className="brand-title">Handz</h1>
            <p className="brand-subtitle">Neural Digit Observatory</p>
          </div>
        </div>

        <nav className="site-nav" aria-label="Primary sections">
          <a href="#board">Live Board</a>
          <a href="#learn">How It Learns</a>
          <a href="#atlas">Filter Atlas</a>
          <a href="#evaluation">Confusion Matrix</a>
          <a href="#mistakes">Mistakes</a>
          <a href="#dossier">Dossier</a>
        </nav>

        {!backendOnline && (
          <div className="topbar-meta">
            <div className="stat-pill">
              <span className="stat-dot offline" />
              <span>Backend Offline</span>
            </div>
          </div>
        )}
      </header>

      {/* Editorial Site Intro */}
      <section className="hero-band" aria-label="Project overview">
        <div className="panel-eyebrow">MNIST Classifier · 784 → 128 → 64 → 10</div>
        <h2 className="hero-headline">
          Watching a Neural Network Read Handwriting, <em>One Square at a Time</em>
        </h2>
        <p className="hero-lead">
          Sketch any digit on the chessboard below. Your stroke is cropped, centered by center of
          mass onto a 28×28 grid, and evaluated live by a scikit-learn neural network trained on
          60,000 handwritten MNIST digits.
        </p>

        <div className="hero-spec-strip">
          <div className="hero-spec-item">
            <strong>60,000</strong>
            <span>Training Digits</span>
          </div>
          <span className="hero-spec-divider" aria-hidden="true" />
          <div className="hero-spec-item">
            <strong>10,000</strong>
            <span>Unseen Test Digits</span>
          </div>
          <span className="hero-spec-divider" aria-hidden="true" />
          <div className="hero-spec-item">
            <strong>
              {modelInfo ? modelInfo.architecture.total_parameters.toLocaleString() : '109,386'}
            </strong>
            <span>Trained Weights</span>
          </div>
          <span className="hero-spec-divider" aria-hidden="true" />
          <div className="hero-spec-item">
            <strong>
              {modelInfo ? `${(modelInfo.best_test_acc * 100).toFixed(2)}%` : '98.45%'}
            </strong>
            <span>Test Accuracy</span>
          </div>
        </div>
      </section>

      {/* Live Commentary & Evaluation Bar */}
      <div id="board" className="commentary-bar" role="status" aria-live="polite">
        <div className="commentary-left">
          <span className={`commentary-tag ${commentary.isSplit ? 'split' : ''}`}>
            {commentary.tag}
          </span>
          <span>{commentary.text}</span>
        </div>

        <div className="eval-meter-wrap">
          <span className="mini-grid-caption">CONFIDENCE</span>
          <div className="eval-meter-track">
            <div className="eval-meter-fill" style={{ width: `${commentary.evalPct}%` }} />
          </div>
          <span className="sim-mono" style={{ fontSize: '0.78rem' }}>
            {commentary.evalPct}%
          </span>
        </div>
      </div>

      <main>
        <div className="workspace-grid">
          <DigitBoard
            prediction={prediction}
            samples={samples}
            externalPixels={externalPixels}
            onPredictGrid={handlePredictGrid}
            onTriggerWave={handleTriggerWave}
            onClear={handleClear}
          />
          <NetworkVisualizer
            prediction={prediction}
            modelInfo={modelInfo}
            waveTriggerKey={waveTriggerKey}
          />
        </div>

        <div id="learn">
          <LearningStudio modelInfo={modelInfo} prediction={prediction} />
        </div>

        <FilterAtlasSection modelInfo={modelInfo} prediction={prediction} />

        <ConfusionMatrixSection modelInfo={modelInfo} />

        <HardestMistakesSection modelInfo={modelInfo} onInspectMistake={handleInspectMistake} />

        <TechDossierSection modelInfo={modelInfo} />
      </main>

      <footer className="site-footer">
        <div>
          <strong>Handz · Neural Digit Observatory</strong>
          <p>
            An interactive MNIST handwriting classifier and visual explainer designed in Chess
            Light Mode.
          </p>
        </div>
        <div>
          <strong>Model &amp; Preprocessing</strong>
          <p>
            scikit-learn <code>MLPClassifier</code> (Adam, ReLU, L2 <code>1e-4</code>) + SciPy
            center-of-mass normalization.
          </p>
        </div>
        <div>
          <strong>Web Stack</strong>
          <p>
            Python + FastAPI inference API paired with React 18, TypeScript, and Vite.
          </p>
        </div>
      </footer>
    </div>
  );
};

export default App;
