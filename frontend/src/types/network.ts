export interface EdgeSignal {
  src: number;
  dst: number;
  strength: number;
  positive: boolean;
}

export interface PredictionResult {
  empty: boolean;
  predicted_digit: number | null;
  confidence: number;
  normalized_image: number[];
  probabilities: number[];
  logits: number[];
  h1_activations: number[];
  h1_raw: number[];
  h2_activations: number[];
  h2_raw: number[];
  edges_in_h1: EdgeSignal[];
  edges_h1_h2: EdgeSignal[];
  edges_h2_out: EdgeSignal[];
}

export interface EpochRecord {
  epoch: number;
  train_loss: number;
  train_acc: number;
  test_loss: number;
  test_acc: number;
}

export interface MisclassifiedExample {
  index: number;
  actual: number;
  predicted: number;
  pred_conf: number;
  actual_prob: number;
  pixels: number[];
}

export interface ModelInfo {
  architecture: {
    input: number;
    hidden1: number;
    hidden2: number;
    output: number;
    activation: string;
    optimizer: string;
    total_parameters: number;
  };
  best_test_acc: number;
  h1_showcase_indices: number[];
  h2_showcase_indices: number[];
  h1_receptive_fields: number[][];
  h1_biases?: number[];
  confusion_matrix?: number[][];
  per_digit_accuracy?: number[];
  misclassified_examples?: MisclassifiedExample[];
  epochs: EpochRecord[];
  weight_snapshots: Record<string, number[][]>;
}

export interface SampleDigit {
  digit: number;
  pixels: number[];
}
