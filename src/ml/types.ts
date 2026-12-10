export type DatasetPresetId = 'moons' | 'circles' | 'spirals' | 'sensor8d' | 'custom';

export interface DataSample {
  features: number[];
  label: 0 | 1;
  isNoisyLabel?: boolean;
}

export interface FeatureStat {
  name: string;
  trainMean: number;
  trainStd: number;
  rawMin: number;
  rawMax: number;
  isInformative?: boolean;
}

export interface DatasetConfig {
  preset: DatasetPresetId;
  sampleCount: number;
  featureNoise: number;
  labelNoise: number;
  trainRatio: number; // e.g., 0.60
  valRatio: number;   // e.g., 0.20
  testRatio: number;  // e.g., 0.20
  standardize: boolean;
  seed: number;
}

export interface PreparedDataset {
  id: DatasetPresetId;
  name: string;
  description: string;
  featureNames: string[];
  classLabels: [string, string];
  is2D: boolean;
  train: DataSample[];
  val: DataSample[];
  test: DataSample[];
  rawTrain: DataSample[];
  rawVal: DataSample[];
  rawTest: DataSample[];
  featureStats: FeatureStat[];
  standardized: boolean;
  classBalance: {
    trainPositiveRate: number;
    valPositiveRate: number;
    testPositiveRate: number;
  };
}

export type ActivationType = 'relu' | 'tanh';

export interface RegularizationConfig {
  l2Lambda: number;        // 0 = disabled
  dropoutRate: number;     // 0 = disabled (0 to 0.6)
  earlyStopping: boolean;
  patience: number;        // epochs without valLoss improvement
  minDelta: number;        // minimum valLoss decrease to count as improvement
}

export interface ModelArchitecture {
  hiddenLayers: number[];
  activation: ActivationType;
  learningRate: number;
  batchSize: number;
  maxEpochs: number;
  seed: number;
}

export interface ExperimentVariantSpec {
  id: string;
  name: string;
  shortLabel: string;
  color: string;
  isBaseline?: boolean;
  architecture: ModelArchitecture;
  regularization: RegularizationConfig;
}

export interface EpochMetrics {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAcc: number;
  valAcc: number;
  weightL2Norm: number;
  generalizationGap: number; // valLoss - trainLoss
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface TestEvaluation {
  testLoss: number;
  testAcc: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: RocPoint[];
  predictions: { prob: number; actual: 0 | 1 }[];
}

export type OverfitDiagnosis =
  | 'Severe Overfit'
  | 'Moderate Overfit'
  | 'Well Generalized'
  | 'Underfit';

export interface DecisionGrid {
  resolution: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  probs: Float32Array;
}

export interface ExperimentResult {
  spec: ExperimentVariantSpec;
  status: 'idle' | 'running' | 'completed';
  history: EpochMetrics[];
  bestEpoch: number;
  stoppedEpoch: number;
  earlyStopped: boolean;
  finalTrainLoss: number;
  finalValLoss: number;
  finalTrainAcc: number;
  finalValAcc: number;
  finalWeightNorm: number;
  generalizationGap: number;
  diagnosis: OverfitDiagnosis;
  testEval: TestEvaluation | null;
  decisionGrid: DecisionGrid | null;
  inputFeatureSensitivity: number[]; // L2 norm of outgoing weights from each input feature
  durationMs: number;
}
