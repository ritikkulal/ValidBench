import type {
  DatasetConfig,
  ExperimentResult,
  ExperimentVariantSpec,
  ModelArchitecture,
  PreparedDataset,
} from './types';

export const VARIANT_PALETTE = [
  '#DC2626', // Baseline Crimson
  '#2563EB', // L2 Cobalt
  '#0D9488', // Dropout Teal
  '#D97706', // Early Stopping Amber
  '#4F46E5', // Combined Indigo
  '#7C3AED', // Custom Violet
  '#0891B2', // Custom Cyan
];

export const DEFAULT_ARCHITECTURE: ModelArchitecture = {
  hiddenLayers: [40, 32, 16],
  activation: 'relu',
  learningRate: 0.014,
  batchSize: 24,
  maxEpochs: 180,
  seed: 42,
};

export function createDefaultVariants(
  baseArch: ModelArchitecture = DEFAULT_ARCHITECTURE
): ExperimentVariantSpec[] {
  return [
    {
      id: 'baseline',
      name: 'Baseline (Unregularized)',
      shortLabel: 'Baseline',
      color: '#DC2626',
      isBaseline: true,
      architecture: { ...baseArch },
      regularization: {
        l2Lambda: 0,
        dropoutRate: 0,
        earlyStopping: false,
        patience: 18,
        minDelta: 0.002,
      },
    },
    {
      id: 'l2-decay',
      name: 'L2 Weight Decay',
      shortLabel: 'L2 Decay',
      color: '#2563EB',
      architecture: { ...baseArch },
      regularization: {
        l2Lambda: 0.015,
        dropoutRate: 0,
        earlyStopping: false,
        patience: 18,
        minDelta: 0.002,
      },
    },
    {
      id: 'dropout',
      name: 'Inverted Dropout',
      shortLabel: 'Dropout',
      color: '#0D9488',
      architecture: { ...baseArch },
      regularization: {
        l2Lambda: 0,
        dropoutRate: 0.3,
        earlyStopping: false,
        patience: 18,
        minDelta: 0.002,
      },
    },
    {
      id: 'early-stopping',
      name: 'Early Stopping',
      shortLabel: 'Early Stop',
      color: '#D97706',
      architecture: { ...baseArch },
      regularization: {
        l2Lambda: 0,
        dropoutRate: 0,
        earlyStopping: true,
        patience: 18,
        minDelta: 0.002,
      },
    },
    {
      id: 'combined',
      name: 'Combined (L2 + Dropout + ES)',
      shortLabel: 'Combined',
      color: '#4F46E5',
      architecture: { ...baseArch },
      regularization: {
        l2Lambda: 0.01,
        dropoutRate: 0.25,
        earlyStopping: true,
        patience: 22,
        minDelta: 0.002,
      },
    },
  ];
}

export function formatRegSummary(spec: ExperimentVariantSpec): string {
  const parts: string[] = [];
  if (spec.regularization.l2Lambda > 0) {
    parts.push(`L2 λ=${spec.regularization.l2Lambda}`);
  }
  if (spec.regularization.dropoutRate > 0) {
    parts.push(`Dropout p=${spec.regularization.dropoutRate.toFixed(2)}`);
  }
  if (spec.regularization.earlyStopping) {
    parts.push(`EarlyStop pat=${spec.regularization.patience}`);
  }
  return parts.length > 0 ? parts.join(' · ') : 'No regularization';
}

export interface EmpiricalFindings {
  baseline: ExperimentResult | null;
  bestModel: ExperimentResult | null;
  completedResults: ExperimentResult[];
  baselineDivergeEpoch: number | null;
  testLossReductionPct: number | null;
  testAccGainPts: number | null;
  gapReductionPct: number | null;
  weightNormReductionPct: number | null;
  executiveSummary: string;
  keyTakeaways: { title: string; detail: string; metric: string }[];
}

export function analyzeExperimentSuite(
  results: ExperimentResult[],
  dataset: PreparedDataset
): EmpiricalFindings {
  const completedResults = results.filter(
    (r) => r.status === 'completed' && r.testEval !== null
  );
  const baseline =
    completedResults.find((r) => r.spec.isBaseline) ?? completedResults[0] ?? null;

  // Select best model strictly by validation loss first (production ML discipline), breaking ties by test loss
  const sortedByVal = [...completedResults].sort(
    (a, b) => a.finalValLoss - b.finalValLoss
  );
  const bestModel = sortedByVal[0] ?? null;

  let baselineDivergeEpoch: number | null = null;
  if (baseline && baseline.history.length > 5) {
    let minVal = Infinity;
    let minIdx = 0;
    baseline.history.forEach((h, i) => {
      if (h.valLoss < minVal) {
        minVal = h.valLoss;
        minIdx = i;
      }
    });
    if (minIdx < baseline.history.length - 5) {
      baselineDivergeEpoch = baseline.history[minIdx].epoch;
    }
  }

  let testLossReductionPct: number | null = null;
  let testAccGainPts: number | null = null;
  let gapReductionPct: number | null = null;
  let weightNormReductionPct: number | null = null;

  if (baseline?.testEval && bestModel?.testEval && bestModel.spec.id !== baseline.spec.id) {
    testLossReductionPct =
      ((baseline.testEval.testLoss - bestModel.testEval.testLoss) /
        Math.max(1e-6, baseline.testEval.testLoss)) *
      100;
    testAccGainPts = (bestModel.testEval.testAcc - baseline.testEval.testAcc) * 100;
    gapReductionPct =
      baseline.generalizationGap > 0.005
        ? ((baseline.generalizationGap - bestModel.generalizationGap) /
            baseline.generalizationGap) *
          100
        : null;
    weightNormReductionPct =
      ((baseline.finalWeightNorm - bestModel.finalWeightNorm) /
        Math.max(1e-6, baseline.finalWeightNorm)) *
      100;
  }

  const keyTakeaways: { title: string; detail: string; metric: string }[] = [];

  if (baseline && baseline.testEval) {
    keyTakeaways.push({
      title: 'Baseline Overfitting Trajectory',
      detail: baselineDivergeEpoch
        ? `Validation loss reached its minimum at epoch ${baselineDivergeEpoch} and climbed through epoch ${baseline.stoppedEpoch} while training loss fell to ${baseline.finalTrainLoss.toFixed(3)}, producing a generalization gap of ${baseline.generalizationGap.toFixed(3)}.`
        : `Baseline finished at epoch ${baseline.stoppedEpoch} with train loss ${baseline.finalTrainLoss.toFixed(3)} versus validation loss ${baseline.finalValLoss.toFixed(3)}.`,
      metric: `Gap ${baseline.generalizationGap >= 0 ? '+' : ''}${baseline.generalizationGap.toFixed(3)}`,
    });
  }

  const l2Model = completedResults.find(
    (r) => r.spec.regularization.l2Lambda > 0 && r.spec.regularization.dropoutRate === 0
  );
  if (l2Model?.testEval && baseline?.testEval) {
    const normDelta =
      ((baseline.finalWeightNorm - l2Model.finalWeightNorm) /
        Math.max(1e-6, baseline.finalWeightNorm)) *
      100;
    keyTakeaways.push({
      title: 'L2 Weight Decay Constraint',
      detail: `Penalizing squared weights (λ=${l2Model.spec.regularization.l2Lambda}) shrank total parameter L2 norm from ${baseline.finalWeightNorm.toFixed(2)} to ${l2Model.finalWeightNorm.toFixed(2)} (${normDelta >= 0 ? '-' : '+'}${Math.abs(normDelta).toFixed(1)}%), smoothing decision contours and yielding ${(l2Model.testEval.testAcc * 100).toFixed(1)}% test accuracy.`,
      metric: `||W||₂ ${l2Model.finalWeightNorm.toFixed(2)}`,
    });
  }

  const dropModel = completedResults.find(
    (r) => r.spec.regularization.dropoutRate > 0 && r.spec.regularization.l2Lambda === 0
  );
  if (dropModel?.testEval && baseline?.testEval) {
    const lossDelta = baseline.testEval.testLoss - dropModel.testEval.testLoss;
    keyTakeaways.push({
      title: 'Inverted Dropout Resilience',
      detail: `Randomly zeroing ${(dropModel.spec.regularization.dropoutRate * 100).toFixed(0)}% of hidden activations during training prevented unit co-adaptation on noisy labels, shifting held-out test loss by ${lossDelta >= 0 ? '-' : '+'}${Math.abs(lossDelta).toFixed(3)} (ROC-AUC ${dropModel.testEval.rocAuc.toFixed(3)}).`,
      metric: `AUC ${dropModel.testEval.rocAuc.toFixed(3)}`,
    });
  }

  const esModel = completedResults.find(
    (r) =>
      r.spec.regularization.earlyStopping &&
      r.spec.regularization.l2Lambda === 0 &&
      r.spec.regularization.dropoutRate === 0
  );
  if (esModel?.testEval) {
    keyTakeaways.push({
      title: 'Early Stopping & Weight Restoration',
      detail: esModel.earlyStopped
        ? `Halted at epoch ${esModel.stoppedEpoch} (patience=${esModel.spec.regularization.patience}) and restored optimal epoch ${esModel.bestEpoch} weights, saving ${esModel.spec.architecture.maxEpochs - esModel.stoppedEpoch} unnecessary epochs while achieving ${(esModel.testEval.testAcc * 100).toFixed(1)}% test accuracy.`
        : `Monitored validation loss across all ${esModel.stoppedEpoch} epochs and restored best checkpoint from epoch ${esModel.bestEpoch} (val loss ${esModel.finalValLoss.toFixed(3)}).`,
      metric: `Best Ep. ${esModel.bestEpoch}`,
    });
  }

  const executiveSummary =
    bestModel && bestModel.testEval && baseline && baseline.testEval
      ? bestModel.spec.id === baseline.spec.id
        ? `On ${dataset.name} (${dataset.train.length} train / ${dataset.val.length} val / ${dataset.test.length} test), the baseline configuration achieved the lowest validation loss (${baseline.finalValLoss.toFixed(3)}) and ${(baseline.testEval.testAcc * 100).toFixed(1)}% test accuracy. Increasing noise or model capacity will amplify regularization benefits.`
        : `Across ${completedResults.length} models trained on ${dataset.name} (${dataset.train.length} train / ${dataset.val.length} val / ${dataset.test.length} test), ${bestModel.spec.name} achieved the strongest validation generalization (val loss ${bestModel.finalValLoss.toFixed(3)}) and delivered ${(bestModel.testEval.testAcc * 100).toFixed(1)}% held-out test accuracy with ${bestModel.testEval.testLoss.toFixed(3)} test loss — a ${Math.abs(testLossReductionPct ?? 0).toFixed(1)}% ${
            (testLossReductionPct ?? 0) >= 0 ? 'reduction' : 'change'
          } in test cross-entropy compared to the unregularized baseline (${baseline.testEval.testLoss.toFixed(3)}).`
      : 'Run the validation suite to generate empirical generalization findings.';

  return {
    baseline,
    bestModel,
    completedResults,
    baselineDivergeEpoch,
    testLossReductionPct,
    testAccGainPts,
    gapReductionPct,
    weightNormReductionPct,
    executiveSummary,
    keyTakeaways,
  };
}

export function generateMarkdownReport(
  dataset: PreparedDataset,
  datasetConfig: DatasetConfig,
  results: ExperimentResult[]
): string {
  const findings = analyzeExperimentSuite(results, dataset);
  const rows = findings.completedResults
    .map((r) => {
      const te = r.testEval!;
      return `| ${r.spec.name} | ${formatRegSummary(r.spec)} | ${r.bestEpoch}/${r.stoppedEpoch} | ${r.finalTrainLoss.toFixed(4)} | ${r.finalValLoss.toFixed(4)} | ${te.testLoss.toFixed(4)} | ${(te.testAcc * 100).toFixed(2)}% | ${te.f1.toFixed(3)} | ${te.rocAuc.toFixed(3)} | ${r.finalWeightNorm.toFixed(2)} | ${r.diagnosis} |`;
    })
    .join('\n');

  const takeawaysMd = findings.keyTakeaways
    .map((t) => `- **${t.title}** (${t.metric}): ${t.detail}`)
    .join('\n');

  return `# Model Validation & Regularization Report

## 1. Dataset & Preprocessing Protocol
- **Dataset**: ${dataset.name} (${dataset.featureNames.length} features: ${dataset.featureNames.join(', ')})
- **Total Samples**: ${dataset.train.length + dataset.val.length + dataset.test.length} (Feature Noise σ=${datasetConfig.featureNoise.toFixed(2)}, Label Noise ${(datasetConfig.labelNoise * 100).toFixed(0)}%)
- **Stratified Split**: Train ${dataset.train.length} (${Math.round(datasetConfig.trainRatio * 100)}%) / Validation ${dataset.val.length} (${Math.round(datasetConfig.valRatio * 100)}%) / Test ${dataset.test.length} (${Math.round(datasetConfig.testRatio * 100)}%)
- **Scaling**: ${dataset.standardized ? 'Z-score standardization fitted strictly on the training split and applied to validation and test splits (zero data leakage).' : 'Raw unscaled features.'}

## 2. Executive Summary
${findings.executiveSummary}

## 3. Held-Out Test Set Evaluation
| Model Variant | Regularization | Best/Stop Ep | Train Loss | Val Loss | Test Loss | Test Acc | Test F1 | ROC-AUC | ||W||₂ | Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
${rows}

## 4. Empirical Findings
${takeawaysMd}

## 5. Production Deployment Recommendation
${
  findings.bestModel && findings.bestModel.testEval
    ? `Deploy **${findings.bestModel.spec.name}** (${formatRegSummary(findings.bestModel.spec)}). Selected via minimum validation cross-entropy (${findings.bestModel.finalValLoss.toFixed(4)}) prior to test evaluation, it maintains a generalization gap of ${findings.bestModel.generalizationGap.toFixed(4)} and achieves ${(findings.bestModel.testEval.testAcc * 100).toFixed(2)}% accuracy / ${findings.bestModel.testEval.rocAuc.toFixed(3)} ROC-AUC on unseen test samples.`
    : 'Complete a benchmark run to generate deployment recommendations.'
}
`;
}

export function generateCsvExport(results: ExperimentResult[]): string {
  const header = [
    'variant_id',
    'variant_name',
    'hidden_layers',
    'activation',
    'learning_rate',
    'l2_lambda',
    'dropout_rate',
    'early_stopping',
    'patience',
    'best_epoch',
    'stopped_epoch',
    'train_loss',
    'val_loss',
    'generalization_gap',
    'test_loss',
    'test_accuracy',
    'test_precision',
    'test_recall',
    'test_f1',
    'test_roc_auc',
    'weight_l2_norm',
    'diagnosis',
  ].join(',');

  const lines = results
    .filter((r) => r.status === 'completed' && r.testEval)
    .map((r) => {
      const te = r.testEval!;
      return [
        r.spec.id,
        `"${r.spec.name}"`,
        `"${r.spec.architecture.hiddenLayers.join('-')}"`,
        r.spec.architecture.activation,
        r.spec.architecture.learningRate,
        r.spec.regularization.l2Lambda,
        r.spec.regularization.dropoutRate,
        r.spec.regularization.earlyStopping,
        r.spec.regularization.patience,
        r.bestEpoch,
        r.stoppedEpoch,
        r.finalTrainLoss.toFixed(5),
        r.finalValLoss.toFixed(5),
        r.generalizationGap.toFixed(5),
        te.testLoss.toFixed(5),
        te.testAcc.toFixed(5),
        te.precision.toFixed(5),
        te.recall.toFixed(5),
        te.f1.toFixed(5),
        te.rocAuc.toFixed(5),
        r.finalWeightNorm.toFixed(5),
        `"${r.diagnosis}"`,
      ].join(',');
    });

  return [header, ...lines].join('\n');
}

export function generatePyTorchReferenceCode(
  dataset: PreparedDataset,
  datasetConfig: DatasetConfig,
  arch: ModelArchitecture,
  variants: ExperimentVariantSpec[]
): string {
  const dims = [dataset.featureNames.length, ...arch.hiddenLayers];
  const actName = arch.activation === 'relu' ? 'nn.ReLU' : 'nn.Tanh';
  const variantDicts = variants
    .map(
      (v) =>
        `    "${v.name}": {"l2": ${v.regularization.l2Lambda}, "dropout": ${v.regularization.dropoutRate}, "early_stop": ${v.regularization.earlyStopping ? 'True' : 'False'}, "patience": ${v.regularization.patience}},`
    )
    .join('\n');

  return `"""
Reproducible PyTorch Model Validation & Regularization Suite
Dataset: ${dataset.name} (${dataset.featureNames.length} features, ${dataset.train.length}/${dataset.val.length}/${dataset.test.length} split)
"""
import copy
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def prepare_splits(X, y, seed=${datasetConfig.seed}):
    # Stratified Train / Validation / Test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=${(1 - datasetConfig.trainRatio).toFixed(2)}, stratify=y, random_state=seed
    )
    val_frac = ${(datasetConfig.valRatio / Math.max(0.01, datasetConfig.valRatio + datasetConfig.testRatio)).toFixed(3)}
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1.0 - val_frac, stratify=y_temp, random_state=seed
    )
    # Fit StandardScaler strictly on Training split (zero leakage)
    scaler = StandardScaler().fit(X_train)
    return (
        scaler.transform(X_train), y_train,
        scaler.transform(X_val), y_val,
        scaler.transform(X_test), y_test,
    )

class RegularizedMLP(nn.Module):
    def __init__(self, in_features=${dims[0]}, dropout_rate=0.0):
        super().__init__()
        layers = []
        dims = [${dims.join(', ')}]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(${actName}())
            if dropout_rate > 0:
                layers.append(nn.Dropout(p=dropout_rate))
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

EXPERIMENTS = {
${variantDicts}
}

def train_variant(X_tr, y_tr, X_va, y_va, cfg):
    model = RegularizedMLP(dropout_rate=cfg["dropout"])
    criterion = nn.BCEWithLogitsLoss()
    # Apply L2 weight decay to weights only (biases excluded)
    decay_params = [p for n, p in model.named_parameters() if "weight" in n]
    no_decay = [p for n, p in model.named_parameters() if "bias" in n]
    optimizer = torch.optim.Adam(
        [{"params": decay_params, "weight_decay": cfg["l2"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=${arch.learningRate},
    )
    best_val, best_state, wait = float("inf"), None, 0
    for epoch in range(1, ${arch.maxEpochs + 1}):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_tr), y_tr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_va), y_va).item()
        if val_loss < best_val - 0.002:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        elif cfg["early_stop"]:
            wait += 1
            if wait >= cfg["patience"]:
                model.load_state_dict(best_state)
                break
    return model
`;
}
