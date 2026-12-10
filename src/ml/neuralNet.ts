import { createRng, randNormal } from './datasets';
import type {
  ActivationType,
  ConfusionMatrix,
  DataSample,
  DecisionGrid,
  EpochMetrics,
  ExperimentResult,
  ExperimentVariantSpec,
  OverfitDiagnosis,
  PreparedDataset,
  RocPoint,
  TestEvaluation,
} from './types';

interface LayerState {
  inDim: number;
  outDim: number;
  weights: Float64Array; // row-major [outDim * inDim]
  biases: Float64Array;  // [outDim]
  // Adam moments
  mW: Float64Array;
  vW: Float64Array;
  mB: Float64Array;
  vB: Float64Array;
  // Gradient accumulators for mini-batch
  gW: Float64Array;
  gB: Float64Array;
}

interface WeightsSnapshot {
  weights: Float64Array[];
  biases: Float64Array[];
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function activate(x: number, type: ActivationType): number {
  return type === 'relu' ? (x > 0 ? x : 0) : Math.tanh(x);
}

function activateDeriv(preAct: number, postAct: number, type: ActivationType): number {
  return type === 'relu' ? (preAct > 0 ? 1 : 0) : 1 - postAct * postAct;
}

export function diagnoseGeneralization(
  history: EpochMetrics[],
  bestEpoch: number,
  earlyStopped: boolean
): OverfitDiagnosis {
  if (history.length === 0) return 'Underfit';
  const evalPoint = earlyStopped
    ? history[Math.max(0, bestEpoch - 1)] ?? history[history.length - 1]
    : history[history.length - 1];

  const minValLoss = history.reduce((m, h) => Math.min(m, h.valLoss), Infinity);
  const gap = evalPoint.valLoss - evalPoint.trainLoss;
  const accGap = evalPoint.trainAcc - evalPoint.valAcc;

  if (evalPoint.trainAcc < 0.72 && evalPoint.valAcc < 0.72) {
    return 'Underfit';
  }
  if (
    gap > 0.22 ||
    (!earlyStopped && evalPoint.valLoss > minValLoss * 1.28 && evalPoint.trainLoss < 0.25) ||
    accGap > 0.14
  ) {
    return 'Severe Overfit';
  }
  if (gap > 0.085 || accGap > 0.075) {
    return 'Moderate Overfit';
  }
  return 'Well Generalized';
}

/**
 * Multi-Layer Perceptron with Adam optimizer, L2 weight decay,
 * inverted dropout, and validation-monitored early stopping.
 */
export class NeuralNetworkTrainer {
  public readonly spec: ExperimentVariantSpec;
  private readonly dataset: PreparedDataset;
  private readonly layers: LayerState[];
  private readonly rng: () => number;
  private readonly activation: ActivationType;

  private adamStep = 0;
  private currentEpoch = 0;
  private bestValLoss = Infinity;
  private bestEpoch = 1;
  private waitCounter = 0;
  private stopped = false;
  private earlyStopped = false;
  private bestSnapshot: WeightsSnapshot | null = null;
  private startTime = 0;

  public history: EpochMetrics[] = [];

  // Pre-allocated scratch buffers for zero-GC inner loop
  private readonly preActs: Float64Array[];
  private readonly postActs: Float64Array[];
  private readonly dropMasks: Float64Array[];
  private readonly deltas: Float64Array[];

  constructor(spec: ExperimentVariantSpec, dataset: PreparedDataset) {
    this.spec = spec;
    this.dataset = dataset;
    this.activation = spec.architecture.activation;
    this.rng = createRng(spec.architecture.seed * 104729 + 31);
    this.startTime = performance.now();

    const inputDim = dataset.featureNames.length;
    const dims = [inputDim, ...spec.architecture.hiddenLayers, 1];
    this.layers = [];
    this.preActs = [];
    this.postActs = [];
    this.dropMasks = [];
    this.deltas = [];

    for (let l = 0; l < dims.length - 1; l++) {
      const inDim = dims[l];
      const outDim = dims[l + 1];
      const weights = new Float64Array(outDim * inDim);
      const biases = new Float64Array(outDim);

      // He initialization for ReLU, Xavier/Glorot for Tanh / output sigmoid
      const isHiddenRelu = l < dims.length - 2 && this.activation === 'relu';
      const scale = isHiddenRelu
        ? Math.sqrt(2 / inDim)
        : Math.sqrt(2 / (inDim + outDim));

      for (let i = 0; i < weights.length; i++) {
        weights[i] = randNormal(this.rng) * scale;
      }

      this.layers.push({
        inDim,
        outDim,
        weights,
        biases,
        mW: new Float64Array(outDim * inDim),
        vW: new Float64Array(outDim * inDim),
        mB: new Float64Array(outDim),
        vB: new Float64Array(outDim),
        gW: new Float64Array(outDim * inDim),
        gB: new Float64Array(outDim),
      });

      this.preActs.push(new Float64Array(outDim));
      this.postActs.push(new Float64Array(outDim));
      this.dropMasks.push(new Float64Array(outDim));
      this.deltas.push(new Float64Array(outDim));
    }
  }

  public isDone(): boolean {
    return this.stopped || this.currentEpoch >= this.spec.architecture.maxEpochs;
  }

  private takeSnapshot(): WeightsSnapshot {
    return {
      weights: this.layers.map((l) => new Float64Array(l.weights)),
      biases: this.layers.map((l) => new Float64Array(l.biases)),
    };
  }

  private restoreSnapshot(snap: WeightsSnapshot): void {
    for (let l = 0; l < this.layers.length; l++) {
      this.layers[l].weights.set(snap.weights[l]);
      this.layers[l].biases.set(snap.biases[l]);
    }
  }

  private computeWeightL2Norm(): number {
    let sumSq = 0;
    for (const layer of this.layers) {
      const w = layer.weights;
      for (let i = 0; i < w.length; i++) {
        sumSq += w[i] * w[i];
      }
    }
    return Math.sqrt(sumSq);
  }

  /** Forward pass for a single input vector. Applies inverted dropout only when training=true. */
  public forwardOne(input: number[], training: boolean): number {
    const numLayers = this.layers.length;
    const dropP = training ? this.spec.regularization.dropoutRate : 0;
    const keepProb = 1 - dropP;
    const invKeep = dropP > 0 ? 1 / keepProb : 1;

    for (let l = 0; l < numLayers; l++) {
      const layer = this.layers[l];
      const prev = l === 0 ? input : this.postActs[l - 1];
      const zArr = this.preActs[l];
      const aArr = this.postActs[l];
      const mask = this.dropMasks[l];
      const w = layer.weights;
      const b = layer.biases;
      const inDim = layer.inDim;
      const outDim = layer.outDim;
      const isOutput = l === numLayers - 1;

      for (let o = 0; o < outDim; o++) {
        let sum = b[o];
        const rowOffset = o * inDim;
        for (let i = 0; i < inDim; i++) {
          sum += w[rowOffset + i] * prev[i];
        }
        zArr[o] = sum;

        if (isOutput) {
          aArr[o] = sigmoid(sum);
          mask[o] = 1;
        } else {
          const actVal = activate(sum, this.activation);
          if (dropP > 0) {
            if (this.rng() < keepProb) {
              mask[o] = invKeep;
              aArr[o] = actVal * invKeep;
            } else {
              mask[o] = 0;
              aArr[o] = 0;
            }
          } else {
            mask[o] = 1;
            aArr[o] = actVal;
          }
        }
      }
    }

    return this.postActs[numLayers - 1][0];
  }

  private evaluateSplit(samples: DataSample[]): { loss: number; acc: number } {
    if (samples.length === 0) return { loss: 0, acc: 0 };
    let lossSum = 0;
    let correct = 0;

    for (let s = 0; s < samples.length; s++) {
      const sample = samples[s];
      const rawProb = this.forwardOne(sample.features, false);
      const p = Math.min(Math.max(rawProb, 1e-7), 1 - 1e-7);
      const y = sample.label;
      lossSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
      if ((rawProb >= 0.5 ? 1 : 0) === y) {
        correct++;
      }
    }

    return {
      loss: lossSum / samples.length,
      acc: correct / samples.length,
    };
  }

  /** Run a single training epoch and append metrics to history. */
  public stepEpoch(): EpochMetrics | null {
    if (this.isDone()) return null;

    const trainData = this.dataset.train;
    const n = trainData.length;
    const batchSize = Math.max(4, Math.min(this.spec.architecture.batchSize, n));
    const lr = this.spec.architecture.learningRate;
    const l2 = this.spec.regularization.l2Lambda;
    const numLayers = this.layers.length;

    // Shuffle training indices deterministically for this epoch
    const indices = new Int32Array(n);
    for (let i = 0; i < n; i++) indices[i] = i;
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(this.rng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }

    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;

    for (let start = 0; start < n; start += batchSize) {
      const end = Math.min(start + batchSize, n);
      const actualBatch = end - start;

      // Zero gradients
      for (let l = 0; l < numLayers; l++) {
        this.layers[l].gW.fill(0);
        this.layers[l].gB.fill(0);
      }

      // Accumulate mini-batch gradients via backpropagation
      for (let idx = start; idx < end; idx++) {
        const sample = trainData[indices[idx]];
        const prob = this.forwardOne(sample.features, true);

        // Output layer delta: d(BCE)/d(z_out) = prob - y
        this.deltas[numLayers - 1][0] = prob - sample.label;

        // Backpropagate through hidden layers
        for (let l = numLayers - 2; l >= 0; l--) {
          const nextLayer = this.layers[l + 1];
          const nextDelta = this.deltas[l + 1];
          const curDelta = this.deltas[l];
          const zArr = this.preActs[l];
          const aArr = this.postActs[l];
          const mask = this.dropMasks[l];
          const outDim = this.layers[l].outDim;
          const nextOut = nextLayer.outDim;
          const nextW = nextLayer.weights;

          for (let i = 0; i < outDim; i++) {
            const m = mask[i];
            if (m === 0) {
              curDelta[i] = 0;
              continue;
            }
            let sum = 0;
            for (let k = 0; k < nextOut; k++) {
              sum += nextW[k * outDim + i] * nextDelta[k];
            }
            // Recover unscaled activation for Tanh derivative if inverted dropout was active
            const unscaledPost = m !== 1 ? aArr[i] / m : aArr[i];
            curDelta[i] = sum * m * activateDeriv(zArr[i], unscaledPost, this.activation);
          }
        }

        // Accumulate parameter gradients
        for (let l = 0; l < numLayers; l++) {
          const layer = this.layers[l];
          const prev = l === 0 ? sample.features : this.postActs[l - 1];
          const delta = this.deltas[l];
          const gW = layer.gW;
          const gB = layer.gB;
          const inDim = layer.inDim;
          const outDim = layer.outDim;

          for (let o = 0; o < outDim; o++) {
            const d = delta[o];
            gB[o] += d;
            const rowOffset = o * inDim;
            for (let i = 0; i < inDim; i++) {
              gW[rowOffset + i] += d * prev[i];
            }
          }
        }
      }

      // Adam parameter update with explicit L2 weight decay on weights (not biases)
      this.adamStep++;
      const biasCorr1 = 1 - Math.pow(beta1, this.adamStep);
      const biasCorr2 = 1 - Math.pow(beta2, this.adamStep);
      const invBatch = 1 / actualBatch;

      for (let l = 0; l < numLayers; l++) {
        const layer = this.layers[l];
        const w = layer.weights;
        const b = layer.biases;
        const gW = layer.gW;
        const gB = layer.gB;
        const mW = layer.mW;
        const vW = layer.vW;
        const mB = layer.mB;
        const vB = layer.vB;

        for (let i = 0; i < w.length; i++) {
          const grad = gW[i] * invBatch + l2 * w[i];
          const m = beta1 * mW[i] + (1 - beta1) * grad;
          const v = beta2 * vW[i] + (1 - beta2) * grad * grad;
          mW[i] = m;
          vW[i] = v;
          const mHat = m / biasCorr1;
          const vHat = v / biasCorr2;
          w[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
        }

        for (let o = 0; o < b.length; o++) {
          const grad = gB[o] * invBatch;
          const m = beta1 * mB[o] + (1 - beta1) * grad;
          const v = beta2 * vB[o] + (1 - beta2) * grad * grad;
          mB[o] = m;
          vB[o] = v;
          const mHat = m / biasCorr1;
          const vHat = v / biasCorr2;
          b[o] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
        }
      }
    }

    this.currentEpoch++;

    // Evaluate deterministically (dropout disabled) on train & val splits
    const trainEval = this.evaluateSplit(this.dataset.train);
    const valEval = this.evaluateSplit(this.dataset.val);
    const weightL2Norm = this.computeWeightL2Norm();

    const metric: EpochMetrics = {
      epoch: this.currentEpoch,
      trainLoss: trainEval.loss,
      valLoss: valEval.loss,
      trainAcc: trainEval.acc,
      valAcc: valEval.acc,
      weightL2Norm,
      generalizationGap: valEval.loss - trainEval.loss,
    };
    this.history.push(metric);

    // Track best validation loss for early stopping & diagnostics
    const { earlyStopping, patience, minDelta } = this.spec.regularization;
    if (valEval.loss < this.bestValLoss - minDelta) {
      this.bestValLoss = valEval.loss;
      this.bestEpoch = this.currentEpoch;
      this.waitCounter = 0;
      if (earlyStopping) {
        this.bestSnapshot = this.takeSnapshot();
      }
    } else if (earlyStopping) {
      this.waitCounter++;
      if (this.waitCounter >= patience) {
        this.stopped = true;
        this.earlyStopped = true;
        if (this.bestSnapshot) {
          this.restoreSnapshot(this.bestSnapshot);
        }
      }
    }

    // If reached maxEpochs with earlyStopping enabled, also restore best weights
    if (
      earlyStopping &&
      !this.stopped &&
      this.currentEpoch >= this.spec.architecture.maxEpochs &&
      this.bestSnapshot
    ) {
      this.restoreSnapshot(this.bestSnapshot);
    }

    return metric;
  }

  /** Evaluate the trained (and possibly restored) weights on the held-out Test set. */
  public evaluateTestSet(): TestEvaluation {
    const testSamples = this.dataset.test;
    let lossSum = 0;
    let tp = 0;
    let fp = 0;
    let tn = 0;
    let fn = 0;
    const predictions: { prob: number; actual: 0 | 1 }[] = [];

    for (const s of testSamples) {
      const prob = this.forwardOne(s.features, false);
      const p = Math.min(Math.max(prob, 1e-7), 1 - 1e-7);
      const y = s.label;
      lossSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
      const pred = prob >= 0.5 ? 1 : 0;
      if (pred === 1 && y === 1) tp++;
      else if (pred === 1 && y === 0) fp++;
      else if (pred === 0 && y === 0) tn++;
      else fn++;
      predictions.push({ prob, actual: y });
    }

    const total = Math.max(1, testSamples.length);
    const testLoss = lossSum / total;
    const testAcc = (tp + tn) / total;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    // Compute exact ROC curve and AUC via trapezoidal rule
    const sorted = [...predictions].sort((a, b) => b.prob - a.prob);
    const totalPos = Math.max(1, tp + fn);
    const totalNeg = Math.max(1, tn + fp);
    const rocCurve: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1 }];
    let cumTp = 0;
    let cumFp = 0;

    for (let i = 0; i < sorted.length; i++) {
      if (sorted[i].actual === 1) cumTp++;
      else cumFp++;
      rocCurve.push({
        fpr: cumFp / totalNeg,
        tpr: cumTp / totalPos,
        threshold: sorted[i].prob,
      });
    }

    let rocAuc = 0;
    for (let i = 1; i < rocCurve.length; i++) {
      const dx = rocCurve[i].fpr - rocCurve[i - 1].fpr;
      const avgY = (rocCurve[i].tpr + rocCurve[i - 1].tpr) * 0.5;
      rocAuc += dx * avgY;
    }

    const confusionMatrix: ConfusionMatrix = { tp, fp, tn, fn };

    return {
      testLoss,
      testAcc,
      precision,
      recall,
      f1,
      rocAuc,
      confusionMatrix,
      rocCurve,
      predictions,
    };
  }

  /** Compute 2D probability surface grid for decision boundary visualization. */
  public computeDecisionGrid(resolution = 56): DecisionGrid | null {
    if (!this.dataset.is2D) return null;

    const allPoints = [...this.dataset.train, ...this.dataset.val, ...this.dataset.test];
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;

    for (const p of allPoints) {
      if (p.features[0] < xMin) xMin = p.features[0];
      if (p.features[0] > xMax) xMax = p.features[0];
      if (p.features[1] < yMin) yMin = p.features[1];
      if (p.features[1] > yMax) yMax = p.features[1];
    }

    const padX = (xMax - xMin) * 0.14 || 0.5;
    const padY = (yMax - yMin) * 0.14 || 0.5;
    xMin -= padX;
    xMax += padX;
    yMin -= padY;
    yMax += padY;

    const probs = new Float32Array(resolution * resolution);
    const pt = [0, 0];

    for (let gy = 0; gy < resolution; gy++) {
      // Top row corresponds to yMax
      const y = yMax - (gy / (resolution - 1)) * (yMax - yMin);
      pt[1] = y;
      for (let gx = 0; gx < resolution; gx++) {
        const x = xMin + (gx / (resolution - 1)) * (xMax - xMin);
        pt[0] = x;
        probs[gy * resolution + gx] = this.forwardOne(pt, false);
      }
    }

    return { resolution, xMin, xMax, yMin, yMax, probs };
  }

  /** L2 norm of first-layer weights per input feature to inspect feature suppression. */
  public computeInputFeatureSensitivity(): number[] {
    const first = this.layers[0];
    const sens: number[] = [];
    for (let f = 0; f < first.inDim; f++) {
      let sq = 0;
      for (let o = 0; o < first.outDim; o++) {
        const w = first.weights[o * first.inDim + f];
        sq += w * w;
      }
      sens.push(Math.sqrt(sq));
    }
    return sens;
  }

  /** Build immutable ExperimentResult snapshot (usable mid-training or on completion). */
  public toResult(completed: boolean): ExperimentResult {
    const last = this.history[this.history.length - 1];
    const effectiveMetric =
      completed && this.spec.regularization.earlyStopping
        ? this.history[Math.max(0, this.bestEpoch - 1)] ?? last
        : last;

    const finalTrainLoss = effectiveMetric ? effectiveMetric.trainLoss : 0;
    const finalValLoss = effectiveMetric ? effectiveMetric.valLoss : 0;
    const finalTrainAcc = effectiveMetric ? effectiveMetric.trainAcc : 0;
    const finalValAcc = effectiveMetric ? effectiveMetric.valAcc : 0;
    const finalWeightNorm = completed
      ? this.computeWeightL2Norm()
      : effectiveMetric?.weightL2Norm ?? 0;

    return {
      spec: this.spec,
      status: completed ? 'completed' : 'running',
      history: [...this.history],
      bestEpoch: this.bestEpoch,
      stoppedEpoch: this.currentEpoch,
      earlyStopped: this.earlyStopped,
      finalTrainLoss,
      finalValLoss,
      finalTrainAcc,
      finalValAcc,
      finalWeightNorm,
      generalizationGap: finalValLoss - finalTrainLoss,
      diagnosis: diagnoseGeneralization(
        this.history,
        this.bestEpoch,
        this.spec.regularization.earlyStopping
      ),
      testEval: completed ? this.evaluateTestSet() : null,
      decisionGrid: completed ? this.computeDecisionGrid(56) : null,
      inputFeatureSensitivity: completed ? this.computeInputFeatureSensitivity() : [],
      durationMs: Math.round(performance.now() - this.startTime),
    };
  }
}
