import type {
  DataSample,
  DatasetConfig,
  DatasetPresetId,
  FeatureStat,
  PreparedDataset,
} from './types';

/**
 * Deterministic PRNG (Mulberry32) so dataset splits, weight initialization,
 * and dropout masks are reproducible across experiment runs.
 */
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller transform for standard normal samples N(0, 1). */
export function randNormal(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function shuffleInPlace<T>(arr: T[], rng: () => number): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

export interface DatasetPresetMeta {
  id: Exclude<DatasetPresetId, 'custom'>;
  name: string;
  shortName: string;
  description: string;
  featureNames: string[];
  classLabels: [string, string];
  is2D: boolean;
  defaultSampleCount: number;
  defaultFeatureNoise: number;
  defaultLabelNoise: number;
}

export const DATASET_PRESETS: DatasetPresetMeta[] = [
  {
    id: 'moons',
    name: 'Interleaving Moons',
    shortName: 'Moons (2D)',
    description:
      'Two interleaving non-linear crescents with Gaussian scatter and stochastic label noise. Ideal for observing decision-boundary memorization versus smooth regularization.',
    featureNames: ['Feature X1', 'Feature X2'],
    classLabels: ['Class 0', 'Class 1'],
    is2D: true,
    defaultSampleCount: 240,
    defaultFeatureNoise: 0.24,
    defaultLabelNoise: 0.1,
  },
  {
    id: 'circles',
    name: 'Concentric Rings',
    shortName: 'Rings (2D)',
    description:
      'Radially separable inner and outer rings with overlapping boundary noise. Highlights radial overfitting islands when model capacity exceeds sample density.',
    featureNames: ['Radial X1', 'Radial X2'],
    classLabels: ['Inner Ring', 'Outer Ring'],
    is2D: true,
    defaultSampleCount: 260,
    defaultFeatureNoise: 0.2,
    defaultLabelNoise: 0.08,
  },
  {
    id: 'spirals',
    name: 'Twin Spirals',
    shortName: 'Spirals (2D)',
    description:
      'High-curvature dual spirals requiring deep non-linear capacity. Unregularized models over-warp sparse outer arms; L2 and dropout stabilize generalization.',
    featureNames: ['Coord X1', 'Coord X2'],
    classLabels: ['Arm A', 'Arm B'],
    is2D: true,
    defaultSampleCount: 300,
    defaultFeatureNoise: 0.18,
    defaultLabelNoise: 0.06,
  },
  {
    id: 'sensor8d',
    name: 'Industrial Sensor Telemetry (8D)',
    shortName: 'Sensors (8D)',
    description:
      'Eight-feature tabular anomaly detection benchmark combining 6 physical telemetry channels with 2 pure distractor noise channels to test weight-decay feature suppression.',
    featureNames: [
      'Bearing Temp',
      'Vibration RMS',
      'Line Pressure',
      'Spindle RPM',
      'Current Draw',
      'Acoustic Crest',
      'Noise Channel A',
      'Noise Channel B',
    ],
    classLabels: ['Nominal', 'Fault'],
    is2D: false,
    defaultSampleCount: 360,
    defaultFeatureNoise: 0.32,
    defaultLabelNoise: 0.08,
  },
];

function generatePresetSamples(config: DatasetConfig): {
  samples: DataSample[];
  meta: DatasetPresetMeta;
} {
  const presetMeta =
    DATASET_PRESETS.find((p) => p.id === config.preset) ?? DATASET_PRESETS[0];
  const rng = createRng(config.seed * 7919 + 17);
  const n = config.sampleCount;
  const samples: DataSample[] = [];

  if (presetMeta.id === 'moons') {
    const half = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const isSecond = i >= half;
      const angle = (Math.PI * (isSecond ? i - half : i)) / Math.max(1, half - 1);
      const baseX = isSecond ? 1 - Math.cos(angle) : Math.cos(angle);
      const baseY = isSecond ? 1 - Math.sin(angle) - 0.5 : Math.sin(angle);
      const x1 = baseX + randNormal(rng) * config.featureNoise;
      const x2 = baseY + randNormal(rng) * config.featureNoise;
      const flip = rng() < config.labelNoise;
      const rawLabel: 0 | 1 = isSecond ? 1 : 0;
      const label: 0 | 1 = flip ? (rawLabel === 1 ? 0 : 1) : rawLabel;
      samples.push({ features: [x1, x2], label, isNoisyLabel: flip });
    }
  } else if (presetMeta.id === 'circles') {
    const half = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const isOuter = i >= half;
      const radius = isOuter ? 1.05 : 0.45;
      const theta = rng() * 2 * Math.PI;
      const x1 = radius * Math.cos(theta) + randNormal(rng) * config.featureNoise;
      const x2 = radius * Math.sin(theta) + randNormal(rng) * config.featureNoise;
      const flip = rng() < config.labelNoise;
      const rawLabel: 0 | 1 = isOuter ? 1 : 0;
      const label: 0 | 1 = flip ? (rawLabel === 1 ? 0 : 1) : rawLabel;
      samples.push({ features: [x1, x2], label, isNoisyLabel: flip });
    }
  } else if (presetMeta.id === 'spirals') {
    const half = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const isArmB = i >= half;
      const idx = isArmB ? i - half : i;
      const t = (idx / Math.max(1, half)) * 1.0;
      const r = 0.15 + t * 1.15;
      const theta = t * 2.65 * Math.PI + (isArmB ? Math.PI : 0);
      const x1 = r * Math.cos(theta) + randNormal(rng) * config.featureNoise;
      const x2 = r * Math.sin(theta) + randNormal(rng) * config.featureNoise;
      const flip = rng() < config.labelNoise;
      const rawLabel: 0 | 1 = isArmB ? 1 : 0;
      const label: 0 | 1 = flip ? (rawLabel === 1 ? 0 : 1) : rawLabel;
      samples.push({ features: [x1, x2], label, isNoisyLabel: flip });
    }
  } else {
    // 8-feature industrial telemetry dataset (unscaled realistic ranges, 2 spurious channels)
    for (let i = 0; i < n; i++) {
      const z1 = randNormal(rng); // thermal load
      const z2 = randNormal(rng); // mechanical imbalance
      const z3 = randNormal(rng); // pressure surge

      const temp = 68 + z1 * 11 + randNormal(rng) * 3.5;
      const vib = 2.4 + z2 * 0.9 + 0.35 * z1 + randNormal(rng) * 0.35;
      const pressure = 115 + z3 * 16 - 0.25 * z2 * 10 + randNormal(rng) * 4;
      const rpm = 1480 + z2 * 95 + z3 * 55 + randNormal(rng) * 30;
      const current = 14.5 + z1 * 2.1 + z2 * 1.4 + randNormal(rng) * 0.6;
      const acoustic = 54 + 0.8 * z1 * z2 * 4 + z3 * 3.2 + randNormal(rng) * 2.2;
      // Spurious distractor channels with zero true correlation to label
      const noiseA = randNormal(rng) * 25 + 50;
      const noiseB = randNormal(rng) * 0.8 - 0.2;

      const score =
        0.75 * z1 +
        0.85 * z2 -
        0.45 * z3 +
        0.55 * (z1 * z2) +
        0.3 * (z2 * z2 - 1) +
        randNormal(rng) * config.featureNoise;
      const rawLabel: 0 | 1 = score > 0.12 ? 1 : 0;
      const flip = rng() < config.labelNoise;
      const label: 0 | 1 = flip ? (rawLabel === 1 ? 0 : 1) : rawLabel;

      samples.push({
        features: [temp, vib, pressure, rpm, current, acoustic, noiseA, noiseB],
        label,
        isNoisyLabel: flip,
      });
    }
  }

  return { samples, meta: presetMeta };
}

/**
 * Stratified Train / Validation / Test split preserving class balance,
 * followed by strictly leak-free Z-score standardization fitted ONLY on train.
 */
export function prepareDataset(
  config: DatasetConfig,
  customData?: {
    name: string;
    featureNames: string[];
    samples: DataSample[];
  } | null
): PreparedDataset {
  let rawSamples: DataSample[];
  let name: string;
  let description: string;
  let featureNames: string[];
  let classLabels: [string, string] = ['Class 0', 'Class 1'];
  let is2D: boolean;

  if (config.preset === 'custom' && customData && customData.samples.length >= 30) {
    rawSamples = customData.samples.map((s) => ({
      features: [...s.features],
      label: s.label,
    }));
    name = customData.name;
    description = `Custom uploaded tabular dataset (${rawSamples.length} rows, ${customData.featureNames.length} numeric features).`;
    featureNames = customData.featureNames;
    is2D = featureNames.length === 2;
  } else {
    const generated = generatePresetSamples(config);
    rawSamples = generated.samples;
    name = generated.meta.name;
    description = generated.meta.description;
    featureNames = generated.meta.featureNames;
    classLabels = generated.meta.classLabels;
    is2D = generated.meta.is2D;
  }

  const rng = createRng(config.seed * 3571 + 101);
  const class0 = shuffleInPlace(
    rawSamples.filter((s) => s.label === 0),
    rng
  );
  const class1 = shuffleInPlace(
    rawSamples.filter((s) => s.label === 1),
    rng
  );

  const splitClass = (arr: DataSample[]) => {
    const nTrain = Math.max(2, Math.round(arr.length * config.trainRatio));
    const nVal = Math.max(2, Math.round(arr.length * config.valRatio));
    const clampedTrain = Math.min(nTrain, arr.length - 4);
    const clampedVal = Math.min(nVal, arr.length - clampedTrain - 2);
    return {
      train: arr.slice(0, clampedTrain),
      val: arr.slice(clampedTrain, clampedTrain + clampedVal),
      test: arr.slice(clampedTrain + clampedVal),
    };
  };

  const s0 = splitClass(class0);
  const s1 = splitClass(class1);

  const rawTrain = shuffleInPlace([...s0.train, ...s1.train], rng);
  const rawVal = shuffleInPlace([...s0.val, ...s1.val], rng);
  const rawTest = shuffleInPlace([...s0.test, ...s1.test], rng);

  const numFeatures = featureNames.length;
  const featureStats: FeatureStat[] = [];

  // Fit mean & standard deviation strictly on Training split (zero data leakage)
  for (let f = 0; f < numFeatures; f++) {
    let sum = 0;
    let rawMin = Infinity;
    let rawMax = -Infinity;
    for (const s of rawTrain) {
      const v = s.features[f];
      sum += v;
      if (v < rawMin) rawMin = v;
      if (v > rawMax) rawMax = v;
    }
    const mean = sum / Math.max(1, rawTrain.length);
    let sqSum = 0;
    for (const s of rawTrain) {
      const d = s.features[f] - mean;
      sqSum += d * d;
    }
    const std = Math.sqrt(sqSum / Math.max(1, rawTrain.length)) || 1;

    featureStats.push({
      name: featureNames[f],
      trainMean: mean,
      trainStd: std,
      rawMin,
      rawMax,
      isInformative:
        config.preset === 'sensor8d' ? f < 6 : true,
    });
  }

  const transformSplit = (split: DataSample[]): DataSample[] => {
    if (!config.standardize) {
      return split.map((s) => ({ ...s, features: [...s.features] }));
    }
    return split.map((s) => ({
      ...s,
      features: s.features.map((v, f) => (v - featureStats[f].trainMean) / featureStats[f].trainStd),
    }));
  };

  const train = transformSplit(rawTrain);
  const val = transformSplit(rawVal);
  const test = transformSplit(rawTest);

  const posRate = (arr: DataSample[]) =>
    arr.length ? arr.reduce((acc, s) => acc + s.label, 0) / arr.length : 0;

  return {
    id: config.preset === 'custom' && customData ? 'custom' : config.preset,
    name,
    description,
    featureNames,
    classLabels,
    is2D,
    train,
    val,
    test,
    rawTrain,
    rawVal,
    rawTest,
    featureStats,
    standardized: config.standardize,
    classBalance: {
      trainPositiveRate: posRate(train),
      valPositiveRate: posRate(val),
      testPositiveRate: posRate(test),
    },
  };
}

/**
 * Parse a user-uploaded CSV where the last column is a binary label (0/1 or two distinct labels)
 * and all preceding columns are numeric features.
 */
export function parseCsvDataset(
  csvText: string,
  fileName: string
): { name: string; featureNames: string[]; samples: DataSample[] } | { error: string } {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 31) {
    return { error: 'CSV must contain a header row plus at least 30 data rows.' };
  }

  const rawHeader = lines[0].split(',').map((h) => h.trim());
  const firstDataCells = lines[1].split(',').map((c) => c.trim());
  const hasHeader = rawHeader.some((cell) => Number.isNaN(Number(cell)));

  const colCount = firstDataCells.length;
  if (colCount < 3 || colCount > 21) {
    return {
      error: 'CSV must have between 2 and 20 numeric feature columns plus 1 binary target column.',
    };
  }

  const featureNames = hasHeader
    ? rawHeader.slice(0, colCount - 1)
    : Array.from({ length: colCount - 1 }, (_, i) => `Feature ${i + 1}`);

  const startRow = hasHeader ? 1 : 0;
  const parsedRows: { features: number[]; rawTarget: string }[] = [];
  const targetValues = new Set<string>();

  for (let r = startRow; r < lines.length; r++) {
    const cells = lines[r].split(',').map((c) => c.trim());
    if (cells.length !== colCount) continue;
    const feats: number[] = [];
    let valid = true;
    for (let c = 0; c < colCount - 1; c++) {
      const val = Number(cells[c]);
      if (!Number.isFinite(val)) {
        valid = false;
        break;
      }
      feats.push(val);
    }
    if (!valid) continue;
    const rawTarget = cells[colCount - 1];
    targetValues.add(rawTarget);
    parsedRows.push({ features: feats, rawTarget });
  }

  if (parsedRows.length < 30) {
    return { error: 'Fewer than 30 valid numeric rows were parsed from the CSV.' };
  }

  const distinctTargets = Array.from(targetValues).sort();
  if (distinctTargets.length !== 2) {
    return {
      error: `Target column must be binary (2 classes). Found ${distinctTargets.length} distinct values.`,
    };
  }

  const positiveToken = distinctTargets[1];
  const samples: DataSample[] = parsedRows.slice(0, 1200).map((row) => ({
    features: row.features,
    label: row.rawTarget === positiveToken ? 1 : 0,
  }));

  return {
    name: fileName.replace(/\.csv$/i, ''),
    featureNames,
    samples,
  };
}
