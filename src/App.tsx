import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { prepareDataset } from './ml/datasets';
import { NeuralNetworkTrainer } from './ml/neuralNet';
import {
  createDefaultVariants,
  DEFAULT_ARCHITECTURE,
  VARIANT_PALETTE,
} from './ml/reportGenerator';
import type {
  DataSample,
  DatasetConfig,
  ExperimentResult,
  ExperimentVariantSpec,
  ModelArchitecture,
  RegularizationConfig,
} from './ml/types';
import { DatasetView } from './components/DatasetView';
import { EvaluationView } from './components/EvaluationView';
import { ExperimentWorkbench } from './components/ExperimentWorkbench';
import { ReportView } from './components/ReportView';

type ActiveTab = 'dataset' | 'experiments' | 'evaluation' | 'report';

const STORAGE_KEY = 'validbench_saved_variants_v1';

const DEFAULT_DATASET_CONFIG: DatasetConfig = {
  preset: 'moons',
  sampleCount: 240,
  featureNoise: 0.24,
  labelNoise: 0.1,
  trainRatio: 0.6,
  valRatio: 0.2,
  testRatio: 0.2,
  standardize: true,
  seed: 42,
};

function loadInitialVariants(): ExperimentVariantSpec[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return createDefaultVariants(DEFAULT_ARCHITECTURE);
    const parsed = JSON.parse(raw) as ExperimentVariantSpec[];
    if (Array.isArray(parsed) && parsed.length >= 2) {
      return parsed;
    }
  } catch {
    // fallback to defaults
  }
  return createDefaultVariants(DEFAULT_ARCHITECTURE);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('experiments');
  const [datasetConfig, setDatasetConfig] = useState<DatasetConfig>(DEFAULT_DATASET_CONFIG);
  const [customData, setCustomData] = useState<{
    name: string;
    featureNames: string[];
    samples: DataSample[];
  } | null>(null);

  const [sharedArch, setSharedArch] = useState<ModelArchitecture>(DEFAULT_ARCHITECTURE);
  const [variants, setVariants] = useState<ExperimentVariantSpec[]>(loadInitialVariants);
  const [results, setResults] = useState<ExperimentResult[]>([]);
  const [isTraining, setIsTraining] = useState<boolean>(false);

  const rafRef = useRef<number | null>(null);
  const runIdRef = useRef<number>(0);

  const dataset = useMemo(
    () => prepareDataset(datasetConfig, customData),
    [datasetConfig, customData]
  );

  // Persist user's variant configurations locally
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(variants));
    } catch {
      // ignore quota errors
    }
  }, [variants]);

  const cancelRunningLoop = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    runIdRef.current++;
  }, []);

  /**
   * Executes one or more neural network trainers smoothly across animation frames
   * so learning curves update live without blocking user interaction.
   */
  const runTrainers = useCallback(
    (specsToRun: ExperimentVariantSpec[], replaceAll: boolean) => {
      cancelRunningLoop();
      const myRunId = runIdRef.current;

      const trainers = specsToRun.map(
        (spec) =>
          new NeuralNetworkTrainer(
            { ...spec, architecture: { ...sharedArch } },
            dataset
          )
      );

      setIsTraining(true);

      // Initialize placeholders in results state
      setResults((prev) => {
        const fresh = trainers.map((t) => t.toResult(false));
        if (replaceAll) return fresh;
        const map = new Map(prev.map((r) => [r.spec.id, r]));
        for (const r of fresh) map.set(r.spec.id, r);
        return variants
          .map((v) => map.get(v.id))
          .filter((r): r is ExperimentResult => Boolean(r));
      });

      const epochsPerFrame = trainers.length > 3 ? 6 : 10;

      const tick = () => {
        if (myRunId !== runIdRef.current) return;

        let anyRemaining = false;
        const updates = new Map<string, ExperimentResult>();

        for (const trainer of trainers) {
          if (!trainer.isDone()) {
            for (let k = 0; k < epochsPerFrame; k++) {
              if (trainer.isDone()) break;
              trainer.stepEpoch();
            }
          }
          const done = trainer.isDone();
          if (!done) anyRemaining = true;
          updates.set(trainer.spec.id, trainer.toResult(done));
        }

        setResults((prev) => {
          if (replaceAll) {
            return trainers.map((t) => updates.get(t.spec.id)!);
          }
          return prev.map((item) => updates.get(item.spec.id) ?? item);
        });

        if (anyRemaining) {
          rafRef.current = requestAnimationFrame(tick);
        } else {
          rafRef.current = null;
          setIsTraining(false);
        }
      };

      rafRef.current = requestAnimationFrame(tick);
    },
    [cancelRunningLoop, dataset, sharedArch, variants]
  );

  // Auto-run the initial benchmark suite on mount so the workbench opens with live empirical data
  const didAutoRunRef = useRef(false);
  useEffect(() => {
    if (!didAutoRunRef.current) {
      didAutoRunRef.current = true;
      runTrainers(variants, true);
    }
    return () => {
      cancelRunningLoop();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleRunAll = useCallback(() => {
    runTrainers(variants, true);
  }, [runTrainers, variants]);

  const handleRunSingle = useCallback(
    (id: string) => {
      const target = variants.find((v) => v.id === id);
      if (target) {
        runTrainers([target], false);
      }
    },
    [runTrainers, variants]
  );

  const handleUpdateDatasetConfig = (patch: Partial<DatasetConfig>) => {
    setDatasetConfig((prev) => ({ ...prev, ...patch }));
  };

  const handleUploadCustom = (data: {
    name: string;
    featureNames: string[];
    samples: DataSample[];
  }) => {
    setCustomData(data);
    setDatasetConfig((prev) => ({ ...prev, preset: 'custom' }));
  };

  const handleUpdateSharedArch = (patch: Partial<ModelArchitecture>) => {
    setSharedArch((prev) => ({ ...prev, ...patch }));
  };

  const handleUpdateVariantReg = (id: string, patch: Partial<RegularizationConfig>) => {
    setVariants((prev) =>
      prev.map((v) =>
        v.id === id
          ? { ...v, regularization: { ...v.regularization, ...patch } }
          : v
      )
    );
  };

  const handleAddCustomVariant = (): string => {
    const idx = variants.length;
    const color = VARIANT_PALETTE[idx % VARIANT_PALETTE.length];
    const newId = `custom-${Date.now().toString(36)}`;
    const nextVariant: ExperimentVariantSpec = {
      id: newId,
      name: `Custom Variant ${idx}`,
      shortLabel: `Custom ${idx}`,
      color,
      architecture: { ...sharedArch },
      regularization: {
        l2Lambda: 0.008,
        dropoutRate: 0.2,
        earlyStopping: true,
        patience: 16,
        minDelta: 0.002,
      },
    };
    setVariants((prev) => [...prev, nextVariant]);
    return newId;
  };

  const handleDeleteVariant = (id: string) => {
    setVariants((prev) => prev.filter((v) => v.id !== id));
    setResults((prev) => prev.filter((r) => r.spec.id !== id));
  };

  const handleResetVariants = () => {
    const defaults = createDefaultVariants(sharedArch);
    setVariants(defaults);
    runTrainers(defaults, true);
  };

  const handleApplyDatasetAndRun = () => {
    setActiveTab('experiments');
    runTrainers(variants, true);
  };

  const navItems: { id: ActiveTab; label: string }[] = [
    { id: 'dataset', label: 'Dataset' },
    { id: 'experiments', label: 'Experiments' },
    { id: 'evaluation', label: 'Evaluation' },
    { id: 'report', label: 'Report' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-white border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
          {/* Zone 1: Single-element brand wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('experiments')}
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            ValidBench
          </button>

          {/* Zone 2: Clean single-line text navigation links */}
          <nav
            aria-label="Workspace Sections"
            className="flex items-center gap-6 overflow-x-auto"
          >
            {navItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative py-4 text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    isActive
                      ? 'text-slate-900'
                      : 'text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                  {isActive && (
                    <span className="absolute left-0 right-0 bottom-0 h-0.5 bg-blue-600" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Single Primary Action */}
          <div className="flex items-center shrink-0">
            <button
              type="button"
              disabled={isTraining}
              onClick={handleRunAll}
              className="px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {isTraining ? 'Training...' : 'Run Suite'}
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace Stage */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6">
        {activeTab === 'dataset' && (
          <DatasetView
            datasetConfig={datasetConfig}
            dataset={dataset}
            customDatasetName={customData?.name ?? null}
            onUpdateConfig={handleUpdateDatasetConfig}
            onUploadCustom={handleUploadCustom}
            onApplyAndRun={handleApplyDatasetAndRun}
          />
        )}

        {activeTab === 'experiments' && (
          <ExperimentWorkbench
            dataset={dataset}
            sharedArch={sharedArch}
            variants={variants}
            results={results}
            isTraining={isTraining}
            onUpdateSharedArch={handleUpdateSharedArch}
            onUpdateVariantReg={handleUpdateVariantReg}
            onAddCustomVariant={handleAddCustomVariant}
            onDeleteVariant={handleDeleteVariant}
            onResetVariants={handleResetVariants}
            onRunSingle={handleRunSingle}
            onRunAll={handleRunAll}
          />
        )}

        {activeTab === 'evaluation' && (
          <EvaluationView
            dataset={dataset}
            results={results}
            onRunSuite={handleRunAll}
          />
        )}

        {activeTab === 'report' && (
          <ReportView
            dataset={dataset}
            datasetConfig={datasetConfig}
            sharedArch={sharedArch}
            variants={variants}
            results={results}
          />
        )}
      </main>
    </div>
  );
}
