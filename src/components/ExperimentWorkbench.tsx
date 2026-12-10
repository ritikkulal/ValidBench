import React, { useState } from 'react';
import { Play, Plus, Trash2, RotateCcw } from 'lucide-react';
import { formatRegSummary } from '../ml/reportGenerator';
import type {
  ActivationType,
  ExperimentResult,
  ExperimentVariantSpec,
  ModelArchitecture,
  PreparedDataset,
  RegularizationConfig,
} from '../ml/types';
import {
  DecisionBoundaryCanvas,
  FeatureSensitivityChart,
} from './DecisionBoundaryCanvas';
import { CurveMetricMode, LearningCurveChart } from './LearningCurveChart';

interface ExperimentWorkbenchProps {
  dataset: PreparedDataset;
  sharedArch: ModelArchitecture;
  variants: ExperimentVariantSpec[];
  results: ExperimentResult[];
  isTraining: boolean;
  onUpdateSharedArch: (patch: Partial<ModelArchitecture>) => void;
  onUpdateVariantReg: (id: string, patch: Partial<RegularizationConfig>) => void;
  onAddCustomVariant: () => string;
  onDeleteVariant: (id: string) => void;
  onResetVariants: () => void;
  onRunSingle: (id: string) => void;
  onRunAll: () => void;
}

const ARCH_PRESETS: { label: string; layers: number[] }[] = [
  { label: 'Compact (16-8)', layers: [16, 8] },
  { label: 'Standard (40-32-16)', layers: [40, 32, 16] },
  { label: 'High Capacity (64-48-24)', layers: [64, 48, 24] },
];

export const ExperimentWorkbench: React.FC<ExperimentWorkbenchProps> = ({
  dataset,
  sharedArch,
  variants,
  results,
  isTraining,
  onUpdateSharedArch,
  onUpdateVariantReg,
  onAddCustomVariant,
  onDeleteVariant,
  onResetVariants,
  onRunSingle,
  onRunAll,
}) => {
  const [selectedVariantId, setSelectedVariantId] = useState<string>('l2-decay');
  const [metricMode, setMetricMode] = useState<CurveMetricMode>('loss');
  const [showTrainCurves, setShowTrainCurves] = useState<boolean>(true);
  const [hiddenIds, setHiddenIds] = useState<Set<string>>(new Set());

  const activeVariant =
    variants.find((v) => v.id === selectedVariantId) ?? variants[0];

  const visibleIds = new Set(
    variants.filter((v) => !hiddenIds.has(v.id)).map((v) => v.id)
  );

  const toggleVisible = (id: string) => {
    setHiddenIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const baselineResult =
    results.find((r) => r.spec.isBaseline) ?? results[0] ?? null;
  const selectedResult =
    results.find((r) => r.spec.id === activeVariant?.id) ??
    results[1] ??
    baselineResult;

  const completed = results.filter((r) => r.status === 'completed' && r.testEval);
  const bestByVal = [...completed].sort((a, b) => a.finalValLoss - b.finalValLoss)[0] ?? null;

  return (
    <div className="space-y-5">
      {/* Top Metric Strip (Quiet, single-elevation, tabular numerals) */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
          <div className="text-xs text-slate-500">Active Benchmark</div>
          <div className="text-lg font-semibold text-slate-900 mt-1 truncate">
            {dataset.name}
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
            {dataset.train.length} tr · {dataset.val.length} val · {dataset.test.length} test
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
          <div className="text-xs text-slate-500">Baseline Overfit Gap</div>
          <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
            {baselineResult && baselineResult.history.length > 0
              ? `${baselineResult.generalizationGap >= 0 ? '+' : ''}${baselineResult.generalizationGap.toFixed(3)}`
              : '—'}
          </div>
          <div className="text-xs text-slate-500 mt-0.5">
            {baselineResult ? baselineResult.diagnosis : 'Pending run'}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
          <div className="text-xs text-slate-500">Best Validation Loss</div>
          <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
            {bestByVal ? bestByVal.finalValLoss.toFixed(3) : '—'}
          </div>
          <div className="text-xs text-slate-500 mt-0.5 truncate">
            {bestByVal ? bestByVal.spec.name : 'Pending run'}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
          <div className="text-xs text-slate-500">Best Held-Out Test Accuracy</div>
          <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
            {bestByVal?.testEval
              ? `${(bestByVal.testEval.testAcc * 100).toFixed(1)}%`
              : '—'}
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
            {bestByVal?.testEval
              ? `ROC-AUC ${bestByVal.testEval.rocAuc.toFixed(3)}`
              : 'Evaluated after training'}
          </div>
        </div>
      </div>

      {/* Asymmetric Split Console: Left Control Column + Right Stage */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Parameter & Regularization Column (4 cols / ~360px on desktop) */}
        <aside className="lg:col-span-4 space-y-5">
          {/* Shared Architecture Panel */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">
                Network Architecture
              </h2>
              <span className="text-xs font-mono text-slate-500 tabular-nums">
                [{dataset.featureNames.length} → {sharedArch.hiddenLayers.join(' → ')} → 1]
              </span>
            </div>

            <div className="space-y-3">
              <div>
                <label className="block text-xs text-slate-600 mb-1.5">
                  Hidden Layer Capacity
                </label>
                <div className="grid grid-cols-1 gap-1.5">
                  {ARCH_PRESETS.map((preset) => {
                    const isCurrent =
                      preset.layers.join(',') === sharedArch.hiddenLayers.join(',');
                    return (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() =>
                          onUpdateSharedArch({ hiddenLayers: [...preset.layers] })
                        }
                        className={`text-left px-3 py-1.5 text-xs rounded-md border transition-colors ${
                          isCurrent
                            ? 'border-blue-600 bg-blue-50/60 font-medium text-slate-900'
                            : 'border-slate-200 text-slate-600 hover:border-slate-300'
                        }`}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs text-slate-600 mb-1">Activation</label>
                  <div className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-md">
                    {(['relu', 'tanh'] as ActivationType[]).map((act) => (
                      <button
                        key={act}
                        type="button"
                        onClick={() => onUpdateSharedArch({ activation: act })}
                        className={`flex-1 py-1 text-xs font-medium rounded transition-colors ${
                          sharedArch.activation === act
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {act === 'relu' ? 'ReLU' : 'Tanh'}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">Epochs</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      {sharedArch.maxEpochs}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={60}
                    max={300}
                    step={20}
                    value={sharedArch.maxEpochs}
                    onChange={(e) =>
                      onUpdateSharedArch({ maxEpochs: Number(e.target.value) })
                    }
                    className="w-full mt-1"
                  />
                </div>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-600">Adam Learning Rate</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {sharedArch.learningRate.toFixed(3)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.002}
                  max={0.03}
                  step={0.002}
                  value={sharedArch.learningRate}
                  onChange={(e) =>
                    onUpdateSharedArch({ learningRate: Number(e.target.value) })
                  }
                  className="w-full"
                />
              </div>
            </div>
          </div>

          {/* Regularization Variant Inspector & Tuner */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-900">
                Regularization Experiments
              </h2>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    const id = onAddCustomVariant();
                    setSelectedVariantId(id);
                  }}
                  disabled={variants.length >= 7}
                  className="inline-flex items-center gap-1 px-2 py-1 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded hover:bg-slate-100 disabled:opacity-40 transition-colors whitespace-nowrap"
                >
                  <Plus className="w-3 h-3" />
                  Add
                </button>
                <button
                  type="button"
                  onClick={onResetVariants}
                  className="p-1.5 text-slate-500 hover:text-slate-800 rounded hover:bg-slate-100 transition-colors"
                  title="Reset default variants"
                  aria-label="Reset default variants"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {/* Variant list selector */}
            <div className="divide-y divide-slate-100 border border-slate-200 rounded-md overflow-hidden">
              {variants.map((v) => {
                const isSelected = v.id === activeVariant?.id;
                const res = results.find((r) => r.spec.id === v.id);
                return (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => setSelectedVariantId(v.id)}
                    className={`w-full text-left px-3 py-2.5 flex items-center justify-between gap-2 transition-colors ${
                      isSelected ? 'bg-slate-50' : 'bg-white hover:bg-slate-50/60'
                    }`}
                  >
                    <div className="min-w-0 flex items-center gap-2.5">
                      <span
                        className="w-2.5 h-2.5 rounded-xs shrink-0"
                        style={{ backgroundColor: v.color }}
                      />
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-900 truncate">
                          {v.name}
                        </div>
                        <div className="text-[11px] font-mono text-slate-500 truncate">
                          {formatRegSummary(v)}
                        </div>
                      </div>
                    </div>
                    <div className="text-right font-mono tabular-nums text-[11px] shrink-0">
                      {res?.testEval ? (
                        <span className="text-slate-900 font-medium">
                          {(res.testEval.testAcc * 100).toFixed(1)}%
                        </span>
                      ) : res?.status === 'running' ? (
                        <span className="text-blue-600">Ep {res.stoppedEpoch}</span>
                      ) : (
                        <span className="text-slate-400">—</span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Active Variant Hyperparameter Controls */}
            {activeVariant && (
              <div className="pt-3 border-t border-slate-100 space-y-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-900 truncate">
                    Tune: {activeVariant.name}
                  </span>
                  {!activeVariant.isBaseline && variants.length > 2 && (
                    <button
                      type="button"
                      onClick={() => {
                        const fallbackId = variants[0].id;
                        onDeleteVariant(activeVariant.id);
                        setSelectedVariantId(fallbackId);
                      }}
                      className="inline-flex items-center gap-1 text-[11px] text-rose-600 hover:text-rose-800"
                    >
                      <Trash2 className="w-3 h-3" />
                      Remove
                    </button>
                  )}
                </div>

                {/* L2 Weight Decay */}
                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">L2 Weight Decay (λ)</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {activeVariant.regularization.l2Lambda.toFixed(4)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.05}
                    step={0.001}
                    value={activeVariant.regularization.l2Lambda}
                    onChange={(e) =>
                      onUpdateVariantReg(activeVariant.id, {
                        l2Lambda: Number(e.target.value),
                      })
                    }
                    className="w-full"
                  />
                </div>

                {/* Inverted Dropout */}
                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">Inverted Dropout Rate (p)</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {(activeVariant.regularization.dropoutRate * 100).toFixed(0)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.6}
                    step={0.05}
                    value={activeVariant.regularization.dropoutRate}
                    onChange={(e) =>
                      onUpdateVariantReg(activeVariant.id, {
                        dropoutRate: Number(e.target.value),
                      })
                    }
                    className="w-full"
                  />
                </div>

                {/* Early Stopping */}
                <div className="space-y-2 pt-1">
                  <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
                    <span className="font-medium">Early Stopping (Restore Best)</span>
                    <input
                      type="checkbox"
                      checked={activeVariant.regularization.earlyStopping}
                      onChange={(e) =>
                        onUpdateVariantReg(activeVariant.id, {
                          earlyStopping: e.target.checked,
                        })
                      }
                      className="w-4 h-4 accent-blue-600"
                    />
                  </label>

                  {activeVariant.regularization.earlyStopping && (
                    <div>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-500">Validation Patience</span>
                        <span className="font-mono tabular-nums text-slate-900">
                          {activeVariant.regularization.patience} epochs
                        </span>
                      </div>
                      <input
                        type="range"
                        min={5}
                        max={45}
                        step={1}
                        value={activeVariant.regularization.patience}
                        onChange={(e) =>
                          onUpdateVariantReg(activeVariant.id, {
                            patience: Number(e.target.value),
                          })
                        }
                        className="w-full"
                      />
                    </div>
                  )}
                </div>

                <div className="pt-2 flex items-center gap-2">
                  <button
                    type="button"
                    disabled={isTraining}
                    onClick={() => onRunSingle(activeVariant.id)}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 border border-slate-200 rounded-md hover:bg-slate-200 disabled:opacity-50 transition-colors whitespace-nowrap"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Train Selected
                  </button>
                  <button
                    type="button"
                    disabled={isTraining}
                    onClick={onRunAll}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap"
                  >
                    {isTraining ? 'Training...' : 'Run Full Suite'}
                  </button>
                </div>
              </div>
            )}
          </div>
        </aside>

        {/* Right Visualization Stage (8 cols) */}
        <section className="lg:col-span-8 space-y-5">
          {/* Interactive Legend / Curve Filter Row */}
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <span className="text-xs font-medium text-slate-600">
              Plot Visibility
            </span>
            <div className="flex flex-wrap items-center gap-2">
              {variants.map((v) => {
                const isOn = visibleIds.has(v.id);
                return (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => toggleVisible(v.id)}
                    className={`inline-flex items-center gap-2 px-2.5 py-1 text-xs rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                      isOn
                        ? 'border-slate-300 bg-white text-slate-900 font-medium'
                        : 'border-slate-200 bg-slate-50 text-slate-400'
                    }`}
                  >
                    <span
                      className="w-2.5 h-0.5 shrink-0"
                      style={{
                        backgroundColor: v.color,
                        opacity: isOn ? 1 : 0.3,
                      }}
                    />
                    {v.shortLabel}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Primary Learning Curve Comparator */}
          <LearningCurveChart
            results={results}
            visibleIds={visibleIds}
            metricMode={metricMode}
            onMetricModeChange={setMetricMode}
            showTrainCurves={showTrainCurves}
            onToggleTrainCurves={() => setShowTrainCurves((p) => !p)}
          />

          {/* Decision Surface Comparison (2D) OR Feature Sensitivity (Multi-D) */}
          {dataset.is2D ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <DecisionBoundaryCanvas
                dataset={dataset}
                grid={baselineResult?.decisionGrid ?? null}
                title={baselineResult?.spec.name ?? 'Baseline (Unregularized)'}
                subtitle={
                  baselineResult?.testEval
                    ? `Val ${baselineResult.finalValLoss.toFixed(3)} · Test ${(
                        baselineResult.testEval.testAcc * 100
                      ).toFixed(1)}%`
                    : 'Awaiting completion'
                }
                showSplits={{ train: true, val: true, test: false }}
                height={240}
              />

              <DecisionBoundaryCanvas
                dataset={dataset}
                grid={
                  selectedResult && selectedResult.spec.id !== baselineResult?.spec.id
                    ? selectedResult.decisionGrid
                    : (results.find((r) => !r.spec.isBaseline)?.decisionGrid ?? null)
                }
                title={
                  selectedResult && selectedResult.spec.id !== baselineResult?.spec.id
                    ? selectedResult.spec.name
                    : (results.find((r) => !r.spec.isBaseline)?.spec.name ??
                      'Regularized Variant')
                }
                subtitle={(() => {
                  const target =
                    selectedResult && selectedResult.spec.id !== baselineResult?.spec.id
                      ? selectedResult
                      : results.find((r) => !r.spec.isBaseline);
                  return target?.testEval
                    ? `Val ${target.finalValLoss.toFixed(3)} · Test ${(
                        target.testEval.testAcc * 100
                      ).toFixed(1)}%`
                    : 'Awaiting completion';
                })()}
                showSplits={{ train: true, val: true, test: false }}
                height={240}
              />
            </div>
          ) : (
            <FeatureSensitivityChart
              dataset={dataset}
              baseline={baselineResult}
              comparison={
                selectedResult && selectedResult.spec.id !== baselineResult?.spec.id
                  ? selectedResult
                  : (results.find((r) => r.spec.regularization.l2Lambda > 0) ?? null)
              }
            />
          )}
        </section>
      </div>
    </div>
  );
};
