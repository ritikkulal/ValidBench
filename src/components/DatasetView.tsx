import React, { useRef, useState } from 'react';
import { Upload, RotateCcw } from 'lucide-react';
import { DATASET_PRESETS, parseCsvDataset } from '../ml/datasets';
import type { DataSample, DatasetConfig, PreparedDataset } from '../ml/types';
import { DecisionBoundaryCanvas } from './DecisionBoundaryCanvas';

interface DatasetViewProps {
  datasetConfig: DatasetConfig;
  dataset: PreparedDataset;
  customDatasetName: string | null;
  onUpdateConfig: (next: Partial<DatasetConfig>) => void;
  onUploadCustom: (data: {
    name: string;
    featureNames: string[];
    samples: DataSample[];
  }) => void;
  onApplyAndRun: () => void;
}

export const DatasetView: React.FC<DatasetViewProps> = ({
  datasetConfig,
  dataset,
  customDatasetName,
  onUpdateConfig,
  onUploadCustom,
  onApplyAndRun,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [showSplits, setShowSplits] = useState({ train: true, val: true, test: true });

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      const parsed = parseCsvDataset(text, file.name);
      if ('error' in parsed) {
        setUploadError(parsed.error);
      } else {
        setUploadError(null);
        onUploadCustom(parsed);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleTrainSplitChange = (newTrainPct: number) => {
    const trainRatio = newTrainPct / 100;
    const remaining = Math.max(0.2, 1 - trainRatio);
    const valRatio = Number((remaining / 2).toFixed(2));
    const testRatio = Number((1 - trainRatio - valRatio).toFixed(2));
    onUpdateConfig({ trainRatio, valRatio, testRatio });
  };

  const handleValSplitChange = (newValPct: number) => {
    const maxVal = Math.round((1 - datasetConfig.trainRatio - 0.1) * 100);
    const clampedVal = Math.max(10, Math.min(maxVal, newValPct)) / 100;
    const testRatio = Number((1 - datasetConfig.trainRatio - clampedVal).toFixed(2));
    onUpdateConfig({ valRatio: clampedVal, testRatio });
  };

  const totalCount = dataset.train.length + dataset.val.length + dataset.test.length;

  return (
    <div className="space-y-6">
      {/* Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Dataset &amp; Preprocessing Pipeline
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Configure benchmark datasets or upload a binary classification CSV, enforce stratified Train / Validation / Test splits, and inspect leak-free Z-score standardization fitted strictly on training samples.
          </p>
        </div>
        <button
          type="button"
          onClick={onApplyAndRun}
          className="px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
        >
          Apply Split &amp; Run Suite
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Controls (5 cols) */}
        <div className="lg:col-span-5 space-y-5">
          {/* Dataset Selection */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between gap-3">
              <h2 className="text-sm font-semibold text-slate-900">
                01. Benchmark Dataset
              </h2>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
              >
                <Upload className="w-3.5 h-3.5" />
                Upload CSV
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                onChange={handleFileChange}
                className="hidden"
              />
            </div>

            {uploadError && (
              <div className="p-3 text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-md">
                {uploadError}
              </div>
            )}

            <div className="grid grid-cols-2 gap-2">
              {DATASET_PRESETS.map((preset) => {
                const active = datasetConfig.preset === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() =>
                      onUpdateConfig({
                        preset: preset.id,
                        sampleCount: preset.defaultSampleCount,
                        featureNoise: preset.defaultFeatureNoise,
                        labelNoise: preset.defaultLabelNoise,
                      })
                    }
                    className={`text-left px-3 py-2.5 rounded-md border transition-colors ${
                      active
                        ? 'border-blue-600 bg-blue-50/60 text-slate-900'
                        : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300'
                    }`}
                  >
                    <div className="text-xs font-semibold">{preset.shortName}</div>
                    <div className="text-[11px] text-slate-500 mt-0.5 truncate">
                      {preset.featureNames.length} features · {preset.defaultSampleCount} rows
                    </div>
                  </button>
                );
              })}
            </div>

            {customDatasetName && (
              <button
                type="button"
                onClick={() => onUpdateConfig({ preset: 'custom' })}
                className={`w-full text-left px-3 py-2 rounded-md border text-xs transition-colors ${
                  datasetConfig.preset === 'custom'
                    ? 'border-blue-600 bg-blue-50/60 text-slate-900 font-medium'
                    : 'border-slate-200 text-slate-700 hover:border-slate-300'
                }`}
              >
                Custom CSV: {customDatasetName}
              </button>
            )}

            <p className="text-xs text-slate-600 leading-relaxed pt-1">
              {dataset.description}
            </p>
          </div>

          {/* Sampling & Noise Controls */}
          {datasetConfig.preset !== 'custom' && (
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  02. Sample Complexity &amp; Noise
                </h2>
                <button
                  type="button"
                  onClick={() =>
                    onUpdateConfig({ seed: ((datasetConfig.seed + 7) % 997) + 1 })
                  }
                  className="inline-flex items-center gap-1 text-xs text-slate-600 hover:text-slate-900 transition-colors"
                >
                  <RotateCcw className="w-3 h-3" />
                  Resample (Seed {datasetConfig.seed})
                </button>
              </div>

              <div className="space-y-3">
                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">Total Sample Count</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {datasetConfig.sampleCount} rows
                    </span>
                  </div>
                  <input
                    type="range"
                    min={120}
                    max={600}
                    step={20}
                    value={datasetConfig.sampleCount}
                    onChange={(e) =>
                      onUpdateConfig({ sampleCount: Number(e.target.value) })
                    }
                    className="w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">Feature Gaussian Noise (σ)</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {datasetConfig.featureNoise.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.5}
                    step={0.01}
                    value={datasetConfig.featureNoise}
                    onChange={(e) =>
                      onUpdateConfig({ featureNoise: Number(e.target.value) })
                    }
                    className="w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-600">Label Flip Noise (Overfit Stress)</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {(datasetConfig.labelNoise * 100).toFixed(0)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.25}
                    step={0.01}
                    value={datasetConfig.labelNoise}
                    onChange={(e) =>
                      onUpdateConfig({ labelNoise: Number(e.target.value) })
                    }
                    className="w-full"
                  />
                </div>
              </div>
            </div>
          )}

          {/* Split & Standardization Controls */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <h2 className="text-sm font-semibold text-slate-900">
              03. Stratified Split &amp; Scaling
            </h2>

            <div className="space-y-3">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-600">Training Split</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {Math.round(datasetConfig.trainRatio * 100)}% ({dataset.train.length})
                  </span>
                </div>
                <input
                  type="range"
                  min={40}
                  max={75}
                  step={5}
                  value={Math.round(datasetConfig.trainRatio * 100)}
                  onChange={(e) => handleTrainSplitChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-600">Validation Split</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {Math.round(datasetConfig.valRatio * 100)}% ({dataset.val.length})
                  </span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={Math.round((1 - datasetConfig.trainRatio - 0.1) * 100)}
                  step={5}
                  value={Math.round(datasetConfig.valRatio * 100)}
                  onChange={(e) => handleValSplitChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>

              <div className="flex items-center justify-between text-xs pt-1 text-slate-600">
                <span>Held-Out Test Split (Locked)</span>
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {Math.round(datasetConfig.testRatio * 100)}% ({dataset.test.length})
                </span>
              </div>

              {/* Split proportion bar */}
              <div className="h-2.5 w-full rounded-xs overflow-hidden flex border border-slate-200">
                <div
                  className="bg-blue-600"
                  style={{ width: `${(dataset.train.length / totalCount) * 100}%` }}
                  title="Training Split"
                />
                <div
                  className="bg-teal-600"
                  style={{ width: `${(dataset.val.length / totalCount) * 100}%` }}
                  title="Validation Split"
                />
                <div
                  className="bg-slate-400"
                  style={{ width: `${(dataset.test.length / totalCount) * 100}%` }}
                  title="Held-Out Test Split"
                />
              </div>
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 tabular-nums">
                <span>Train {(dataset.classBalance.trainPositiveRate * 100).toFixed(1)}% pos</span>
                <span>Val {(dataset.classBalance.valPositiveRate * 100).toFixed(1)}% pos</span>
                <span>Test {(dataset.classBalance.testPositiveRate * 100).toFixed(1)}% pos</span>
              </div>
            </div>

            <div className="pt-3 border-t border-slate-100 flex items-center justify-between gap-4">
              <div>
                <div className="text-xs font-medium text-slate-900">
                  Z-Score Standardization (Train-Only Fit)
                </div>
                <div className="text-[11px] text-slate-500">
                  Computes μ and σ exclusively on training rows to prevent data leakage.
                </div>
              </div>
              <input
                type="checkbox"
                checked={datasetConfig.standardize}
                onChange={(e) => onUpdateConfig({ standardize: e.target.checked })}
                className="w-4 h-4 accent-blue-600 shrink-0"
                aria-label="Enable Z-score standardization"
              />
            </div>
          </div>
        </div>

        {/* Right Inspection Stage (7 cols) */}
        <div className="lg:col-span-7 space-y-5">
          {dataset.is2D ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-600">
                  Split Geometry Overlay ({dataset.standardized ? 'Standardized Z-space' : 'Raw Feature Space'})
                </span>
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                  {(
                    [
                      ['train', `Train (${dataset.train.length})`],
                      ['val', `Val (${dataset.val.length})`],
                      ['test', `Test (${dataset.test.length})`],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() =>
                        setShowSplits((prev) => ({ ...prev, [key]: !prev[key] }))
                      }
                      className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                        showSplits[key]
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-500 hover:text-slate-800'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <DecisionBoundaryCanvas
                dataset={dataset}
                grid={null}
                title={dataset.name}
                subtitle={`n=${totalCount} · ${dataset.featureNames.join(' × ')}`}
                showSplits={showSplits}
                height={320}
              />
            </div>
          ) : (
            <div className="bg-white border border-slate-200 rounded-lg p-5">
              <h2 className="text-sm font-semibold text-slate-900">
                Sample Preview (First 8 Standardized Training Rows)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Multi-dimensional feature vectors after train-only preprocessing
              </p>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 text-left">
                      <th className="py-2 pr-3 font-medium">Row</th>
                      {dataset.featureNames.map((fn) => (
                        <th key={fn} className="py-2 px-2 font-medium text-right whitespace-nowrap">
                          {fn}
                        </th>
                      ))}
                      <th className="py-2 pl-3 font-medium text-right">Target</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono tabular-nums divide-y divide-slate-100">
                    {dataset.train.slice(0, 8).map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50/70">
                        <td className="py-2 pr-3 text-slate-500">#{idx + 1}</td>
                        {row.features.map((val, fIdx) => (
                          <td key={fIdx} className="py-2 px-2 text-right text-slate-800">
                            {val >= 0 ? ` ${val.toFixed(2)}` : val.toFixed(2)}
                          </td>
                        ))}
                        <td className="py-2 pl-3 text-right font-semibold text-slate-900">
                          {dataset.classLabels[row.label]}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Feature Preprocessing Audit Table */}
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-slate-100">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Preprocessing &amp; Scaler Audit
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Statistics fitted strictly on {dataset.train.length} training observations
                </p>
              </div>
              <span className="text-xs font-mono text-slate-500">
                {dataset.standardized ? 'Zero-Leakage Z-Score Active' : 'Raw Unscaled Input'}
              </span>
            </div>

            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 text-left font-medium">Feature</th>
                    <th className="py-2 text-right font-medium">Train Mean (μ)</th>
                    <th className="py-2 text-right font-medium">Train Std (σ)</th>
                    <th className="py-2 text-right font-medium">Raw Min</th>
                    <th className="py-2 text-right font-medium">Raw Max</th>
                    <th className="py-2 text-right font-medium">Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {dataset.featureStats.map((st) => (
                    <tr key={st.name} className="hover:bg-slate-50/70">
                      <td className="py-2 font-medium text-slate-900">{st.name}</td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-700">
                        {st.trainMean.toFixed(3)}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-700">
                        {st.trainStd.toFixed(3)}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                        {st.rawMin.toFixed(2)}
                      </td>
                      <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                        {st.rawMax.toFixed(2)}
                      </td>
                      <td className="py-2 text-right text-slate-600">
                        {st.isInformative === false ? (
                          <span className="text-amber-700 font-medium">Noise Distractor</span>
                        ) : (
                          <span>Signal Input</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
