import React, { useMemo, useState } from 'react';
import { formatRegSummary } from '../ml/reportGenerator';
import type { ExperimentResult, OverfitDiagnosis, PreparedDataset } from '../ml/types';
import { DecisionBoundaryCanvas } from './DecisionBoundaryCanvas';
import { RocCurveChart } from './RocCurveChart';

interface EvaluationViewProps {
  dataset: PreparedDataset;
  results: ExperimentResult[];
  onRunSuite: () => void;
}

function renderDiagnosisText(diag: OverfitDiagnosis): {
  symbol: string;
  className: string;
} {
  switch (diag) {
    case 'Well Generalized':
      return { symbol: '●', className: 'text-emerald-700' };
    case 'Moderate Overfit':
      return { symbol: '▲', className: 'text-amber-700' };
    case 'Severe Overfit':
      return { symbol: '✖', className: 'text-rose-700' };
    case 'Underfit':
      return { symbol: '◆', className: 'text-slate-600' };
  }
}

export const EvaluationView: React.FC<EvaluationViewProps> = ({
  dataset,
  results,
  onRunSuite,
}) => {
  const completed = useMemo(
    () => results.filter((r) => r.status === 'completed' && r.testEval !== null),
    [results]
  );

  const bestByTestLoss = useMemo(
    () =>
      [...completed].sort(
        (a, b) => (a.testEval?.testLoss ?? 99) - (b.testEval?.testLoss ?? 99)
      )[0] ?? null,
    [completed]
  );

  const [selectedId, setSelectedId] = useState<string>('');
  const activeResult =
    completed.find((r) => r.spec.id === selectedId) ??
    bestByTestLoss ??
    completed[0] ??
    null;

  if (completed.length === 0) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center">
        <h2 className="text-base font-semibold text-slate-900">
          No Completed Test Evaluations Yet
        </h2>
        <p className="text-sm text-slate-500 mt-1 max-w-md mx-auto">
          Run the validation suite to train baseline and regularized models and score them against the locked held-out test set.
        </p>
        <button
          type="button"
          onClick={onRunSuite}
          className="mt-4 px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors"
        >
          Run Validation Suite
        </button>
      </div>
    );
  }

  const cm = activeResult?.testEval?.confusionMatrix;
  const totalTest = dataset.test.length || 1;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Held-Out Test Set Evaluation
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Unbiased generalization performance measured on {dataset.test.length} unseen test samples strictly excluded from training, scaling, and early-stopping decisions.
          </p>
        </div>
        <div className="text-xs font-mono text-slate-500 tabular-nums">
          Dataset: {dataset.name} · Test n={dataset.test.length}
        </div>
      </div>

      {/* Comparative Test Metrics Table */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Model Variant Benchmark Matrix
          </h2>
          <span className="text-xs text-slate-500">
            Click any row to inspect confusion matrix and test predictions
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-slate-500">
                <th className="py-2.5 pl-5 pr-3 text-left font-medium">Variant</th>
                <th className="py-2.5 px-3 text-right font-medium">Best / Stop Ep</th>
                <th className="py-2.5 px-3 text-right font-medium">Train Loss</th>
                <th className="py-2.5 px-3 text-right font-medium">Val Loss</th>
                <th className="py-2.5 px-3 text-right font-medium">Overfit Gap</th>
                <th className="py-2.5 px-3 text-right font-medium">Test Loss</th>
                <th className="py-2.5 px-3 text-right font-medium">Test Acc</th>
                <th className="py-2.5 px-3 text-right font-medium">F1 Score</th>
                <th className="py-2.5 px-3 text-right font-medium">ROC-AUC</th>
                <th className="py-2.5 px-3 text-right font-medium">||W||₂</th>
                <th className="py-2.5 pl-3 pr-5 text-left font-medium">Diagnosis</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {completed.map((r) => {
                const te = r.testEval!;
                const isSelected = activeResult?.spec.id === r.spec.id;
                const isBestLoss = bestByTestLoss?.spec.id === r.spec.id;
                const diagStyle = renderDiagnosisText(r.diagnosis);
                return (
                  <tr
                    key={r.spec.id}
                    onClick={() => setSelectedId(r.spec.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-50/50' : 'hover:bg-slate-50/80'
                    }`}
                  >
                    <td className="py-3 pl-5 pr-3">
                      <div className="flex items-center gap-2">
                        <span
                          className="w-2.5 h-2.5 rounded-xs shrink-0"
                          style={{ backgroundColor: r.spec.color }}
                        />
                        <div>
                          <div className="font-semibold text-slate-900 whitespace-nowrap">
                            {r.spec.name}
                          </div>
                          <div className="text-[11px] font-mono text-slate-500">
                            {formatRegSummary(r.spec)}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {r.bestEpoch} / {r.stoppedEpoch}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-600">
                      {r.finalTrainLoss.toFixed(4)}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                      {r.finalValLoss.toFixed(4)}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                      {r.generalizationGap >= 0 ? '+' : ''}
                      {r.generalizationGap.toFixed(3)}
                    </td>
                    <td
                      className={`py-3 px-3 text-right font-mono tabular-nums ${
                        isBestLoss ? 'font-semibold text-blue-700' : 'text-slate-900'
                      }`}
                    >
                      {te.testLoss.toFixed(4)}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {(te.testAcc * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                      {te.f1.toFixed(3)}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700">
                      {te.rocAuc.toFixed(3)}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-600">
                      {r.finalWeightNorm.toFixed(2)}
                    </td>
                    <td className="py-3 pl-3 pr-5 whitespace-nowrap">
                      <span className={`font-medium ${diagStyle.className}`}>
                        <span aria-hidden="true" className="mr-1.5">
                          {diagStyle.symbol}
                        </span>
                        {r.diagnosis}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Detailed Diagnostic Inspector Row */}
      {activeResult && activeResult.testEval && cm && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Confusion Matrix & Classification Report (5 cols) */}
          <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
            <div className="pb-3 border-b border-slate-100">
              <div className="text-xs text-slate-500">Selected Variant Inspection</div>
              <h3 className="text-base font-semibold text-slate-900 mt-0.5">
                {activeResult.spec.name}
              </h3>
              <div className="text-xs font-mono text-slate-500 mt-0.5">
                {formatRegSummary(activeResult.spec)}
              </div>
            </div>

            {/* 2x2 Confusion Matrix */}
            <div>
              <div className="text-xs font-medium text-slate-700 mb-2">
                Test Set Confusion Matrix (Threshold = 0.50)
              </div>
              <div className="grid grid-cols-3 gap-1.5 text-xs">
                <div />
                <div className="text-center font-mono text-[11px] text-slate-500 py-1">
                  Pred: {dataset.classLabels[0]}
                </div>
                <div className="text-center font-mono text-[11px] text-slate-500 py-1">
                  Pred: {dataset.classLabels[1]}
                </div>

                <div className="flex items-center justify-end pr-2 font-mono text-[11px] text-slate-500">
                  Actual: {dataset.classLabels[0]}
                </div>
                <div className="border border-slate-200 bg-slate-50 rounded p-3 text-center">
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900">
                    {cm.tn}
                  </div>
                  <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                    TN ({((cm.tn / totalTest) * 100).toFixed(1)}%)
                  </div>
                </div>
                <div className="border border-rose-200 bg-rose-50/50 rounded p-3 text-center">
                  <div className="text-lg font-mono font-semibold tabular-nums text-rose-800">
                    {cm.fp}
                  </div>
                  <div className="text-[11px] text-rose-700 font-mono tabular-nums">
                    FP ({((cm.fp / totalTest) * 100).toFixed(1)}%)
                  </div>
                </div>

                <div className="flex items-center justify-end pr-2 font-mono text-[11px] text-slate-500">
                  Actual: {dataset.classLabels[1]}
                </div>
                <div className="border border-amber-200 bg-amber-50/50 rounded p-3 text-center">
                  <div className="text-lg font-mono font-semibold tabular-nums text-amber-800">
                    {cm.fn}
                  </div>
                  <div className="text-[11px] text-amber-700 font-mono tabular-nums">
                    FN ({((cm.fn / totalTest) * 100).toFixed(1)}%)
                  </div>
                </div>
                <div className="border border-slate-200 bg-slate-50 rounded p-3 text-center">
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900">
                    {cm.tp}
                  </div>
                  <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                    TP ({((cm.tp / totalTest) * 100).toFixed(1)}%)
                  </div>
                </div>
              </div>
            </div>

            {/* Precision / Recall / F1 Summary */}
            <div className="grid grid-cols-3 gap-3 pt-3 border-t border-slate-100 text-center">
              <div>
                <div className="text-[11px] text-slate-500">Precision</div>
                <div className="text-base font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                  {(activeResult.testEval.precision * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Recall</div>
                <div className="text-base font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                  {(activeResult.testEval.recall * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">F1 Score</div>
                <div className="text-base font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                  {activeResult.testEval.f1.toFixed(3)}
                </div>
              </div>
            </div>
          </div>

          {/* ROC Curve (7 cols or 4 cols + Test Decision Boundary) */}
          <div className="lg:col-span-7 grid grid-cols-1 md:grid-cols-2 gap-5">
            <RocCurveChart results={completed} selectedId={activeResult.spec.id} />

            {dataset.is2D ? (
              <DecisionBoundaryCanvas
                dataset={dataset}
                grid={activeResult.decisionGrid}
                title={`Held-Out Test Overlay: ${activeResult.spec.shortLabel}`}
                subtitle={`Acc ${(activeResult.testEval.testAcc * 100).toFixed(1)}%`}
                showSplits={{ train: false, val: false, test: true }}
                height={265}
              />
            ) : (
              <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                <h3 className="text-sm font-semibold text-slate-900">
                  Generalization Breakdown
                </h3>
                <p className="text-xs text-slate-500">
                  Comparison across all three data partitions for {activeResult.spec.name}.
                </p>
                <div className="space-y-3 pt-2">
                  {[
                    {
                      label: 'Training Split',
                      loss: activeResult.finalTrainLoss,
                      acc: activeResult.finalTrainAcc,
                    },
                    {
                      label: 'Validation Split',
                      loss: activeResult.finalValLoss,
                      acc: activeResult.finalValAcc,
                    },
                    {
                      label: 'Held-Out Test Split',
                      loss: activeResult.testEval.testLoss,
                      acc: activeResult.testEval.testAcc,
                    },
                  ].map((row) => (
                    <div
                      key={row.label}
                      className="flex items-center justify-between py-2 border-b border-slate-100 last:border-0 text-xs"
                    >
                      <span className="font-medium text-slate-800">{row.label}</span>
                      <span className="font-mono tabular-nums text-slate-700">
                        Loss {row.loss.toFixed(4)} · Acc {(row.acc * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
