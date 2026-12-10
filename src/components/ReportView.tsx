import React, { useMemo, useState } from 'react';
import { Copy, Check, Download, FileSpreadsheet } from 'lucide-react';
import {
  analyzeExperimentSuite,
  formatRegSummary,
  generateCsvExport,
  generateMarkdownReport,
  generatePyTorchReferenceCode,
} from '../ml/reportGenerator';
import type {
  DatasetConfig,
  ExperimentResult,
  ExperimentVariantSpec,
  ModelArchitecture,
  PreparedDataset,
} from '../ml/types';

interface ReportViewProps {
  dataset: PreparedDataset;
  datasetConfig: DatasetConfig;
  sharedArch: ModelArchitecture;
  variants: ExperimentVariantSpec[];
  results: ExperimentResult[];
}

function triggerFileDownload(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export const ReportView: React.FC<ReportViewProps> = ({
  dataset,
  datasetConfig,
  sharedArch,
  variants,
  results,
}) => {
  const [copiedCode, setCopiedCode] = useState(false);

  const findings = useMemo(
    () => analyzeExperimentSuite(results, dataset),
    [results, dataset]
  );

  const pytorchCode = useMemo(
    () => generatePyTorchReferenceCode(dataset, datasetConfig, sharedArch, variants),
    [dataset, datasetConfig, sharedArch, variants]
  );

  const handleDownloadMarkdown = () => {
    const md = generateMarkdownReport(dataset, datasetConfig, results);
    triggerFileDownload(
      md,
      `validbench-report-${dataset.id}.md`,
      'text/markdown;charset=utf-8'
    );
  };

  const handleDownloadCsv = () => {
    const csv = generateCsvExport(results);
    triggerFileDownload(
      csv,
      `validbench-metrics-${dataset.id}.csv`,
      'text/csv;charset=utf-8'
    );
  };

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(pytorchCode);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      setCopiedCode(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header & Exports */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Empirical Validation Report
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Synthesized generalization audit, regularization comparisons, and deployment recommendation derived directly from the completed benchmark run.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleDownloadCsv}
            disabled={findings.completedResults.length === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" />
            Export CSV
          </button>
          <button
            type="button"
            onClick={handleDownloadMarkdown}
            disabled={findings.completedResults.length === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Download Report (.md)
          </button>
        </div>
      </div>

      {/* Executive Summary & Quantitative Delta Strip */}
      <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 pb-4 border-b border-slate-100">
          <h2 className="text-base font-semibold text-slate-900">
            01. Executive Summary
          </h2>
          <div className="text-xs font-mono text-slate-500 tabular-nums">
            {dataset.name} · {dataset.train.length}/{dataset.val.length}/{dataset.test.length} split ·{' '}
            {dataset.standardized ? 'Train-fitted Z-score' : 'Unscaled'}
          </div>
        </div>

        <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
          {findings.executiveSummary}
        </p>

        {findings.bestModel?.testEval && findings.baseline?.testEval && (
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 pt-2 border-t border-slate-100">
            <div>
              <div className="text-xs text-slate-500">Recommended Variant</div>
              <div className="text-sm font-semibold text-slate-900 mt-1">
                {findings.bestModel.spec.name}
              </div>
              <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                {formatRegSummary(findings.bestModel.spec)}
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Test Loss vs. Baseline</div>
              <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                {findings.testLossReductionPct !== null
                  ? `${findings.testLossReductionPct >= 0 ? '−' : '+'}${Math.abs(
                      findings.testLossReductionPct
                    ).toFixed(1)}%`
                  : '0.0%'}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {findings.baseline.testEval.testLoss.toFixed(3)} →{' '}
                {findings.bestModel.testEval.testLoss.toFixed(3)}
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Test Accuracy Delta</div>
              <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                {findings.testAccGainPts !== null
                  ? `${findings.testAccGainPts >= 0 ? '+' : ''}${findings.testAccGainPts.toFixed(
                      1
                    )} pts`
                  : '0.0 pts'}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {(findings.baseline.testEval.testAcc * 100).toFixed(1)}% →{' '}
                {(findings.bestModel.testEval.testAcc * 100).toFixed(1)}%
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Weight L2 Norm Shift</div>
              <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                {findings.weightNormReductionPct !== null
                  ? `${findings.weightNormReductionPct >= 0 ? '−' : '+'}${Math.abs(
                      findings.weightNormReductionPct
                    ).toFixed(1)}%`
                  : '0.0%'}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                ||W||₂ {findings.baseline.finalWeightNorm.toFixed(2)} →{' '}
                {findings.bestModel.finalWeightNorm.toFixed(2)}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Findings Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {findings.keyTakeaways.map((item, idx) => (
          <div
            key={item.title}
            className="bg-white border border-slate-200 rounded-lg p-5 space-y-2"
          >
            <div className="flex items-baseline justify-between gap-3">
              <h3 className="text-sm font-semibold text-slate-900">
                0{idx + 2}. {item.title}
              </h3>
              <span className="text-xs font-mono tabular-nums text-blue-700 font-medium whitespace-nowrap shrink-0">
                {item.metric}
              </span>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">{item.detail}</p>
          </div>
        ))}
      </div>

      {/* Reproducible PyTorch Reference Implementation */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Reproducible PyTorch Reference Script
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Mirrors your active architecture ([{dataset.featureNames.length} →{' '}
              {sharedArch.hiddenLayers.join(' → ')} → 1]), leak-free StandardScaler, and regularization hyperparameters
            </p>
          </div>
          <button
            type="button"
            onClick={handleCopyCode}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            {copiedCode ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600" />
                Copied
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                Copy Script
              </>
            )}
          </button>
        </div>
        <pre className="p-5 bg-slate-950 text-slate-200 text-xs font-mono overflow-x-auto leading-relaxed">
          <code>{pytorchCode}</code>
        </pre>
      </div>
    </div>
  );
};
