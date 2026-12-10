import React, { useEffect, useRef } from 'react';
import type { DataSample, DecisionGrid, ExperimentResult, PreparedDataset } from '../ml/types';

interface DecisionBoundaryCanvasProps {
  dataset: PreparedDataset;
  grid: DecisionGrid | null;
  title: string;
  subtitle: string;
  accentColor?: string;
  showSplits?: { train: boolean; val: boolean; test: boolean };
  height?: number;
}

/**
 * Renders an exact 2D neural network probability contour field and dataset splits
 * on a high-DPI HTML5 canvas.
 */
export const DecisionBoundaryCanvas: React.FC<DecisionBoundaryCanvasProps> = ({
  dataset,
  grid,
  title,
  subtitle,
  showSplits = { train: true, val: true, test: false },
  height = 248,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 360;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(0, 0, width, height);

    const allPoints = [...dataset.train, ...dataset.val, ...dataset.test];
    let xMin = grid?.xMin ?? Infinity;
    let xMax = grid?.xMax ?? -Infinity;
    let yMin = grid?.yMin ?? Infinity;
    let yMax = grid?.yMax ?? -Infinity;

    if (!grid) {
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
    }

    const toPxX = (x: number) => ((x - xMin) / Math.max(1e-6, xMax - xMin)) * width;
    const toPxY = (y: number) => ((yMax - y) / Math.max(1e-6, yMax - yMin)) * height;

    // 1. Render decision probability heatmap if grid exists
    if (grid) {
      const res = grid.resolution;
      const offscreen = document.createElement('canvas');
      offscreen.width = res;
      offscreen.height = res;
      const octx = offscreen.getContext('2d');
      if (octx) {
        const img = octx.createImageData(res, res);
        for (let i = 0; i < res * res; i++) {
          const p = grid.probs[i]; // 0 -> Class 0 (Slate Blue), 1 -> Class 1 (Warm Amber)
          const idx = i * 4;
          if (p < 0.5) {
            const t = (0.5 - p) * 2; // 0 at boundary, 1 at pure class 0
            img.data[idx] = Math.round(248 - t * (248 - 219));
            img.data[idx + 1] = Math.round(250 - t * (250 - 234));
            img.data[idx + 2] = Math.round(252 - t * (252 - 254));
          } else {
            const t = (p - 0.5) * 2; // 0 at boundary, 1 at pure class 1
            img.data[idx] = Math.round(248 + t * (254 - 248));
            img.data[idx + 1] = Math.round(250 - t * (250 - 235));
            img.data[idx + 2] = Math.round(252 - t * (252 - 205));
          }
          // Subtle crisp contour line near p = 0.50
          if (Math.abs(p - 0.5) < 0.032) {
            img.data[idx] = 71;
            img.data[idx + 1] = 85;
            img.data[idx + 2] = 105;
          }
          img.data[idx + 3] = 255;
        }
        octx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(offscreen, 0, 0, width, height);
      }
    }

    // 2. Subtle coordinate crosshairs at x=0, y=0
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.lineWidth = 1;
    if (xMin < 0 && xMax > 0) {
      const zx = toPxX(0);
      ctx.beginPath();
      ctx.moveTo(zx, 0);
      ctx.lineTo(zx, height);
      ctx.stroke();
    }
    if (yMin < 0 && yMax > 0) {
      const zy = toPxY(0);
      ctx.beginPath();
      ctx.moveTo(0, zy);
      ctx.lineTo(width, zy);
      ctx.stroke();
    }

    // 3. Plot data samples cleanly (Class 0 = Cobalt circle, Class 1 = Amber circle; Val = hollow ring, Test = square)
    const drawSplit = (
      samples: DataSample[],
      shape: 'filled' | 'ring' | 'square'
    ) => {
      for (const s of samples) {
        const px = toPxX(s.features[0]);
        const py = toPxY(s.features[1]);
        const fill = s.label === 0 ? '#2563EB' : '#D97706';

        if (shape === 'filled') {
          ctx.beginPath();
          ctx.arc(px, py, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1;
          ctx.stroke();
        } else if (shape === 'ring') {
          ctx.beginPath();
          ctx.arc(px, py, 3.8, 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.fill();
          ctx.strokeStyle = fill;
          ctx.lineWidth = 1.8;
          ctx.stroke();
        } else {
          ctx.fillStyle = fill;
          ctx.strokeStyle = '#0f172a';
          ctx.lineWidth = 1;
          ctx.fillRect(px - 3.2, py - 3.2, 6.4, 6.4);
          ctx.strokeRect(px - 3.2, py - 3.2, 6.4, 6.4);
        }
      }
    };

    if (showSplits.train) drawSplit(dataset.train, 'filled');
    if (showSplits.val) drawSplit(dataset.val, 'ring');
    if (showSplits.test) drawSplit(dataset.test, 'square');
  }, [dataset, grid, showSplits, height]);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex items-baseline justify-between gap-2 mb-3">
        <h3 className="text-sm font-semibold text-slate-900 truncate">{title}</h3>
        <span className="text-[11px] font-mono text-slate-500 whitespace-nowrap shrink-0 tabular-nums">
          {subtitle}
        </span>
      </div>
      <div className="relative overflow-hidden rounded border border-slate-200">
        <canvas
          ref={canvasRef}
          style={{ height: `${height}px` }}
          className="w-full block"
        />
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 mt-2.5 text-[11px] text-slate-500">
        <div className="flex items-center gap-3">
          <span>{dataset.classLabels[0]} (Blue)</span>
          <span aria-hidden="true">·</span>
          <span>{dataset.classLabels[1]} (Amber)</span>
        </div>
        <div>
          {showSplits.train && 'Solid = Train'}
          {showSplits.train && showSplits.val && ' · '}
          {showSplits.val && 'Ring = Val'}
          {(showSplits.train || showSplits.val) && showSplits.test && ' · '}
          {showSplits.test && 'Square = Test'}
        </div>
      </div>
    </div>
  );
};

interface FeatureSensitivityChartProps {
  dataset: PreparedDataset;
  baseline: ExperimentResult | null;
  comparison: ExperimentResult | null;
}

/**
 * For high-dimensional datasets (e.g. 8-feature telemetry), compares input-layer
 * weight magnitudes ||W_in,j||₂ between Baseline and a Regularized model to demonstrate
 * suppression of spurious noise features.
 */
export const FeatureSensitivityChart: React.FC<FeatureSensitivityChartProps> = ({
  dataset,
  baseline,
  comparison,
}) => {
  const baseSens = baseline?.inputFeatureSensitivity ?? [];
  const compSens = comparison?.inputFeatureSensitivity ?? [];
  const maxVal = Math.max(1, ...baseSens, ...compSens);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-slate-100">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Input Feature Weight Magnitude (First-Layer L2 Sensitivity)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Regularization shrinks outgoing weights on distractor noise features while preserving informative channels.
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-600">
          {baseline && (
            <span className="flex items-center gap-1.5">
              <span
                className="inline-block w-2.5 h-2.5 rounded-xs"
                style={{ backgroundColor: baseline.spec.color }}
              />
              {baseline.spec.shortLabel}
            </span>
          )}
          {comparison && comparison.spec.id !== baseline?.spec.id && (
            <span className="flex items-center gap-1.5">
              <span
                className="inline-block w-2.5 h-2.5 rounded-xs"
                style={{ backgroundColor: comparison.spec.color }}
              />
              {comparison.spec.shortLabel}
            </span>
          )}
        </div>
      </div>

      <div className="mt-4 space-y-3">
        {dataset.featureNames.map((fname, idx) => {
          const bv = baseSens[idx] ?? 0;
          const cv = compSens[idx] ?? 0;
          const isNoise = dataset.featureStats[idx]?.isInformative === false;
          return (
            <div key={fname} className="grid grid-cols-12 items-center gap-3 text-xs">
              <div className="col-span-4 sm:col-span-3 truncate">
                <span className="font-medium text-slate-800">{fname}</span>
                {isNoise && (
                  <span className="ml-1.5 text-[11px] text-amber-700 font-mono">
                    (Distractor)
                  </span>
                )}
              </div>
              <div className="col-span-6 sm:col-span-7 space-y-1">
                {baseline && (
                  <div className="h-2 bg-slate-100 rounded-xs overflow-hidden">
                    <div
                      className="h-full transition-all duration-200"
                      style={{
                        width: `${(bv / maxVal) * 100}%`,
                        backgroundColor: baseline.spec.color,
                      }}
                    />
                  </div>
                )}
                {comparison && comparison.spec.id !== baseline?.spec.id && (
                  <div className="h-2 bg-slate-100 rounded-xs overflow-hidden">
                    <div
                      className="h-full transition-all duration-200"
                      style={{
                        width: `${(cv / maxVal) * 100}%`,
                        backgroundColor: comparison.spec.color,
                      }}
                    />
                  </div>
                )}
              </div>
              <div className="col-span-2 text-right font-mono tabular-nums text-[11px] text-slate-600">
                {baseline ? bv.toFixed(2) : '—'}
                {comparison && comparison.spec.id !== baseline?.spec.id
                  ? ` / ${cv.toFixed(2)}`
                  : ''}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
