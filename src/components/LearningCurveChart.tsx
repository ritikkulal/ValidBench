import React, { useMemo, useState } from 'react';
import type { ExperimentResult } from '../ml/types';

export type CurveMetricMode = 'loss' | 'accuracy' | 'gap' | 'weightNorm';

interface LearningCurveChartProps {
  results: ExperimentResult[];
  visibleIds: Set<string>;
  metricMode: CurveMetricMode;
  onMetricModeChange: (mode: CurveMetricMode) => void;
  showTrainCurves: boolean;
  onToggleTrainCurves: () => void;
}

const CHART_W = 860;
const CHART_H = 340;
const PAD = { top: 20, right: 24, bottom: 42, left: 56 };
const PLOT_W = CHART_W - PAD.left - PAD.right;
const PLOT_H = CHART_H - PAD.top - PAD.bottom;

export const LearningCurveChart: React.FC<LearningCurveChartProps> = ({
  results,
  visibleIds,
  metricMode,
  onMetricModeChange,
  showTrainCurves,
  onToggleTrainCurves,
}) => {
  const [hoverEpoch, setHoverEpoch] = useState<number | null>(null);

  const activeResults = useMemo(
    () => results.filter((r) => visibleIds.has(r.spec.id) && r.history.length > 0),
    [results, visibleIds]
  );

  const { maxEpoch, yMin, yMax, yTicks, xTicks } = useMemo(() => {
    let maxEp = 10;
    let minVal = Infinity;
    let maxVal = -Infinity;

    for (const res of activeResults) {
      for (const h of res.history) {
        if (h.epoch > maxEp) maxEp = h.epoch;
        if (metricMode === 'loss') {
          minVal = Math.min(minVal, h.valLoss, showTrainCurves ? h.trainLoss : Infinity);
          maxVal = Math.max(maxVal, h.valLoss, showTrainCurves ? h.trainLoss : -Infinity);
        } else if (metricMode === 'accuracy') {
          minVal = Math.min(minVal, h.valAcc * 100, showTrainCurves ? h.trainAcc * 100 : Infinity);
          maxVal = Math.max(maxVal, h.valAcc * 100, showTrainCurves ? h.trainAcc * 100 : -Infinity);
        } else if (metricMode === 'gap') {
          minVal = Math.min(minVal, h.generalizationGap, -0.05);
          maxVal = Math.max(maxVal, h.generalizationGap, 0.15);
        } else {
          minVal = Math.min(minVal, h.weightL2Norm, 0);
          maxVal = Math.max(maxVal, h.weightL2Norm);
        }
      }
    }

    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
      minVal = 0;
      maxVal = 1;
    }

    if (metricMode === 'loss') {
      minVal = 0;
      maxVal = Math.min(Math.max(maxVal * 1.08, 0.6), 3.0);
    } else if (metricMode === 'accuracy') {
      minVal = Math.max(0, Math.floor((minVal - 5) / 10) * 10);
      maxVal = 100;
    } else if (metricMode === 'gap') {
      const absPad = (maxVal - minVal) * 0.12 || 0.05;
      minVal = Math.min(-0.08, minVal - absPad);
      maxVal = Math.min(Math.max(maxVal + absPad, 0.25), 2.5);
    } else {
      minVal = 0;
      maxVal = Math.max(maxVal * 1.1, 2);
    }

    const tickCount = 5;
    const yt: number[] = [];
    for (let i = 0; i <= tickCount; i++) {
      yt.push(minVal + ((maxVal - minVal) * i) / tickCount);
    }

    const xTickCount = 6;
    const xt: number[] = [];
    for (let i = 0; i <= xTickCount; i++) {
      xt.push(Math.max(1, Math.round((maxEp * i) / xTickCount)));
    }
    const uniqueX = Array.from(new Set(xt));

    return { maxEpoch: maxEp, yMin: minVal, yMax: maxVal, yTicks: yt, xTicks: uniqueX };
  }, [activeResults, metricMode, showTrainCurves]);

  const xScale = (epoch: number) =>
    PAD.left + ((epoch - 1) / Math.max(1, maxEpoch - 1)) * PLOT_W;

  const yScale = (val: number) => {
    const clamped = Math.min(Math.max(val, yMin), yMax);
    return PAD.top + PLOT_H - ((clamped - yMin) / Math.max(1e-6, yMax - yMin)) * PLOT_H;
  };

  const buildPath = (pts: { x: number; y: number }[]) => {
    if (pts.length === 0) return '';
    return pts
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
      .join(' ');
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * CHART_W;
    if (relX < PAD.left || relX > CHART_W - PAD.right) {
      setHoverEpoch(null);
      return;
    }
    const frac = (relX - PAD.left) / PLOT_W;
    const ep = Math.max(1, Math.min(maxEpoch, Math.round(1 + frac * (maxEpoch - 1))));
    setHoverEpoch(ep);
  };

  const formatYLabel = (v: number) => {
    if (metricMode === 'accuracy') return `${v.toFixed(0)}%`;
    if (metricMode === 'weightNorm') return v.toFixed(1);
    return v.toFixed(2);
  };

  const yAxisTitle =
    metricMode === 'loss'
      ? 'Binary Cross-Entropy Loss'
      : metricMode === 'accuracy'
      ? 'Classification Accuracy (%)'
      : metricMode === 'gap'
      ? 'Generalization Gap (Val − Train)'
      : 'Total Parameter L2 Norm ||W||₂';

  const hoverRows = useMemo(() => {
    if (hoverEpoch === null) return [];
    return activeResults
      .map((res) => {
        const entry =
          res.history.find((h) => h.epoch === hoverEpoch) ??
          (hoverEpoch > res.stoppedEpoch ? null : res.history[res.history.length - 1]);
        return { res, entry };
      })
      .filter((row) => row.entry !== null);
  }, [activeResults, hoverEpoch]);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Learning Curve Comparator
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {metricMode === 'loss' || metricMode === 'accuracy'
              ? 'Solid lines show validation metrics · Dashed lines show training metrics · Diamonds mark best restored checkpoint'
              : metricMode === 'gap'
              ? 'Values rising above 0.00 indicate memorization and train/validation divergence'
              : 'L2 norm of all hidden and output layer weights tracked per epoch'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {(metricMode === 'loss' || metricMode === 'accuracy') && (
            <button
              type="button"
              onClick={onToggleTrainCurves}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
            >
              {showTrainCurves ? 'Hide Train Curves' : 'Show Train Curves'}
            </button>
          )}

          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(
              [
                ['loss', 'Loss'],
                ['accuracy', 'Accuracy'],
                ['gap', 'Overfit Gap'],
                ['weightNorm', 'Weight Norm'],
              ] as [CurveMetricMode, string][]
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => onMetricModeChange(mode)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  metricMode === mode
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {activeResults.length === 0 ? (
        <div className="h-[300px] flex items-center justify-center text-sm text-slate-500">
          Select at least one model variant below or run the validation suite to plot learning curves.
        </div>
      ) : (
        <div className="relative mt-4">
          <svg
            viewBox={`0 0 ${CHART_W} ${CHART_H}`}
            className="w-full h-auto cursor-crosshair select-none"
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverEpoch(null)}
            role="img"
            aria-label={yAxisTitle}
          >
            {/* Horizontal grid lines & Y axis labels */}
            {yTicks.map((tick, idx) => {
              const y = yScale(tick);
              return (
                <g key={idx}>
                  <line
                    x1={PAD.left}
                    x2={CHART_W - PAD.right}
                    y1={y}
                    y2={y}
                    stroke="#e2e8f0"
                    strokeWidth={1}
                  />
                  <text
                    x={PAD.left - 10}
                    y={y + 4}
                    textAnchor="end"
                    className="fill-slate-500 text-[11px] font-mono tabular-nums"
                  >
                    {formatYLabel(tick)}
                  </text>
                </g>
              );
            })}

            {/* Zero reference line for Overfit Gap */}
            {metricMode === 'gap' && yMin < 0 && yMax > 0 && (
              <line
                x1={PAD.left}
                x2={CHART_W - PAD.right}
                y1={yScale(0)}
                y2={yScale(0)}
                stroke="#64748b"
                strokeWidth={1}
                strokeDasharray="4 4"
              />
            )}

            {/* Vertical X ticks */}
            {xTicks.map((ep) => {
              const x = xScale(ep);
              return (
                <g key={ep}>
                  <line
                    x1={x}
                    x2={x}
                    y1={PAD.top + PLOT_H}
                    y2={PAD.top + PLOT_H + 5}
                    stroke="#cbd5e1"
                    strokeWidth={1}
                  />
                  <text
                    x={x}
                    y={PAD.top + PLOT_H + 19}
                    textAnchor="middle"
                    className="fill-slate-500 text-[11px] font-mono tabular-nums"
                  >
                    {ep}
                  </text>
                </g>
              );
            })}

            {/* Axis Titles */}
            <text
              x={PAD.left + PLOT_W / 2}
              y={CHART_H - 4}
              textAnchor="middle"
              className="fill-slate-500 text-[11px] font-medium"
            >
              Training Epoch
            </text>
            <text
              x={14}
              y={PAD.top + PLOT_H / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${PAD.top + PLOT_H / 2})`}
              className="fill-slate-500 text-[11px] font-medium"
            >
              {yAxisTitle}
            </text>

            {/* Curves */}
            {activeResults.map((res) => {
              const color = res.spec.color;
              const valPts = res.history.map((h) => ({
                x: xScale(h.epoch),
                y: yScale(
                  metricMode === 'loss'
                    ? h.valLoss
                    : metricMode === 'accuracy'
                    ? h.valAcc * 100
                    : metricMode === 'gap'
                    ? h.generalizationGap
                    : h.weightL2Norm
                ),
              }));

              const trainPts =
                showTrainCurves && (metricMode === 'loss' || metricMode === 'accuracy')
                  ? res.history.map((h) => ({
                      x: xScale(h.epoch),
                      y: yScale(metricMode === 'loss' ? h.trainLoss : h.trainAcc * 100),
                    }))
                  : [];

              const bestEntry =
                res.spec.regularization.earlyStopping && res.history.length > 0
                  ? res.history[Math.max(0, res.bestEpoch - 1)]
                  : null;

              const bestMarkerY = bestEntry
                ? yScale(
                    metricMode === 'loss'
                      ? bestEntry.valLoss
                      : metricMode === 'accuracy'
                      ? bestEntry.valAcc * 100
                      : metricMode === 'gap'
                      ? bestEntry.generalizationGap
                      : bestEntry.weightL2Norm
                  )
                : null;

              return (
                <g key={res.spec.id}>
                  {/* Dashed Training curve */}
                  {trainPts.length > 1 && (
                    <path
                      d={buildPath(trainPts)}
                      fill="none"
                      stroke={color}
                      strokeWidth={1.5}
                      strokeOpacity={0.45}
                      strokeDasharray="4 4"
                    />
                  )}
                  {/* Solid Validation / Primary curve */}
                  {valPts.length > 1 && (
                    <path
                      d={buildPath(valPts)}
                      fill="none"
                      stroke={color}
                      strokeWidth={2.2}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                    />
                  )}
                  {/* Early stopping restored checkpoint marker */}
                  {bestEntry && bestMarkerY !== null && (
                    <g>
                      <line
                        x1={xScale(bestEntry.epoch)}
                        x2={xScale(bestEntry.epoch)}
                        y1={PAD.top}
                        y2={PAD.top + PLOT_H}
                        stroke={color}
                        strokeWidth={1}
                        strokeOpacity={0.35}
                        strokeDasharray="2 3"
                      />
                      <polygon
                        points={`${xScale(bestEntry.epoch)},${bestMarkerY - 5} ${
                          xScale(bestEntry.epoch) + 5
                        },${bestMarkerY} ${xScale(bestEntry.epoch)},${bestMarkerY + 5} ${
                          xScale(bestEntry.epoch) - 5
                        },${bestMarkerY}`}
                        fill="#ffffff"
                        stroke={color}
                        strokeWidth={2}
                      />
                    </g>
                  )}
                </g>
              );
            })}

            {/* Interactive Crosshair */}
            {hoverEpoch !== null && (
              <g>
                <line
                  x1={xScale(hoverEpoch)}
                  x2={xScale(hoverEpoch)}
                  y1={PAD.top}
                  y2={PAD.top + PLOT_H}
                  stroke="#0f172a"
                  strokeWidth={1}
                  strokeOpacity={0.35}
                />
                {hoverRows.map(({ res, entry }) => {
                  if (!entry) return null;
                  const cy = yScale(
                    metricMode === 'loss'
                      ? entry.valLoss
                      : metricMode === 'accuracy'
                      ? entry.valAcc * 100
                      : metricMode === 'gap'
                      ? entry.generalizationGap
                      : entry.weightL2Norm
                  );
                  return (
                    <circle
                      key={res.spec.id}
                      cx={xScale(hoverEpoch)}
                      cy={cy}
                      r={4}
                      fill="#ffffff"
                      stroke={res.spec.color}
                      strokeWidth={2.2}
                    />
                  );
                })}
              </g>
            )}
          </svg>

          {/* Compact Monospace Crosshair HUD */}
          {hoverEpoch !== null && hoverRows.length > 0 && (
            <div
              className="pointer-events-none absolute top-3 bg-white/95 border border-slate-200 rounded-md px-3 py-2 shadow-sm text-xs font-mono tabular-nums"
              style={{
                left: hoverEpoch > maxEpoch * 0.62 ? '68px' : undefined,
                right: hoverEpoch <= maxEpoch * 0.62 ? '32px' : undefined,
              }}
            >
              <div className="text-[11px] font-semibold text-slate-900 pb-1 mb-1 border-b border-slate-100">
                Epoch {hoverEpoch}
              </div>
              <div className="space-y-1">
                {hoverRows.map(({ res, entry }) => {
                  if (!entry) return null;
                  return (
                    <div
                      key={res.spec.id}
                      className="flex items-center justify-between gap-4 text-[11px]"
                    >
                      <span className="flex items-center gap-1.5 text-slate-700">
                        <span
                          className="inline-block w-2.5 h-0.5 shrink-0"
                          style={{ backgroundColor: res.spec.color }}
                        />
                        {res.spec.shortLabel}
                      </span>
                      <span className="text-slate-900">
                        {metricMode === 'loss' &&
                          `val ${entry.valLoss.toFixed(3)} · tr ${entry.trainLoss.toFixed(3)}`}
                        {metricMode === 'accuracy' &&
                          `val ${(entry.valAcc * 100).toFixed(1)}% · tr ${(entry.trainAcc * 100).toFixed(1)}%`}
                        {metricMode === 'gap' &&
                          `${entry.generalizationGap >= 0 ? '+' : ''}${entry.generalizationGap.toFixed(3)}`}
                        {metricMode === 'weightNorm' && `||W||₂ ${entry.weightL2Norm.toFixed(2)}`}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
