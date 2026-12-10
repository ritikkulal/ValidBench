import React from 'react';
import type { ExperimentResult } from '../ml/types';

interface RocCurveChartProps {
  results: ExperimentResult[];
  selectedId: string;
}

const W = 420;
const H = 300;
const PAD = { top: 18, right: 20, bottom: 40, left: 48 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export const RocCurveChart: React.FC<RocCurveChartProps> = ({ results, selectedId }) => {
  const completed = results.filter((r) => r.status === 'completed' && r.testEval);

  const sx = (fpr: number) => PAD.left + fpr * PW;
  const sy = (tpr: number) => PAD.top + PH - tpr * PH;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex items-baseline justify-between gap-2 pb-3 border-b border-slate-100">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Test Set ROC Curves
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            True positive rate vs. false positive rate on held-out test split
          </p>
        </div>
        <span className="text-xs font-mono text-slate-500 tabular-nums">
          Random AUC = 0.500
        </span>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto mt-3"
        role="img"
        aria-label="Receiver Operating Characteristic curves for held-out test evaluation"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line
              x1={PAD.left}
              x2={PAD.left + PW}
              y1={sy(t)}
              y2={sy(t)}
              stroke="#e2e8f0"
              strokeWidth={1}
            />
            <line
              x1={sx(t)}
              x2={sx(t)}
              y1={PAD.top}
              y2={PAD.top + PH}
              stroke="#f1f5f9"
              strokeWidth={1}
            />
            <text
              x={PAD.left - 8}
              y={sy(t) + 3.5}
              textAnchor="end"
              className="fill-slate-500 text-[10px] font-mono tabular-nums"
            >
              {t.toFixed(2)}
            </text>
            <text
              x={sx(t)}
              y={PAD.top + PH + 16}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono tabular-nums"
            >
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Diagonal chance line */}
        <line
          x1={sx(0)}
          y1={sy(0)}
          x2={sx(1)}
          y2={sy(1)}
          stroke="#94a3b8"
          strokeWidth={1}
          strokeDasharray="4 4"
        />

        {/* ROC Curves */}
        {completed.map((r) => {
          const pts = r.testEval!.rocCurve;
          const isSelected = r.spec.id === selectedId;
          const d = pts
            .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.fpr).toFixed(1)},${sy(p.tpr).toFixed(1)}`)
            .join(' ');
          return (
            <path
              key={r.spec.id}
              d={d}
              fill="none"
              stroke={r.spec.color}
              strokeWidth={isSelected ? 2.6 : 1.5}
              strokeOpacity={isSelected ? 1 : 0.55}
              strokeLinejoin="round"
            />
          );
        })}

        <text
          x={PAD.left + PW / 2}
          y={H - 4}
          textAnchor="middle"
          className="fill-slate-500 text-[11px]"
        >
          False Positive Rate
        </text>
        <text
          x={13}
          y={PAD.top + PH / 2}
          textAnchor="middle"
          transform={`rotate(-90 13 ${PAD.top + PH / 2})`}
          className="fill-slate-500 text-[11px]"
        >
          True Positive Rate
        </text>
      </svg>

      <div className="mt-3 pt-3 border-t border-slate-100 flex flex-wrap gap-x-4 gap-y-1.5 text-xs font-mono tabular-nums">
        {completed.map((r) => (
          <span
            key={r.spec.id}
            className={`flex items-center gap-1.5 ${
              r.spec.id === selectedId ? 'font-semibold text-slate-900' : 'text-slate-600'
            }`}
          >
            <span
              className="inline-block w-2.5 h-0.5"
              style={{ backgroundColor: r.spec.color }}
            />
            {r.spec.shortLabel}: {r.testEval!.rocAuc.toFixed(3)}
          </span>
        ))}
      </div>
    </div>
  );
};
