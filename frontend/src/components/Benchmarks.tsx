import { useState } from 'react'
import { sweepBData } from '../data/results'
import RiseBars from './RiseBars'
import SweepLines from './SweepLines'
import ExperimentPanel, { type ExperimentState } from './ExperimentPanel'

type MetricKey = 'f1' | 'prAuc' | 'rocAuc' | 'costPer100'

const METRIC_META: Record<MetricKey, { label: string; domain?: [number, number] }> = {
  f1: { label: 'F1', domain: [0, 1] },
  prAuc: { label: 'PR-AUC', domain: [0, 1] },
  rocAuc: { label: 'ROC-AUC', domain: [0, 1] },
  costPer100: { label: 'Cost/100' },
}

interface Props {
  experiment: ExperimentState
  onExperimentComplete: (next: ExperimentState) => void
  onReset: () => void
}

export default function Benchmarks({ experiment, onExperimentComplete, onReset }: Props) {
  const [metric, setMetric] = useState<MetricKey>('f1')
  const { datasetSummary: ds, results } = experiment

  return (
    <div className="space-y-7">
      {/* Header + Segmented Metric Switcher */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <h1 className="fs-title">
            Benchmarks
          </h1>
          <p className="text-sm text-[#e4dcff]">
            Interactive model comparison &amp; real creditcard.csv sweeps.
          </p>
        </div>

        <div className="flex rounded-full border border-white/15 bg-white/8 p-[3px]">
          {(Object.keys(METRIC_META) as MetricKey[]).map((key) => {
            const active = metric === key
            return (
              <button
                key={key}
                onClick={() => {
                  setMetric(key)
                }}
                className={`rounded-full px-3.5 py-1.5 text-xs transition-all cursor-pointer ${
                  active
                    ? 'bg-white font-bold text-[#1a0b4d] shadow-sm'
                    : 'font-semibold text-[#e4dcff] hover:text-[#ffb86b]'
                }`}
              >
                {METRIC_META[key].label}
              </button>
            )
          })}
        </div>
      </div>

      {/* Interactive Dataset & Split Controls */}
      <ExperimentPanel
        experiment={experiment}
        onExperimentComplete={onExperimentComplete}
        onReset={onReset}
      />

      {/* Charts */}
      <div className="grid gap-5">
        <section className="fs-surface rounded-xl p-6">
          <RiseBars results={results} testSamples={ds.test_samples} initial={metric} />
        </section>

        <section className="fs-surface rounded-xl p-6">
          <h2 className="mb-4 text-[13px] font-semibold text-white">
            Sweep A — {METRIC_META[metric].label} vs. Train Samples (60 → 1,400)
          </h2>
          <SweepLines metric={metric} label={METRIC_META[metric].label} />
        </section>
      </div>

      {/* Sweep B Table */}
      <section className="fs-surface overflow-hidden rounded-xl">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/15 px-5 py-3.5">
          <h2 className="text-[13px] font-semibold text-white">
            Sweep B — Fixed 350 Train vs. Test Size Scaling
          </h2>
          <span className="text-xs text-[#cfc6f5]">
            Includes full 227,845 / 56,962 classical reference
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="bg-white/10 text-[11px] font-medium text-[#cfc6f5]">
                <th className="px-5 py-2.5 font-medium">Test Split</th>
                <th className="px-3 py-2.5 text-right font-medium">Fraud %</th>
                <th className="px-3 py-2.5 text-right font-medium">LR PR-AUC</th>
                <th className="px-3 py-2.5 text-right font-medium">RF PR-AUC</th>
                <th className="px-3 py-2.5 text-right font-medium">QSVM PR-AUC</th>
                <th className="px-3 py-2.5 text-right font-medium">Two-Stage PR-AUC</th>
                <th className="px-5 py-2.5 text-right font-medium">Guardrailed Cost/100</th>
              </tr>
            </thead>
            <tbody>
              {sweepBData.map((row) => (
                <tr
                  key={row.label}
                  className={`border-t border-white/12 ${
                    row.highlight ? 'bg-emerald-500/15' : 'hover:bg-white/5'
                  }`}
                >
                  <td
                    className={`whitespace-nowrap px-5 py-3 text-white ${
                      row.highlight ? 'font-semibold' : ''
                    }`}
                  >
                    {row.label}
                  </td>
                  <td className="px-3 py-3 text-right text-[#e4dcff]">{row.fraudPct}</td>
                  <td className="px-3 py-3 text-right text-[#e4dcff]">{row.lrPrAuc}</td>
                  <td className="px-3 py-3 text-right text-[#e4dcff]">{row.rfPrAuc}</td>
                  <td className="px-3 py-3 text-right text-[#e4dcff]">{row.qsvmPrAuc}</td>
                  <td className="px-3 py-3 text-right text-[#e4dcff]">{row.twoStagePrAuc}</td>
                  <td
                    className={`px-5 py-3 text-right ${
                      row.highlight ? 'font-semibold text-[#6dffc0]' : 'text-[#e4dcff]'
                    }`}
                  >
                    {row.guardrailedCost100}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Quiet Deliverable Figures Row */}
      <section className="grid gap-5 md:grid-cols-2">
        <div className="fs-surface rounded-xl p-4">
          <p className="mb-2.5 text-xs font-medium text-[#cfc6f5]">
            Precision-Recall Curve (`pr_comparison.png`)
          </p>
          <img
            src={`${import.meta.env.BASE_URL}pr_comparison.png`}
            alt="Precision-Recall curve comparison"
            className="w-full rounded-lg border border-white/15 bg-white object-contain"
          />
        </div>
        <div className="fs-surface rounded-xl p-4">
          <p className="mb-2.5 text-xs font-medium text-[#cfc6f5]">
            4-Qubit ZZ Kernel Circuit (`qsvm_circuit.png`)
          </p>
          <img
            src={`${import.meta.env.BASE_URL}qsvm_circuit.png`}
            alt="4-qubit ZZ quantum kernel circuit"
            className="w-full rounded-lg border border-white/15 bg-white object-contain"
          />
        </div>
      </section>
    </div>
  )
}
