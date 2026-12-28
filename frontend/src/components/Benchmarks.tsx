import { useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { sweepAData, sweepBData } from '../data/results'
import ExperimentPanel, { type ExperimentState } from './ExperimentPanel'

type MetricKey = 'f1' | 'prAuc' | 'rocAuc' | 'costPer100'

const METRIC_META: Record<MetricKey, { label: string; domain?: [number, number] }> = {
  f1: { label: 'F1', domain: [0, 1] },
  prAuc: { label: 'PR-AUC', domain: [0, 1] },
  rocAuc: { label: 'ROC-AUC', domain: [0, 1] },
  costPer100: { label: 'Cost/100' },
}

const BAR_COLORS: Record<string, string> = {
  LR: '#a1a1aa',
  RF: '#71717a',
  QSVM: '#d4d4d8',
  'TS-PCA': '#6366f1',
  'TS-MI': '#818cf8',
  Guard: '#52525b',
  Tuned: '#059669',
}

function MinimalTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean
  payload?: { name: string; value: number; color: string }[]
  label?: string
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-lg border border-[#e4e4e7] bg-white px-3 py-2 text-xs shadow-sm">
      <p className="mb-1 font-semibold text-[#09090b]">{label}</p>
      {payload.map((item) => (
        <div key={item.name} className="flex items-center justify-between gap-4 py-0.5">
          <span className="flex items-center gap-1.5 text-[#52525b]">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: item.color }}
            />
            {item.name}
          </span>
          <span className="font-medium text-[#09090b]">
            {typeof item.value === 'number' ? item.value.toFixed(4) : item.value}
          </span>
        </div>
      ))}
    </div>
  )
}

interface Props {
  experiment: ExperimentState
  onExperimentComplete: (next: ExperimentState) => void
  onReset: () => void
}

export default function Benchmarks({ experiment, onExperimentComplete, onReset }: Props) {
  const [metric, setMetric] = useState<MetricKey>('f1')
  const { datasetSummary: ds, results } = experiment

  const barData = results.map((r) => ({
    name: r.short,
    value:
      metric === 'costPer100'
        ? Number(((100 * r.expectedCost) / Math.max(1, ds.test_samples)).toFixed(2))
        : r[metric],
  }))

  const sizes = [...new Set(sweepAData.map((d) => d.trainSamples))]
  const lineData = sizes.map((size) => {
    const point: Record<string, number> = { trainSamples: size }
    sweepAData
      .filter((d) => d.trainSamples === size)
      .forEach((d) => {
        point[d.model] = d[metric]
      })
    return point
  })

  return (
    <div className="space-y-7">
      {/* Header + Segmented Metric Switcher */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <h1 className="text-[28px] font-semibold leading-tight tracking-[-0.02em] text-[#09090b]">
            Benchmarks
          </h1>
          <p className="text-sm text-[#71717a]">
            Interactive model comparison &amp; real creditcard.csv sweeps.
          </p>
        </div>

        <div className="flex rounded-lg bg-[#f4f4f5] p-[3px]">
          {(Object.keys(METRIC_META) as MetricKey[]).map((key) => {
            const active = metric === key
            return (
              <button
                key={key}
                onClick={() => setMetric(key)}
                className={`rounded-md px-3 py-1.5 text-xs transition-all cursor-pointer ${
                  active
                    ? 'bg-white font-medium text-[#09090b] shadow-[0_1px_2px_rgba(0,0,0,0.06)]'
                    : 'text-[#71717a] hover:text-[#09090b]'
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
      <div className="grid gap-5 lg:grid-cols-2">
        <section className="rounded-xl border border-[#e4e4e7] bg-white p-6">
          <h2 className="mb-4 text-[13px] font-semibold text-[#09090b]">
            {METRIC_META[metric].label} — {ds.train_samples} Train / {ds.test_samples} Test
          </h2>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={barData} margin={{ top: 6, right: 8, left: -16, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#f4f4f5" />
              <XAxis
                dataKey="name"
                axisLine={{ stroke: '#e4e4e7' }}
                tickLine={false}
                tick={{ fill: '#71717a', fontSize: 11 }}
              />
              <YAxis
                domain={METRIC_META[metric].domain}
                axisLine={false}
                tickLine={false}
                tick={{ fill: '#71717a', fontSize: 11 }}
              />
              <Tooltip content={<MinimalTooltip />} cursor={{ fill: '#fafafa' }} />
              <Bar dataKey="value" name={METRIC_META[metric].label} radius={[4, 4, 0, 0]} maxBarSize={44}>
                {barData.map((entry) => (
                  <Cell key={entry.name} fill={BAR_COLORS[entry.name] ?? '#71717a'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </section>

        <section className="rounded-xl border border-[#e4e4e7] bg-white p-6">
          <h2 className="mb-4 text-[13px] font-semibold text-[#09090b]">
            Sweep A — {METRIC_META[metric].label} vs. Train Samples (60 → 1,400)
          </h2>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={lineData} margin={{ top: 6, right: 12, left: -16, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#f4f4f5" />
              <XAxis
                dataKey="trainSamples"
                axisLine={{ stroke: '#e4e4e7' }}
                tickLine={false}
                tick={{ fill: '#71717a', fontSize: 11 }}
              />
              <YAxis
                domain={METRIC_META[metric].domain}
                axisLine={false}
                tickLine={false}
                tick={{ fill: '#71717a', fontSize: 11 }}
              />
              <Tooltip content={<MinimalTooltip />} />
              <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }} />
              <Line type="monotone" dataKey="LR" stroke="#a1a1aa" strokeWidth={1.8} dot={{ r: 2.5 }} />
              <Line type="monotone" dataKey="RF" stroke="#18181b" strokeWidth={1.8} dot={{ r: 2.5 }} />
              <Line type="monotone" dataKey="QSVM" stroke="#d4d4d8" strokeWidth={1.8} dot={{ r: 2.5 }} />
              <Line
                type="monotone"
                dataKey="Two-Stage Tuned"
                stroke="#4f46e5"
                strokeWidth={2.4}
                dot={{ r: 3, fill: '#4f46e5' }}
                activeDot={{ r: 5 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </section>
      </div>

      {/* Sweep B Table */}
      <section className="overflow-hidden rounded-xl border border-[#e4e4e7] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#e4e4e7] px-5 py-3.5">
          <h2 className="text-[13px] font-semibold text-[#09090b]">
            Sweep B — Fixed 350 Train vs. Test Size Scaling
          </h2>
          <span className="text-xs text-[#71717a]">
            Includes full 227,845 / 56,962 classical reference
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="bg-[#f4f4f5] text-[11px] font-medium text-[#71717a]">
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
                  className={`border-t border-[#e4e4e7] ${
                    row.highlight ? 'bg-[#ecfdf5]' : 'hover:bg-[#fafafa]'
                  }`}
                >
                  <td
                    className={`whitespace-nowrap px-5 py-3 text-[#09090b] ${
                      row.highlight ? 'font-semibold' : ''
                    }`}
                  >
                    {row.label}
                  </td>
                  <td className="px-3 py-3 text-right text-[#52525b]">{row.fraudPct}</td>
                  <td className="px-3 py-3 text-right text-[#52525b]">{row.lrPrAuc}</td>
                  <td className="px-3 py-3 text-right text-[#52525b]">{row.rfPrAuc}</td>
                  <td className="px-3 py-3 text-right text-[#52525b]">{row.qsvmPrAuc}</td>
                  <td className="px-3 py-3 text-right text-[#52525b]">{row.twoStagePrAuc}</td>
                  <td
                    className={`px-5 py-3 text-right ${
                      row.highlight ? 'font-semibold text-[#059669]' : 'text-[#52525b]'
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
        <div className="rounded-xl border border-[#e4e4e7] bg-white p-4">
          <p className="mb-2.5 text-xs font-medium text-[#71717a]">
            Precision-Recall Curve (`pr_comparison.png`)
          </p>
          <img
            src="/pr_comparison.png"
            alt="Precision-Recall curve comparison"
            className="w-full rounded-lg border border-[#f4f4f5] bg-white object-contain"
          />
        </div>
        <div className="rounded-xl border border-[#e4e4e7] bg-white p-4">
          <p className="mb-2.5 text-xs font-medium text-[#71717a]">
            4-Qubit ZZ Kernel Circuit (`qsvm_circuit.png`)
          </p>
          <img
            src="/qsvm_circuit.png"
            alt="4-qubit ZZ quantum kernel circuit"
            className="w-full rounded-lg border border-[#f4f4f5] bg-white object-contain"
          />
        </div>
      </section>
    </div>
  )
}
