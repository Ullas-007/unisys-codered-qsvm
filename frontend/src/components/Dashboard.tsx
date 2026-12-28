import ExperimentPanel, { type ExperimentState } from './ExperimentPanel'

function KpiCard({ label, value, subtitle }: { label: string; value: string; subtitle: string }) {
  return (
    <div className="rounded-xl border border-[#e4e4e7] bg-white p-5">
      <p className="text-[11px] font-medium uppercase tracking-[0.06em] text-[#71717a]">
        {label}
      </p>
      <p className="mt-1.5 text-[28px] font-semibold leading-tight tracking-[-0.025em] text-[#09090b]">
        {value}
      </p>
      <p className="mt-1.5 text-xs text-[#71717a]">{subtitle}</p>
    </div>
  )
}

interface Props {
  experiment: ExperimentState
  onExperimentComplete: (next: ExperimentState) => void
  onReset: () => void
}

export default function Dashboard({ experiment, onExperimentComplete, onReset }: Props) {
  const { datasetSummary: ds, guardrail: g, reductionDetail: red, results } = experiment
  const best = results[results.length - 1]
  const escPct = `${(g.escalation_rate * 100).toFixed(1)}%`

  const pipelineSteps = [
    { label: `${ds.n_features} Features`, className: 'bg-[#f4f4f5] text-[#52525b]' },
    { label: 'RobustScaler', className: 'bg-[#f4f4f5] text-[#52525b]' },
    { label: 'Stage 1 · Calibrated LR', className: 'bg-[#f4f4f5] text-[#09090b]' },
    { label: `Gray-Zone [${g.low_band.toFixed(2)}, ${g.high_band.toFixed(2)}] · ${escPct}`, className: 'bg-[#eef2ff] text-[#4f46e5]' },
    { label: 'Stage 2 · 4-Qubit QSVM', className: 'bg-[#eef2ff] text-[#4f46e5]' },
    { label: `Threshold t* = ${g.tuned_threshold.toFixed(4)}`, className: 'bg-[#ecfdf5] text-[#059669]' },
  ]

  return (
    <div className="space-y-8">
      {/* Typographic Hero */}
      <section className="space-y-2">
        <h1 className="text-[30px] font-semibold leading-9 tracking-[-0.025em] text-[#09090b]">
          Credit Card Fraud Detection
        </h1>
        <p className="text-sm text-[#71717a]">
          Two-stage calibrated Logistic Regression &amp; 4-qubit ZZ quantum kernel SVM ·{' '}
          <span className="font-medium text-[#52525b]">{ds.source}</span> ({ds.total_rows.toLocaleString()} rows,{' '}
          {ds.fraud_pct}% fraud)
        </p>
      </section>

      {/* Interactive Dataset & Train/Test Split Controls */}
      <ExperimentPanel
        experiment={experiment}
        onExperimentComplete={onExperimentComplete}
        onReset={onReset}
      />

      {/* Minimalist Pipeline Strip */}
      <section
        aria-label="Pipeline flow"
        className="flex flex-wrap items-center gap-2.5 rounded-[10px] border border-[#e4e4e7] bg-white px-4 py-3"
      >
        {pipelineSteps.map((step, i) => (
          <div key={step.label} className="flex items-center gap-2.5">
            {i > 0 && <span className="text-xs text-[#a1a1aa]">→</span>}
            <span className={`rounded-md px-2.5 py-1 text-xs font-medium ${step.className}`}>
              {step.label}
            </span>
          </div>
        ))}
      </section>

      {/* KPI Row */}
      <section className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <KpiCard
          label="Cost-Tuned F1"
          value={best.f1.toFixed(4)}
          subtitle={`Two-Stage Guardrailed · t* = ${g.tuned_threshold.toFixed(4)}`}
        />
        <KpiCard
          label="Expected Cost"
          value={best.expectedCost.toFixed(1)}
          subtitle={`${g.fn_cost}·FN + ${g.fp_cost}·FP · FP=${best.fp}, FN=${best.fn}`}
        />
        <KpiCard
          label="QSVM Escalation"
          value={escPct}
          subtitle={`${g.escalated_count} of ${g.test_count} gray-zone transactions`}
        />
        <KpiCard
          label="p95 Latency"
          value={`${g.p95_latency_ms.toFixed(3)} ms`}
          subtitle={`${g.fallback_count} fallbacks · timeout 2.0 s`}
        />
      </section>

      {/* Benchmark Results Table */}
      <section className="overflow-hidden rounded-xl border border-[#e4e4e7] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#e4e4e7] px-5 py-3.5">
          <h2 className="text-sm font-semibold text-[#09090b]">Benchmark Results</h2>
          <span className="text-xs text-[#71717a]">
            {ds.train_samples} train ({ds.train_fraud} fraud) · {ds.test_samples} test ({ds.test_fraud} fraud) ·{' '}
            {Math.round((1 - ds.test_ratio) * 100)}/{Math.round(ds.test_ratio * 100)} split
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="bg-[#f4f4f5] text-[11px] font-medium text-[#71717a]">
                <th className="px-5 py-2.5 font-medium">Model</th>
                <th className="px-3 py-2.5 text-right font-medium">Thresh</th>
                <th className="px-3 py-2.5 text-right font-medium">TP</th>
                <th className="px-3 py-2.5 text-right font-medium">FP</th>
                <th className="px-3 py-2.5 text-right font-medium">FN</th>
                <th className="px-3 py-2.5 text-right font-medium">Precision</th>
                <th className="px-3 py-2.5 text-right font-medium">Recall</th>
                <th className="px-3 py-2.5 text-right font-medium">F1</th>
                <th className="px-3 py-2.5 text-right font-medium">ROC-AUC</th>
                <th className="px-3 py-2.5 text-right font-medium">PR-AUC</th>
                <th className="px-5 py-2.5 text-right font-medium">Cost</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r, i) => {
                const isBest = i === results.length - 1
                return (
                  <tr
                    key={r.model}
                    className={`border-t border-[#e4e4e7] transition-colors ${
                      isBest ? 'bg-[#ecfdf5]' : 'hover:bg-[#fafafa]'
                    }`}
                  >
                    <td
                      className={`whitespace-nowrap px-5 py-3 text-[#09090b] ${
                        isBest ? 'font-semibold' : 'font-normal'
                      }`}
                    >
                      {r.model}
                    </td>
                    <td className="px-3 py-3 text-right text-[#52525b]">
                      {r.threshold.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 text-right text-[#52525b]">{r.tp}</td>
                    <td className="px-3 py-3 text-right text-[#52525b]">{r.fp}</td>
                    <td className="px-3 py-3 text-right text-[#52525b]">{r.fn}</td>
                    <td className="px-3 py-3 text-right text-[#52525b]">
                      {r.precision.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 text-right text-[#52525b]">
                      {r.recall.toFixed(4)}
                    </td>
                    <td
                      className={`px-3 py-3 text-right ${
                        isBest ? 'font-semibold text-[#059669]' : 'text-[#52525b]'
                      }`}
                    >
                      {r.f1.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 text-right text-[#52525b]">
                      {r.rocAuc.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 text-right text-[#52525b]">
                      {r.prAuc.toFixed(4)}
                    </td>
                    <td
                      className={`px-5 py-3 text-right ${
                        isBest ? 'font-semibold text-[#059669]' : 'text-[#52525b]'
                      }`}
                    >
                      {r.expectedCost.toFixed(1)}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Two-Column Spec Cards */}
      <section className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-[#e4e4e7] bg-white px-6 py-5">
          <h3 className="text-[13px] font-semibold text-[#09090b]">Quantum Circuit</h3>
          <dl className="mt-3.5 space-y-2.5 text-xs">
            {[
              ['Qubits / Layers', '4 qubits · 2 ZZ-entangling layers'],
              ['Total Gates / Depth', '96 gates · depth 60 (compute-uncompute)'],
              ['Backend / Shots', 'lightning.qubit · analytic statevector'],
              ['Active 4D Reducer', red.active_mode === 'pca' ? red.pca : red.mutual_info],
            ].map(([k, v]) => (
              <div key={k} className="flex items-center justify-between gap-4">
                <dt className="text-[#71717a]">{k}</dt>
                <dd className="text-right font-medium text-[#4f46e5]">{v}</dd>
              </div>
            ))}
          </dl>
        </div>

        <div className="rounded-xl border border-[#e4e4e7] bg-white px-6 py-5">
          <h3 className="text-[13px] font-semibold text-[#09090b]">Production Guardrails</h3>
          <dl className="mt-3.5 space-y-2.5 text-xs">
            {[
              ['Cost Model', `fn_cost = ${g.fn_cost.toFixed(1)} · fp_cost = ${g.fp_cost.toFixed(1)}`],
              ['Gray-Zone Band', `[${g.low_band.toFixed(2)}, ${g.high_band.toFixed(2)}] → Stage-2 QSVM`],
              ['Timeout / Fallback', '2.0 s strict guard → Stage-1 LR'],
              ['Pool Split', `${ds.train_pool.toLocaleString()} train / ${ds.test_pool.toLocaleString()} test`],
            ].map(([k, v]) => (
              <div key={k} className="flex items-center justify-between gap-4">
                <dt className="text-[#71717a]">{k}</dt>
                <dd className="text-right font-medium text-[#09090b]">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
    </div>
  )
}
