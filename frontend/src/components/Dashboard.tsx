import { ArrowDown, ArrowUp, Download, Maximize2, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import type { ModelResult } from '../data/results'
import ModelLines from './ModelLines'
import ExperimentPanel, { type ExperimentState } from './ExperimentPanel'

function KpiCard({ label, value, subtitle }: { label: string; value: string; subtitle: string }) {
  return (
    <div className="fs-surface fs-kpi rounded-xl p-5">
      <p className="text-[11px] font-medium uppercase tracking-[0.06em] text-[#cfc6f5]">
        {label}
      </p>
      <p className="font-display mt-1.5 text-[24px] font-semibold leading-tight tracking-[-0.025em] text-white">
        {value}
      </p>
      <p className="mt-1.5 text-xs text-[#e4dcff]">{subtitle}</p>
    </div>
  )
}

type SortKey =
  | 'model'
  | 'threshold'
  | 'prAuc'
  | 'rocAuc'
  | 'precision'
  | 'recall'
  | 'f1'
  | 'tp'
  | 'tn'
  | 'fp'
  | 'fn'
  | 'expectedCost'
  | 'runtime_s'
  | 'p95LatencyMs'

interface ColumnDef {
  key: SortKey
  label: string
  align: 'left' | 'right'
  csvHeader: string
}

const COLUMNS: ColumnDef[] = [
  { key: 'model', label: 'Model', align: 'left', csvHeader: 'Model' },
  { key: 'threshold', label: 'Threshold', align: 'right', csvHeader: 'Threshold' },
  { key: 'prAuc', label: 'PR-AUC', align: 'right', csvHeader: 'PR-AUC' },
  { key: 'rocAuc', label: 'ROC-AUC', align: 'right', csvHeader: 'ROC-AUC' },
  { key: 'precision', label: 'Precision', align: 'right', csvHeader: 'Precision' },
  { key: 'recall', label: 'Recall', align: 'right', csvHeader: 'Recall' },
  { key: 'f1', label: 'F1', align: 'right', csvHeader: 'F1' },
  { key: 'tp', label: 'TP', align: 'right', csvHeader: 'TP' },
  { key: 'tn', label: 'TN', align: 'right', csvHeader: 'TN' },
  { key: 'fp', label: 'FP', align: 'right', csvHeader: 'FP' },
  { key: 'fn', label: 'FN', align: 'right', csvHeader: 'FN' },
  { key: 'expectedCost', label: 'Expected Cost', align: 'right', csvHeader: 'Expected Cost' },
  { key: 'runtime_s', label: 'Runtime (s)', align: 'right', csvHeader: 'Runtime (s)' },
  { key: 'p95LatencyMs', label: 'P95 Latency (ms)', align: 'right', csvHeader: 'P95 Latency (ms)' },
]

function pickBestModel(results: ModelResult[]): ModelResult {
  return results.reduce((acc, cur) => {
    if (cur.expectedCost < acc.expectedCost) return cur
    if (cur.expectedCost === acc.expectedCost && cur.f1 > acc.f1) return cur
    return acc
  }, results[0])
}

function escapeCsvCell(value: string | number | null): string {
  const s = value === null ? '' : String(value)
  if (/[",\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`
  return s
}

function downloadCsv(results: ModelResult[], filename = 'benchmark_results.csv') {
  const header = COLUMNS.map((c) => escapeCsvCell(c.csvHeader)).join(',')
  const rows = results.map((r) =>
    [
      r.model,
      r.threshold.toFixed(4),
      r.prAuc.toFixed(4),
      r.rocAuc.toFixed(4),
      r.precision.toFixed(4),
      r.recall.toFixed(4),
      r.f1.toFixed(4),
      r.tp,
      r.tn,
      r.fp,
      r.fn,
      r.expectedCost.toFixed(1),
      r.runtime_s.toFixed(4),
      r.p95LatencyMs === null ? '' : r.p95LatencyMs.toFixed(3),
    ]
      .map(escapeCsvCell)
      .join(',')
  )
  const csv = [header, ...rows].join('\n')
  const claude = (window as { claude?: { use: (n: string) => Promise<{ save: (f: { filename: string; data: string }) => Promise<unknown> } | null> } }).claude
  if (claude) {
    void claude.use('downloads').then((d) => d?.save({ filename, data: csv })).catch(() => {})
    return
  }
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}

interface BenchmarkTableProps {
  title?: string
  badge?: string
  variant?: 'qsvm' | 'hqnn'
  csvFilename?: string
  results: ModelResult[]
  bestModelName: string
  sortKey: SortKey | null
  sortDir: 'asc' | 'desc'
  onSort: (key: SortKey) => void
  onExpand?: () => void
  onClose?: () => void
  subtitle?: string
}

function BenchmarkTable({
  title = 'QSVM Benchmark Results',
  badge,
  variant = 'qsvm',
  csvFilename = 'qsvm_benchmark_results.csv',
  results,
  bestModelName,
  sortKey,
  sortDir,
  onSort,
  onExpand,
  onClose,
  subtitle,
}: BenchmarkTableProps) {
  const extremes = useMemo(() => {
    const maxOf = (fn: (r: ModelResult) => number) => Math.max(...results.map(fn))
    const minOf = (fn: (r: ModelResult) => number) => Math.min(...results.map(fn))
    const nonNullLat = results
      .map((r) => r.p95LatencyMs)
      .filter((v): v is number => v !== null)
    return {
      prAuc: maxOf((r) => r.prAuc),
      rocAuc: maxOf((r) => r.rocAuc),
      precision: maxOf((r) => r.precision),
      recall: maxOf((r) => r.recall),
      f1: maxOf((r) => r.f1),
      tp: maxOf((r) => r.tp),
      tn: maxOf((r) => r.tn),
      fp: minOf((r) => r.fp),
      fn: minOf((r) => r.fn),
      expectedCost: minOf((r) => r.expectedCost),
      p95LatencyMs: nonNullLat.length ? Math.min(...nonNullLat) : null,
    }
  }, [results])

  const sortedRows = useMemo(() => {
    if (!sortKey) return results
    const dir = sortDir === 'asc' ? 1 : -1
    return [...results].sort((a, b) => {
      const av = a[sortKey]
      const bv = b[sortKey]
      if (av === null && bv === null) return 0
      if (av === null) return 1
      if (bv === null) return -1
      if (typeof av === 'string' && typeof bv === 'string') return av.localeCompare(bv) * dir
      return ((av as number) - (bv as number)) * dir
    })
  }, [results, sortKey, sortDir])

  const isBestNum = (val: number | null, target: number | null) =>
    val !== null && target !== null && val === target

  const isHqnn = variant === 'hqnn'
  const surfaceBorder = isHqnn ? 'border-[#ffb86b]/35' : 'border-[#7b5cff]/35'
  const accentBar = isHqnn
    ? 'bg-gradient-to-r from-[#ffb86b] via-[#ff7a59] to-[#f472b6]'
    : 'bg-gradient-to-r from-[#7b5cff] via-[#c4b5fd] to-[#6dffc0]'
  const headerTint = isHqnn ? 'bg-[#ffb86b]/[0.10]' : 'bg-[#7b5cff]/[0.12]'
  const badgeCls = isHqnn
    ? 'rounded-full border border-[#ffb86b]/40 bg-[#ffb86b]/20 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-[0.06em] text-[#ffd36b]'
    : 'rounded-full border border-[#7b5cff]/40 bg-[#7b5cff]/25 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-[0.06em] text-[#c4b5fd]'
  const highlightRowCls = isHqnn
    ? 'bg-[#ffb86b]/[0.08] border-l-2 border-l-[#ffb86b]'
    : 'bg-[#7b5cff]/[0.09] border-l-2 border-l-[#c4b5fd]'

  return (
    <div className={`fs-surface overflow-hidden rounded-xl border ${surfaceBorder}`}>
      <div className={`h-[3px] w-full ${accentBar}`} aria-hidden="true" />
      <div className={`flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] ${headerTint} px-4 py-3`}>
        <div className="flex flex-wrap items-center gap-2.5">
          <h2 className="text-sm font-semibold text-white">{title}</h2>
          {badge && <span className={badgeCls}>{badge}</span>}
          {subtitle && <span className="text-xs text-[#9aa8c7]">{subtitle}</span>}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => downloadCsv(sortedRows, csvFilename)}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.06] px-2.5 py-1 text-[11px] font-medium text-[#e4dcff] transition-colors hover:border-[#ffb86b] hover:bg-white/[0.12] hover:text-[#ffb86b]"
            title="Export table as CSV"
            aria-label="Export CSV"
          >
            <Download size={12} />
            CSV
          </button>
          {onExpand && (
            <button
              type="button"
              onClick={onExpand}
              className="inline-flex cursor-pointer items-center justify-center rounded-full border border-white/15 bg-white/[0.06] p-1.5 text-[#e4dcff] transition-colors hover:border-[#ffb86b] hover:bg-white/[0.12] hover:text-[#ffb86b]"
              title="Expand table fullscreen"
              aria-label="Expand table fullscreen"
            >
              <Maximize2 size={12} />
            </button>
          )}
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="inline-flex cursor-pointer items-center justify-center rounded-full border border-white/15 bg-white/[0.06] p-1.5 text-[#e4dcff] transition-colors hover:border-[#ffb86b] hover:bg-white/[0.12] hover:text-[#ffb86b]"
              title="Close fullscreen table"
              aria-label="Close fullscreen table"
            >
              <X size={13} />
            </button>
          )}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-[12.5px]">
          <thead>
            <tr className="border-b border-white/[0.08] bg-white/[0.07] text-[12px] font-semibold text-white">
              {COLUMNS.map((col) => {
                const active = sortKey === col.key
                return (
                  <th
                    key={col.key}
                    scope="col"
                    onClick={() => onSort(col.key)}
                    className={`cursor-pointer select-none whitespace-nowrap border-r border-white/[0.06] px-2.5 py-2.5 font-semibold last:border-r-0 hover:bg-white/[0.05] ${
                      col.align === 'right' ? 'text-right' : 'text-left'
                    }`}
                  >
                    <span className="inline-flex items-center gap-1">
                      {col.label}
                      {active &&
                        (sortDir === 'asc' ? (
                          <ArrowUp size={11} className="text-[#ffb86b]" />
                        ) : (
                          <ArrowDown size={11} className="text-[#ffb86b]" />
                        ))}
                    </span>
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {sortedRows.map((r) => {
              const isBestModel = r.model === bestModelName
              const isMainVariantRow = isHqnn
                ? r.short === 'Vote+HQNN' || r.model.includes('Soft Voting + HQNN')
                : r.short === 'Vote+QSVM' || r.model.includes('Soft Voting + QSVM')
              return (
                <tr
                  key={r.model}
                  className={`border-t border-white/[0.08] transition-colors hover:bg-white/[0.04] ${
                    isMainVariantRow ? highlightRowCls : ''
                  }`}
                >
                  <td
                    className={`min-w-[165px] border-r border-white/[0.06] px-2.5 py-3 leading-snug ${
                      isBestModel || isMainVariantRow ? 'font-bold text-white' : 'font-normal text-[#e6e6ee]'
                    }`}
                  >
                    {r.model}
                  </td>
                  <td className="whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right">
                    <span className="inline-block rounded-md border border-white/10 bg-white/[0.07] px-2 py-0.5 font-mono text-[12px] text-[#9aa8c7]">
                      {r.threshold.toFixed(4)}
                    </span>
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.prAuc, extremes.prAuc)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.prAuc.toFixed(4)}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.rocAuc, extremes.rocAuc)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.rocAuc.toFixed(4)}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.precision, extremes.precision)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.precision.toFixed(4)}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.recall, extremes.recall)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.recall.toFixed(4)}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.f1, extremes.f1)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.f1.toFixed(4)}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.tp, extremes.tp)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.tp}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.tn, extremes.tn)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.tn}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.fp, extremes.fp)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.fp}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.fn, extremes.fn)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.fn}
                  </td>
                  <td
                    className={`whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right ${
                      isBestNum(r.expectedCost, extremes.expectedCost)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.expectedCost.toFixed(1)}
                  </td>
                  <td className="whitespace-nowrap border-r border-white/[0.06] px-2.5 py-3 text-right font-normal text-[#d4d4dc]">
                    {r.runtime_s.toFixed(4)}
                  </td>
                  <td
                    className={`whitespace-nowrap px-2.5 py-3 text-right ${
                      isBestNum(r.p95LatencyMs, extremes.p95LatencyMs)
                        ? 'font-bold text-white'
                        : 'font-normal text-[#d4d4dc]'
                    }`}
                  >
                    {r.p95LatencyMs === null ? '—' : r.p95LatencyMs.toFixed(3)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

interface Props {
  experiment: ExperimentState
  onExperimentComplete: (next: ExperimentState) => void
  onReset: () => void
}

export default function Dashboard({ experiment, onExperimentComplete, onReset }: Props) {
  const {
    datasetSummary: ds,
    guardrail: g,
    tierSummary: ts,
    reductionDetail: red,
    results,
    hqnnResults,
  } = experiment
  const best = pickBestModel(results)
  const bestHqnn = pickBestModel(hqnnResults)
  const mainModel =
    results.find((r) => r.short === 'Vote+QSVM' || r.model.includes('Soft Voting + QSVM')) ?? best
  const escRate = mainModel.escalationRate ?? g.escalation_rate
  const escPct = `${(escRate * 100).toFixed(1)}%`
  const escCount = Math.round(escRate * ds.test_samples)
  const mainLatencyMs = mainModel.p95LatencyMs ?? g.p95_latency_ms
  const mainFallbacks = mainModel.fallbackCount ?? g.fallback_count

  const [sortKey, setSortKey] = useState<SortKey | null>(null)
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  const [expanded, setExpanded] = useState(false)

  const [hqnnSortKey, setHqnnSortKey] = useState<SortKey | null>(null)
  const [hqnnSortDir, setHqnnSortDir] = useState<'asc' | 'desc'>('desc')
  const [hqnnExpanded, setHqnnExpanded] = useState(false)

  useEffect(() => {
    if (!expanded && !hqnnExpanded) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setExpanded(false)
        setHqnnExpanded(false)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [expanded, hqnnExpanded])

  const handleSort = (key: SortKey) => {
    if (sortKey !== key) {
      setSortKey(key)
      setSortDir(key === 'model' ? 'asc' : 'desc')
    } else if (sortDir === 'desc') {
      setSortDir('asc')
    } else {
      setSortKey(null)
      setSortDir('desc')
    }
  }

  const handleHqnnSort = (key: SortKey) => {
    if (hqnnSortKey !== key) {
      setHqnnSortKey(key)
      setHqnnSortDir(key === 'model' ? 'asc' : 'desc')
    } else if (hqnnSortDir === 'desc') {
      setHqnnSortDir('asc')
    } else {
      setHqnnSortKey(null)
      setHqnnSortDir('desc')
    }
  }

  const pipelineSteps = [
    { label: `${ds.n_features} Features`, className: 'bg-white/10 text-[#e4dcff]' },
    { label: 'RobustScaler', className: 'bg-white/10 text-[#e4dcff]' },
    { label: 'Stage 1 · LR · XGBoost · Soft Voting (0.25/0.75)', className: 'bg-white/15 text-white' },
    { label: `Gray-Zone [${g.low_band.toFixed(2)}, ${g.high_band.toFixed(2)}] · ${escPct}`, className: 'bg-[#7b5cff]/25 text-[#c4b5fd]' },
    { label: 'Stage 2 · 4-Qubit ZZ QSVM', className: 'bg-[#7b5cff]/25 text-[#c4b5fd]' },
    { label: `Cost-Tuned t* = ${mainModel.threshold.toFixed(4)}`, className: 'bg-emerald-500/15 text-[#6dffc0]' },
    { label: '3-Tier · APPROVE / REVIEW / BLOCK', className: 'bg-[#ffb86b]/20 text-[#ffd36b]' },
  ]

  const tableSubtitle = `${ds.train_samples} train (${ds.train_fraud} fraud) · ${ds.test_samples} test (${ds.test_fraud} fraud) · ${Math.round((1 - ds.test_ratio) * 100)}/${Math.round(ds.test_ratio * 100)} split`

  return (
    <div className="space-y-8">
      {/* Typographic Hero */}
      <section className="space-y-2">
        <h1 className="fs-title">
          Credit Card Fraud Detection
        </h1>
        <p className="text-sm text-[#e4dcff]">
          Two-stage calibrated Logistic Regression, XGBoost &amp; Soft Voting + 4-qubit ZZ quantum kernel SVM ·{' '}
          <span className="font-semibold text-white">{ds.source}</span> ({ds.total_rows.toLocaleString()} rows,{' '}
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
        className="fs-surface flex flex-nowrap items-center justify-between gap-1.5 overflow-x-auto rounded-[10px] px-3.5 py-3"
      >
        {pipelineSteps.map((step, i) => (
          <div key={step.label} className="flex shrink-0 items-center gap-1.5">
            {i > 0 && <span className="text-[11px] text-[#cfc6f5]">→</span>}
            <span className={`whitespace-nowrap rounded-full px-2.5 py-1 text-[11.5px] font-medium ${step.className}`}>
              {step.label}
            </span>
          </div>
        ))}
      </section>

      {/* KPI Row */}
      <section className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <KpiCard
          label="Cost-Tuned F1"
          value={mainModel.f1.toFixed(4)}
          subtitle={`${mainModel.model} · t* = ${mainModel.threshold.toFixed(4)}`}
        />
        <KpiCard
          label="Expected Cost"
          value={mainModel.expectedCost.toFixed(1)}
          subtitle={`${g.fn_cost}·FN + ${g.fp_cost}·FP · FP=${mainModel.fp}, FN=${mainModel.fn}`}
        />
        <KpiCard
          label="QSVM Escalation"
          value={escPct}
          subtitle={`${escCount} of ${ds.test_samples} gray-zone transactions`}
        />
        <KpiCard
          label="p95 Latency"
          value={`${mainLatencyMs.toFixed(3)} ms`}
          subtitle={`${mainFallbacks} fallbacks · timeout 2.0 s`}
        />
      </section>

      {/* QSVM Benchmark Results Table */}
      <section>
        <BenchmarkTable
          title="QSVM Benchmark Results"
          badge="Primary · 4-Qubit ZZ Kernel"
          variant="qsvm"
          csvFilename="qsvm_benchmark_results.csv"
          results={results}
          bestModelName={best.model}
          sortKey={sortKey}
          sortDir={sortDir}
          onSort={handleSort}
          onExpand={() => setExpanded(true)}
          subtitle={tableSubtitle}
        />
      </section>

      {/* HQNN Benchmark Results Table */}
      <section>
        <BenchmarkTable
          title="HQNN Benchmark Results"
          badge="Comparison · 4-Qubit VQC"
          variant="hqnn"
          csvFilename="hqnn_benchmark_results.csv"
          results={hqnnResults}
          bestModelName={bestHqnn.model}
          sortKey={hqnnSortKey}
          sortDir={hqnnSortDir}
          onSort={handleHqnnSort}
          onExpand={() => setHqnnExpanded(true)}
          subtitle={tableSubtitle}
        />
      </section>

      {/* Fullscreen QSVM Table Modal */}
      {expanded && (
        <div
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm sm:p-8"
          role="dialog"
          aria-modal="true"
          aria-label="Expanded QSVM Benchmark Results Table"
          onClick={(e) => {
            if (e.target === e.currentTarget) setExpanded(false)
          }}
        >
          <div className="max-h-[90vh] w-full max-w-[1440px] overflow-auto">
            <BenchmarkTable
              title="QSVM Benchmark Results"
              badge="Primary · 4-Qubit ZZ Kernel"
              variant="qsvm"
              csvFilename="qsvm_benchmark_results.csv"
              results={results}
              bestModelName={best.model}
              sortKey={sortKey}
              sortDir={sortDir}
              onSort={handleSort}
              onClose={() => setExpanded(false)}
              subtitle={tableSubtitle}
            />
          </div>
        </div>
      )}

      {/* Fullscreen HQNN Table Modal */}
      {hqnnExpanded && (
        <div
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm sm:p-8"
          role="dialog"
          aria-modal="true"
          aria-label="Expanded HQNN Benchmark Results Table"
          onClick={(e) => {
            if (e.target === e.currentTarget) setHqnnExpanded(false)
          }}
        >
          <div className="max-h-[90vh] w-full max-w-[1440px] overflow-auto">
            <BenchmarkTable
              title="HQNN Benchmark Results"
              badge="Comparison · 4-Qubit VQC"
              variant="hqnn"
              csvFilename="hqnn_benchmark_results.csv"
              results={hqnnResults}
              bestModelName={bestHqnn.model}
              sortKey={hqnnSortKey}
              sortDir={hqnnSortDir}
              onSort={handleHqnnSort}
              onClose={() => setHqnnExpanded(false)}
              subtitle={tableSubtitle}
            />
          </div>
        </div>
      )}

      {/* Two-Column Spec Cards */}
      <section className="space-y-4">
        <ModelLines results={results} />
        <p className="text-[11px] text-[#cfc6f5]">
          Quantum circuit: 4 qubits · 2 ZZ-entangling layers · 96 gates · depth 60 · lightning.qubit ·{' '}
          {red.active_mode === 'pca' ? red.pca : red.mutual_info}
        </p>

        <div className="grid gap-4 lg:grid-cols-2">
          <div className="fs-surface rounded-xl px-6 py-5">
            <h3 className="text-[13px] font-semibold text-white">Two-Stage Ensemble &amp; Routing</h3>
            <dl className="mt-3.5 space-y-2.5 text-xs">
              {[
                ['Stage 1 · Base Models', 'Calibrated Logistic Regression · Calibrated XGBoost'],
                ['Stage 1 · Soft Voting', '0.25 · LR + 0.75 · XGBoost probability blend'],
                ['Stage 2 · Quantum Routing', `Gray-Zone [${g.low_band.toFixed(2)}, ${g.high_band.toFixed(2)}] → 4-Qubit ZZ QSVM`],
                [
                  '3-Tier Thresholds & Split',
                  `[${ts.tier_low.toFixed(4)}, ${ts.tier_high.toFixed(2)}] · ${ds.train_pool.toLocaleString()} train / ${ds.test_pool.toLocaleString()} test`,
                ],
              ].map(([k, v]) => (
                <div key={k} className="flex items-center justify-between gap-4">
                  <dt className="text-[#cfc6f5]">{k}</dt>
                  <dd className="text-right font-medium text-white">{v}</dd>
                </div>
              ))}
            </dl>
          </div>

          <div className="fs-surface rounded-xl px-6 py-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-[13px] font-semibold text-white">
                3-Tier Decision System
              </h3>
              <span className="rounded-full border border-white/15 bg-white/8 px-2.5 py-0.5 text-[10px] font-medium text-[#cfc6f5]">
                tier_low = {ts.tier_low.toFixed(4)} · tier_high = {ts.tier_high.toFixed(2)}
              </span>
            </div>
            <div className="mt-3.5 space-y-2.5 text-xs">
              {[
                {
                  tier: 'APPROVE',
                  band: `p < ${ts.tier_low.toFixed(4)}`,
                  action: 'ALLOW',
                  code: 'TIER_APPROVE',
                  count: ts.approve_count,
                  badgeCls: 'border-emerald-400/35 bg-emerald-500/15 text-[#6dffc0]',
                },
                {
                  tier: 'REVIEW',
                  band: `${ts.tier_low.toFixed(4)} ≤ p < ${ts.tier_high.toFixed(2)}`,
                  action: 'STEP_UP_OR_REVIEW',
                  code: 'TIER_REVIEW_STEP_UP',
                  count: ts.review_count,
                  badgeCls: 'border-[#ffb86b]/40 bg-[#ffb86b]/20 text-[#ffd36b]',
                },
                {
                  tier: 'BLOCK',
                  band: `p ≥ ${ts.tier_high.toFixed(2)}`,
                  action: 'DENY',
                  code: 'TIER_BLOCK',
                  count: ts.block_count,
                  badgeCls: 'border-[#ff8095]/40 bg-[#e0143c]/20 text-[#ff8095]',
                },
              ].map((row) => {
                const pct = ((100 * row.count) / Math.max(1, ts.total_count)).toFixed(1)
                return (
                  <div
                    key={row.tier}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-2"
                  >
                    <div className="flex items-center gap-2.5">
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[10px] font-bold tracking-[0.04em] ${row.badgeCls}`}
                      >
                        {row.tier}
                      </span>
                      <span className="font-mono text-[11px] text-[#e4dcff]">{row.band}</span>
                    </div>
                    <div className="flex items-center gap-3 text-right">
                      <span className="font-mono text-[11px] text-[#cfc6f5]">
                        {row.action} · {row.code}
                      </span>
                      <span className="font-semibold text-white">
                        {row.count} <span className="font-normal text-[#9aa8c7]">({pct}%)</span>
                      </span>
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}
