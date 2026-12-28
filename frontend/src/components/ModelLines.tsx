import type { ChartConfiguration } from 'chart.js'
import { useMemo, useRef, useState } from 'react'
import type { ModelResult } from '../data/results'
import ChartView from './ChartView'
import { makeTrail } from './lineMotion'

const VIEWS = {
  scores: {
    label: 'Scores',
    note: 'Higher is better',
    lines: [
      { key: 'f1', label: 'F1', color: '#ffb86b' },
      { key: 'precision', label: 'Precision', color: '#ffffff' },
      { key: 'recall', label: 'Recall', color: '#6dffc0' },
      { key: 'prAuc', label: 'PR-AUC', color: '#c4b5fd' },
      { key: 'rocAuc', label: 'ROC-AUC', color: '#ff9cc4' },
    ],
  },
  errors: {
    label: 'Cost and errors',
    note: 'Lower is better',
    lines: [
      { key: 'expectedCost', label: 'Expected cost', color: '#ffb86b' },
      { key: 'fp', label: 'False alarms', color: '#ffffff' },
      { key: 'fn', label: 'Missed fraud', color: '#6dffc0' },
    ],
  },
  speed: {
    label: 'Speed',
    note: 'Lower is better',
    lines: [
      { key: 'runtime_s', label: 'Runtime (s)', color: '#ffb86b' },
      { key: 'p95LatencyMs', label: 'P95 latency (ms)', color: '#ffffff' },
    ],
  },
} as const

type View = keyof typeof VIEWS

const format = (v: number) => String(Number(v.toFixed(v < 2 ? 3 : 1)))

export default function ModelLines({ results }: { results: ModelResult[] }) {
  const [view, setView] = useState<View>('scores')
  const [paused, setPaused] = useState(false)
  const [reached, setReached] = useState<number[]>([])
  const pausedRef = useRef(false)
  const focusRef = useRef<number | null>(null)
  const [trail] = useState(() =>
    makeTrail({ paused: () => pausedRef.current, focus: () => focusRef.current, onStep: setReached }),
  )

  const config = useMemo<ChartConfiguration<'line'>>(() => {
    const lines = VIEWS[view].lines
    const all = lines.flatMap(({ key }) => results.map((r) => r[key] ?? 0))
    const low = Math.min(...all)
    const high = Math.max(...all)
    const pad = (high - low || high || 1) * 0.12
    return {
      type: 'line',
      data: {
        labels: results.map((r) => r.short),
        // the plugin draws the ribbons; these points only serve hover
        datasets: lines.map(({ key, label, color }) => ({
          label,
          data: results.map((r) => r[key] ?? 0),
          borderColor: color,
          backgroundColor: color,
          showLine: false,
          pointRadius: 0,
          pointHitRadius: 16,
        })),
      },
      options: {
        maintainAspectRatio: false,
        animation: false,
        layout: { padding: { top: 20, right: 40 } },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: { backgroundColor: 'rgba(8,4,31,0.94)', padding: 12, cornerRadius: 12, usePointStyle: true },
        },
        scales: {
          x: { offset: true, grid: { color: 'rgba(255,255,255,0.08)' }, ticks: { color: '#ffffff', font: { size: 12, weight: 700 } } },
          y: {
            min: Math.max(0, low - pad),
            max: high + pad,
            grid: { color: 'rgba(255,255,255,0.06)' },
            border: { display: false },
            ticks: { color: '#cfc6f5', maxTicksLimit: 6, includeBounds: false, callback: (v) => format(Number(v)) },
          },
        },
      },
      plugins: [trail],
    }
  }, [results, view, trail])

  return (
    <div className="fs-surface overflow-hidden rounded-xl">
      <div className="relative px-6 py-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-xl font-extrabold text-white">Model Race</h3>
            <p className="mt-1 text-xs text-[#e4dcff]">{VIEWS[view].note} · axis may not start at zero</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(Object.keys(VIEWS) as View[]).map((v) => (
              <button
                key={v}
                type="button"
                aria-pressed={v === view}
                onClick={() => {
                  focusRef.current = null
                  setView(v)
                }}
                className={`px-3.5 py-1.5 text-xs ${v === view ? 'fs-btn' : 'fs-btn-ghost'}`}
              >
                {VIEWS[v].label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => {
                pausedRef.current = !paused
                setPaused(!paused)
              }}
              className="fs-btn-ghost px-3.5 py-1.5 text-xs"
            >
              {paused ? 'Play' : 'Pause'}
            </button>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap gap-2.5">
          {VIEWS[view].lines.map(({ key, label, color }, i) => {
            const current = results[Math.min(reached[i] ?? 0, results.length - 1)]
            return (
            <div
              key={key}
              tabIndex={0}
              onPointerEnter={() => (focusRef.current = i)}
              onPointerLeave={() => (focusRef.current = null)}
              onFocus={() => (focusRef.current = i)}
              onBlur={() => (focusRef.current = null)}
              className="min-w-[132px] rounded-2xl border border-white/15 bg-white/5 px-3.5 py-2"
            >
              <p className="text-[11px] font-semibold" style={{ color }}>
                {label}
              </p>
              <p className="font-display text-xl font-extrabold text-white">{format(current[key] ?? 0)}</p>
              <p className="text-[11px] text-[#e4dcff]">{current.short}</p>
            </div>
            )
          })}
        </div>

        <div className="mt-6">
          <ChartView config={config} height={420} label={`Animated line graph of ${VIEWS[view].label} for all models`} />
        </div>
      </div>
    </div>
  )
}
