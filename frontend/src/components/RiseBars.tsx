import { useEffect, useRef, useState } from 'react'
import type { ModelResult } from '../data/results'

const METRICS = {
  f1: 'F1',
  precision: 'Precision',
  recall: 'Recall',
  prAuc: 'PR-AUC',
  rocAuc: 'ROC-AUC',
  costPer100: 'Cost/100',
} as const

// one colour per view, so a switch is easy to notice
const COLORS = {
  f1: '#ff7a85',
  precision: '#6dffc0',
  recall: '#ffd15c',
  prAuc: '#b7a2ff',
  rocAuc: '#6fd3ff',
  costPer100: '#ff9ad5',
} as const

export type BarMetric = keyof typeof METRICS

interface Props {
  results: ModelResult[]
  testSamples: number
  initial: BarMetric
}

export default function RiseBars({ results, testSamples, initial }: Props) {
  const [metric, setMetric] = useState<BarMetric>(initial)
  const [shown, setShown] = useState<BarMetric>(initial)
  const [slim, setSlim] = useState(false)
  const [seen, setSeen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)

  // start rising only once the chart is on screen
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const io = new IntersectionObserver(([e]) => e.isIntersecting && setSeen(true), { threshold: 0.35 })
    io.observe(el)
    return () => io.disconnect()
  }, [])

  useEffect(() => setMetric(initial), [initial])

  // squeeze the bars, swap the values while they are thin, then widen again
  useEffect(() => {
    if (metric === shown) {
      const t = setTimeout(() => setSlim(false), 550)
      return () => clearTimeout(t)
    }
    setSlim(true)
    const t = setTimeout(() => setShown(metric), 320)
    return () => clearTimeout(t)
  }, [metric, shown])

  const cost = shown === 'costPer100'
  const values = results.map((r) =>
    shown === 'costPer100' ? (100 * r.expectedCost) / Math.max(1, testSamples) : r[shown],
  )
  const top = cost ? Math.max(1, Math.ceil(Math.max(...values) * 1.15)) : 1
  const best = cost ? Math.min(...values) : Math.max(...values)
  const show = (v: number) => v.toFixed(cost ? 2 : 3)

  return (
    <div ref={ref}>
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="font-display text-xl font-extrabold text-white">{METRICS[metric]} by model</h2>
          <p className="mt-1 text-xs text-[#e4dcff]">
            {cost ? 'Lower is better' : 'Higher is better'}. The white tag marks the best.
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {(Object.keys(METRICS) as BarMetric[]).map((m) => (
            <button
              key={m}
              type="button"
              aria-pressed={m === metric}
              onClick={() => setMetric(m)}
              className={`px-3 py-1 text-xs ${m === metric ? 'fs-btn' : 'fs-btn-ghost'}`}
            >
              {METRICS[m]}
            </button>
          ))}
        </div>
      </div>

      <div
        className={`rise ${seen ? 'rise-on' : ''} ${slim ? 'rise-slim' : ''}`}
        style={{ '--c': COLORS[shown] } as React.CSSProperties}
      >
        <div className="rise-axis" aria-hidden="true">
          {[1, 0.75, 0.5, 0.25, 0].map((f) => (
            <span key={f} style={{ bottom: `${f * 100}%` }}>
              {Number((f * top).toFixed(2))}
            </span>
          ))}
        </div>
        <ul className="rise-plot">
          {results.map((r, i) => (
            <li key={r.short} style={{ '--i': i, '--h': `${(values[i] / top) * 100}%` } as React.CSSProperties}>
              <div className="rise-bar" />
              <span className={values[i] === best ? 'rise-value rise-tag' : 'rise-value'}>{show(values[i])}</span>
              <span className="rise-name">{r.short.replace('+', '+\u200b')}</span>
              <span className="sr-only">{values[i] === best ? ', best' : ''}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}
