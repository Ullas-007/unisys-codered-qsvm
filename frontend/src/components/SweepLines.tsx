import type { ChartConfiguration } from 'chart.js'
import { useMemo, useRef, useState } from 'react'
import { sweepAData } from '../data/results'
import ChartView from './ChartView'
import { makeSteps } from './stepMotion'

const LINES = [
  { key: 'LR', color: '#ffb86b' },
  { key: 'RF', color: '#c4b5fd' },
  { key: 'QSVM', color: '#ff9cc4' },
  { key: 'Two-Stage Tuned', color: '#6dffc0' },
]
const SIZES = [...new Set(sweepAData.map((d) => d.trainSamples))]

type Metric = 'f1' | 'prAuc' | 'rocAuc' | 'costPer100'

export default function SweepLines({ metric, label }: { metric: Metric; label: string }) {
  const [reached, setReached] = useState<number[]>([])
  const [paused, setPaused] = useState(false)
  const pausedRef = useRef(false)
  const focusRef = useRef<number | null>(null)
  const [steps] = useState(() =>
    makeSteps({ paused: () => pausedRef.current, focus: () => focusRef.current, onStep: setReached }),
  )

  const values = useMemo(
    () => LINES.map(({ key }) => SIZES.map((s) => sweepAData.find((d) => d.trainSamples === s && d.model === key)?.[metric] ?? 0)),
    [metric],
  )

  const config = useMemo<ChartConfiguration<'line'>>(
    () => ({
      type: 'line',
      data: {
        labels: SIZES,
        datasets: LINES.map(({ key, color }, i) => ({
          label: key,
          data: values[i],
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
        layout: { padding: { top: 18, right: 20 } },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: 'rgba(8,4,31,0.94)',
            padding: 12,
            cornerRadius: 12,
            usePointStyle: true,
            callbacks: { title: (items) => `${items[0]?.label} train samples` },
          },
        },
        scales: {
          x: { offset: true, grid: { color: 'rgba(255,255,255,0.08)' }, ticks: { color: '#e4dcff' } },
          y: {
            beginAtZero: true,
            max: metric === 'costPer100' ? undefined : 1,
            grid: { color: 'rgba(255,255,255,0.08)' },
            border: { display: false },
          },
        },
      },
      plugins: [steps],
    }),
    [values, metric, steps],
  )

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center gap-2.5">
        {LINES.map(({ key, color }, i) => {
          const max = Math.max(...values[i]) || 1
          const spark = values[i].map((v, j) => `${6 + (j * 44) / (SIZES.length - 1)},${28 - (v / max) * 22}`).join(' ')
          const at = reached[i] ?? 0
          return (
            <button
              key={key}
              type="button"
              onPointerEnter={() => (focusRef.current = i)}
              onPointerLeave={() => (focusRef.current = null)}
              onFocus={() => (focusRef.current = i)}
              onBlur={() => (focusRef.current = null)}
              className="flex items-center gap-3 rounded-[22px] bg-white/10 pr-4 text-left"
            >
              <span className="rounded-[22px] px-1 py-1.5" style={{ background: `${color}2e` }}>
                <svg width="56" height="34" viewBox="0 0 56 34" aria-hidden="true">
                  <polyline points={spark} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
                </svg>
              </span>
              <span className="min-w-[92px]">
                <span className="block text-xs font-bold text-white">{key}</span>
                <span className="block text-[11px] text-[#e4dcff]">
                  {Number(values[i][at].toFixed(3))} at {SIZES[at]}
                </span>
              </span>
            </button>
          )
        })}
        <button
          type="button"
          onClick={() => {
            pausedRef.current = !paused
            setPaused(!paused)
          }}
          className="fs-btn-ghost ml-auto px-3.5 py-1.5 text-xs"
        >
          {paused ? 'Play' : 'Pause'}
        </button>
      </div>
      <ChartView config={config} height={340} label={`Animated line chart of ${label} against train samples`} />
    </div>
  )
}
