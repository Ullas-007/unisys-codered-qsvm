import { lazy, Suspense, useEffect, useState } from 'react'
import BackgroundBoundary from './components/BackgroundBoundary'
import Benchmarks from './components/Benchmarks'
import Dashboard from './components/Dashboard'
import { type ExperimentState } from './components/ExperimentPanel'
import NavBar, { type Tab } from './components/NavBar'
import { hqnnModelResults, modelResults } from './data/results'

const ShaderBackground = lazy(() => import('./components/ShaderBackground'))

export interface HealthState {
  online: boolean
  checking: boolean
  threshold?: number
  reduction?: string
}

const DEFAULT_EXPERIMENT: ExperimentState = {
  isCustomRun: false,
  datasetSummary: {
    source: 'data/creditcard.csv',
    total_rows: 284807,
    n_features: 30,
    total_fraud: 492,
    fraud_pct: 0.173,
    train_pool: 227845,
    test_pool: 56962,
    train_samples: 3000,
    train_fraud: 180,
    test_samples: 750,
    test_fraud: 45,
    test_ratio: 0.2,
  },
  guardrail: {
    tuned_threshold: 0.073,
    escalation_rate: 0.04,
    escalated_count: 6,
    test_count: 750,
    fallback_count: 0,
    p95_latency_ms: 15.621,
    low_band: 0.2,
    high_band: 0.8,
    fn_cost: 10.0,
    fp_cost: 1.0,
  },
  tierSummary: {
    tier_low: 0.073,
    tier_high: 0.8,
    approve_count: 138,
    review_count: 4,
    block_count: 8,
    total_count: 150,
  },
  reductionDetail: {
    active_mode: 'pca',
    pca: 'PCA(4) var=52.22%',
    mutual_info: 'SelectKBest(k=4): V10,V12,V14,V17',
  },
  results: modelResults,
  hqnnResults: hqnnModelResults,
}

export default function App() {
  const [tab, setTab] = useState<Tab>('overview')
  const [health, setHealth] = useState<HealthState>({ online: false, checking: true })
  const [experiment, setExperiment] = useState<ExperimentState>(DEFAULT_EXPERIMENT)

  useEffect(() => {
    let active = true
    const poll = async () => {
      try {
        const res = await fetch('/api/health')
        if (!res.ok) throw new Error('offline')
        const data = await res.json()
        if (active) {
          setHealth({
            online: true,
            checking: false,
            threshold: data.tuned_threshold,
            reduction: data.reduction,
          })
        }
      } catch {
        if (active) {
          setHealth({ online: false, checking: false })
        }
      }
    }
    void poll()
    const timer = setInterval(() => void poll(), 15_000)
    return () => {
      active = false
      clearInterval(timer)
    }
  }, [])

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const onMove = (e: PointerEvent) => {
      const s = document.documentElement.style
      s.setProperty('--mx', `${e.clientX}px`)
      s.setProperty('--my', `${e.clientY}px`)
    }
    window.addEventListener('pointermove', onMove)
    return () => window.removeEventListener('pointermove', onMove)
  }, [])

  return (
    <div className="relative min-h-screen text-white">
      <BackgroundBoundary>
        <Suspense fallback={null}>
          <ShaderBackground tab={tab} />
        </Suspense>
      </BackgroundBoundary>
      <div className="fs-glow" aria-hidden="true" />
      <NavBar active={tab} onChange={setTab} health={health} />
      <main className="relative z-10 mx-auto max-w-[1440px] px-6 py-12">
        <div key={tab} className="fs-enter">
        {tab === 'overview' && (
          <Dashboard
            experiment={experiment}
            onExperimentComplete={setExperiment}
            onReset={() => setExperiment(DEFAULT_EXPERIMENT)}
          />
        )}
        {tab === 'benchmarks' && (
          <Benchmarks
            experiment={experiment}
            onExperimentComplete={setExperiment}
            onReset={() => setExperiment(DEFAULT_EXPERIMENT)}
          />
        )}
        </div>
      </main>
    </div>
  )
}
