import { useEffect, useState } from 'react'
import Benchmarks from './components/Benchmarks'
import Dashboard from './components/Dashboard'
import { type ExperimentState } from './components/ExperimentPanel'
import NavBar, { type Tab } from './components/NavBar'
import ScorePanel from './components/ScorePanel'
import { modelResults } from './data/results'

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
    train_samples: 350,
    train_fraud: 21,
    test_samples: 150,
    test_fraud: 9,
    test_ratio: 0.2,
  },
  guardrail: {
    tuned_threshold: 0.151,
    escalation_rate: 0.04,
    escalated_count: 6,
    test_count: 150,
    fallback_count: 0,
    p95_latency_ms: 0.0615,
    low_band: 0.2,
    high_band: 0.8,
    fn_cost: 10.0,
    fp_cost: 1.0,
  },
  reductionDetail: {
    active_mode: 'pca',
    pca: 'PCA(4) var=52.22%',
    mutual_info: 'SelectKBest(k=4): V10,V12,V14,V17',
  },
  results: modelResults,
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

  return (
    <div className="min-h-screen bg-[#fafafa] text-[#09090b]">
      <NavBar active={tab} onChange={setTab} health={health} />
      <main className="mx-auto max-w-[1200px] px-6 py-12">
        {tab === 'overview' && (
          <Dashboard
            experiment={experiment}
            onExperimentComplete={setExperiment}
            onReset={() => setExperiment(DEFAULT_EXPERIMENT)}
          />
        )}
        {tab === 'score' && <ScorePanel />}
        {tab === 'benchmarks' && (
          <Benchmarks
            experiment={experiment}
            onExperimentComplete={setExperiment}
            onReset={() => setExperiment(DEFAULT_EXPERIMENT)}
          />
        )}
      </main>
    </div>
  )
}
