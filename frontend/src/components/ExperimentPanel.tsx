import { Loader2, RotateCcw, SlidersHorizontal, Upload } from 'lucide-react'
import { useState, type ChangeEvent } from 'react'
import type { ModelResult } from '../data/results'

export interface DatasetSummary {
  source: string
  total_rows: number
  n_features: number
  total_fraud: number
  fraud_pct: number
  train_pool: number
  test_pool: number
  train_samples: number
  train_fraud: number
  test_samples: number
  test_fraud: number
  test_ratio: number
}

export interface GuardrailSummary {
  tuned_threshold: number
  escalation_rate: number
  escalated_count: number
  test_count: number
  fallback_count: number
  p95_latency_ms: number
  low_band: number
  high_band: number
  fn_cost: number
  fp_cost: number
}

export interface ReductionDetail {
  active_mode: 'pca' | 'mutual_info'
  pca: string
  mutual_info: string
}

export interface TierSummary {
  tier_low: number
  tier_high: number
  approve_count: number
  review_count: number
  block_count: number
  total_count: number
}

export interface ExperimentState {
  isCustomRun: boolean
  datasetSummary: DatasetSummary
  guardrail: GuardrailSummary
  tierSummary: TierSummary
  reductionDetail: ReductionDetail
  results: ModelResult[]
  hqnnResults: ModelResult[]
}

interface Props {
  experiment: ExperimentState
  onExperimentComplete: (next: ExperimentState) => void
  onReset: () => void
}

const SPLIT_PRESETS = [
  { label: '100 / 50', train: 100, test: 50 },
  { label: '350 / 150', train: 350, test: 150 },
  { label: '600 / 250', train: 600, test: 250 },
  { label: '1000 / 500', train: 1000, test: 500 },
  { label: '3000 / 750', train: 3000, test: 750 },
]

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`
}

function parseCsvHeader(line: string): string[] {
  const cols: string[] = []
  let current = ''
  let inQuotes = false
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i]
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"'
        i += 1
      } else {
        inQuotes = !inQuotes
      }
    } else if (ch === ',' && !inQuotes) {
      cols.push(current.trim())
      current = ''
    } else {
      current += ch
    }
  }
  cols.push(current.trim())
  return cols.filter(Boolean)
}

function clampInt(raw: string, min: number, max: number, fallback: number): number {
  const parsed = Number.parseInt(raw, 10)
  if (Number.isNaN(parsed)) return fallback
  return Math.max(min, Math.min(max, parsed))
}

export default function ExperimentPanel({ experiment, onExperimentComplete, onReset }: Props) {
  const [open, setOpen] = useState(true)
  const [source, setSource] = useState<'default' | 'custom'>('default')
  const [trainSamplesInput, setTrainSamplesInput] = useState('3000')
  const [testSamplesInput, setTestSamplesInput] = useState('750')

  const [csvFile, setCsvFile] = useState<File | null>(null)
  const [csvFilename, setCsvFilename] = useState<string>('')
  const [csvPreview, setCsvPreview] = useState<{ sizeBytes: number; cols: string[] } | null>(null)
  const [targetCol, setTargetCol] = useState('Class')

  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    setError(null)
    // Read only the header slice so arbitrarily large CSV files load instantaneously.
    const headText = await file.slice(0, 64 * 1024).text()
    const firstLine = headText.replace(/^\uFEFF/, '').split(/\r?\n/, 1)[0] ?? ''
    const header = parseCsvHeader(firstLine)
    setCsvFile(file)
    setCsvFilename(file.name)
    setCsvPreview({ sizeBytes: file.size, cols: header })
    if (header.includes('Class')) {
      setTargetCol('Class')
    } else if (header.length > 0) {
      setTargetCol(header[header.length - 1])
    }
  }

  const runExperiment = async () => {
    setError(null)
    if (source === 'custom' && !csvFile) {
      setError('Select a CSV file before running a custom dataset experiment.')
      return
    }
    setRunning(true)
    try {
      const testRatio = 0.2
      const trainSamples = clampInt(trainSamplesInput, 20, 3000, 3000)
      const testSamples = clampInt(testSamplesInput, 10, 5000, 750)
      setTrainSamplesInput(String(trainSamples))
      setTestSamplesInput(String(testSamples))
      let res: Response
      if (source === 'custom' && csvFile) {
        const params = new URLSearchParams({
          filename: csvFilename,
          target_col: targetCol,
          test_ratio: String(testRatio),
          train_samples: String(trainSamples),
          test_samples: String(testSamples),
          reduction: 'pca',
        })
        res = await fetch(`/api/experiment/upload?${params.toString()}`, {
          method: 'POST',
          headers: { 'Content-Type': 'text/csv' },
          body: csvFile,
        })
      } else {
        const payload = {
          dataset_source: source,
          target_col: 'Class',
          test_ratio: testRatio,
          train_samples: trainSamples,
          test_samples: testSamples,
          reduction: 'pca',
        }
        res = await fetch('/api/experiment', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        })
      }
      if (!res.ok) {
        const err = await res.json().catch(() => null)
        if (res.status === 404) {
          throw new Error(
            'Live runs require the Python backend API (/api/experiment), which is not hosted on static deployments like Netlify. Run serve_api.py locally to execute custom splits.'
          )
        }
        if (res.status === 503 || (err && err.status === 'offline')) {
          throw new Error(
            'Backend API is offline. Start it with: .\\.venv\\Scripts\\python.exe serve_api.py --host 127.0.0.1 --port 8000'
          )
        }
        const detail =
          err && typeof err.detail === 'string'
            ? err.detail
            : err
              ? JSON.stringify(err)
              : res.statusText || `Request failed with HTTP ${res.status}`
        throw new Error(detail)
      }
      const contentType = res.headers.get('content-type') ?? ''
      if (!contentType.includes('application/json')) {
        throw new Error(
          'Live runs require the Python backend API (/api/experiment), which is not reachable from this deployment. Run serve_api.py locally to execute custom splits.'
        )
      }
      const data = await res.json()
      onExperimentComplete({
        isCustomRun: true,
        datasetSummary: data.dataset_summary,
        guardrail: data.guardrail,
        tierSummary: data.tier_summary ?? experiment.tierSummary,
        reductionDetail: data.reduction_detail,
        results: data.results,
        hqnnResults: data.hqnn_results ?? experiment.hqnnResults,
      })
    } catch (e: unknown) {
      setError(e instanceof TypeError ? 'Live runs need the Python backend, which this page cannot reach. Run the project locally to use it.' : e instanceof Error ? e.message : String(e))
    } finally {
      setRunning(false)
    }
  }

  return (
    <section className="fs-surface rounded-xl">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <SlidersHorizontal size={15} className="text-[#cfc6f5]" />
          <h2 className="text-[13px] font-semibold text-white">
            Dataset &amp; Train/Test Split
          </h2>
          {experiment.isCustomRun && (
            <span className="rounded-full bg-[#7b5cff]/25 px-2.5 py-0.5 text-[11px] font-medium text-[#c4b5fd]">
              Live run · {experiment.datasetSummary.train_samples}/{experiment.datasetSummary.test_samples}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {experiment.isCustomRun && (
            <button
              onClick={onReset}
              className="fs-btn-ghost gap-1 px-3 py-1 text-xs"
            >
              <RotateCcw size={12} />
              Reset baseline
            </button>
          )}
          <button
            onClick={() => setOpen((v) => !v)}
            className="fs-btn-ghost px-3 py-1 text-xs"
          >
            {open ? 'Hide' : 'Configure'}
          </button>
        </div>
      </div>

      {open && (
        <div className="space-y-4 border-t border-white/15 px-5 py-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            {/* Dataset Source Switcher */}
            <div className="space-y-1.5">
              <p className="text-[11px] font-medium uppercase tracking-[0.06em] text-[#cfc6f5]">
                Dataset Source
              </p>
              <div className="flex rounded-full border border-white/15 bg-white/8 p-[3px]">
                {(
                  [
                    ['default', 'Default CSV'],
                    ['custom', 'Upload CSV'],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    onClick={() => {
                      setSource(id)
                      setError(null)
                    }}
                    className={`rounded-full px-3 py-1.5 text-xs transition-all cursor-pointer ${
                      source === id
                        ? 'bg-white font-bold text-[#1a0b4d] shadow-sm'
                        : 'font-semibold text-[#e4dcff] hover:text-[#ffb86b]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Quick Split Presets */}
            <div className="space-y-1.5">
              <p className="text-[11px] font-medium uppercase tracking-[0.06em] text-[#cfc6f5]">
                Quick Split Presets
              </p>
              <div className="flex flex-wrap gap-1.5">
                {SPLIT_PRESETS.map((p) => {
                  const active =
                    Number(trainSamplesInput) === p.train && Number(testSamplesInput) === p.test
                  return (
                    <button
                      key={p.label}
                      onClick={() => {
                        setTrainSamplesInput(String(p.train))
                        setTestSamplesInput(String(p.test))
                      }}
                      className={`px-3 py-1 text-xs transition-colors cursor-pointer ${
                        active
                          ? 'fs-btn'
                          : 'fs-btn-ghost'
                      }`}
                    >
                      {p.label}
                    </button>
                  )
                })}
              </div>
            </div>
          </div>

          {/* Custom CSV Upload Dropzone */}
          {source === 'custom' && (
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-dashed border-white/30 bg-white/5 px-4 py-3">
              <label className="flex cursor-pointer items-center gap-3 text-xs text-[#e4dcff]">
                <span className="flex h-8 w-8 items-center justify-center rounded-full border border-white/25 bg-white/10 text-white">
                  <Upload size={14} />
                </span>
                <div>
                  <p className="font-medium text-white">
                    {csvFilename ? csvFilename : 'Choose a .csv dataset file'}
                  </p>
                  <p className="text-[11px] text-[#cfc6f5]">
                    {csvPreview
                      ? `${formatFileSize(csvPreview.sizeBytes)} · ${csvPreview.cols.length} columns`
                      : 'No file size limit · Requires ≥ 4 numeric columns + binary {0, 1} target'}
                  </p>
                </div>
                <input type="file" accept=".csv,text/csv" onChange={handleFileChange} className="hidden" />
              </label>

              <label className="flex items-center gap-2 text-xs text-[#e4dcff]">
                <span>Target column</span>
                {csvPreview && csvPreview.cols.length > 0 ? (
                  <select
                    value={targetCol}
                    onChange={(e) => setTargetCol(e.target.value)}
                    className="rounded-lg border border-white/25 bg-[#08041f]/80 px-2.5 py-1.5 text-xs font-medium text-white focus:border-[#ffb86b] focus:outline-none"
                  >
                    {csvPreview.cols.map((col) => (
                      <option key={col} value={col}>
                        {col}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={targetCol}
                    onChange={(e) => setTargetCol(e.target.value)}
                    className="w-28 rounded-lg border border-white/25 bg-[#08041f]/80 px-2.5 py-1.5 text-xs text-white focus:border-[#ffb86b] focus:outline-none"
                  />
                )}
              </label>
            </div>
          )}

          {/* Configurable Split Parameters */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="space-y-1">
              <span className="block text-xs text-[#cfc6f5]">Holdout Split</span>
              <div className="rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-white">
                Default 80% / 20% <span className="font-normal text-[#cfc6f5]">(Stratified Train / Test)</span>
              </div>
            </div>

            <label className="block space-y-1">
              <span className="text-xs text-[#cfc6f5]">Train Samples (20–3,000)</span>
              <input
                type="number"
                min={20}
                max={3000}
                step={10}
                value={trainSamplesInput}
                onChange={(e) => setTrainSamplesInput(e.target.value)}
                onBlur={() =>
                  setTrainSamplesInput(String(clampInt(trainSamplesInput, 20, 3000, 3000)))
                }
                className="w-full rounded-lg border border-white/25 bg-[#08041f]/80 px-3 py-1.5 text-xs text-white focus:border-[#ffb86b] focus:outline-none"
              />
            </label>

            <label className="block space-y-1">
              <span className="text-xs text-[#cfc6f5]">Test Samples (10–5,000)</span>
              <input
                type="number"
                min={10}
                max={5000}
                step={10}
                value={testSamplesInput}
                onChange={(e) => setTestSamplesInput(e.target.value)}
                onBlur={() =>
                  setTestSamplesInput(String(clampInt(testSamplesInput, 10, 5000, 750)))
                }
                className="w-full rounded-lg border border-white/25 bg-[#08041f]/80 px-3 py-1.5 text-xs text-white focus:border-[#ffb86b] focus:outline-none"
              />
            </label>

            <div className="flex items-end justify-end">
              <button
                onClick={runExperiment}
                disabled={running}
                className="fs-btn fs-btn-cta"
              >
                {running && <Loader2 size={13} className="animate-spin" />}
                {running ? 'Running…' : 'Run split'}
              </button>
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-[#ff8095]/40 bg-[#e0143c]/15 px-3.5 py-2.5 text-xs text-[#ffb3c1]">
              {error}
            </div>
          )}
        </div>
      )}
    </section>
  )
}
