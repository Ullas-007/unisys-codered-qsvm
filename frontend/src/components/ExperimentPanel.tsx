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

export interface ExperimentState {
  isCustomRun: boolean
  datasetSummary: DatasetSummary
  guardrail: GuardrailSummary
  reductionDetail: ReductionDetail
  results: ModelResult[]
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

export default function ExperimentPanel({ experiment, onExperimentComplete, onReset }: Props) {
  const [open, setOpen] = useState(true)
  const [source, setSource] = useState<'default' | 'synthetic' | 'custom'>('default')
  const [testRatioPct, setTestRatioPct] = useState(20)
  const [trainSamples, setTrainSamples] = useState(350)
  const [testSamples, setTestSamples] = useState(150)
  const [reduction, setReduction] = useState<'pca' | 'mutual_info'>('pca')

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
      const testRatio = Number((testRatioPct / 100).toFixed(2))
      let res: Response
      if (source === 'custom' && csvFile) {
        const params = new URLSearchParams({
          filename: csvFilename,
          target_col: targetCol,
          test_ratio: String(testRatio),
          train_samples: String(trainSamples),
          test_samples: String(testSamples),
          reduction,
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
          reduction,
        }
        res = await fetch('/api/experiment', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        })
      }
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(typeof err.detail === 'string' ? err.detail : JSON.stringify(err))
      }
      const data = await res.json()
      onExperimentComplete({
        isCustomRun: true,
        datasetSummary: data.dataset_summary,
        guardrail: data.guardrail,
        reductionDetail: data.reduction_detail,
        results: data.results,
      })
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setRunning(false)
    }
  }

  return (
    <section className="rounded-xl border border-[#e4e4e7] bg-white">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <SlidersHorizontal size={15} className="text-[#52525b]" />
          <h2 className="text-[13px] font-semibold text-[#09090b]">
            Dataset &amp; Train/Test Split
          </h2>
          {experiment.isCustomRun && (
            <span className="rounded-full bg-[#eef2ff] px-2 py-0.5 text-[11px] font-medium text-[#4f46e5]">
              Live run · {experiment.datasetSummary.train_samples}/{experiment.datasetSummary.test_samples}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {experiment.isCustomRun && (
            <button
              onClick={onReset}
              className="flex items-center gap-1 rounded-md px-2.5 py-1 text-xs text-[#71717a] transition-colors hover:bg-[#f4f4f5] hover:text-[#09090b] cursor-pointer"
            >
              <RotateCcw size={12} />
              Reset baseline
            </button>
          )}
          <button
            onClick={() => setOpen((v) => !v)}
            className="rounded-md border border-[#e4e4e7] px-2.5 py-1 text-xs font-medium text-[#52525b] transition-colors hover:bg-[#fafafa] hover:text-[#09090b] cursor-pointer"
          >
            {open ? 'Hide' : 'Configure'}
          </button>
        </div>
      </div>

      {open && (
        <div className="space-y-4 border-t border-[#e4e4e7] px-5 py-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            {/* Dataset Source Switcher */}
            <div className="space-y-1.5">
              <p className="text-[11px] font-medium uppercase tracking-[0.06em] text-[#71717a]">
                Dataset Source
              </p>
              <div className="flex rounded-lg bg-[#f4f4f5] p-[3px]">
                {(
                  [
                    ['default', 'Default CSV'],
                    ['synthetic', 'Synthetic (25k)'],
                    ['custom', 'Upload CSV'],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    onClick={() => {
                      setSource(id)
                      setError(null)
                    }}
                    className={`rounded-md px-3 py-1.5 text-xs transition-all cursor-pointer ${
                      source === id
                        ? 'bg-white font-medium text-[#09090b] shadow-[0_1px_2px_rgba(0,0,0,0.06)]'
                        : 'text-[#71717a] hover:text-[#09090b]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Quick Split Presets */}
            <div className="space-y-1.5">
              <p className="text-[11px] font-medium uppercase tracking-[0.06em] text-[#71717a]">
                Quick Split Presets
              </p>
              <div className="flex flex-wrap gap-1.5">
                {SPLIT_PRESETS.map((p) => {
                  const active = trainSamples === p.train && testSamples === p.test
                  return (
                    <button
                      key={p.label}
                      onClick={() => {
                        setTrainSamples(p.train)
                        setTestSamples(p.test)
                      }}
                      className={`rounded-md border px-2.5 py-1 text-xs transition-colors cursor-pointer ${
                        active
                          ? 'border-[#18181b] bg-[#18181b] font-medium text-white'
                          : 'border-[#e4e4e7] bg-white text-[#52525b] hover:bg-[#fafafa] hover:text-[#09090b]'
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
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-dashed border-[#d4d4d8] bg-[#fafafa] px-4 py-3">
              <label className="flex cursor-pointer items-center gap-3 text-xs text-[#52525b]">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#e4e4e7] bg-white text-[#09090b]">
                  <Upload size={14} />
                </span>
                <div>
                  <p className="font-medium text-[#09090b]">
                    {csvFilename ? csvFilename : 'Choose a .csv dataset file'}
                  </p>
                  <p className="text-[11px] text-[#71717a]">
                    {csvPreview
                      ? `${formatFileSize(csvPreview.sizeBytes)} · ${csvPreview.cols.length} columns`
                      : 'No file size limit · Requires ≥ 4 numeric columns + binary {0, 1} target'}
                  </p>
                </div>
                <input type="file" accept=".csv,text/csv" onChange={handleFileChange} className="hidden" />
              </label>

              <label className="flex items-center gap-2 text-xs text-[#52525b]">
                <span>Target column</span>
                {csvPreview && csvPreview.cols.length > 0 ? (
                  <select
                    value={targetCol}
                    onChange={(e) => setTargetCol(e.target.value)}
                    className="rounded-md border border-[#e4e4e7] bg-white px-2.5 py-1.5 text-xs font-medium text-[#09090b] focus:border-[#18181b] focus:outline-none"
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
                    className="w-28 rounded-md border border-[#e4e4e7] bg-white px-2.5 py-1.5 text-xs text-[#09090b] focus:border-[#18181b] focus:outline-none"
                  />
                )}
              </label>
            </div>
          )}

          {/* Configurable Split Parameters */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <label className="block space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-[#71717a]">Holdout Split (Train / Test)</span>
                <span className="font-medium text-[#09090b]">
                  {100 - testRatioPct}% / {testRatioPct}%
                </span>
              </div>
              <input
                type="range"
                min={10}
                max={40}
                step={5}
                value={testRatioPct}
                onChange={(e) => setTestRatioPct(Number(e.target.value))}
                className="w-full accent-[#18181b]"
              />
            </label>

            <label className="block space-y-1">
              <span className="text-xs text-[#71717a]">Train Samples (20–2,000)</span>
              <input
                type="number"
                min={20}
                max={2000}
                step={10}
                value={trainSamples}
                onChange={(e) => setTrainSamples(Math.max(20, Math.min(2000, Number(e.target.value) || 20)))}
                className="w-full rounded-lg border border-[#e4e4e7] bg-[#fafafa] px-3 py-1.5 text-xs text-[#09090b] focus:border-[#18181b] focus:bg-white focus:outline-none"
              />
            </label>

            <label className="block space-y-1">
              <span className="text-xs text-[#71717a]">Test Samples (10–5,000)</span>
              <input
                type="number"
                min={10}
                max={5000}
                step={10}
                value={testSamples}
                onChange={(e) => setTestSamples(Math.max(10, Math.min(5000, Number(e.target.value) || 10)))}
                className="w-full rounded-lg border border-[#e4e4e7] bg-[#fafafa] px-3 py-1.5 text-xs text-[#09090b] focus:border-[#18181b] focus:bg-white focus:outline-none"
              />
            </label>

            <div className="flex items-end justify-between gap-2">
              <div className="space-y-1">
                <span className="block text-xs text-[#71717a]">4D Reducer</span>
                <div className="flex rounded-lg bg-[#f4f4f5] p-[2px]">
                  <button
                    onClick={() => setReduction('pca')}
                    className={`rounded-md px-2.5 py-1 text-xs cursor-pointer ${
                      reduction === 'pca'
                        ? 'bg-white font-medium text-[#09090b] shadow-[0_1px_2px_rgba(0,0,0,0.06)]'
                        : 'text-[#71717a]'
                    }`}
                  >
                    PCA-4
                  </button>
                  <button
                    onClick={() => setReduction('mutual_info')}
                    className={`rounded-md px-2.5 py-1 text-xs cursor-pointer ${
                      reduction === 'mutual_info'
                        ? 'bg-white font-medium text-[#09090b] shadow-[0_1px_2px_rgba(0,0,0,0.06)]'
                        : 'text-[#71717a]'
                    }`}
                  >
                    MI-4
                  </button>
                </div>
              </div>

              <button
                onClick={runExperiment}
                disabled={running}
                className="flex items-center gap-1.5 rounded-lg bg-[#18181b] px-4 py-2 text-xs font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
              >
                {running && <Loader2 size={13} className="animate-spin" />}
                {running ? 'Running…' : 'Run split'}
              </button>
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-[#fecaca] bg-[#fef2f2] px-3.5 py-2.5 text-xs text-[#dc2626]">
              {error}
            </div>
          )}
        </div>
      )}
    </section>
  )
}
