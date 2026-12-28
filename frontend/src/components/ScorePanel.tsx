import { Loader2 } from 'lucide-react'
import { useState } from 'react'

const FEATURE_NAMES = ['Time', ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`), 'Amount']

const DEFAULT_FRAUD_TX = [
  406.0, -2.3122, 1.952, -1.6099, 3.9979, -0.5222, -1.4265, -2.5374, 1.3917,
  -2.7701, -2.7723, 3.202, -2.8999, -0.5952, -4.2893, 0.3897, -1.1407,
  -2.8301, -0.0168, 0.4169, 0.1269, 0.5172, -0.035, -0.4652, 0.3202, 0.0445,
  0.1778, 0.2611, -0.1433, 149.62,
]

const DEFAULT_NORMAL_TX = Array(30).fill(0)

interface ScoreResult {
  prediction: number
  fraud_prob: number
  stage_used: string
  fallback_used: boolean
  latency_ms: number
  reason_codes: string[]
}

function ProbGauge({ prob }: { prob: number }) {
  const clamped = Math.max(0, Math.min(1, prob))
  const r = 48
  const circumference = 2 * Math.PI * r
  const dash = circumference * clamped
  const color = clamped >= 0.5 ? '#dc2626' : clamped >= 0.151 ? '#d97706' : '#059669'

  return (
    <svg width="112" height="112" viewBox="0 0 112 112" className="shrink-0">
      <circle cx="56" cy="56" r={r} fill="none" stroke="#e4e4e7" strokeWidth="8" />
      <circle
        cx="56"
        cy="56"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="8"
        strokeDasharray={`${dash} ${circumference}`}
        strokeLinecap="round"
        transform="rotate(-90 56 56)"
        style={{ transition: 'stroke-dasharray 0.45s ease' }}
      />
    </svg>
  )
}

export default function ScorePanel({ onScored }: { onScored?: () => void }) {
  const [mode, setMode] = useState<'vector' | 'dict'>('vector')
  const [features, setFeatures] = useState<number[]>([...DEFAULT_FRAUD_TX])
  const [dictInput, setDictInput] = useState(
    '{\n  "Time": 406.0,\n  "V14": -4.2893,\n  "V17": -2.8301,\n  "Amount": 149.62\n}'
  )
  const [shadowMode, setShadowMode] = useState(false)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<ScoreResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  const loadPreset = (preset: 'fraud' | 'normal') => {
    setFeatures(preset === 'fraud' ? [...DEFAULT_FRAUD_TX] : [...DEFAULT_NORMAL_TX])
    setMode('vector')
    setResult(null)
    setError(null)
  }

  const submit = async () => {
    setLoading(true)
    setResult(null)
    setError(null)
    try {
      const body =
        mode === 'vector'
          ? { features, shadow_mode: shadowMode }
          : { features: JSON.parse(dictInput), shadow_mode: shadowMode }

      const res = await fetch('/api/score', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(typeof err.detail === 'string' ? err.detail : JSON.stringify(err, null, 2))
      }
      const data: ScoreResult = await res.json()
      setResult(data)
      onScored?.()
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-7">
      <section className="space-y-1.5">
        <h1 className="text-[28px] font-semibold leading-tight tracking-[-0.02em] text-[#09090b]">
          Score Transaction
        </h1>
        <p className="text-sm text-[#71717a]">
          Submit a 30-feature transaction vector or partial JSON object to{' '}
          <code className="rounded bg-[#f4f4f5] px-1.5 py-0.5 text-xs text-[#52525b]">
            POST /score
          </code>
          .
        </p>
      </section>

      <div className="grid items-start gap-6 lg:grid-cols-[1fr_400px]">
        {/* Left Input Card */}
        <section className="space-y-5 rounded-xl border border-[#e4e4e7] bg-white p-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex rounded-lg bg-[#f4f4f5] p-[3px]">
              <button
                onClick={() => setMode('vector')}
                className={`rounded-md px-3 py-1.5 text-xs transition-all cursor-pointer ${
                  mode === 'vector'
                    ? 'bg-white font-medium text-[#09090b] shadow-[0_1px_2px_rgba(0,0,0,0.06)]'
                    : 'text-[#71717a] hover:text-[#09090b]'
                }`}
              >
                30-Feature Vector
              </button>
              <button
                onClick={() => setMode('dict')}
                className={`rounded-md px-3 py-1.5 text-xs transition-all cursor-pointer ${
                  mode === 'dict'
                    ? 'bg-white font-medium text-[#09090b] shadow-[0_1px_2px_rgba(0,0,0,0.06)]'
                    : 'text-[#71717a] hover:text-[#09090b]'
                }`}
              >
                JSON Dict
              </button>
            </div>

            <div className="flex gap-2">
              <button
                onClick={() => loadPreset('fraud')}
                className="rounded-lg border border-[#e4e4e7] bg-white px-3 py-1.5 text-xs font-medium text-[#52525b] transition-colors hover:bg-[#fafafa] hover:text-[#09090b] cursor-pointer"
              >
                Fraud preset
              </button>
              <button
                onClick={() => loadPreset('normal')}
                className="rounded-lg border border-[#e4e4e7] bg-white px-3 py-1.5 text-xs font-medium text-[#52525b] transition-colors hover:bg-[#fafafa] hover:text-[#09090b] cursor-pointer"
              >
                Normal preset
              </button>
            </div>
          </div>

          {mode === 'vector' ? (
            <div className="grid max-h-[300px] grid-cols-3 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-5">
              {FEATURE_NAMES.map((name, i) => (
                <label key={name} className="block space-y-1">
                  <span className="text-[11px] font-medium text-[#71717a]">{name}</span>
                  <input
                    type="number"
                    step="any"
                    value={features[i]}
                    onChange={(e) => {
                      const next = [...features]
                      next[i] = parseFloat(e.target.value) || 0
                      setFeatures(next)
                    }}
                    className="w-full rounded-[7px] border border-[#e4e4e7] bg-[#fafafa] px-2.5 py-2 text-xs text-[#09090b] transition-colors focus:border-[#18181b] focus:bg-white focus:outline-none"
                  />
                </label>
              ))}
            </div>
          ) : (
            <label className="block space-y-1.5">
              <span className="text-xs text-[#71717a]">
                Any subset of <span className="font-medium text-[#52525b]">Time, V1–V28, Amount</span>
              </span>
              <textarea
                rows={9}
                value={dictInput}
                onChange={(e) => setDictInput(e.target.value)}
                className="w-full resize-y rounded-lg border border-[#e4e4e7] bg-[#fafafa] px-3 py-2.5 font-mono text-xs text-[#09090b] focus:border-[#18181b] focus:bg-white focus:outline-none"
              />
            </label>
          )}

          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[#f4f4f5] pt-4">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-[#71717a]">
              <input
                type="checkbox"
                checked={shadowMode}
                onChange={(e) => setShadowMode(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-[#d4d4d8] accent-[#18181b]"
              />
              Shadow audit logging (shadow_audit.jsonl)
            </label>

            <button
              onClick={submit}
              disabled={loading}
              className="flex items-center gap-2 rounded-lg bg-[#18181b] px-[18px] py-2.5 text-[13px] font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
            >
              {loading && <Loader2 size={14} className="animate-spin" />}
              {loading ? 'Scoring…' : 'Score transaction'}
            </button>
          </div>
        </section>

        {/* Right Result Card */}
        <section className="space-y-5 rounded-xl border border-[#e4e4e7] bg-white p-6">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[13px] font-semibold text-[#09090b]">Scoring Result</h2>
            {result && (
              <span
                className={`flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                  result.prediction === 1
                    ? 'bg-[#fef2f2] text-[#dc2626]'
                    : 'bg-[#ecfdf5] text-[#059669]'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    result.prediction === 1 ? 'bg-[#dc2626]' : 'bg-[#059669]'
                  }`}
                />
                {result.prediction === 1 ? 'FRAUD DETECTED' : 'LEGITIMATE'}
              </span>
            )}
          </div>

          {!result && !error && (
            <div className="rounded-lg border border-dashed border-[#e4e4e7] bg-[#fafafa] px-4 py-10 text-center">
              <p className="text-xs text-[#71717a]">
                Run a transaction to inspect probability, stage routing, and dispute reason codes.
              </p>
            </div>
          )}

          {error && (
            <div className="space-y-2 rounded-lg border border-[#fecaca] bg-[#fef2f2] p-4">
              <p className="text-xs font-semibold text-[#dc2626]">Request failed</p>
              <pre className="whitespace-pre-wrap break-words text-[11px] text-[#991b1b]">
                {error}
              </pre>
              <p className="pt-1 text-[11px] text-[#71717a]">
                Start the server with{' '}
                <code className="rounded bg-white px-1 py-0.5 text-[#52525b]">
                  python serve_api.py --host 127.0.0.1 --port 8000
                </code>
              </p>
            </div>
          )}

          {result && (
            <>
              <div className="flex items-center gap-5">
                <ProbGauge prob={result.fraud_prob} />
                <div className="space-y-2">
                  <p className="text-[32px] font-semibold leading-none tracking-[-0.03em] text-[#09090b]">
                    {(result.fraud_prob * 100).toFixed(1)}%
                  </p>
                  <p className="text-xs text-[#71717a]">Threshold t* = 0.1510</p>
                  <span
                    className={`inline-block rounded-md px-2 py-0.5 text-[11px] font-medium ${
                      result.stage_used === 'stage2_qsvm'
                        ? 'bg-[#eef2ff] text-[#4f46e5]'
                        : result.fallback_used
                          ? 'bg-[#fffbeb] text-[#d97706]'
                          : 'bg-[#f4f4f5] text-[#52525b]'
                    }`}
                  >
                    {result.stage_used} · {result.latency_ms.toFixed(3)} ms
                  </span>
                </div>
              </div>

              {result.reason_codes.length > 0 && (
                <div className="space-y-2 border-t border-[#f4f4f5] pt-4">
                  <p className="text-[11px] font-medium uppercase tracking-[0.06em] text-[#71717a]">
                    Reason Codes
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {result.reason_codes.map((code, idx) => (
                      <span
                        key={`${code}-${idx}`}
                        className="rounded-full border border-[#e4e4e7] bg-[#f4f4f5] px-2.5 py-1 text-[11px] font-medium text-[#52525b]"
                      >
                        {code}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  )
}
