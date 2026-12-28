import type { HealthState } from '../App'

export type Tab = 'overview' | 'benchmarks'

interface Props {
  active: Tab
  onChange: (t: Tab) => void
  health: HealthState
}

const tabs: { id: Tab; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'benchmarks', label: 'Benchmarks' },
]

export default function NavBar({ active, onChange, health }: Props) {
  return (
    <header className="sticky top-0 z-50 border-b border-white/15 bg-black/35 backdrop-blur-md">
      <div className="mx-auto flex h-[60px] max-w-[1440px] items-center justify-between gap-4 px-6">
        {/* Brand mark matching Figma */}
        <div className="flex items-center gap-2.5">
          <svg
            width="20"
            height="20"
            viewBox="0 0 20 20"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
            aria-hidden="true"
          >
            <rect width="20" height="20" rx="5" fill="#1a0b4d" stroke="rgba(255,255,255,0.35)" />
            <circle cx="7" cy="10" r="2.2" fill="#ffffff" />
            <circle cx="13" cy="10" r="2.2" fill="#ffb86b" />
            <line x1="9.2" y1="10" x2="10.8" y2="10" stroke="#cfc6f5" strokeWidth="1.2" />
          </svg>
          <span className="font-display text-sm font-extrabold tracking-[-0.02em] text-white">
            QSVM Fraud
          </span>
          <span className="hidden text-xs text-white/35 sm:inline">/</span>
          <span className="hidden text-[13px] text-[#cfc6f5] sm:inline">Unisys 07</span>
        </div>

        {/* Segmented pill nav */}
        <nav
          aria-label="Primary"
          className="flex items-center gap-1 rounded-full border border-white/15 bg-white/8 p-1"
        >
          {tabs.map((t) => {
            const isActive = active === t.id
            return (
              <button
                key={t.id}
                onClick={() => onChange(t.id)}
                className={`rounded-full px-4 py-1.5 text-[13px] transition-all cursor-pointer ${
                  isActive
                    ? 'bg-white font-bold text-[#1a0b4d] shadow-sm'
                    : 'font-semibold text-[#e4dcff] hover:text-[#ffb86b]'
                }`}
              >
                {t.label}
              </button>
            )
          })}
        </nav>

        {/* Live API status badge */}
        <div
          className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
            health.online
              ? 'border-emerald-400/30 bg-emerald-500/15 text-emerald-300'
              : 'border-white/15 bg-white/10 text-[#cfc6f5]'
          }`}
          title={
            health.online
              ? `FastAPI connected · ${health.reduction ?? 'pca'} · t*=${health.threshold ?? 0.151}`
              : 'Start API with: python serve_api.py --host 127.0.0.1 --port 8000'
          }
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              health.online ? 'bg-[#6dffc0]' : health.checking ? 'bg-[#cfc6f5]' : 'bg-[#ffb86b]'
            }`}
          />
          <span className="hidden sm:inline">
            {health.online ? 'API Online' : health.checking ? 'Checking…' : 'API Offline'}
          </span>
        </div>
      </div>
    </header>
  )
}
