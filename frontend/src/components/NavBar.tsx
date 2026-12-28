import type { HealthState } from '../App'

export type Tab = 'overview' | 'score' | 'benchmarks'

interface Props {
  active: Tab
  onChange: (t: Tab) => void
  health: HealthState
}

const tabs: { id: Tab; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'score', label: 'Score' },
  { id: 'benchmarks', label: 'Benchmarks' },
]

export default function NavBar({ active, onChange, health }: Props) {
  return (
    <header className="sticky top-0 z-50 border-b border-[#e4e4e7] bg-white/95 backdrop-blur">
      <div className="mx-auto flex h-[60px] max-w-[1200px] items-center justify-between gap-4 px-6">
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
            <rect width="20" height="20" rx="5" fill="#18181b" />
            <circle cx="7" cy="10" r="2.2" fill="#ffffff" />
            <circle cx="13" cy="10" r="2.2" fill="#818cf8" />
            <line x1="9.2" y1="10" x2="10.8" y2="10" stroke="#a1a1aa" strokeWidth="1.2" />
          </svg>
          <span className="text-sm font-semibold tracking-[-0.015em] text-[#09090b]">
            QSVM Fraud
          </span>
          <span className="hidden text-xs text-[#a1a1aa] sm:inline">/</span>
          <span className="hidden text-[13px] text-[#71717a] sm:inline">Unisys 07</span>
        </div>

        {/* Segmented pill nav */}
        <nav
          aria-label="Primary"
          className="flex items-center gap-1 rounded-lg bg-[#f4f4f5] p-1"
        >
          {tabs.map((t) => {
            const isActive = active === t.id
            return (
              <button
                key={t.id}
                onClick={() => onChange(t.id)}
                className={`rounded-md px-3.5 py-1.5 text-[13px] transition-all cursor-pointer ${
                  isActive
                    ? 'bg-white font-medium text-[#09090b] shadow-[0_1px_2px_rgba(0,0,0,0.06)]'
                    : 'font-normal text-[#71717a] hover:text-[#09090b]'
                }`}
              >
                {t.label}
              </button>
            )
          })}
        </nav>

        {/* Live API status badge */}
        <div
          className={`flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium ${
            health.online
              ? 'bg-[#ecfdf5] text-[#059669]'
              : health.checking
                ? 'bg-[#f4f4f5] text-[#71717a]'
                : 'bg-[#f4f4f5] text-[#71717a]'
          }`}
          title={
            health.online
              ? `FastAPI connected · ${health.reduction ?? 'pca'} · t*=${health.threshold ?? 0.151}`
              : 'Start API with: python serve_api.py --host 127.0.0.1 --port 8000'
          }
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              health.online ? 'bg-[#059669]' : health.checking ? 'bg-[#a1a1aa]' : 'bg-[#d97706]'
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
