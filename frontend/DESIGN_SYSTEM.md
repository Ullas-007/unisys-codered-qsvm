# Design System Rules — Unisys Challenge 07 (QSVM Fraud Frontend)

Rules and codebase conventions for integrating Figma designs via MCP into the `frontend/` React + Vite + Tailwind v4 application.

---

## 1. Token Definitions

### Where Tokens Live
- **Global CSS Custom Properties**: [`frontend/src/index.css`](frontend/src/index.css) inside `@layer base` `:root`.
- **No `tailwind.config.*` / `@theme` block / Style Dictionary pipeline**: Tailwind CSS v4 is loaded via `@import "tailwindcss";` with zero token transformation build step.
- **Note on Legacy File**: [`frontend/src/App.css`](frontend/src/App.css) contains leftover Vite starter styles (`.counter`, `.hero`, `#center`, `#next-steps`, `#spacer`, `.ticks`) referencing undefined variables (`--accent`, `--border`, `--text-h`, `--social-bg`, `--shadow`) and is **not imported** by `main.tsx` or `App.tsx`.

### Exact Token Palette (`frontend/src/index.css`)

```css
@import "tailwindcss";

@layer base {
  :root {
    --color-bg: #0a0e1a;        /* App canvas background */
    --color-surface: #111827;   /* Primary card / table surface */
    --color-surface2: #1a2235;  /* Elevated / secondary surface (defined, unused in TSX) */
    --color-border: #1e3a5f;    /* Default border / SVG track / Recharts grid */
    --color-accent: #3b82f6;    /* Primary interactive accent (blue-500) */
    --color-accent2: #8b5cf6;   /* Secondary / quantum accent (violet-500) */
    --color-fraud: #ef4444;     /* Fraud / error semantic (red-500) */
    --color-safe: #10b981;      /* Legitimate / best-model semantic (emerald-500) */
    --color-warn: #f59e0b;      /* Warning / FN / medium-risk semantic (amber-500) */
  }
  body {
    background-color: var(--color-bg);
    color: #e2e8f0;
    font-family: 'Inter', system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
}
```

### Token Usage Rule for Figma Integration
- **Prefer Tailwind v4 utility classes or CSS variables** over duplicating raw hex codes. Currently, components mix hardcoded hexes (`bg-[#0a0e1a]`, `bg-[#111827]`, `bg-[#0d1626]`, `stroke="#1e3a5f"`) and Tailwind palette scales (`slate-*`, `blue-*`, `purple-*`, `emerald-*`, `red-*`, `amber-*`).
- **Additional inline colors in components**:
  - Hero / table header dark navy: `#0d1626` (`Dashboard.tsx`)
  - Body text default: `#e2e8f0` (`slate-200`), axis/muted label: `#94a3b8` (`slate-400`), axis secondary label: `#64748b` (`slate-500`)
  - Chart series palette (`Benchmarks.tsx`): `['#3b82f6', '#10b981', '#8b5cf6', '#f59e0b']` + `Expected Cost: '#ef4444'`
  - Gauge thresholds (`ScorePanel.tsx`): `> 0.5` → `#ef4444`, `> 0.15` → `#f59e0b`, else `#10b981`
- **Typography**: `'Inter', system-ui, sans-serif` (note: `Inter` is not loaded via Google Fonts or local `@font-face` in `frontend/index.html`, so browsers fall back to `system-ui, sans-serif` unless installed locally).
- **Spacing & Radius Patterns**:
  - Page container: `mx-auto max-w-7xl px-4 py-8 sm:px-6`
  - Hero panel: `rounded-2xl p-6`
  - Standard cards / chart wrappers: `rounded-xl p-5` (or `p-4` for KPI cards and image cards)
  - Buttons / flow pills: `rounded-lg` (primary CTA) or `rounded-md` (tabs, mode toggles)
  - Badges / reason-code chips: `rounded` or `rounded-full`
- **Semantic Role Mapping**:
  - **Classical / Stage 1 / Primary CTA**: `blue-*` (`bg-blue-600`, `border-blue-900/40`, `bg-blue-950/20`)
  - **Quantum / Stage 2 / Gray-Zone**: `purple-*` (`text-purple-400`, `border-purple-900/40`, `bg-purple-950/20`)
  - **Safe / Best / Legitimate**: `emerald-*` (`text-emerald-400`, `border-emerald-800/50`, `bg-emerald-950/20`)
  - **Fraud / FP / API Error**: `red-*` (`text-red-400`, `border-red-800/50`, `bg-red-950/30`)
  - **Warn / FN / Fallback**: `amber-*` (`text-amber-400`, `border-amber-800/50`, `bg-amber-900/20`)

---

## 2. Component Library

### Where Components Are Defined
All UI views and local sub-components live flat under [`frontend/src/components/`](frontend/src/components/):

| File | Export | Purpose & Internal Helpers |
| :--- | :--- | :--- |
| [`frontend/src/App.tsx`](frontend/src/App.tsx) | `App` | Root shell + client-side tab state (`'dashboard' \| 'score' \| 'benchmarks' \| 'system'`) |
| [`frontend/src/components/NavBar.tsx`](frontend/src/components/NavBar.tsx) | `NavBar` | Sticky top nav bar (`backdrop-blur`, brand badge, 4 tab buttons) |
| [`frontend/src/components/Dashboard.tsx`](frontend/src/components/Dashboard.tsx) | `Dashboard` | Hero architecture flow diagram, 4 KPI cards (`MetricCard`), benchmark table, Circuit & Guardrail spec cards |
| [`frontend/src/components/ScorePanel.tsx`](frontend/src/components/ScorePanel.tsx) | `ScorePanel` | Interactive transaction scorer (`vector` / `dict` modes, fraud/normal presets, shadow-mode toggle, SVG `ProbGauge`, reason-code chips) |
| [`frontend/src/components/Benchmarks.tsx`](frontend/src/components/Benchmarks.tsx) | `Benchmarks` | Recharts `BarChart` (metrics & cost) and interactive `LineChart` (SweepA metric switcher) with `CustomTooltip` |
| [`frontend/src/components/SystemInfo.tsx`](frontend/src/components/SystemInfo.tsx) | `SystemInfo` | Live `GET /api/health` polling (15 s), PNG deliverable previews with error fallbacks, `GuardrailTelemetry`, module reference list |

### Component Architecture & Documentation
- **No external UI kit** (no Radix, shadcn/ui, MUI, or Headless UI) and **no Storybook / component docs site**.
- **Functional React 19 components** with TypeScript interfaces (`Props`, `ScoreResult`, `HealthResponse`, `ModelResult`, `SweepPoint`).
- **Co-located primitives**: Small helper components (`MetricCard`, `ProbGauge`, `CustomTooltip`, `GuardrailTelemetry`) are defined inline in the same file as their parent view.
- **When adding Figma components**: Place reusable cross-view primitives under `frontend/src/components/ui/` (e.g., `Card.tsx`, `MetricCard.tsx`, `Badge.tsx`, `Button.tsx`) and keep feature views in `frontend/src/components/`.

### Key Patterns

```tsx
// Sticky top nav active/inactive pill (frontend/src/components/NavBar.tsx)
className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm transition-colors ${
  active === t.id
    ? 'bg-blue-600 text-white'
    : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
}`}
```

```tsx
// Surface card + header pattern (Dashboard.tsx, Benchmarks.tsx, SystemInfo.tsx)
<div className="rounded-xl border border-slate-700/50 bg-[#111827] p-5">
  <h2 className="text-sm font-semibold text-slate-200 mb-4">Section Title</h2>
  {/* Content */}
</div>
```

---

## 3. Frameworks & Libraries

From [`frontend/package.json`](frontend/package.json) and [`frontend/vite.config.ts`](frontend/vite.config.ts):

- **UI Framework**: `react` `^19.3.1`, `react-dom` `^19.3.1` (JSX runtime `react-jsx`)
- **Language**: `typescript` `~7.1.2` (`strict`-oriented bundler config with `verbatimModuleSyntax`, `noUnusedLocals`, `noUnusedParameters`, `erasableSyntaxOnly`)
- **Styling**: `tailwindcss` `^4.3.5` via `@tailwindcss/vite` `^4.3.5` (Vite plugin integration, no PostCSS config)
- **Charts / Data Viz**: `recharts` `^3.11.3` (`ResponsiveContainer`, `BarChart`, `LineChart`, `Tooltip`, `Legend`, `CartesianGrid`)
- **Icons**: `lucide-react` `^1.96.0`
- **Build & Bundler**: `vite` `^8.4.5` with `@vitejs/plugin-react` `^6.3.1` (`npm run build` runs `tsc -b && vite build`)
- **Linter**: `oxlint` `^1.98.0` (configured via `frontend/.oxlintrc.json`)
- **Routing**: None (tab state via `useState<Tab>('dashboard')` in `App.tsx`)
- **API Integration**: Vite dev-server proxy in [`frontend/vite.config.ts`](frontend/vite.config.ts) maps `/api/*` → `http://127.0.0.1:8000/*` (stripping the `/api` prefix). No Axios/React Query—uses native `fetch`.

---

## 4. Asset Management

- **Public Static Assets (`frontend/public/`)**: Served from `/` at runtime and copied to `frontend/dist/`.
  - `pr_comparison.png`, `qsvm_circuit.png`, `sample_size_comparison.png` — generated at the Python repo root by `report_and_deliverables.py` and `benchmark_sample_sizes.py`, then manually copied into `frontend/public/`.
  - `favicon.svg` (referenced by `frontend/index.html`) and `icons.svg` (unused Vite template sprite).
- **Bundled Source Assets (`frontend/src/assets/`)**: Contains leftover Vite template files (`hero.png`, `react.svg`, `vite.svg`) — none are currently imported.
- **Image Rendering & Fallback Pattern** (`frontend/src/components/SystemInfo.tsx`):
  ```tsx
  <img
    src="/qsvm_circuit.png"
    alt="4-qubit ZZ quantum kernel circuit"
    className="w-full rounded-lg border border-slate-700/50 object-contain bg-white"
    onError={(e) => { /* hides img and reveals sibling fallback hint */ }}
  />
  ```
  Note: Matplotlib PNGs have white backgrounds, so `bg-white` is applied to blend cleanly inside dark `#111827` cards.
- **Optimization & CDN**: No CDN, no `vite-plugin-image-optimizer`, no responsive `srcset`, and no automated sync script copying updated root PNGs into `frontend/public/`.

---

## 5. Icon System

- **Library**: [`lucide-react`](frontend/package.json) (`^1.96.0`) — tree-shaken named component imports, PascalCase naming.
- **No custom icon wrapper or sprite system**: `frontend/public/icons.svg` is unused template residue.
- **Standard Sizing & Coloring**:
  - Nav tabs: `size={16}` (`Shield`, `Brain`, `BarChart2`, `Cpu`), brand mark: `size={20}` (`Activity`)
  - KPI cards: `size={20}` with `opacity-80` (`CheckCircle`, `TrendingDown`, `Zap`, `AlertTriangle`)
  - Result / status indicators: `size={14}`–`size={22}` (`CheckCircle2`, `AlertCircle`, `XCircle`, `Loader2` with `animate-spin`, `Send`, `RefreshCw` `size={12}`)
- **Inline Custom SVG Exception**: `ProbGauge` in [`frontend/src/components/ScorePanel.tsx`](frontend/src/components/ScorePanel.tsx) renders a hand-authored `120×120` circular progress ring (`<svg width="120" height="120" viewBox="0 0 120 120">`).
- **Figma Icon Rule**: Map Figma UI icons to equivalent `lucide-react` components first; only add inline SVGs for domain-specific gauges/diagrams or brand marks that Lucide does not provide.

---

## 6. Styling Approach

- **Methodology**: Utility-first **Tailwind CSS v4** (`@import "tailwindcss";`) directly in JSX `className` props. No CSS Modules, Styled Components, Emotion, or Sass.
- **Global Styles**: Only [`frontend/src/index.css`](frontend/src/index.css) is imported (via `frontend/src/main.tsx`). It defines `:root` tokens, `body` background/text/font, and `* { box-sizing: border-box; }`.
- **Dark-Mode Only**: Single dark theme (`#0a0e1a` canvas); no `dark:` variant switching or light theme.
- **Responsive Design**: Mobile-first Tailwind breakpoints (`sm:` heavily used, `max-w-7xl` container, `overflow-x-auto` for wide tables):
  - KPI grid: `grid-cols-2 gap-4 sm:grid-cols-4` (`Dashboard.tsx`)
  - Spec & image grids: `grid gap-4 sm:grid-cols-2` (`Dashboard.tsx`, `SystemInfo.tsx`)
  - Feature vector input grid: `grid-cols-3 gap-2 sm:grid-cols-5 max-h-72 overflow-y-auto` (`ScorePanel.tsx`)
  - Health metrics grid: `grid-cols-2 gap-3 sm:grid-cols-4` (`SystemInfo.tsx`)
  - Recharts charts wrapped in `<ResponsiveContainer width="100%" height={260..300}>` (`Benchmarks.tsx`)

---

## 7. Project Structure

```text
unisys-codered-qsvm/
├── data_and_baselines.py           # Dataset loader (data/creditcard.csv or 25k synthetic), RobustScaler, LR & RF
├── qsvm_fraud.py                   # 4-qubit PennyLane ZZ QSVM, PCA-4 / MI-4, cached statevectors, reason codes
├── field_guardrails.py             # OOF cost threshold tuning, [0.20, 0.80] routing, timeout fallback
├── report_and_deliverables.py      # 350/150 benchmark, exports PNGs + results.csv + field_guardrails.log
├── benchmark_sample_sizes.py       # 114-run multi-scale sweeps (Sweeps A, B, C)
├── drift_monitor.py                # Top-4 feature PSI & ±15% escalation drift monitor
├── serve_api.py                    # FastAPI microservice (GET /health, POST /score, shadow_audit.jsonl)
├── scripts/token_counter.py        # Antigravity transcript.jsonl per-step token counter CLI
├── tests/test_pipeline.py          # Pytest suite (determinism, timeout fallback, leakage, API)
└── frontend/                       # React 19 + TypeScript + Vite 8 + Tailwind v4 SPA
    ├── index.html                  # App mount + favicon
    ├── vite.config.ts              # React + Tailwind plugins & /api → 127.0.0.1:8000 proxy
    ├── package.json                # Dependencies & scripts (dev, build, lint, preview)
    ├── public/                     # Served static assets (deliverable PNGs + favicon.svg)
    └── src/
        ├── main.tsx                # Entry point (imports index.css + App.tsx)
        ├── index.css               # Tailwind v4 import + :root color tokens
        ├── App.tsx                 # Shell + tab router ('dashboard' | 'score' | 'benchmarks' | 'system')
        ├── App.css                 # UNUSED Vite starter CSS (safe to ignore or remove)
        ├── assets/                 # UNUSED Vite starter assets
        ├── data/results.ts         # Static typed arrays (modelResults, sweepData350)
        └── components/             # Feature-tab views (NavBar, Dashboard, ScorePanel, Benchmarks, SystemInfo)
```

### Integration Notes for Figma-to-Code
1. **Static vs. Live Data**: `Dashboard.tsx`, `Benchmarks.tsx`, and `GuardrailTelemetry` read static snapshots from `frontend/src/data/results.ts` (and an inline constant in `SystemInfo.tsx`); only `ScorePanel.tsx` (`POST /api/score`) and `SystemInfo.tsx` (`GET /api/health`) call the FastAPI backend.
2. **Chart Tooltips & Colors**: Recharts components expect hex strings (not Tailwind classes). Use `#1e3a5f` for `CartesianGrid`, `#94a3b8` for tick labels, `#3b82f6` / `#8b5cf6` / `#10b981` / `#f59e0b` / `#ef4444` for series.
3. **Preserve Existing API Proxy Paths**: Always call `/api/health` and `/api/score` from frontend components so Vite's dev proxy works seamlessly without CORS changes.
4. **Update Tab Union When Adding Views**: Extending top-level navigation requires updating `type Tab` in both `App.tsx` and `NavBar.tsx` (or extracting `type Tab` into a shared file).
