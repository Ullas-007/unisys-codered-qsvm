import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import type { Group } from 'three'
import './s.css'

type Score = { prediction: number; fraud_prob: number; stage_used: string; fallback_used: boolean; latency_ms: number; reason_codes: string[]; circuit_state: string }
type Health = { status: string; tuned_threshold: number; low_band: number; high_band: number; timeout_s: number; circuit_state: string }
type Examples = { source: string; items: Record<string, number[]> }
type Row = Record<string, string>

async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch('/api' + path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined)
  if (!r.ok) throw new Error(`${path} failed (${r.status})`)
  return r.json()
}

const still = matchMedia('(prefers-reduced-motion: reduce)').matches
const hasGL = !!document.createElement('canvas').getContext('webgl2')

function QuantumCore({ active }: { active: boolean }) {
  const g = useRef<Group>(null)
  useFrame((_, d) => { if (g.current && !still) g.current.rotation.y += d * (active ? 2 : 0.25) })
  return <group ref={g}>
    <mesh><icosahedronGeometry args={[0.8, 3]} /><meshStandardMaterial color="#22d3ee" emissive="#22d3ee" emissiveIntensity={active ? 1.2 : 0.4} /></mesh>
    {[0, 1, 2].map(i => <mesh key={i} rotation={[i * 1.1, i * 0.7, 0]}><torusGeometry args={[1.4 + i * 0.3, 0.015, 8, 96]} /><meshBasicMaterial color="#a78bfa" /></mesh>)}
    {[0, 1, 2, 3].map(i => <mesh key={i} position={[2 * Math.cos(i * Math.PI / 2), 0, 2 * Math.sin(i * Math.PI / 2)]}><sphereGeometry args={[0.13]} /><meshBasicMaterial color="#e6ecff" /></mesh>)}
  </group>
}

function App() {
  const [page, setPage] = useState('Command Center')
  const [health, setHealth] = useState<Health>()
  const [rows, setRows] = useState<Row[]>([])
  const [ex, setEx] = useState<Examples>()
  const [log, setLog] = useState<Score[]>([])
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const fail = (e: Error) => setErr(e.message)
  useEffect(() => {
    api<Health>('/health').then(setHealth, fail)
    api<Row[]>('/results').then(setRows, fail)
    api<Examples>('/examples').then(setEx, fail)
  }, [])
  const score = async (features: number[]) => {
    setBusy(true); setErr('')
    try {
      const s = await api<Score>('/score', { features, pre_scaled: true })
      setLog(l => [s, ...l])
      setHealth(h => h && { ...h, circuit_state: s.circuit_state })
    } catch (e) { fail(e as Error) }
    setBusy(false)
  }
  const last = log[0]
  const card = (k: string, v: string | number) => <div className="card" key={k}>{k}<b className="v">{v}</b></div>
  const lat = log.map(s => s.latency_ms).sort((a, b) => a - b)
  return <main>
    <h1>QuantumShield</h1><p>Classical speed. Quantum intelligence. Resilient fraud detection.</p>
    {['Command Center', 'Simulator', 'Benchmarks'].map(p => <button key={p} className={p === page ? 'on' : ''} onClick={() => setPage(p)}>{p}</button>)}
    {err && <p role="alert">⚠ {err}. Is the backend running on port 8000?</p>}
    {page === 'Command Center' && <>
      <div style={{ height: 360 }}>{hasGL ? <Canvas dpr={[1, 1.5]} camera={{ position: [0, 2, 5] }}><ambientLight /><pointLight position={[4, 4, 4]} intensity={30} /><QuantumCore active={busy} /><OrbitControls enableZoom={false} /></Canvas> : <p>3D view needs WebGL.</p>}</div>
      <p>Session figures, from requests made in this tab. The 3D core is illustrative and speeds up while a request runs.</p>
      <div className="grid">
        {card('Backend', health?.status ?? 'unknown')}{card('Circuit breaker', health?.circuit_state ?? '—')}
        {card('Transactions', log.length)}{card('Flagged as fraud', log.filter(s => s.prediction).length)}
        {card('Sent to QSVM', log.filter(s => s.stage_used !== 'stage1_classical').length)}{card('Fallbacks', log.filter(s => s.fallback_used).length)}
        {card('P95 latency (ms)', lat.length ? lat[Math.ceil(lat.length * 0.95) - 1].toFixed(2) : '—')}
      </div></>}
    {page === 'Simulator' && <>
      <p>Examples come from: {ex?.source ?? 'loading…'}</p>
      {ex && Object.entries(ex.items).map(([k, f]) => <button key={k} disabled={busy} onClick={() => score(f)}>{k} example</button>)}
      {last ? <div className="card">
        <b className="v">{last.prediction ? 'Fraud' : 'Legitimate'}</b>
        <p>Fraud {(last.fraud_prob * 100).toFixed(2)}% · Legitimate {(100 - last.fraud_prob * 100).toFixed(2)}% · Threshold {health?.tuned_threshold}</p>
        <p>Validation → Classical model → Routing → {last.stage_used === 'stage1_classical' ? 'direct decision' : last.fallback_used ? 'QSVM failed, classical fallback' : 'Quantum SVM'} → Decision</p>
        <p>{last.latency_ms.toFixed(2)} ms · {last.reason_codes.join(', ')}</p>
      </div> : <p>Pick an example to score it.</p>}</>}
    {page === 'Benchmarks' && (rows.length ? <>
      <p>From results.csv. XGBoost and LR + XGBoost soft voting: no results, because neither is implemented in the repository.</p>
      {['F1', 'PR-AUC', 'Expected_Cost'].map(m => <div className="card" key={m}>{m}{m === 'Expected_Cost' ? ' (lower is better)' : ''}
        <ResponsiveContainer height={260}><BarChart layout="vertical" data={rows.map(r => ({ name: r.Model, value: Number(r[m]) }))}><XAxis type="number" /><YAxis dataKey="name" type="category" width={210} tick={{ fontSize: 11 }} /><Tooltip contentStyle={{ background: '#111a33' }} /><Bar dataKey="value" fill="#22d3ee" /></BarChart></ResponsiveContainer></div>)}
      <div className="card"><table><tbody><tr>{Object.keys(rows[0]).map(k => <th key={k}>{k}</th>)}</tr>{rows.map(r => <tr key={r.Model}>{Object.values(r).map((v, i) => <td key={i}>{v || '—'}</td>)}</tr>)}</tbody></table></div>
    </> : <p>No benchmark results loaded.</p>)}
  </main>
}
createRoot(document.getElementById('root')!).render(<App />)
