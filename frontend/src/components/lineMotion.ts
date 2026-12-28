import type { Chart, Plugin } from 'chart.js'

const DRAW_MS = 3200
const STAGGER_MS = 550
const HOLD_MS = 2600
const FADE_MS = 500
const ECHOES = 7

interface Hooks {
  paused: () => boolean
  focus: () => number | null
  onStep: (reached: number[]) => void
}

type XY = { x: number; y: number }

const clamp = (v: number) => Math.min(1, Math.max(0, v))
const ease = (v: number) => (1 - Math.cos(Math.PI * v)) / 2

/** Smooth curve that levels off at every point, so it never overshoots a real value. */
export function trace(ctx: CanvasRenderingContext2D, points: XY[], dx = 0, dy = 0) {
  ctx.beginPath()
  ctx.moveTo(points[0].x + dx, points[0].y + dy)
  for (let i = 1; i < points.length; i += 1) {
    const a = points[i - 1]
    const b = points[i]
    const mid = (a.x + b.x) / 2 + dx
    ctx.bezierCurveTo(mid, a.y + dy, mid, b.y + dy, b.x + dx, b.y + dy)
  }
  ctx.stroke()
}

/** Flat lines that draw themselves left to right, one after another. */
export function makeTrail({ paused, focus, onStep }: Hooks): Plugin<'line'> {
  let data: unknown = null
  let elapsed = 0
  let last = 0
  let frame = 0
  let seen = ''

  const paint = (chart: Chart<'line'>) => {
    const { ctx } = chart
    const series = chart.data.datasets.map((d, i) => ({
      color: d.borderColor as string,
      points: chart.getDatasetMeta(i).data as XY[],
    }))
    const count = series[0]?.points.length ?? 0
    if (count < 2) return

    const now = performance.now()
    if (data !== chart.data.datasets) {
      data = chart.data.datasets
      elapsed = 0
      seen = ''
    } else if (!paused()) {
      elapsed += Math.min(now - last, 100)
    }
    last = now

    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const drawn = DRAW_MS + (series.length - 1) * STAGGER_MS
    const total = drawn + HOLD_MS + FADE_MS
    const t = still ? drawn : elapsed % total
    const picked = focus()
    const reached: number[] = []

    ctx.save()
    ctx.lineJoin = 'round'
    ctx.lineCap = 'round'

    series.forEach(({ color, points }, i) => {
      const progress = ease(clamp((t - i * STAGGER_MS) / DRAW_MS))
      const start = points[0].x
      const head = start + (points[count - 1].x - start) * progress
      reached[i] = Math.max(0, points.filter((p) => p.x <= head + 0.5).length - 1)
      if (progress === 0) return

      const fade = 1 - clamp((t - drawn - HOLD_MS - i * 40) / (FADE_MS - 200))
      const alpha = (picked === null || picked === i ? 1 : 0.18) * fade
      const dotted = i % 2 === 1

      ctx.save()
      // reveal up to the head; the margin leaves room for the echoes and round caps
      ctx.beginPath()
      ctx.rect(start - 40, 0, head - start + 44, chart.height)
      ctx.clip()
      ctx.strokeStyle = color

      if (!dotted) {
        ctx.lineWidth = 3
        for (let e = ECHOES; e >= 1; e -= 1) {
          ctx.globalAlpha = alpha * 0.2 * (1 - e / (ECHOES + 2))
          trace(ctx, points, -e * 3, e * 3.5)
        }
      }

      ctx.globalAlpha = alpha
      ctx.lineWidth = picked === i ? 5 : 3.5
      if (dotted) ctx.setLineDash([0.1, 9])
      trace(ctx, points)
      ctx.restore()

      ctx.globalAlpha = alpha
      ctx.fillStyle = color
      points.slice(0, reached[i] + 1).forEach((p) => {
        ctx.beginPath()
        ctx.arc(p.x, p.y, 4, 0, Math.PI * 2)
        ctx.fill()
      })
    })
    ctx.restore()

    if (reached.join() !== seen) {
      seen = reached.join()
      onStep(reached)
    }

    cancelAnimationFrame(frame)
    if (!still) frame = requestAnimationFrame(() => chart.draw())
  }

  return {
    id: 'trail',
    afterDatasetsDraw: paint,
    beforeDestroy() {
      cancelAnimationFrame(frame)
      data = null
    },
  }
}
