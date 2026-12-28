import type { Chart, Plugin } from 'chart.js'
import { trace } from './lineMotion'

const LEG_MS = 650
const MOVE_MS = 460
const STAGGER_MS = 260
const HOLD_MS = 2600
const POP_MS = 450

interface Hooks {
  paused: () => boolean
  focus: () => number | null
  onStep: (reached: number[]) => void
}

/** Lines hop from point to point, and each arrival sends out a ring. */
export function makeSteps({ paused, focus, onStep }: Hooks): Plugin<'line'> {
  let data: unknown = null
  let elapsed = 0
  let last = 0
  let frame = 0
  let seen = ''

  return {
    id: 'steps',
    afterDatasetsDraw(chart: Chart<'line'>) {
      const { ctx } = chart
      const series = chart.data.datasets.map((d, i) => ({
        color: d.borderColor as string,
        points: chart.getDatasetMeta(i).data as { x: number; y: number }[],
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
      const drawn = (count - 1) * LEG_MS + (series.length - 1) * STAGGER_MS + POP_MS
      const t = still ? drawn : elapsed % (drawn + HOLD_MS)
      const picked = focus()
      const reached: number[] = []

      series.forEach(({ color, points }, i) => {
        const local = t - i * STAGGER_MS
        reached[i] = Math.max(0, Math.min(count - 1, Math.floor((local + LEG_MS - MOVE_MS) / LEG_MS)))
        if (local <= 0) return
        const k = Math.min(count - 2, Math.floor(local / LEG_MS))
        const f = Math.min(1, (local - k * LEG_MS) / MOVE_MS)
        const eased = 1 - (1 - f) ** 3
        const head = points[k].x + (points[k + 1].x - points[k].x) * eased
        const alpha = picked === null || picked === i ? 1 : 0.16

        ctx.save()
        ctx.beginPath()
        ctx.rect(points[0].x - 6, 0, head - points[0].x + 8, chart.height)
        ctx.clip()
        ctx.strokeStyle = color
        ctx.lineCap = 'round'
        ctx.lineWidth = 2
        // flat echoes stacked straight below the line
        for (let e = 5; e >= 1; e -= 1) {
          ctx.globalAlpha = alpha * (0.26 - e * 0.04)
          trace(ctx, points, 0, e * 5)
        }
        ctx.globalAlpha = alpha
        ctx.lineWidth = picked === i ? 5 : 3
        trace(ctx, points)
        ctx.restore()

        ctx.save()
        ctx.strokeStyle = color
        ctx.lineWidth = 2
        points.slice(0, reached[i] + 1).forEach((p, j) => {
          ctx.globalAlpha = alpha
          ctx.fillStyle = '#08041f'
          ctx.beginPath()
          ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2)
          ctx.fill()
          ctx.stroke()
          const age = local - (j === 0 ? 0 : (j - 1) * LEG_MS + MOVE_MS)
          if (!still && age < POP_MS) {
            ctx.globalAlpha = alpha * (1 - age / POP_MS)
            ctx.beginPath()
            ctx.arc(p.x, p.y, 5 + (age / POP_MS) * 13, 0, Math.PI * 2)
            ctx.stroke()
          }
        })
        ctx.restore()
      })

      if (reached.join() !== seen) {
        seen = reached.join()
        onStep(reached)
      }

      cancelAnimationFrame(frame)
      if (!still) frame = requestAnimationFrame(() => chart.draw())
    },
    beforeDestroy() {
      cancelAnimationFrame(frame)
      data = null
    },
  }
}
