import Chart from 'chart.js/auto'
import type { ChartConfiguration, ChartType } from 'chart.js'
import { useEffect, useRef } from 'react'

Chart.defaults.font.family = "'Figtree', system-ui, sans-serif"
Chart.defaults.color = '#cfc6f5'

interface Props<T extends ChartType> {
  config: ChartConfiguration<T>
  height: number
  label: string
}

export default function ChartView<T extends ChartType>({ config, height, label }: Props<T>) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const chartRef = useRef<Chart<T> | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const chart = chartRef.current
    if (chart) {
      chart.data = config.data
      if (config.options) chart.options = config.options
      chart.update()
    } else {
      chartRef.current = new Chart<T>(canvas, config)
    }
  }, [config])

  useEffect(
    () => () => {
      chartRef.current?.destroy()
      chartRef.current = null
    },
    [],
  )

  return (
    <div className="relative w-full" style={{ height }}>
      <canvas ref={canvasRef} role="img" aria-label={label} />
    </div>
  )
}
