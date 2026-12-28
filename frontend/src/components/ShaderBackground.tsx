import { Canvas, useFrame } from '@react-three/fiber'
import { ShaderGradient, ShaderGradientCanvas } from '@shadergradient/react'
import { useMemo, useRef } from 'react'
import type { Points } from 'three'
import type { Tab } from './NavBar'

// Gradient settings and colours are copied from the 3D tour (index.html / app.js).
const PALETTES: Record<Tab, { c1: string; c2: string; c3: string; dot: string }> = {
  overview: { c1: '#7b5cff', c2: '#1b2a9c', c3: '#07041f', dot: '#b9a8ff' },
  benchmarks: { c1: '#2ee6c5', c2: '#3b2a9c', c3: '#06071c', dot: '#c4fff2' },
}

const COUNT = 700

function Dots({ color, still }: { color: string; still: boolean }) {
  const ref = useRef<Points>(null)
  const positions = useMemo(() => {
    const a = new Float32Array(COUNT * 3)
    for (let i = 0; i < COUNT; i += 1) {
      a[i * 3] = (Math.random() - 0.5) * 24
      a[i * 3 + 1] = (Math.random() - 0.5) * 16
      a[i * 3 + 2] = (Math.random() - 0.5) * 8
    }
    return a
  }, [])

  useFrame(({ clock }) => {
    if (still || !ref.current) return
    const t = clock.getElapsedTime()
    ref.current.rotation.y = Math.sin(t * 0.05) * 0.25
    ref.current.position.y = Math.sin(t * 0.12) * 0.4
  })

  return (
    <points ref={ref} frustumCulled={false}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
      </bufferGeometry>
      <pointsMaterial color={color} size={0.045} transparent opacity={0.65} depthWrite={false} />
    </points>
  )
}

export default function ShaderBackground({ tab }: { tab: Tab }) {
  const p = PALETTES[tab]
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches

  return (
    <div className="fs-bg" aria-hidden="true">
      <ShaderGradientCanvas style={{ width: '100%', height: '100%' }} pixelDensity={1} pointerEvents="none">
        <ShaderGradient
          type="waterPlane"
          animate={still ? 'off' : 'on'}
          color1={p.c1}
          color2={p.c2}
          color3={p.c3}
          uSpeed={0.14}
          uStrength={2.2}
          uDensity={1.3}
          cDistance={3.9}
          cPolarAngle={95}
          cAzimuthAngle={180}
          positionX={-1.2}
          rotationZ={50}
          rotationY={10}
          lightType="3d"
          brightness={0.8}
          grain="off"
        />
      </ShaderGradientCanvas>
      <div className="fs-bg-layer">
        <Canvas camera={{ fov: 45, position: [0, 0, 10] }} dpr={[1, 1.5]} gl={{ alpha: true }}>
          <Dots color={p.dot} still={still} />
        </Canvas>
      </div>
      <div className="fs-bg-layer fs-scrim" />
    </div>
  )
}
