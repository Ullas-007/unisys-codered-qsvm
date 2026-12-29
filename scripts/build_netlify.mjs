import { execSync } from 'node:child_process'
import { cpSync, existsSync, mkdirSync, rmSync, statSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = dirname(fileURLToPath(import.meta.url))
const rootDir = resolve(__dirname, '..')
const frontendDir = join(rootDir, 'frontend')
const frontendDistDir = join(frontendDir, 'dist')
const outDir = join(rootDir, '_site')
const outDashboardDir = join(outDir, 'dashboard')

const staticRootFiles = [
  'index.html',
  'approach.html',
  'why.html',
  'team.html',
  'simulator.html',
  'app.js',
  'nav.js',
  'stars.js',
  'approach.js',
  'team.js',
  'style.css',
  'pages.css',
  'favicon.svg',
  'pr_comparison.png',
  'qsvm_circuit.png',
  'sample_size_comparison.png',
  'test_size_and_prevalence_comparison.png',
]

rmSync(outDir, { recursive: true, force: true })
mkdirSync(outDashboardDir, { recursive: true })

for (const file of staticRootFiles) {
  const src = join(rootDir, file)
  if (!existsSync(src)) {
    throw new Error(`Missing required static asset: ${file}`)
  }
  if (!statSync(src).isFile()) {
    throw new Error(`Expected file, found directory: ${file}`)
  }
  cpSync(src, join(outDir, file))
}

execSync('npm run build', {
  cwd: frontendDir,
  stdio: 'inherit',
  env: {
    ...process.env,
    VITE_BASE_PATH: '/dashboard/',
  },
})

if (!existsSync(join(frontendDistDir, 'index.html'))) {
  throw new Error('Dashboard build failed: frontend/dist/index.html not found')
}

cpSync(frontendDistDir, outDashboardDir, { recursive: true })

console.log(`Built Netlify publish directory at ${outDir}`)
