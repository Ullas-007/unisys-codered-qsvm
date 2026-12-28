export interface ModelResult {
  model: string
  short: string
  tp: number
  tn: number
  fp: number
  fn: number
  precision: number
  recall: number
  f1: number
  rocAuc: number
  prAuc: number
  runtime_s: number
  threshold: number
  expectedCost: number
  escalationRate: number | null
  fallbackCount: number | null
  p95LatencyMs: number | null
}

// Verified 350 train / 150 test benchmark on real data/creditcard.csv (284,807 rows, 0.173% fraud)
export const modelResults: ModelResult[] = [
  {
    model: 'Logistic Regression',
    short: 'LR',
    tp: 8, tn: 136, fp: 5, fn: 1,
    precision: 0.6154, recall: 0.8889, f1: 0.7273,
    rocAuc: 0.9764, prAuc: 0.9145,
    runtime_s: 0.0087, threshold: 0.5, expectedCost: 15.0,
    escalationRate: null, fallbackCount: null, p95LatencyMs: null,
  },
  {
    model: 'Random Forest',
    short: 'RF',
    tp: 7, tn: 140, fp: 1, fn: 2,
    precision: 0.875, recall: 0.7778, f1: 0.8235,
    rocAuc: 0.9677, prAuc: 0.897,
    runtime_s: 0.3537, threshold: 0.5, expectedCost: 21.0,
    escalationRate: null, fallbackCount: null, p95LatencyMs: null,
  },
  {
    model: 'QSVM (4-qubit ZZ)',
    short: 'QSVM',
    tp: 5, tn: 140, fp: 1, fn: 4,
    precision: 0.8333, recall: 0.5556, f1: 0.6667,
    rocAuc: 0.9212, prAuc: 0.6875,
    runtime_s: 1.4687, threshold: 0.5, expectedCost: 41.0,
    escalationRate: null, fallbackCount: null, p95LatencyMs: null,
  },
  {
    model: 'Two-Stage (PCA-4)',
    short: 'TS-PCA',
    tp: 8, tn: 137, fp: 4, fn: 1,
    precision: 0.6667, recall: 0.8889, f1: 0.7619,
    rocAuc: 0.9819, prAuc: 0.9201,
    runtime_s: 1.3694, threshold: 0.5, expectedCost: 14.0,
    escalationRate: null, fallbackCount: null, p95LatencyMs: null,
  },
  {
    model: 'Two-Stage (Mutual-Info-4)',
    short: 'TS-MI',
    tp: 8, tn: 137, fp: 4, fn: 1,
    precision: 0.6667, recall: 0.8889, f1: 0.7619,
    rocAuc: 0.9732, prAuc: 0.9121,
    runtime_s: 1.3726, threshold: 0.5, expectedCost: 14.0,
    escalationRate: null, fallbackCount: null, p95LatencyMs: null,
  },
  {
    model: 'Two-Stage Guardrailed (Default)',
    short: 'Guard',
    tp: 5, tn: 141, fp: 0, fn: 4,
    precision: 1.0, recall: 0.5556, f1: 0.7143,
    rocAuc: 0.9764, prAuc: 0.9145,
    runtime_s: 5.5919, threshold: 0.5, expectedCost: 40.0,
    escalationRate: 0.04, fallbackCount: 0, p95LatencyMs: 0.0615,
  },
  {
    model: 'Two-Stage Guardrailed (Cost-Tuned)',
    short: 'Tuned',
    tp: 8, tn: 141, fp: 0, fn: 1,
    precision: 1.0, recall: 0.8889, f1: 0.9412,
    rocAuc: 0.9764, prAuc: 0.9145,
    runtime_s: 5.5919, threshold: 0.151, expectedCost: 10.0,
    escalationRate: 0.04, fallbackCount: 0, p95LatencyMs: 0.0615,
  },
]

export interface SweepPoint {
  trainSamples: number
  model: string
  f1: number
  prAuc: number
  rocAuc: number
  costPer100: number
}

// Sweep A — Joint (train/test) scaling on real data/creditcard.csv
export const sweepAData: SweepPoint[] = [
  { trainSamples: 60, model: 'LR', f1: 1.0, prAuc: 1.0, rocAuc: 1.0, costPer100: 0.0 },
  { trainSamples: 60, model: 'RF', f1: 1.0, prAuc: 1.0, rocAuc: 1.0, costPer100: 0.0 },
  { trainSamples: 60, model: 'QSVM', f1: 1.0, prAuc: 1.0, rocAuc: 1.0, costPer100: 0.0 },
  { trainSamples: 60, model: 'Two-Stage Tuned', f1: 1.0, prAuc: 1.0, rocAuc: 1.0, costPer100: 0.0 },

  { trainSamples: 100, model: 'LR', f1: 0.6667, prAuc: 0.8667, rocAuc: 0.9858, costPer100: 22.0 },
  { trainSamples: 100, model: 'RF', f1: 0.8, prAuc: 0.8333, rocAuc: 0.9787, costPer100: 20.0 },
  { trainSamples: 100, model: 'QSVM', f1: 0.0, prAuc: 0.0747, rocAuc: 0.4965, costPer100: 60.0 },
  { trainSamples: 100, model: 'Two-Stage Tuned', f1: 0.8, prAuc: 0.9167, rocAuc: 0.9929, costPer100: 20.0 },

  { trainSamples: 200, model: 'LR', f1: 0.7143, prAuc: 0.9333, rocAuc: 0.9929, costPer100: 13.0 },
  { trainSamples: 200, model: 'RF', f1: 1.0, prAuc: 1.0, rocAuc: 1.0, costPer100: 0.0 },
  { trainSamples: 200, model: 'QSVM', f1: 0.6667, prAuc: 0.9056, rocAuc: 0.9911, costPer100: 30.0 },
  { trainSamples: 200, model: 'Two-Stage Tuned', f1: 0.75, prAuc: 1.0, rocAuc: 1.0, costPer100: 4.0 },

  { trainSamples: 350, model: 'LR', f1: 0.7273, prAuc: 0.9145, rocAuc: 0.9764, costPer100: 10.0 },
  { trainSamples: 350, model: 'RF', f1: 0.8235, prAuc: 0.897, rocAuc: 0.9677, costPer100: 14.0 },
  { trainSamples: 350, model: 'QSVM', f1: 0.6667, prAuc: 0.6875, rocAuc: 0.9212, costPer100: 27.333 },
  { trainSamples: 350, model: 'Two-Stage Tuned', f1: 0.9412, prAuc: 0.9145, rocAuc: 0.9764, costPer100: 6.667 },

  { trainSamples: 600, model: 'LR', f1: 0.7429, prAuc: 0.8844, rocAuc: 0.9458, costPer100: 10.8 },
  { trainSamples: 600, model: 'RF', f1: 0.9286, prAuc: 0.9661, rocAuc: 0.9972, costPer100: 8.0 },
  { trainSamples: 600, model: 'QSVM', f1: 0.5116, prAuc: 0.7506, rocAuc: 0.9123, costPer100: 22.8 },
  { trainSamples: 600, model: 'Two-Stage Tuned', f1: 0.8966, prAuc: 0.8819, rocAuc: 0.9359, costPer100: 8.4 },

  { trainSamples: 1000, model: 'LR', f1: 0.6571, prAuc: 0.8142, rocAuc: 0.9101, costPer100: 17.4 },
  { trainSamples: 1000, model: 'RF', f1: 0.8519, prAuc: 0.8421, rocAuc: 0.9299, costPer100: 14.2 },
  { trainSamples: 1000, model: 'QSVM', f1: 0.4948, prAuc: 0.5876, rocAuc: 0.8872, costPer100: 20.6 },
  { trainSamples: 1000, model: 'Two-Stage Tuned', f1: 0.7188, prAuc: 0.8135, rocAuc: 0.9063, costPer100: 16.2 },

  { trainSamples: 1400, model: 'LR', f1: 0.7234, prAuc: 0.8259, rocAuc: 0.91, costPer100: 14.0 },
  { trainSamples: 1400, model: 'RF', f1: 0.88, prAuc: 0.8374, rocAuc: 0.9415, costPer100: 12.857 },
  { trainSamples: 1400, model: 'QSVM', f1: 0.5167, prAuc: 0.582, rocAuc: 0.8619, costPer100: 22.429 },
  { trainSamples: 1400, model: 'Two-Stage Tuned', f1: 0.7586, prAuc: 0.8334, rocAuc: 0.9149, costPer100: 14.571 },
]

export interface SweepBRow {
  label: string
  fraudPct: string
  lrPrAuc: string
  rfPrAuc: string
  qsvmPrAuc: string
  twoStagePrAuc: string
  guardrailedCost100: string
  highlight?: boolean
}

// Sweep B — Fixed 350 train vs. test size scaling (real data/creditcard.csv)
export const sweepBData: SweepBRow[] = [
  { label: '50 test tx', fraudPct: '6.00%', lrPrAuc: '0.6894', rfPrAuc: '0.6989', qsvmPrAuc: '0.7436', twoStagePrAuc: '0.6894', guardrailedCost100: '20.00' },
  { label: '150 test tx', fraudPct: '6.00%', lrPrAuc: '0.9145', rfPrAuc: '0.8970', qsvmPrAuc: '0.6875', twoStagePrAuc: '0.9201', guardrailedCost100: '6.67', highlight: true },
  { label: '500 test tx', fraudPct: '6.00%', lrPrAuc: '0.8072', rfPrAuc: '0.8215', qsvmPrAuc: '0.5670', twoStagePrAuc: '0.8215', guardrailedCost100: '16.00' },
  { label: '1,500 test tx', fraudPct: '6.00%', lrPrAuc: '0.8798', rfPrAuc: '0.8792', qsvmPrAuc: '0.6906', twoStagePrAuc: '0.8839', guardrailedCost100: '10.87' },
  { label: '5,000 test tx', fraudPct: '1.96%', lrPrAuc: '0.8748', rfPrAuc: '0.8494', qsvmPrAuc: '0.4639', twoStagePrAuc: '0.8770', guardrailedCost100: '3.60' },
  { label: 'Full 227,845 / 56,962 (ref)', fraudPct: '0.172%', lrPrAuc: '0.7156', rfPrAuc: '0.7512', qsvmPrAuc: '—', twoStagePrAuc: '—', guardrailedCost100: '—' },
]
