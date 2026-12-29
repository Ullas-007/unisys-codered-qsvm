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

// Verified 6-model benchmark on 3,000 train (180 fraud) / 750 test (45 fraud)
export const modelResults: ModelResult[] = [
  {
    model: 'Logistic Regression (Calibrated)',
    short: 'LR',
    tp: 40, tn: 705, fp: 0, fn: 5,
    precision: 1.0, recall: 0.8889, f1: 0.9412,
    rocAuc: 0.9758, prAuc: 0.9484,
    runtime_s: 3.2095, threshold: 0.5, expectedCost: 50.0,
    escalationRate: null, fallbackCount: 0, p95LatencyMs: 6.098,
  },
  {
    model: 'Two-Stage (LR + QSVM)',
    short: 'LR+QSVM',
    tp: 42, tn: 697, fp: 8, fn: 3,
    precision: 0.84, recall: 0.9333, f1: 0.8842,
    rocAuc: 0.9758, prAuc: 0.9484,
    runtime_s: 96.8276, threshold: 0.0513, expectedCost: 38.0,
    escalationRate: null, fallbackCount: 0, p95LatencyMs: 5.82,
  },
  {
    model: 'XGBoost (Calibrated)',
    short: 'XGB',
    tp: 42, tn: 704, fp: 1, fn: 3,
    precision: 0.9767, recall: 0.9333, f1: 0.9545,
    rocAuc: 0.9657, prAuc: 0.9409,
    runtime_s: 9.0989, threshold: 0.5, expectedCost: 31.0,
    escalationRate: null, fallbackCount: 0, p95LatencyMs: 10.902,
  },
  {
    model: 'Two-Stage (XGBoost + QSVM)',
    short: 'XGB+QSVM',
    tp: 42, tn: 687, fp: 18, fn: 3,
    precision: 0.7, recall: 0.9333, f1: 0.8,
    rocAuc: 0.9657, prAuc: 0.9404,
    runtime_s: 123.2475, threshold: 0.0229, expectedCost: 48.0,
    escalationRate: null, fallbackCount: 0, p95LatencyMs: 9.821,
  },
  {
    model: 'Soft Voting (LR 0.25 + XGB 0.75)',
    short: 'Voting',
    tp: 41, tn: 704, fp: 1, fn: 4,
    precision: 0.9762, recall: 0.9111, f1: 0.9425,
    rocAuc: 0.9731, prAuc: 0.946,
    runtime_s: 10.1531, threshold: 0.5, expectedCost: 41.0,
    escalationRate: null, fallbackCount: 0, p95LatencyMs: 15.117,
  },
  {
    model: 'Two-Stage (Soft Voting + QSVM)',
    short: 'Vote+QSVM',
    tp: 42, tn: 699, fp: 6, fn: 3,
    precision: 0.875, recall: 0.9333, f1: 0.9032,
    rocAuc: 0.973, prAuc: 0.9455,
    runtime_s: 135.1406, threshold: 0.073, expectedCost: 36.0,
    escalationRate: null, fallbackCount: 0, p95LatencyMs: 15.621,
  },
]

// Verified 6-model HQNN benchmark on 3,000 train (180 fraud) / 750 test (45 fraud)
export const hqnnModelResults: ModelResult[] = [
  {
    model: 'Logistic Regression (Calibrated)',
    short: 'LR',
    tp: 40, tn: 705, fp: 0, fn: 5,
    precision: 1.0, recall: 0.8889, f1: 0.9412,
    rocAuc: 0.9758, prAuc: 0.9484,
    runtime_s: 0.2692, threshold: 0.5, expectedCost: 50.0,
    escalationRate: 0.0, fallbackCount: 0, p95LatencyMs: 6.045,
  },
  {
    model: 'Two-Stage (LR + HQNN)',
    short: 'LR+HQNN',
    tp: 42, tn: 698, fp: 7, fn: 3,
    precision: 0.8571, recall: 0.9333, f1: 0.8936,
    rocAuc: 0.9758, prAuc: 0.9484,
    runtime_s: 240.543, threshold: 0.0533, expectedCost: 37.0,
    escalationRate: 0.0053, fallbackCount: 0, p95LatencyMs: 5.561,
  },
  {
    model: 'XGBoost (Calibrated)',
    short: 'XGB',
    tp: 42, tn: 704, fp: 1, fn: 3,
    precision: 0.9767, recall: 0.9333, f1: 0.9545,
    rocAuc: 0.9657, prAuc: 0.9409,
    runtime_s: 1.7994, threshold: 0.5, expectedCost: 31.0,
    escalationRate: 0.0, fallbackCount: 0, p95LatencyMs: 10.555,
  },
  {
    model: 'Two-Stage (XGBoost + HQNN)',
    short: 'XGB+HQNN',
    tp: 42, tn: 702, fp: 3, fn: 3,
    precision: 0.9333, recall: 0.9333, f1: 0.9333,
    rocAuc: 0.9657, prAuc: 0.9404,
    runtime_s: 247.2254, threshold: 0.163, expectedCost: 33.0,
    escalationRate: 0.004, fallbackCount: 0, p95LatencyMs: 9.029,
  },
  {
    model: 'Soft Voting (LR 0.25 + XGB 0.75)',
    short: 'Voting',
    tp: 41, tn: 704, fp: 1, fn: 4,
    precision: 0.9762, recall: 0.9111, f1: 0.9425,
    rocAuc: 0.9731, prAuc: 0.946,
    runtime_s: 2.0902, threshold: 0.5, expectedCost: 41.0,
    escalationRate: 0.0, fallbackCount: 0, p95LatencyMs: 14.395,
  },
  {
    model: 'Two-Stage (Soft Voting + HQNN)',
    short: 'Vote+HQNN',
    tp: 42, tn: 702, fp: 3, fn: 3,
    precision: 0.9333, recall: 0.9333, f1: 0.9333,
    rocAuc: 0.973, prAuc: 0.945,
    runtime_s: 251.4553, threshold: 0.148, expectedCost: 33.0,
    escalationRate: 0.0053, fallbackCount: 0, p95LatencyMs: 14.445,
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
