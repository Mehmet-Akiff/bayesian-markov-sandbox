export interface MatrixValidationResult {
  valid: boolean;
  reason?: string;
}

export interface StationaryResult {
  stationary: number[];
  iterations: number;
  converged: boolean;
  lastDeltaL1: number;
  deltaHistory: number[];
}

export interface MarkovStateNode {
  id: string;
  label: string;
  x: number;
  y: number;
  color: string;
}

export interface MarkovPreset {
  id: string;
  name: string;
  description: string;
  states: MarkovStateNode[];
  matrix: number[][];
}

export function validateTransitionMatrix(
  matrix: number[][],
  tol = 1e-6,
): MatrixValidationResult {
  const n = matrix.length;
  if (n === 0) {
    return { valid: false, reason: 'Transition matrix must not be empty' };
  }
  for (let i = 0; i < n; i++) {
    const row = matrix[i];
    if (!Array.isArray(row) || row.length !== n) {
      return { valid: false, reason: `Row ${i} length does not match ${n}` };
    }
    let rowSum = 0;
    for (let j = 0; j < n; j++) {
      const val = row[j];
      if (!Number.isFinite(val) || val < -tol) {
        return {
          valid: false,
          reason: `Invalid entry at (${i}, ${j}): ${val}`,
        };
      }
      rowSum += val;
    }
    if (Math.abs(rowSum - 1.0) > tol) {
      return {
        valid: false,
        reason: `Row ${i} sum is ${rowSum.toFixed(6)}, expected 1.0`,
      };
    }
  }
  return { valid: true };
}

export function normalizeTransitionMatrix(weights: number[][]): number[][] {
  return weights.map((row, i) => {
    const clean = row.map((v) => (Number.isFinite(v) && v > 0 ? v : 0));
    const sum = clean.reduce((acc, v) => acc + v, 0);
    if (sum <= 0) {
      return clean.map((_, j) => (j === i ? 1 : 0));
    }
    return clean.map((v) => v / sum);
  });
}

export function solveStationaryDistribution(
  matrix: number[][],
  tolerance = 1e-10,
  maxIterations = 20000,
): StationaryResult {
  const check = validateTransitionMatrix(matrix, 1e-5);
  if (!check.valid) {
    throw new Error(check.reason ?? 'Invalid transition matrix');
  }

  const n = matrix.length;
  let pi = new Array<number>(n).fill(1 / n);
  let next = new Array<number>(n).fill(0);
  const deltaHistory: number[] = [];
  let lastDeltaL1 = Infinity;
  let iterations = 0;

  for (let iter = 1; iter <= maxIterations; iter++) {
    next.fill(0);
    for (let i = 0; i < n; i++) {
      const pii = pi[i];
      if (pii === 0) continue;
      const row = matrix[i];
      for (let j = 0; j < n; j++) {
        next[j] += pii * row[j];
      }
    }

    // Re-normalize to eliminate tiny floating drift
    let norm = 0;
    for (let j = 0; j < n; j++) norm += next[j];
    if (norm > 0) {
      for (let j = 0; j < n; j++) next[j] /= norm;
    }

    let deltaL1 = 0;
    for (let j = 0; j < n; j++) {
      deltaL1 += Math.abs(next[j] - pi[j]);
    }
    lastDeltaL1 = deltaL1;
    iterations = iter;
    if (iter <= 120 || iter % 10 === 0 || deltaL1 < tolerance) {
      deltaHistory.push(deltaL1);
    }

    const tmp = pi;
    pi = next;
    next = tmp;

    if (deltaL1 < tolerance) {
      return {
        stationary: pi,
        iterations,
        converged: true,
        lastDeltaL1,
        deltaHistory,
      };
    }
  }

  return {
    stationary: pi,
    iterations,
    converged: false,
    lastDeltaL1,
    deltaHistory,
  };
}

export function sampleNextState(
  matrix: number[][],
  currentState: number,
  rng: () => number = Math.random,
): number {
  const row = matrix[currentState];
  if (!row) {
    throw new Error(`Invalid state index: ${currentState}`);
  }
  const u = rng();
  let cumulative = 0;
  for (let j = 0; j < row.length; j++) {
    cumulative += row[j];
    if (u <= cumulative) {
      return j;
    }
  }
  return row.length - 1;
}

export const MARKOV_PRESETS: MarkovPreset[] = [
  {
    id: 'weather',
    name: 'Atmospheric Regimes',
    description: '3-state ergodic weather transition dynamics (Clear, Overcast, Storm).',
    states: [
      { id: 'S0', label: 'Clear', x: 0.25, y: 0.3, color: '#22d3ee' },
      { id: 'S1', label: 'Overcast', x: 0.72, y: 0.28, color: '#a855f7' },
      { id: 'S2', label: 'Storm', x: 0.49, y: 0.76, color: '#10b981' },
    ],
    matrix: [
      [0.65, 0.25, 0.1],
      [0.3, 0.45, 0.25],
      [0.2, 0.4, 0.4],
    ],
  },
  {
    id: 'pagerank',
    name: 'Web Graph Rank',
    description: '4-node directed web surfer chain with teleportation damping.',
    states: [
      { id: 'S0', label: 'Index', x: 0.24, y: 0.26, color: '#22d3ee' },
      { id: 'S1', label: 'Papers', x: 0.74, y: 0.24, color: '#a855f7' },
      { id: 'S2', label: 'Solver', x: 0.76, y: 0.74, color: '#10b981' },
      { id: 'S3', label: 'Archive', x: 0.24, y: 0.74, color: '#f59e0b' },
    ],
    matrix: [
      [0.05, 0.45, 0.45, 0.05],
      [0.15, 0.05, 0.65, 0.15],
      [0.7, 0.1, 0.05, 0.15],
      [0.35, 0.25, 0.35, 0.05],
    ],
  },
  {
    id: 'queue',
    name: 'Server Load Queue',
    description: 'Birth-death load chain transitioning between Idle, Nominal, Burst, and Throttled.',
    states: [
      { id: 'S0', label: 'Idle', x: 0.16, y: 0.52, color: '#10b981' },
      { id: 'S1', label: 'Nominal', x: 0.39, y: 0.3, color: '#22d3ee' },
      { id: 'S2', label: 'Burst', x: 0.63, y: 0.68, color: '#a855f7' },
      { id: 'S3', label: 'Throttled', x: 0.85, y: 0.42, color: '#f43f5e' },
    ],
    matrix: [
      [0.55, 0.4, 0.05, 0.0],
      [0.25, 0.45, 0.25, 0.05],
      [0.05, 0.35, 0.4, 0.2],
      [0.0, 0.15, 0.55, 0.3],
    ],
  },
];
