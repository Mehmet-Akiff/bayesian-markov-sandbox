import { describe, expect, it } from 'vitest';
import {
  MARKOV_PRESETS,
  solveStationaryDistribution,
  validateTransitionMatrix,
} from '../src/math/markov';
import {
  betaPdf,
  credibleInterval,
  regularizedIncompleteBeta,
  updateBetaBinomial,
} from '../src/math/bayesian';
import {
  birthdayExactProbability,
  gamblersRuinExact,
  montyHallExact,
} from '../src/math/paradoxes';

describe('bayesian-markov-sandbox black-box acceptance tests', () => {
  it('imports pure TS math kernels without DOM and solves all Markov presets to ||delta||_1 < 1e-10', () => {
    expect(typeof document).toBe('undefined');

    expect(MARKOV_PRESETS.length).toBeGreaterThanOrEqual(3);
    for (const preset of MARKOV_PRESETS) {
      expect(validateTransitionMatrix(preset.matrix).valid).toBe(true);
      const res = solveStationaryDistribution(preset.matrix, 1e-10, 20000);
      expect(res.converged).toBe(true);
      expect(res.lastDeltaL1).toBeLessThan(1e-10);

      const n = preset.matrix.length;
      const sumPi = res.stationary.reduce((a, b) => a + b, 0);
      expect(sumPi).toBeCloseTo(1.0, 10);

      for (let j = 0; j < n; j++) {
        let nextJ = 0;
        for (let i = 0; i < n; i++) {
          nextJ += res.stationary[i] * preset.matrix[i][j];
        }
        expect(nextJ).toBeCloseTo(res.stationary[j], 9);
      }
    }
  });

  it('computes conjugate Beta-Binomial posteriors and 95% credible intervals accurate to 1e-8', () => {
    for (const [a0, b0, k, n] of [
      [1, 1, 0, 20],
      [1, 1, 20, 20],
      [2, 5, 14, 30],
      [10, 10, 25, 50],
    ]) {
      const post = updateBetaBinomial(a0, b0, k, n);
      expect(post.alpha).toBe(a0 + k);
      expect(post.beta).toBe(b0 + (n - k));
      expect(post.mean).toBeCloseTo(post.alpha / (post.alpha + post.beta), 12);
      expect(post.ci95.lower).toBeLessThan(post.mean);
      expect(post.ci95.upper).toBeGreaterThan(post.mean);

      const cdfLow = regularizedIncompleteBeta(post.ci95.lower, post.alpha, post.beta);
      const cdfHigh = regularizedIncompleteBeta(post.ci95.upper, post.alpha, post.beta);
      expect(cdfLow).toBeCloseTo(0.025, 8);
      expect(cdfHigh).toBeCloseTo(0.975, 8);
    }

    const ci = credibleInterval(4, 12, 0.95, 1e-8);
    expect(ci.upper - ci.lower).toBeGreaterThan(0);
    expect(betaPdf(0.25, 4, 12)).toBeGreaterThan(0);
  });

  it('verifies N-door Monty Hall, Birthday Paradox monotonicity, and overflow-safe Gamblers Ruin (p=0.3, N=200)', () => {
    for (const [N, k] of [
      [3, 1],
      [5, 3],
      [12, 7],
      [20, 18],
    ]) {
      const res = montyHallExact(N, k);
      expect(res.stay).toBeCloseTo(1 / N, 12);
      expect(res.switch).toBeCloseTo((N - 1) / (N * (N - 1 - k)), 12);
      expect(res.switch).toBeGreaterThan(res.stay);
    }

    let prev = birthdayExactProbability(1);
    expect(prev).toBe(0);
    for (let n = 2; n <= 60; n++) {
      const p = birthdayExactProbability(n);
      expect(p).toBeGreaterThan(prev);
      prev = p;
    }
    expect(birthdayExactProbability(23)).toBeGreaterThan(0.5);
    expect(birthdayExactProbability(57)).toBeGreaterThan(0.99);
    expect(birthdayExactProbability(366)).toBe(1);

    // Explicit SPEC / prompt test case: p = 0.3, N = 200 (overflow-safe branch)
    const ruin200 = gamblersRuinExact(100, 200, 0.3);
    const s = 0.3 / 0.7;
    const expectedWin = (Math.pow(s, 100) - Math.pow(s, 200)) / (1 - Math.pow(s, 200));
    expect(Number.isFinite(ruin200.winProbability)).toBe(true);
    expect(Number.isFinite(ruin200.expectedDuration)).toBe(true);
    expect(ruin200.winProbability).toBeCloseTo(expectedWin, 15);
    expect(ruin200.expectedDuration).toBeCloseTo(100 / (0.7 - 0.3), 6);

    // Boundary check near target where win probability is non-negligible for p=0.3, N=200
    const nearGoal = gamblersRuinExact(198, 200, 0.3);
    const expectedNear = (Math.pow(s, 2) - Math.pow(s, 200)) / (1 - Math.pow(s, 200));
    expect(nearGoal.winProbability).toBeCloseTo(expectedNear, 12);
  });
});
