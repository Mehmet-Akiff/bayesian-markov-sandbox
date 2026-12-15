import { describe, expect, it } from 'vitest';
import {
  normalizeTransitionMatrix,
  sampleNextState,
  solveStationaryDistribution,
  validateTransitionMatrix,
} from '../src/math/markov';
import {
  betaPdf,
  betaQuantile,
  credibleInterval,
  lnGamma,
  regularizedIncompleteBeta,
  updateBetaBinomial,
} from '../src/math/bayesian';
import {
  birthdayExactProbability,
  gamblersRuinExact,
  montyHallExact,
  simulateBirthdayTrial,
  simulateGamblersRuinTrial,
  simulateMontyHallTrial,
} from '../src/math/paradoxes';

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('Markov Chain math kernel', () => {
  it('validates row-stochastic matrices and rejects invalid ones', () => {
    const valid = [
      [0.7, 0.3],
      [0.4, 0.6],
    ];
    expect(validateTransitionMatrix(valid).valid).toBe(true);

    const badSum = [
      [0.7, 0.2],
      [0.4, 0.6],
    ];
    expect(validateTransitionMatrix(badSum).valid).toBe(false);

    const negative = [
      [-0.1, 1.1],
      [0.5, 0.5],
    ];
    expect(validateTransitionMatrix(negative).valid).toBe(false);
  });

  it('normalizes non-negative weights into an exact row-stochastic matrix', () => {
    const normalized = normalizeTransitionMatrix([
      [2, 3, 5],
      [0, 0, 0],
      [1, 1, 2],
    ]);
    expect(normalized[0][0]).toBeCloseTo(0.2, 12);
    expect(normalized[0][1]).toBeCloseTo(0.3, 12);
    expect(normalized[0][2]).toBeCloseTo(0.5, 12);
    expect(normalized[1][1]).toBeCloseTo(1.0, 12);
    // Zero row falls back to self-loop; must be row-stochastic
    expect(validateTransitionMatrix(normalized).valid).toBe(true);
  });

  it('converges via power iteration to ||delta||_1 < 1e-10 for ergodic chains', () => {
    const P = [
      [0.7, 0.2, 0.1],
      [0.3, 0.4, 0.3],
      [0.2, 0.3, 0.5],
    ];
    const result = solveStationaryDistribution(P, 1e-10, 10000);
    expect(result.converged).toBe(true);
    expect(result.lastDeltaL1).toBeLessThan(1e-10);

    // Verify pi * P = pi
    const pi = result.stationary;
    const sumPi = pi.reduce((a, b) => a + b, 0);
    expect(sumPi).toBeCloseTo(1.0, 10);
    for (let j = 0; j < 3; j++) {
      let nextJ = 0;
      for (let i = 0; i < 3; i++) {
        nextJ += pi[i] * P[i][j];
      }
      expect(nextJ).toBeCloseTo(pi[j], 9);
    }
  });

  it('samples next state consistently with row probabilities', () => {
    const rng = createSeededRng(42);
    const P = [
      [0.1, 0.9],
      [0.8, 0.2],
    ];
    let toOne = 0;
    const trials = 4000;
    for (let i = 0; i < trials; i++) {
      if (sampleNextState(P, 0, rng) === 1) toOne++;
    }
    expect(toOne / trials).toBeCloseTo(0.9, 1);
  });
});

describe('Beta-Binomial Bayesian inference kernel', () => {
  it('computes lnGamma accurately at integer and half-integer points', () => {
    expect(Math.exp(lnGamma(1))).toBeCloseTo(1, 10);
    expect(Math.exp(lnGamma(5))).toBeCloseTo(24, 9);
    expect(Math.exp(lnGamma(0.5))).toBeCloseTo(Math.sqrt(Math.PI), 10);
  });

  it('computes exact Beta PDF and conjugate update', () => {
    // Beta(1, 1) is Uniform(0, 1)
    expect(betaPdf(0.37, 1, 1)).toBeCloseTo(1, 10);
    // Beta(2, 2) at x=0.5 is 6 * 0.5 * 0.5 = 1.5
    expect(betaPdf(0.5, 2, 2)).toBeCloseTo(1.5, 10);

    const post = updateBetaBinomial(2, 3, 7, 10);
    expect(post.alpha).toBe(9);
    expect(post.beta).toBe(6);
    expect(post.mean).toBeCloseTo(9 / 15, 10);
    expect(post.mode).toBeCloseTo((9 - 1) / (9 + 6 - 2), 10);
  });

  it('computes regularized incomplete Beta and 95% equal-tailed credible interval to 1e-8', () => {
    // Symmetric Beta(5, 5): median is 0.5
    expect(regularizedIncompleteBeta(0.5, 5, 5)).toBeCloseTo(0.5, 10);
    // Beta(2, 1): CDF is x^2 -> quantile at 0.25 is 0.5
    expect(betaQuantile(0.25, 2, 1, 1e-10)).toBeCloseTo(0.5, 8);

    const ci = credibleInterval(12, 8, 0.95, 1e-8);
    expect(regularizedIncompleteBeta(ci.lower, 12, 8)).toBeCloseTo(0.025, 8);
    expect(regularizedIncompleteBeta(ci.upper, 12, 8)).toBeCloseTo(0.975, 8);
    expect(ci.lower).toBeLessThan(ci.upper);
  });
});

describe('Classic probability paradoxes kernel', () => {
  it('computes exact N-door Monty Hall stay and switch probabilities', () => {
    const classic = montyHallExact(3, 1);
    expect(classic.stay).toBeCloseTo(1 / 3, 12);
    expect(classic.switch).toBeCloseTo(2 / 3, 12);

    const tenDoors = montyHallExact(10, 5);
    expect(tenDoors.stay).toBeCloseTo(1 / 10, 12);
    expect(tenDoors.switch).toBeCloseTo(9 / (10 * 4), 12);

    const rng = createSeededRng(101);
    let winsSwitch = 0;
    const runs = 3000;
    for (let i = 0; i < runs; i++) {
      if (simulateMontyHallTrial(5, 2, true, rng)) winsSwitch++;
    }
    expect(winsSwitch / runs).toBeCloseTo(montyHallExact(5, 2).switch, 1);
  });

  it('computes exact Birthday Paradox probability', () => {
    expect(birthdayExactProbability(1)).toBe(0);
    expect(birthdayExactProbability(23)).toBeCloseTo(0.5072972343, 8);
    expect(birthdayExactProbability(366)).toBe(1);

    const rng = createSeededRng(202);
    let matches = 0;
    const runs = 3000;
    for (let i = 0; i < runs; i++) {
      if (simulateBirthdayTrial(23, rng)) matches++;
    }
    expect(matches / runs).toBeCloseTo(birthdayExactProbability(23), 1);
  });

  it('computes exact Gamblers Ruin win probability and expected duration including overflow-safe p < 0.5', () => {
    // Fair game p = 0.5
    const fair = gamblersRuinExact(5, 12, 0.5);
    expect(fair.winProbability).toBeCloseTo(5 / 12, 12);
    expect(fair.expectedDuration).toBeCloseTo(5 * 7, 12);

    // Biased p > 0.5
    const fav = gamblersRuinExact(3, 10, 0.6);
    const qp = 0.4 / 0.6;
    const expectedFav = (1 - Math.pow(qp, 3)) / (1 - Math.pow(qp, 10));
    expect(fav.winProbability).toBeCloseTo(expectedFav, 10);

    // Overflow-safe p < 0.5 for large N = 500
    const unfavLarge = gamblersRuinExact(250, 500, 0.4);
    expect(Number.isFinite(unfavLarge.winProbability)).toBe(true);
    expect(Number.isFinite(unfavLarge.expectedDuration)).toBe(true);
    expect(unfavLarge.winProbability).toBeGreaterThanOrEqual(0);
    expect(unfavLarge.winProbability).toBeLessThan(1e-20);
    expect(unfavLarge.expectedDuration).toBeCloseTo(250 / (0.6 - 0.4), 6);

    // Small unfav check against Monte Carlo
    const unfavSmall = gamblersRuinExact(4, 10, 0.45);
    const rng = createSeededRng(303);
    let wins = 0;
    let totalSteps = 0;
    const runs = 3000;
    for (let i = 0; i < runs; i++) {
      const res = simulateGamblersRuinTrial(4, 10, 0.45, rng);
      if (res.won) wins++;
      totalSteps += res.steps;
    }
    expect(wins / runs).toBeCloseTo(unfavSmall.winProbability, 1);
    expect(totalSteps / runs).toBeCloseTo(unfavSmall.expectedDuration, 0);
  });
});
