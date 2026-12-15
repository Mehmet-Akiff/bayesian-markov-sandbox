const LANCZOS_G = 7;
const LANCZOS_COEFFS = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
];

export interface CredibleInterval {
  lower: number;
  upper: number;
  level: number;
}

export interface BetaPosteriorSummary {
  alpha: number;
  beta: number;
  mean: number;
  mode: number | null;
  variance: number;
  ci95: CredibleInterval;
}

export function lnGamma(z: number): number {
  if (z <= 0) {
    throw new Error(`lnGamma requires z > 0, got ${z}`);
  }
  if (z < 0.5) {
    return (
      Math.log(Math.PI) -
      Math.log(Math.sin(Math.PI * z)) -
      lnGamma(1 - z)
    );
  }
  const zm1 = z - 1;
  let x = LANCZOS_COEFFS[0];
  for (let i = 1; i < LANCZOS_COEFFS.length; i++) {
    x += LANCZOS_COEFFS[i] / (zm1 + i);
  }
  const t = zm1 + LANCZOS_G + 0.5;
  return (
    0.5 * Math.log(2 * Math.PI) +
    (zm1 + 0.5) * Math.log(t) -
    t +
    Math.log(x)
  );
}

export function lnBeta(alpha: number, beta: number): number {
  return lnGamma(alpha) + lnGamma(beta) - lnGamma(alpha + beta);
}

export function betaPdf(x: number, alpha: number, beta: number): number {
  if (alpha <= 0 || beta <= 0) {
    throw new Error('Beta parameters alpha and beta must be positive');
  }
  if (x < 0 || x > 1) return 0;
  if (x === 0) {
    if (alpha < 1) return Infinity;
    if (alpha === 1) return beta;
    return 0;
  }
  if (x === 1) {
    if (beta < 1) return Infinity;
    if (beta === 1) return alpha;
    return 0;
  }
  const logVal =
    (alpha - 1) * Math.log(x) +
    (beta - 1) * Math.log(1 - x) -
    lnBeta(alpha, beta);
  return Math.exp(logVal);
}

function betacf(a: number, b: number, x: number): number {
  const MAXIT = 300;
  const EPS = 3e-14;
  const FPMIN = 1e-30;

  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;

  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

export function regularizedIncompleteBeta(
  x: number,
  alpha: number,
  beta: number,
): number {
  if (alpha <= 0 || beta <= 0) {
    throw new Error('Beta parameters alpha and beta must be positive');
  }
  if (x <= 0) return 0;
  if (x >= 1) return 1;

  const bt = Math.exp(
    lnGamma(alpha + beta) -
      lnGamma(alpha) -
      lnGamma(beta) +
      alpha * Math.log(x) +
      beta * Math.log(1 - x),
  );

  if (x < (alpha + 1) / (alpha + beta + 2)) {
    return (bt * betacf(alpha, beta, x)) / alpha;
  }
  return 1 - (bt * betacf(beta, alpha, 1 - x)) / beta;
}

export function betaQuantile(
  p: number,
  alpha: number,
  beta: number,
  tol = 1e-10,
): number {
  if (p <= 0) return 0;
  if (p >= 1) return 1;

  let lo = 0;
  let hi = 1;
  let x = alpha / (alpha + beta);
  if (x <= 0 || x >= 1) x = 0.5;

  for (let iter = 0; iter < 120; iter++) {
    const cdf = regularizedIncompleteBeta(x, alpha, beta);
    const err = cdf - p;
    if (Math.abs(err) <= tol * 0.1 || hi - lo <= tol * 0.5) {
      return x;
    }
    if (err < 0) {
      lo = x;
    } else {
      hi = x;
    }

    const pdf = betaPdf(x, alpha, beta);
    if (pdf > 1e-15 && Number.isFinite(pdf)) {
      const newton = x - err / pdf;
      if (newton > lo && newton < hi) {
        x = newton;
        continue;
      }
    }
    x = 0.5 * (lo + hi);
  }
  return x;
}

export function credibleInterval(
  alpha: number,
  beta: number,
  level = 0.95,
  tol = 1e-8,
): CredibleInterval {
  const tail = (1 - level) / 2;
  return {
    lower: betaQuantile(tail, alpha, beta, tol),
    upper: betaQuantile(1 - tail, alpha, beta, tol),
    level,
  };
}

export function updateBetaBinomial(
  alpha0: number,
  beta0: number,
  successes: number,
  trials: number,
): BetaPosteriorSummary {
  if (alpha0 <= 0 || beta0 <= 0) {
    throw new Error('Prior parameters alpha0 and beta0 must be positive');
  }
  if (trials < 0 || successes < 0 || successes > trials) {
    throw new Error('Require 0 <= successes <= trials');
  }
  const alpha = alpha0 + successes;
  const beta = beta0 + (trials - successes);
  const sum = alpha + beta;
  const mean = alpha / sum;
  const mode = alpha > 1 && beta > 1 ? (alpha - 1) / (sum - 2) : null;
  const variance = (alpha * beta) / (sum * sum * (sum + 1));
  const ci95 = credibleInterval(alpha, beta, 0.95, 1e-9);
  return { alpha, beta, mean, mode, variance, ci95 };
}
