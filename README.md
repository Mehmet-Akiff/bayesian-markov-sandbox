# Bayesian & Markov Sandbox

Interactive dark-mode scientific web laboratory uniting three core stochastic & statistical engines in **TypeScript**, **HTML5 Canvas**, and **Vite** — built with zero external runtime dependencies and pure Node-testable mathematical kernels.

- **Live Demo:** https://mehmet-akiff.github.io/bayesian-markov-sandbox/
- **License:** MIT

## Architecture

```mermaid
flowchart LR
  UI["Dark Neon Scientific UI (src/main.ts)"] --> MK["Markov Graph Canvas (src/render/markovCanvas.ts)"]
  UI --> BY["Bayesian Density Canvas (src/render/bayesianCanvas.ts)"]
  UI --> PX["Paradox Racer Canvas (src/render/paradoxCanvas.ts)"]

  MK --> MKM["src/math/markov.ts\nRow-stochastic validation\nPower iteration ||Δ||₁ < 1e-10"]
  BY --> BYM["src/math/bayesian.ts\nlnGamma + Beta PDF\nLentz Iₓ(α,β) & 95% CI"]
  PX --> PXM["src/math/paradoxes.ts\nN-Door Monty Hall\nBirthday & Overflow-safe Ruin"]

  VIT["Vitest Pure Math Suite (tests/math.test.ts)"] --> MKM
  VIT --> BYM
  VIT --> PXM
```

## Modules & Mathematical Contracts

### 1. Draggable Markov Chain State-Graph Studio
- Interactive node topology on `devicePixelRatio`-aware HTML5 Canvas with curved directed Bezier edges, self-loops, animated transition particles, and a live random-walk token comparing empirical frequencies against $\pi$.
- Row-stochastic validation ($\sum_j P_{ij} = 1$, $P_{ij} \ge 0$) and one-click row normalization.
- Exact power iteration solver $\pi^{(t+1)} = \pi^{(t)} P$ converging to $\|\Delta\|_1 < 10^{-10}$ with live $\log_{10}\|\Delta\|_1$ convergence trace.

### 2. Beta-Binomial Bayesian Inference Updater
- Exact conjugate posterior update $(\alpha_0 + k, \beta_0 + n - k)$.
- Numerically stable $\ln\Gamma(z)$ (Lanczos approximation) and Beta PDF.
- Regularized incomplete Beta $I_x(\alpha, \beta)$ via Lentz's continued fraction and safeguarded Newton-bisection quantile solver for exact **95% equal-tailed credible intervals** to $10^{-8}$.

### 3. Classic Paradox Monte Carlo Racer
- **N-Door Monty Hall** ($N \ge 3$, $1 \le k \le N-2$): empirical switch vs stay convergence against $\frac{N-1}{N(N-1-k)}$ and $\frac{1}{N}$.
- **Birthday Paradox**: exact $P(n) = 1 - \prod_{i=0}^{n-1}(1 - i/365)$ vs live collision sampling.
- **Gambler's Ruin**: exact absorption probability $P_{\text{win}}(i)$ and expected duration $E[T \mid i]$, using the overflow-safe $(p/q)$ formulation $\frac{(p/q)^{N-i} - (p/q)^N}{1 - (p/q)^N}$ when $p < 0.5$.

## Local Development & Verification

```bash
npm install
npm test
npm run build
npm run dev
```
