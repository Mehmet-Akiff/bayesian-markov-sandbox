import './style.css';
import {
  MARKOV_PRESETS,
  MarkovStateNode,
  StationaryResult,
  normalizeTransitionMatrix,
  solveStationaryDistribution,
  validateTransitionMatrix,
} from './math/markov';
import { updateBetaBinomial } from './math/bayesian';
import {
  birthdayExactProbability,
  gamblersRuinExact,
  montyHallExact,
  simulateBirthdayTrial,
  simulateGamblersRuinTrial,
  simulateMontyHallTrial,
} from './math/paradoxes';
import { MarkovGraphCanvas } from './render/markovCanvas';
import { BayesianInferenceCanvas } from './render/bayesianCanvas';
import { ParadoxRacerCanvas, ParadoxSeriesPoint } from './render/paradoxCanvas';

type TabId = 'markov' | 'bayesian' | 'paradox';

const STATE_PALETTE = ['#22d3ee', '#a855f7', '#10b981', '#f59e0b', '#f43f5e', '#38bdf8'];

const app = document.querySelector<HTMLDivElement>('#app');
if (!app) throw new Error('Missing #app root element');

app.innerHTML = `
<div class="app-shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">P(θ)</div>
      <div>
        <h1>Bayesian &amp; Markov Sandbox</h1>
        <p>Stochastic state graphs, Beta-Binomial conjugate inference &amp; Monte Carlo paradox racing</p>
      </div>
    </div>
    <nav class="tab-strip" aria-label="Sandbox modules">
      <button class="tab-btn active" data-tab="markov">Markov Chain Studio</button>
      <button class="tab-btn" data-tab="bayesian">Beta-Binomial Updater</button>
      <button class="tab-btn" data-tab="paradox">Paradox Monte Carlo Racer</button>
    </nav>
  </header>

  <!-- MARKOV MODULE -->
  <section id="tab-markov" class="workspace-grid">
    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Draggable State Graph &amp; Particle Flows <span id="mk-status-pill" class="pill ok">Row-Stochastic</span></h2>
        <div class="controls-row">
          <button id="mk-toggle-run" class="btn primary">Pause Flow</button>
          <button id="mk-reset-walk" class="btn">Reset Walk</button>
          <button id="mk-add-state" class="btn emerald">+ State</button>
          <button id="mk-remove-state" class="btn">- State</button>
        </div>
      </div>
      <div class="canvas-frame">
        <canvas id="mk-graph-canvas"></canvas>
        <div class="canvas-hint">Drag any state node to rearrange topology · Glowing token traces random walk</div>
      </div>
      <div class="panel-header">
        <span class="panel-title" style="font-size:0.84rem">Power Iteration Convergence ‖π(t+1) − π(t)‖₁ &lt; 10⁻¹⁰</span>
        <span id="mk-conv-badge" class="pill">Converged</span>
      </div>
      <div class="canvas-frame short">
        <canvas id="mk-spark-canvas"></canvas>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Transition Matrix P &amp; Stationary π</h2>
        <div class="controls-row">
          <select id="mk-preset-select" class="btn" aria-label="Markov Preset">
            ${MARKOV_PRESETS.map((p) => `<option value="${p.id}">${p.name}</option>`).join('')}
          </select>
          <button id="mk-normalize-btn" class="btn violet">Normalize Rows</button>
        </div>
      </div>
      <div class="matrix-table-wrap" id="mk-matrix-wrap"></div>
      <div class="metrics-grid">
        <div class="metric-box">
          <div class="metric-label">Iterations</div>
          <div class="metric-value cyan" id="mk-iters">0</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Final ‖Δ‖₁</div>
          <div class="metric-value emerald" id="mk-delta">0</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Walk Steps</div>
          <div class="metric-value violet" id="mk-walk-steps">0</div>
        </div>
      </div>
      <div>
        <div class="panel-title" style="font-size:0.84rem; margin-bottom:8px;">Stationary Distribution π (Exact Power Iteration)</div>
        <div id="mk-stationary-bars" class="stationary-bars"></div>
      </div>
    </div>
  </section>

  <!-- BAYESIAN MODULE -->
  <section id="tab-bayesian" class="workspace-grid hidden">
    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Beta-Binomial Conjugate Posterior <span class="pill">Exact Iₓ(α, β) CI</span></h2>
        <div class="controls-row">
          <button id="by-head" class="btn emerald">+1 Success</button>
          <button id="by-tail" class="btn violet">+1 Failure</button>
          <button id="by-burst" class="btn primary">+25 Sim Flips</button>
          <button id="by-reset-data" class="btn">Reset Data</button>
        </div>
      </div>
      <div class="canvas-frame">
        <canvas id="by-canvas"></canvas>
        <div class="canvas-hint">Hover plot to inspect exact θ, Beta PDF, and Regularized Incomplete Beta CDF</div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Prior, Likelihood &amp; Credible Interval</h2>
      </div>
      <div class="control-grid">
        <div class="field">
          <label>Prior α₀ <span class="val" id="by-a0-val">2.0</span></label>
          <input id="by-a0" type="range" min="0.5" max="20" step="0.5" value="2" />
        </div>
        <div class="field">
          <label>Prior β₀ <span class="val" id="by-b0-val">2.0</span></label>
          <input id="by-b0" type="range" min="0.5" max="20" step="0.5" value="2" />
        </div>
        <div class="field">
          <label>Observed Successes k <span class="val" id="by-k-val">14</span></label>
          <input id="by-k" type="range" min="0" max="200" step="1" value="14" />
        </div>
        <div class="field">
          <label>Observed Trials n <span class="val" id="by-n-val">20</span></label>
          <input id="by-n" type="range" min="0" max="200" step="1" value="20" />
        </div>
        <div class="field">
          <label>True Sim Rate θ* <span class="val" id="by-true-val">0.65</span></label>
          <input id="by-true" type="range" min="0.05" max="0.95" step="0.05" value="0.65" />
        </div>
      </div>
      <div class="metrics-grid">
        <div class="metric-box">
          <div class="metric-label">Posterior (α, β)</div>
          <div class="metric-value cyan" id="by-post-params">(16.0, 8.0)</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Posterior Mean E[θ|D]</div>
          <div class="metric-value" id="by-mean">0.6667</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Posterior Mode (MAP)</div>
          <div class="metric-value violet" id="by-mode">0.6818</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">95% Equal-Tailed CI</div>
          <div class="metric-value emerald" id="by-ci">[0.472, 0.834]</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Std Dev σ</div>
          <div class="metric-value" id="by-sd">0.0943</div>
        </div>
      </div>
    </div>
  </section>

  <!-- PARADOX MODULE -->
  <section id="tab-paradox" class="workspace-grid hidden">
    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Monte Carlo Convergence Racer <span class="pill" id="px-trial-pill">0 trials</span></h2>
        <div class="controls-row">
          <button id="px-toggle-race" class="btn primary">Start Race</button>
          <button id="px-burst" class="btn emerald">+1,000 Trials</button>
          <button id="px-reset" class="btn">Reset Race</button>
        </div>
      </div>
      <div class="canvas-frame">
        <canvas id="px-canvas"></canvas>
      </div>
      <div id="px-door-strip" class="door-strip hidden"></div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Paradox Configuration &amp; Analytical Laws</h2>
      </div>
      <div class="controls-row">
        <button class="btn primary px-mode-btn" data-px="monty">N-Door Monty Hall</button>
        <button class="btn px-mode-btn" data-px="birthday">Birthday Paradox</button>
        <button class="btn px-mode-btn" data-px="ruin">Gambler's Ruin</button>
      </div>
      <div id="px-controls" class="control-grid"></div>
      <div class="metrics-grid" id="px-metrics"></div>
    </div>
  </section>
</div>
`;

// ---------------- TAB NAVIGATION ----------------
const tabButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.tab-btn'));
let activeTab: TabId = 'markov';

function switchTab(tab: TabId): void {
  activeTab = tab;
  tabButtons.forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  document.getElementById('tab-markov')?.classList.toggle('hidden', tab !== 'markov');
  document.getElementById('tab-bayesian')?.classList.toggle('hidden', tab !== 'bayesian');
  document.getElementById('tab-paradox')?.classList.toggle('hidden', tab !== 'paradox');
  if (tab === 'bayesian') renderBayesian();
  if (tab === 'paradox') renderParadoxCanvas();
}

tabButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    const t = btn.dataset.tab as TabId | undefined;
    if (t) switchTab(t);
  });
});

// ---------------- 1. MARKOV CHAIN STUDIO ----------------
let mkStates: MarkovStateNode[] = MARKOV_PRESETS[0].states.map((s) => ({ ...s }));
let mkMatrix: number[][] = MARKOV_PRESETS[0].matrix.map((r) => [...r]);
let mkResult: StationaryResult | null = null;
let mkRunning = true;

const mkGraphCanvasEl = document.getElementById('mk-graph-canvas') as HTMLCanvasElement;
const mkSparkCanvasEl = document.getElementById('mk-spark-canvas') as HTMLCanvasElement;
const mkRenderer = new MarkovGraphCanvas(mkGraphCanvasEl, mkSparkCanvasEl);

function refreshMarkovModel(): void {
  const check = validateTransitionMatrix(mkMatrix, 1e-4);
  const statusPill = document.getElementById('mk-status-pill')!;
  const convBadge = document.getElementById('mk-conv-badge')!;
  const itersEl = document.getElementById('mk-iters')!;
  const deltaEl = document.getElementById('mk-delta')!;
  const barsEl = document.getElementById('mk-stationary-bars')!;

  if (check.valid) {
    statusPill.textContent = 'Row-Stochastic';
    statusPill.className = 'pill ok';
    mkResult = solveStationaryDistribution(mkMatrix, 1e-10, 20000);
    convBadge.textContent = mkResult.converged
      ? `Converged (${mkResult.iterations} iters)`
      : 'Periodic / Slow';
    convBadge.className = mkResult.converged ? 'pill ok' : 'pill warn';
    itersEl.textContent = String(mkResult.iterations);
    deltaEl.textContent = mkResult.lastDeltaL1.toExponential(2);
  } else {
    statusPill.textContent = check.reason ?? 'Invalid Matrix';
    statusPill.className = 'pill warn';
    mkResult = null;
    convBadge.textContent = 'Awaiting Valid Rows';
    convBadge.className = 'pill warn';
    itersEl.textContent = '—';
    deltaEl.textContent = '—';
  }

  mkRenderer.setModel(mkStates, mkMatrix, mkResult);

  const pi = mkResult ? mkResult.stationary : new Array(mkStates.length).fill(0);
  barsEl.innerHTML = mkStates
    .map((s, idx) => {
      const pct = (pi[idx] * 100).toFixed(2);
      return `
        <div class="bar-row">
          <span style="color:${s.color}">${s.label}</span>
          <div class="bar-track">
            <div class="bar-fill" style="width:${Math.min(100, pi[idx] * 100)}%; background:${s.color}"></div>
          </div>
          <span>${pct}%</span>
        </div>
      `;
    })
    .join('');
}

function renderMarkovTable(): void {
  const wrap = document.getElementById('mk-matrix-wrap')!;
  const n = mkStates.length;
  let html = `<table class="matrix-table"><thead><tr><th>From \\ To</th>`;
  for (let j = 0; j < n; j++) {
    html += `<th style="color:${mkStates[j].color}">${mkStates[j].label}</th>`;
  }
  html += `<th>Σ</th></tr></thead><tbody>`;
  for (let i = 0; i < n; i++) {
    const rowSum = mkMatrix[i].reduce((a, b) => a + b, 0);
    const sumOk = Math.abs(rowSum - 1) <= 1e-4;
    html += `<tr><th style="color:${mkStates[i].color}">${mkStates[i].label}</th>`;
    for (let j = 0; j < n; j++) {
      html += `<td><input class="matrix-input" type="number" step="0.05" min="0" max="1" data-row="${i}" data-col="${j}" value="${Number(mkMatrix[i][j].toFixed(3))}" /></td>`;
    }
    html += `<td style="color:${sumOk ? '#10b981' : '#f43f5e'}">${rowSum.toFixed(2)}</td></tr>`;
  }
  html += `</tbody></table>`;
  wrap.innerHTML = html;

  wrap.querySelectorAll<HTMLInputElement>('.matrix-input').forEach((inp) => {
    inp.addEventListener('change', () => {
      const r = Number(inp.dataset.row);
      const c = Number(inp.dataset.col);
      const val = Number(inp.value);
      mkMatrix[r][c] = Number.isFinite(val) && val >= 0 ? val : 0;
      renderMarkovTable();
      refreshMarkovModel();
    });
  });
}

document.getElementById('mk-preset-select')?.addEventListener('change', (ev) => {
  const id = (ev.target as HTMLSelectElement).value;
  const preset = MARKOV_PRESETS.find((p) => p.id === id);
  if (!preset) return;
  mkStates = preset.states.map((s) => ({ ...s }));
  mkMatrix = preset.matrix.map((r) => [...r]);
  mkRenderer.resetWalk();
  renderMarkovTable();
  refreshMarkovModel();
});

document.getElementById('mk-normalize-btn')?.addEventListener('click', () => {
  mkMatrix = normalizeTransitionMatrix(mkMatrix);
  renderMarkovTable();
  refreshMarkovModel();
});

document.getElementById('mk-toggle-run')?.addEventListener('click', (ev) => {
  mkRunning = !mkRunning;
  mkRenderer.setRunning(mkRunning);
  (ev.target as HTMLButtonElement).textContent = mkRunning ? 'Pause Flow' : 'Resume Flow';
});

document.getElementById('mk-reset-walk')?.addEventListener('click', () => {
  mkRenderer.resetWalk();
});

document.getElementById('mk-add-state')?.addEventListener('click', () => {
  if (mkStates.length >= 6) return;
  const idx = mkStates.length;
  const angle = (idx / 6) * Math.PI * 2;
  mkStates.push({
    id: `S${idx}`,
    label: `S${idx}`,
    x: 0.5 + 0.3 * Math.cos(angle),
    y: 0.5 + 0.3 * Math.sin(angle),
    color: STATE_PALETTE[idx % STATE_PALETTE.length],
  });
  mkMatrix.forEach((row) => row.push(0.1));
  const newRow = new Array<number>(mkStates.length).fill(1 / mkStates.length);
  mkMatrix.push(newRow);
  mkMatrix = normalizeTransitionMatrix(mkMatrix);
  mkRenderer.resetWalk();
  renderMarkovTable();
  refreshMarkovModel();
});

document.getElementById('mk-remove-state')?.addEventListener('click', () => {
  if (mkStates.length <= 2) return;
  mkStates.pop();
  mkMatrix.pop();
  mkMatrix.forEach((row) => row.pop());
  mkMatrix = normalizeTransitionMatrix(mkMatrix);
  mkRenderer.resetWalk();
  renderMarkovTable();
  refreshMarkovModel();
});

renderMarkovTable();
refreshMarkovModel();

// ---------------- 2. BETA-BINOMIAL UPDATER ----------------
const byCanvasEl = document.getElementById('by-canvas') as HTMLCanvasElement;
const byRenderer = new BayesianInferenceCanvas(byCanvasEl);

const byA0 = document.getElementById('by-a0') as HTMLInputElement;
const byB0 = document.getElementById('by-b0') as HTMLInputElement;
const byK = document.getElementById('by-k') as HTMLInputElement;
const byN = document.getElementById('by-n') as HTMLInputElement;
const byTrue = document.getElementById('by-true') as HTMLInputElement;

function renderBayesian(): void {
  const alpha0 = Number(byA0.value);
  const beta0 = Number(byB0.value);
  let trials = Number(byN.value);
  let successes = Number(byK.value);
  if (successes > trials) {
    successes = trials;
    byK.value = String(successes);
  }
  byK.max = String(Math.max(200, trials));

  document.getElementById('by-a0-val')!.textContent = alpha0.toFixed(1);
  document.getElementById('by-b0-val')!.textContent = beta0.toFixed(1);
  document.getElementById('by-k-val')!.textContent = String(successes);
  document.getElementById('by-n-val')!.textContent = String(trials);
  document.getElementById('by-true-val')!.textContent = Number(byTrue.value).toFixed(2);

  const posterior = updateBetaBinomial(alpha0, beta0, successes, trials);
  document.getElementById('by-post-params')!.textContent = `(${posterior.alpha.toFixed(1)}, ${posterior.beta.toFixed(1)})`;
  document.getElementById('by-mean')!.textContent = posterior.mean.toFixed(4);
  document.getElementById('by-mode')!.textContent =
    posterior.mode !== null ? posterior.mode.toFixed(4) : 'Boundary';
  document.getElementById('by-ci')!.textContent = `[${posterior.ci95.lower.toFixed(4)}, ${posterior.ci95.upper.toFixed(4)}]`;
  document.getElementById('by-sd')!.textContent = Math.sqrt(posterior.variance).toFixed(4);

  byRenderer.update({ alpha0, beta0, successes, trials, posterior });
}

[byA0, byB0, byK, byN, byTrue].forEach((el) => {
  el.addEventListener('input', renderBayesian);
});

document.getElementById('by-head')?.addEventListener('click', () => {
  const n = Number(byN.value) + 1;
  const k = Number(byK.value) + 1;
  byN.max = String(Math.max(200, n));
  byK.max = String(Math.max(200, n));
  byN.value = String(n);
  byK.value = String(k);
  renderBayesian();
});

document.getElementById('by-tail')?.addEventListener('click', () => {
  const n = Number(byN.value) + 1;
  byN.max = String(Math.max(200, n));
  byN.value = String(n);
  renderBayesian();
});

document.getElementById('by-burst')?.addEventListener('click', () => {
  const trueP = Number(byTrue.value);
  let hits = 0;
  for (let i = 0; i < 25; i++) {
    if (Math.random() < trueP) hits++;
  }
  const n = Number(byN.value) + 25;
  const k = Number(byK.value) + hits;
  byN.max = String(Math.max(200, n));
  byK.max = String(Math.max(200, n));
  byN.value = String(n);
  byK.value = String(k);
  renderBayesian();
});

document.getElementById('by-reset-data')?.addEventListener('click', () => {
  byN.value = '0';
  byK.value = '0';
  renderBayesian();
});

renderBayesian();

// ---------------- 3. PARADOX MONTE CARLO RACER ----------------
type ParadoxMode = 'monty' | 'birthday' | 'ruin';
let pxMode: ParadoxMode = 'monty';
let pxRunning = false;
let pxTrials = 0;
let pxPrimaryHits = 0;
let pxSecondaryHits = 0;
let pxTotalDuration = 0;
let pxHistory: ParadoxSeriesPoint[] = [];
let pxRuinPath: number[] = [];

// Config values
let mhDoors = 5;
let mhOpened = 2;
let bdGroup = 23;
let grStart = 8;
let grTarget = 20;
let grProb = 0.45;

const pxCanvasEl = document.getElementById('px-canvas') as HTMLCanvasElement;
const pxRenderer = new ParadoxRacerCanvas(pxCanvasEl);

function resetParadoxStats(): void {
  pxTrials = 0;
  pxPrimaryHits = 0;
  pxSecondaryHits = 0;
  pxTotalDuration = 0;
  pxHistory = [];
  pxRuinPath = [grStart];
  renderParadoxMetrics();
  renderParadoxCanvas();
}

function buildParadoxControls(): void {
  const container = document.getElementById('px-controls')!;
  const doorStrip = document.getElementById('px-door-strip')!;

  if (pxMode === 'monty') {
    doorStrip.classList.remove('hidden');
    if (mhOpened > mhDoors - 2) mhOpened = mhDoors - 2;
    container.innerHTML = `
      <div class="field">
        <label>Total Doors N <span class="val" id="px-mh-n-v">${mhDoors}</span></label>
        <input id="px-mh-n" type="range" min="3" max="20" step="1" value="${mhDoors}" />
      </div>
      <div class="field">
        <label>Opened Goat Doors k <span class="val" id="px-mh-k-v">${mhOpened}</span></label>
        <input id="px-mh-k" type="range" min="1" max="${mhDoors - 2}" step="1" value="${mhOpened}" />
      </div>
    `;
    const nIn = document.getElementById('px-mh-n') as HTMLInputElement;
    const kIn = document.getElementById('px-mh-k') as HTMLInputElement;
    nIn.addEventListener('input', () => {
      mhDoors = Number(nIn.value);
      if (mhOpened > mhDoors - 2) mhOpened = mhDoors - 2;
      kIn.max = String(mhDoors - 2);
      kIn.value = String(mhOpened);
      document.getElementById('px-mh-n-v')!.textContent = String(mhDoors);
      document.getElementById('px-mh-k-v')!.textContent = String(mhOpened);
      resetParadoxStats();
    });
    kIn.addEventListener('input', () => {
      mhOpened = Number(kIn.value);
      document.getElementById('px-mh-k-v')!.textContent = String(mhOpened);
      resetParadoxStats();
    });
  } else if (pxMode === 'birthday') {
    doorStrip.classList.add('hidden');
    container.innerHTML = `
      <div class="field">
        <label>Group Size n <span class="val" id="px-bd-n-v">${bdGroup}</span></label>
        <input id="px-bd-n" type="range" min="2" max="80" step="1" value="${bdGroup}" />
      </div>
    `;
    const nIn = document.getElementById('px-bd-n') as HTMLInputElement;
    nIn.addEventListener('input', () => {
      bdGroup = Number(nIn.value);
      document.getElementById('px-bd-n-v')!.textContent = String(bdGroup);
      resetParadoxStats();
    });
  } else {
    doorStrip.classList.add('hidden');
    if (grStart >= grTarget) grStart = Math.max(1, Math.floor(grTarget / 2));
    container.innerHTML = `
      <div class="field">
        <label>Target Fortune N <span class="val" id="px-gr-t-v">${grTarget}</span></label>
        <input id="px-gr-t" type="range" min="6" max="80" step="1" value="${grTarget}" />
      </div>
      <div class="field">
        <label>Start Fortune i <span class="val" id="px-gr-i-v">${grStart}</span></label>
        <input id="px-gr-i" type="range" min="1" max="${grTarget - 1}" step="1" value="${grStart}" />
      </div>
      <div class="field">
        <label>Step Win Prob p <span class="val" id="px-gr-p-v">${grProb.toFixed(2)}</span></label>
        <input id="px-gr-p" type="range" min="0.15" max="0.85" step="0.01" value="${grProb}" />
      </div>
    `;
    const tIn = document.getElementById('px-gr-t') as HTMLInputElement;
    const iIn = document.getElementById('px-gr-i') as HTMLInputElement;
    const pIn = document.getElementById('px-gr-p') as HTMLInputElement;
    tIn.addEventListener('input', () => {
      grTarget = Number(tIn.value);
      if (grStart >= grTarget) grStart = grTarget - 1;
      iIn.max = String(grTarget - 1);
      iIn.value = String(grStart);
      document.getElementById('px-gr-t-v')!.textContent = String(grTarget);
      document.getElementById('px-gr-i-v')!.textContent = String(grStart);
      resetParadoxStats();
    });
    iIn.addEventListener('input', () => {
      grStart = Number(iIn.value);
      document.getElementById('px-gr-i-v')!.textContent = String(grStart);
      resetParadoxStats();
    });
    pIn.addEventListener('input', () => {
      grProb = Number(pIn.value);
      document.getElementById('px-gr-p-v')!.textContent = grProb.toFixed(2);
      resetParadoxStats();
    });
  }
}

function updateDoorPreview(): void {
  const strip = document.getElementById('px-door-strip')!;
  if (pxMode !== 'monty') return;
  const car = Math.floor(Math.random() * mhDoors);
  const pick = Math.floor(Math.random() * mhDoors);
  const goatIndices: number[] = [];
  for (let d = 0; d < mhDoors; d++) {
    if (d !== car && d !== pick) goatIndices.push(d);
  }
  const opened = new Set(goatIndices.slice(0, mhOpened));
  strip.innerHTML = Array.from({ length: mhDoors }, (_, d) => {
    const classes = ['door-chip'];
    if (d === pick) classes.push('pick');
    if (opened.has(d)) classes.push('open');
    if (d === car) classes.push('car');
    const tag = d === car ? '★' : opened.has(d) ? '×' : d === pick ? '●' : '';
    return `<span class="${classes.join(' ')}">D${d + 1}${tag}</span>`;
  }).join('');
}

function stepParadoxBatch(batchSize: number): void {
  for (let i = 0; i < batchSize; i++) {
    pxTrials++;
    if (pxMode === 'monty') {
      if (simulateMontyHallTrial(mhDoors, mhOpened, true)) pxPrimaryHits++;
      if (simulateMontyHallTrial(mhDoors, mhOpened, false)) pxSecondaryHits++;
    } else if (pxMode === 'birthday') {
      if (simulateBirthdayTrial(bdGroup)) pxPrimaryHits++;
    } else {
      if (i === batchSize - 1) {
        // Trace latest trajectory
        let f = grStart;
        const trace = [f];
        let steps = 0;
        while (f > 0 && f < grTarget && steps < 4000) {
          f += Math.random() < grProb ? 1 : -1;
          trace.push(f);
          steps++;
        }
        pxRuinPath = trace;
        if (f >= grTarget) pxPrimaryHits++;
        pxTotalDuration += steps;
      } else {
        const res = simulateGamblersRuinTrial(grStart, grTarget, grProb);
        if (res.won) pxPrimaryHits++;
        pxTotalDuration += res.steps;
      }
    }
  }

  pxHistory.push({
    trial: pxTrials,
    primary: pxPrimaryHits / pxTrials,
    secondary: pxMode === 'monty' ? pxSecondaryHits / pxTrials : undefined,
  });
  if (pxHistory.length > 260) {
    pxHistory = pxHistory.filter((_, idx) => idx % 2 === 0 || idx === pxHistory.length - 1);
  }

  if (pxMode === 'monty') updateDoorPreview();
  renderParadoxMetrics();
  renderParadoxCanvas();
}

function renderParadoxMetrics(): void {
  const metricsEl = document.getElementById('px-metrics')!;
  document.getElementById('px-trial-pill')!.textContent = `${pxTrials.toLocaleString()} trials`;

  const empPrimary = pxTrials > 0 ? `${((pxPrimaryHits / pxTrials) * 100).toFixed(2)}%` : '—';
  const empSecondary = pxTrials > 0 ? `${((pxSecondaryHits / pxTrials) * 100).toFixed(2)}%` : '—';

  if (pxMode === 'monty') {
    const exact = montyHallExact(mhDoors, mhOpened);
    metricsEl.innerHTML = `
      <div class="metric-box"><div class="metric-label">Exact Switch</div><div class="metric-value cyan">${(exact.switch * 100).toFixed(2)}%</div></div>
      <div class="metric-box"><div class="metric-label">Sim Switch</div><div class="metric-value">${empPrimary}</div></div>
      <div class="metric-box"><div class="metric-label">Exact Stay</div><div class="metric-value violet">${(exact.stay * 100).toFixed(2)}%</div></div>
      <div class="metric-box"><div class="metric-label">Sim Stay</div><div class="metric-value">${empSecondary}</div></div>
    `;
  } else if (pxMode === 'birthday') {
    const exact = birthdayExactProbability(bdGroup);
    metricsEl.innerHTML = `
      <div class="metric-box"><div class="metric-label">Exact P(match)</div><div class="metric-value cyan">${(exact * 100).toFixed(2)}%</div></div>
      <div class="metric-box"><div class="metric-label">Simulated P(match)</div><div class="metric-value emerald">${empPrimary}</div></div>
      <div class="metric-box"><div class="metric-label">Pairwise Pairs C(n,2)</div><div class="metric-value">${(bdGroup * (bdGroup - 1)) / 2}</div></div>
    `;
  } else {
    const exact = gamblersRuinExact(grStart, grTarget, grProb);
    const empDur = pxTrials > 0 ? (pxTotalDuration / pxTrials).toFixed(1) : '—';
    metricsEl.innerHTML = `
      <div class="metric-box"><div class="metric-label">Exact P(win)</div><div class="metric-value cyan">${(exact.winProbability * 100).toFixed(2)}%</div></div>
      <div class="metric-box"><div class="metric-label">Sim P(win)</div><div class="metric-value">${empPrimary}</div></div>
      <div class="metric-box"><div class="metric-label">Exact E[T | i]</div><div class="metric-value emerald">${exact.expectedDuration.toFixed(1)}</div></div>
      <div class="metric-box"><div class="metric-label">Sim Mean T</div><div class="metric-value">${empDur}</div></div>
    `;
  }
}

function renderParadoxCanvas(): void {
  if (pxMode === 'monty') {
    const exact = montyHallExact(mhDoors, mhOpened);
    pxRenderer.render({
      mode: 'monty',
      title: `N-Door Monty Hall (N=${mhDoors}, k=${mhOpened} goats opened)`,
      primaryLabel: 'Switch',
      secondaryLabel: 'Stay',
      exactPrimary: exact.switch,
      exactSecondary: exact.stay,
      history: pxHistory,
    });
  } else if (pxMode === 'birthday') {
    const exact = birthdayExactProbability(bdGroup);
    pxRenderer.render({
      mode: 'birthday',
      title: `Birthday Paradox Collision Convergence (n=${bdGroup})`,
      primaryLabel: 'Match',
      exactPrimary: exact,
      history: pxHistory,
    });
  } else {
    const exact = gamblersRuinExact(grStart, grTarget, grProb);
    pxRenderer.render({
      mode: 'ruin',
      title: `Gambler's Ruin Absorption (i=${grStart}, N=${grTarget}, p=${grProb.toFixed(2)})`,
      primaryLabel: 'Win',
      exactPrimary: exact.winProbability,
      history: pxHistory,
      ruinPath: pxRuinPath,
      ruinTarget: grTarget,
    });
  }
}

document.querySelectorAll<HTMLButtonElement>('.px-mode-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.px as ParadoxMode | undefined;
    if (!mode) return;
    pxMode = mode;
    document.querySelectorAll<HTMLButtonElement>('.px-mode-btn').forEach((b) => {
      b.classList.toggle('primary', b.dataset.px === mode);
    });
    buildParadoxControls();
    resetParadoxStats();
    if (mode === 'monty') updateDoorPreview();
  });
});

document.getElementById('px-toggle-race')?.addEventListener('click', (ev) => {
  pxRunning = !pxRunning;
  (ev.target as HTMLButtonElement).textContent = pxRunning ? 'Pause Race' : 'Start Race';
});

document.getElementById('px-burst')?.addEventListener('click', () => {
  stepParadoxBatch(1000);
});

document.getElementById('px-reset')?.addEventListener('click', () => {
  pxRunning = false;
  document.getElementById('px-toggle-race')!.textContent = 'Start Race';
  resetParadoxStats();
});

buildParadoxControls();
updateDoorPreview();
renderParadoxMetrics();
renderParadoxCanvas();

// ---------------- 60 FPS ANIMATION LOOP ----------------
let lastTime = performance.now();
function animate(now: number): void {
  const dt = (now - lastTime) / 1000;
  lastTime = now;

  if (activeTab === 'markov') {
    mkRenderer.tick(dt);
    document.getElementById('mk-walk-steps')!.textContent = String(
      mkRenderer.getTotalWalkSteps(),
    );
  } else if (activeTab === 'paradox' && pxRunning) {
    stepParadoxBatch(40);
  }

  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
