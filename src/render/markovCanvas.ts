import {
  MarkovStateNode,
  StationaryResult,
  sampleNextState,
} from '../math/markov';

interface EdgeParticle {
  from: number;
  to: number;
  progress: number;
  speed: number;
  color: string;
}

export class MarkovGraphCanvas {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private sparkCanvas: HTMLCanvasElement;
  private sparkCtx: CanvasRenderingContext2D;
  private states: MarkovStateNode[] = [];
  private matrix: number[][] = [];
  private stationary: number[] = [];
  private deltaHistory: number[] = [];
  private visitCounts: number[] = [];
  private totalSteps = 0;
  private currentState = 0;
  private particles: EdgeParticle[] = [];
  private draggingIndex: number | null = null;
  private walkerTimer = 0;
  private running = true;
  private onStateChanged?: () => void;

  constructor(
    canvas: HTMLCanvasElement,
    sparkCanvas: HTMLCanvasElement,
    onStateChanged?: () => void,
  ) {
    this.canvas = canvas;
    this.sparkCanvas = sparkCanvas;
    const ctx = canvas.getContext('2d');
    const sCtx = sparkCanvas.getContext('2d');
    if (!ctx || !sCtx) {
      throw new Error('2D Canvas context unavailable');
    }
    this.ctx = ctx;
    this.sparkCtx = sCtx;
    this.onStateChanged = onStateChanged;

    this.attachPointerHandlers();
  }

  public setModel(
    states: MarkovStateNode[],
    matrix: number[][],
    result: StationaryResult | null,
  ): void {
    this.states = states;
    this.matrix = matrix;
    this.stationary = result ? result.stationary : new Array(states.length).fill(0);
    this.deltaHistory = result ? result.deltaHistory : [];
    if (this.visitCounts.length !== states.length) {
      this.visitCounts = new Array(states.length).fill(0);
      this.totalSteps = 0;
      this.currentState = 0;
    }
    this.syncParticles();
  }

  public resetWalk(): void {
    this.visitCounts = new Array(this.states.length).fill(0);
    this.totalSteps = 0;
    this.currentState = 0;
    if (this.visitCounts.length > 0) {
      this.visitCounts[0] = 1;
      this.totalSteps = 1;
    }
  }

  public setRunning(running: boolean): void {
    this.running = running;
  }

  public getEmpiricalDistribution(): number[] {
    if (this.totalSteps === 0) {
      return new Array(this.states.length).fill(0);
    }
    return this.visitCounts.map((c) => c / this.totalSteps);
  }

  public getCurrentState(): number {
    return this.currentState;
  }

  public getTotalWalkSteps(): number {
    return this.totalSteps;
  }

  private syncParticles(): void {
    const desired: EdgeParticle[] = [];
    const n = this.states.length;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const p = this.matrix[i]?.[j] ?? 0;
        if (p < 0.02) continue;
        const count = Math.max(1, Math.round(p * 4));
        for (let k = 0; k < count; k++) {
          desired.push({
            from: i,
            to: j,
            progress: k / count,
            speed: 0.25 + p * 0.45,
            color: this.states[i].color,
          });
        }
      }
    }
    this.particles = desired;
  }

  private attachPointerHandlers(): void {
    const toNorm = (ev: PointerEvent): { nx: number; ny: number } => {
      const rect = this.canvas.getBoundingClientRect();
      return {
        nx: Math.max(0.08, Math.min(0.92, (ev.clientX - rect.left) / rect.width)),
        ny: Math.max(0.1, Math.min(0.9, (ev.clientY - rect.top) / rect.height)),
      };
    };

    this.canvas.addEventListener('pointerdown', (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const px = ev.clientX - rect.left;
      const py = ev.clientY - rect.top;
      for (let i = 0; i < this.states.length; i++) {
        const sx = this.states[i].x * rect.width;
        const sy = this.states[i].y * rect.height;
        if (Math.hypot(px - sx, py - sy) <= 32) {
          this.draggingIndex = i;
          this.canvas.setPointerCapture(ev.pointerId);
          return;
        }
      }
    });

    this.canvas.addEventListener('pointermove', (ev) => {
      if (this.draggingIndex === null) return;
      const { nx, ny } = toNorm(ev);
      this.states[this.draggingIndex].x = nx;
      this.states[this.draggingIndex].y = ny;
      this.onStateChanged?.();
    });

    const release = (ev: PointerEvent): void => {
      if (this.draggingIndex !== null) {
        this.draggingIndex = null;
        if (this.canvas.hasPointerCapture(ev.pointerId)) {
          this.canvas.releasePointerCapture(ev.pointerId);
        }
      }
    };
    this.canvas.addEventListener('pointerup', release);
    this.canvas.addEventListener('pointercancel', release);
  }

  public tick(dtSeconds: number): void {
    const dt = Math.min(0.05, dtSeconds);
    if (this.running && this.states.length > 0 && this.matrix.length === this.states.length) {
      for (const part of this.particles) {
        part.progress += part.speed * dt;
        if (part.progress >= 1) part.progress -= 1;
      }

      this.walkerTimer += dt;
      if (this.walkerTimer >= 0.42) {
        this.walkerTimer = 0;
        try {
          const next = sampleNextState(this.matrix, this.currentState);
          this.currentState = next;
          this.visitCounts[next] = (this.visitCounts[next] ?? 0) + 1;
          this.totalSteps++;
        } catch {
          // Ignore invalid transient matrix while user edits
        }
      }
    }
    this.renderGraph();
    this.renderSparkline();
  }

  private resizeCanvasToDisplay(
    canvas: HTMLCanvasElement,
    ctx: CanvasRenderingContext2D,
  ): { width: number; height: number } {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.floor(rect.width * dpr));
    const h = Math.max(80, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width: rect.width, height: rect.height };
  }

  private renderGraph(): void {
    const { width, height } = this.resizeCanvasToDisplay(this.canvas, this.ctx);
    const ctx = this.ctx;
    ctx.clearRect(0, 0, width, height);

    // Subtle scientific grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.06)';
    ctx.lineWidth = 1;
    for (let x = 32; x < width; x += 32) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let y = 32; y < height; y += 32) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    const n = this.states.length;
    const nodeRadius = 28;
    const positions = this.states.map((s) => ({
      x: s.x * width,
      y: s.y * height,
      state: s,
    }));

    // Draw edges
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const p = this.matrix[i]?.[j] ?? 0;
        if (p < 0.005) continue;
        const from = positions[i];
        const to = positions[j];
        const color = from.state.color;

        if (i === j) {
          // Self loop above node
          const cx = from.x;
          const cy = from.y - nodeRadius - 14;
          ctx.save();
          ctx.strokeStyle = color;
          ctx.globalAlpha = 0.28 + 0.65 * p;
          ctx.lineWidth = 1.2 + 3.2 * p;
          ctx.beginPath();
          ctx.arc(cx, cy, 16, 0.25 * Math.PI, 0.75 * Math.PI, true);
          ctx.stroke();
          ctx.globalAlpha = 0.9;
          ctx.fillStyle = '#e2e8f0';
          ctx.font = '11px ui-monospace, monospace';
          ctx.textAlign = 'center';
          ctx.fillText(p.toFixed(2), cx, cy - 20);
          ctx.restore();
          continue;
        }

        const dx = to.x - from.x;
        const dy = to.y - from.y;
        const dist = Math.hypot(dx, dy) || 1;
        const ux = dx / dist;
        const uy = dy / dist;
        // Normal offset for curved directed edge
        const nx = -uy;
        const ny = ux;
        const curveOffset = Math.min(44, dist * 0.18);

        const startX = from.x + ux * (nodeRadius + 2);
        const startY = from.y + uy * (nodeRadius + 2);
        const endX = to.x - ux * (nodeRadius + 7);
        const endY = to.y - uy * (nodeRadius + 7);
        const ctrlX = (startX + endX) * 0.5 + nx * curveOffset;
        const ctrlY = (startY + endY) * 0.5 + ny * curveOffset;

        ctx.save();
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.22 + 0.68 * p;
        ctx.lineWidth = 1.1 + 3.6 * p;
        ctx.beginPath();
        ctx.moveTo(startX, startY);
        ctx.quadraticCurveTo(ctrlX, ctrlY, endX, endY);
        ctx.stroke();

        // Arrowhead
        const tx = endX - ctrlX;
        const ty = endY - ctrlY;
        const angle = Math.atan2(ty, tx);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(endX, endY);
        ctx.lineTo(endX - 9 * Math.cos(angle - 0.36), endY - 9 * Math.sin(angle - 0.36));
        ctx.lineTo(endX - 9 * Math.cos(angle + 0.36), endY - 9 * Math.sin(angle + 0.36));
        ctx.closePath();
        ctx.fill();

        // Midpoint label
        const labelX = 0.25 * startX + 0.5 * ctrlX + 0.25 * endX;
        const labelY = 0.25 * startY + 0.5 * ctrlY + 0.25 * endY;
        ctx.globalAlpha = 0.92;
        ctx.fillStyle = 'rgba(7, 11, 20, 0.85)';
        ctx.fillRect(labelX - 16, labelY - 8, 32, 15);
        ctx.fillStyle = '#cbd5e1';
        ctx.font = '10.5px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(p.toFixed(2), labelX, labelY);
        ctx.restore();
      }
    }

    // Draw flowing particles along directed edges
    for (const part of this.particles) {
      const from = positions[part.from];
      const to = positions[part.to];
      if (!from || !to) continue;
      let px: number;
      let py: number;
      if (part.from === part.to) {
        const angle = Math.PI * 0.75 + part.progress * Math.PI * 1.5;
        px = from.x + Math.cos(angle) * 16;
        py = from.y - nodeRadius - 14 + Math.sin(angle) * 16;
      } else {
        const dx = to.x - from.x;
        const dy = to.y - from.y;
        const dist = Math.hypot(dx, dy) || 1;
        const ux = dx / dist;
        const uy = dy / dist;
        const nx = -uy;
        const ny = ux;
        const curveOffset = Math.min(44, dist * 0.18);
        const startX = from.x + ux * (nodeRadius + 2);
        const startY = from.y + uy * (nodeRadius + 2);
        const endX = to.x - ux * (nodeRadius + 7);
        const endY = to.y - uy * (nodeRadius + 7);
        const ctrlX = (startX + endX) * 0.5 + nx * curveOffset;
        const ctrlY = (startY + endY) * 0.5 + ny * curveOffset;
        const t = part.progress;
        const mt = 1 - t;
        px = mt * mt * startX + 2 * mt * t * ctrlX + t * t * endX;
        py = mt * mt * startY + 2 * mt * t * ctrlY + t * t * endY;
      }
      ctx.save();
      ctx.shadowColor = part.color;
      ctx.shadowBlur = 10;
      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.arc(px, py, 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Draw state nodes
    const emp = this.getEmpiricalDistribution();
    for (let i = 0; i < n; i++) {
      const pos = positions[i];
      const piVal = this.stationary[i] ?? 0;
      const isCurrent = i === this.currentState;

      // Outer stationary halo
      ctx.save();
      ctx.strokeStyle = pos.state.color;
      ctx.globalAlpha = isCurrent ? 0.95 : 0.35;
      ctx.lineWidth = isCurrent ? 3.5 : 2;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, nodeRadius + 6 + piVal * 12, 0, Math.PI * 2);
      ctx.stroke();

      // Node body
      ctx.globalAlpha = 1;
      ctx.shadowColor = pos.state.color;
      ctx.shadowBlur = isCurrent ? 22 : 10;
      ctx.fillStyle = '#0d1424';
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, nodeRadius, 0, Math.PI * 2);
      ctx.fill();

      ctx.lineWidth = 2.2;
      ctx.strokeStyle = pos.state.color;
      ctx.stroke();

      // Labels
      ctx.shadowBlur = 0;
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 12px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(pos.state.label, pos.x, pos.y - 5);

      ctx.fillStyle = pos.state.color;
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.fillText(`π=${(piVal * 100).toFixed(1)}%`, pos.x, pos.y + 10);

      // Empirical badge below
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`emp ${(emp[i] * 100).toFixed(1)}%`, pos.x, pos.y + nodeRadius + 16);
      ctx.restore();
    }
  }

  private renderSparkline(): void {
    const { width, height } = this.resizeCanvasToDisplay(
      this.sparkCanvas,
      this.sparkCtx,
    );
    const ctx = this.sparkCtx;
    ctx.clearRect(0, 0, width, height);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(40, height - 22);
    ctx.lineTo(width - 12, height - 22);
    ctx.moveTo(40, 12);
    ctx.lineTo(40, height - 22);
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px ui-monospace, monospace';
    ctx.fillText('log10 ||Δ||1', 46, 16);
    ctx.fillText('1e-10', 4, height - 20);
    ctx.fillText('1e0', 12, 20);

    if (this.deltaHistory.length < 2) return;
    const minLog = -11;
    const maxLog = 0.5;
    const plotW = width - 56;
    const plotH = height - 38;

    ctx.save();
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2;
    ctx.beginPath();
    this.deltaHistory.forEach((d, idx) => {
      const logVal = Math.max(minLog, Math.min(maxLog, Math.log10(Math.max(d, 1e-12))));
      const x = 42 + (idx / (this.deltaHistory.length - 1)) * plotW;
      const y = 14 + ((maxLog - logVal) / (maxLog - minLog)) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Threshold 1e-10 line
    const threshY = 14 + ((maxLog - -10) / (maxLog - minLog)) * plotH;
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(42, threshY);
    ctx.lineTo(width - 12, threshY);
    ctx.stroke();
    ctx.restore();
  }
}
