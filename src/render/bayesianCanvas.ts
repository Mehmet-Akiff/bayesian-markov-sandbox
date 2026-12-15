import {
  BetaPosteriorSummary,
  betaPdf,
  regularizedIncompleteBeta,
} from '../math/bayesian';

export interface BayesianPlotState {
  alpha0: number;
  beta0: number;
  successes: number;
  trials: number;
  posterior: BetaPosteriorSummary;
}

export class BayesianInferenceCanvas {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private state: BayesianPlotState | null = null;
  private hoverX: number | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D Canvas context unavailable');
    this.ctx = ctx;

    this.canvas.addEventListener('pointermove', (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const padL = 48;
      const padR = 20;
      const rel = (ev.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR);
      if (rel >= 0 && rel <= 1) {
        this.hoverX = rel;
      } else {
        this.hoverX = null;
      }
      this.render();
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.hoverX = null;
      this.render();
    });
  }

  public update(state: BayesianPlotState): void {
    this.state = state;
    this.render();
  }

  public render(): void {
    if (!this.state) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const cw = Math.max(120, Math.floor(rect.width * dpr));
    const ch = Math.max(120, Math.floor(rect.height * dpr));
    if (this.canvas.width !== cw || this.canvas.height !== ch) {
      this.canvas.width = cw;
      this.canvas.height = ch;
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const width = rect.width;
    const height = rect.height;
    ctx.clearRect(0, 0, width, height);

    const padL = 48;
    const padR = 20;
    const padT = 26;
    const padB = 34;
    const plotW = Math.max(40, width - padL - padR);
    const plotH = Math.max(40, height - padT - padB);

    const { alpha0, beta0, successes, trials, posterior } = this.state;
    const samples = 240;
    const xs: number[] = [];
    const priorY: number[] = [];
    const postY: number[] = [];
    const likRaw: number[] = [];

    let maxY = 1.2;
    let maxLik = 0;

    for (let i = 0; i <= samples; i++) {
      const x = 0.002 + (i / samples) * 0.996;
      xs.push(x);
      const pr = Math.min(25, betaPdf(x, alpha0, beta0));
      const po = Math.min(25, betaPdf(x, posterior.alpha, posterior.beta));
      priorY.push(pr);
      postY.push(po);
      if (pr > maxY) maxY = pr;
      if (po > maxY) maxY = po;

      const lk =
        trials > 0
          ? Math.exp(
              successes * Math.log(x) + (trials - successes) * Math.log(1 - x),
            )
          : 1;
      likRaw.push(lk);
      if (lk > maxLik) maxLik = lk;
    }

    const scaleY = maxY * 1.12;
    const toPxX = (x: number): number => padL + x * plotW;
    const toPxY = (y: number): number => padT + plotH - (y / scaleY) * plotH;

    // Gridlines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    ctx.lineWidth = 1;
    for (let t = 0; t <= 4; t++) {
      const x = padL + (t / 4) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText((t * 0.25).toFixed(2), x, padT + plotH + 16);
    }

    for (let r = 0; r <= 4; r++) {
      const yVal = (r / 4) * scaleY;
      const py = toPxY(yVal);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(yVal.toFixed(1), padL - 6, py + 3);
    }

    // 95% Credible Interval shaded area under posterior
    const { lower, upper } = posterior.ci95;
    ctx.save();
    ctx.beginPath();
    let started = false;
    for (let i = 0; i <= samples; i++) {
      const x = xs[i];
      if (x >= lower && x <= upper) {
        const px = toPxX(x);
        const py = toPxY(postY[i]);
        if (!started) {
          ctx.moveTo(px, toPxY(0));
          ctx.lineTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
    }
    if (started) {
      ctx.lineTo(toPxX(upper), toPxY(0));
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
      grad.addColorStop(0, 'rgba(34, 211, 238, 0.36)');
      grad.addColorStop(1, 'rgba(16, 185, 129, 0.08)');
      ctx.fillStyle = grad;
      ctx.fill();
    }
    ctx.restore();

    // Likelihood scaled to 70% of maxY
    if (trials > 0 && maxLik > 0) {
      ctx.save();
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      for (let i = 0; i <= samples; i++) {
        const px = toPxX(xs[i]);
        const py = toPxY((likRaw[i] / maxLik) * (maxY * 0.72));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Prior curve
    ctx.save();
    ctx.strokeStyle = '#a855f7';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    for (let i = 0; i <= samples; i++) {
      const px = toPxX(xs[i]);
      const py = toPxY(priorY[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // Posterior curve
    ctx.save();
    ctx.strokeStyle = '#22d3ee';
    ctx.shadowColor = '#22d3ee';
    ctx.shadowBlur = 10;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let i = 0; i <= samples; i++) {
      const px = toPxX(xs[i]);
      const py = toPxY(postY[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // CI bounds & mean line
    const drawVMarker = (xVal: number, color: string, label: string): void => {
      const px = toPxX(xVal);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(label, px, padT - 8);
      ctx.restore();
    };

    drawVMarker(lower, '#10b981', `2.5%: ${lower.toFixed(3)}`);
    drawVMarker(upper, '#10b981', `97.5%: ${upper.toFixed(3)}`);
    drawVMarker(posterior.mean, '#f8fafc', `μ=${posterior.mean.toFixed(3)}`);

    // Legend
    ctx.save();
    ctx.font = '11px system-ui, sans-serif';
    ctx.textAlign = 'left';
    const legendItems: Array<[string, string]> = [
      ['Posterior Beta', '#22d3ee'],
      ['Prior Beta', '#a855f7'],
      ['Scaled Likelihood', '#f59e0b'],
      ['95% Equal-Tailed CI', '#10b981'],
    ];
    let lx = padL + 10;
    for (const [text, col] of legendItems) {
      ctx.fillStyle = col;
      ctx.fillRect(lx, padT + 8, 10, 3);
      ctx.fillStyle = '#cbd5e1';
      ctx.fillText(text, lx + 14, padT + 13);
      lx += ctx.measureText(text).width + 30;
    }
    ctx.restore();

    // Hover crosshair
    if (this.hoverX !== null) {
      const x = Math.max(0.001, Math.min(0.999, this.hoverX));
      const pdf = betaPdf(x, posterior.alpha, posterior.beta);
      const cdf = regularizedIncompleteBeta(x, posterior.alpha, posterior.beta);
      const px = toPxX(x);

      ctx.save();
      ctx.strokeStyle = 'rgba(248, 250, 252, 0.4)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();

      const boxX = Math.min(width - 175, Math.max(padL + 8, px + 10));
      const boxY = padT + 26;
      ctx.fillStyle = 'rgba(7, 11, 20, 0.9)';
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.45)';
      ctx.fillRect(boxX, boxY, 165, 58);
      ctx.strokeRect(boxX, boxY, 165, 58);

      ctx.fillStyle = '#e2e8f0';
      ctx.font = '11px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`θ   = ${x.toFixed(4)}`, boxX + 8, boxY + 16);
      ctx.fillText(`PDF = ${pdf.toFixed(4)}`, boxX + 8, boxY + 33);
      ctx.fillText(`CDF = ${cdf.toFixed(4)}`, boxX + 8, boxY + 50);
      ctx.restore();
    }
  }
}
