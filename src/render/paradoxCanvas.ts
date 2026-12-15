export interface ParadoxSeriesPoint {
  trial: number;
  primary: number;
  secondary?: number;
}

export interface ParadoxRenderConfig {
  mode: 'monty' | 'birthday' | 'ruin';
  title: string;
  primaryLabel: string;
  secondaryLabel?: string;
  exactPrimary: number;
  exactSecondary?: number;
  history: ParadoxSeriesPoint[];
  ruinPath?: number[];
  ruinTarget?: number;
}

export class ParadoxRacerCanvas {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D Canvas context unavailable');
    this.ctx = ctx;
  }

  public render(cfg: ParadoxRenderConfig): void {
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

    const padL = 52;
    const padR = 20;
    const padT = 30;
    const hasSubChart = cfg.mode === 'ruin' && cfg.ruinPath && cfg.ruinPath.length > 1;
    const mainH = hasSubChart ? (height - padT - 44) * 0.6 : height - padT - 34;
    const plotW = Math.max(40, width - padL - padR);

    // Probability convergence frame (0..1)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (i / 4) * mainH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(((4 - i) * 0.25).toFixed(2), padL - 8, y + 3);
    }

    const toY = (prob: number): number =>
      padT + (1 - Math.max(0, Math.min(1, prob))) * mainH;

    // Exact reference lines
    const drawRef = (val: number, color: string, label: string): void => {
      const py = toY(val);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(label, padL + plotW - 4, py - 5);
      ctx.restore();
    };

    drawRef(
      cfg.exactPrimary,
      'rgba(34, 211, 238, 0.7)',
      `Exact ${cfg.primaryLabel}: ${(cfg.exactPrimary * 100).toFixed(2)}%`,
    );
    if (cfg.exactSecondary !== undefined && cfg.secondaryLabel) {
      drawRef(
        cfg.exactSecondary,
        'rgba(168, 85, 247, 0.7)',
        `Exact ${cfg.secondaryLabel}: ${(cfg.exactSecondary * 100).toFixed(2)}%`,
      );
    }

    // Empirical convergence curves
    if (cfg.history.length >= 2) {
      const maxTrial = cfg.history[cfg.history.length - 1].trial;
      const minTrial = cfg.history[0].trial;
      const span = Math.max(1, maxTrial - minTrial);

      const drawSeries = (
        getter: (pt: ParadoxSeriesPoint) => number | undefined,
        color: string,
      ): void => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.shadowColor = color;
        ctx.shadowBlur = 8;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        let started = false;
        for (const pt of cfg.history) {
          const v = getter(pt);
          if (v === undefined) continue;
          const x = padL + ((pt.trial - minTrial) / span) * plotW;
          const y = toY(v);
          if (!started) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
        ctx.restore();
      };

      if (cfg.exactSecondary !== undefined) {
        drawSeries((p) => p.secondary, '#a855f7');
      }
      drawSeries((p) => p.primary, '#22d3ee');
    } else {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(
        'Press "Run Race" or "+1000 Trials" to race Monte Carlo convergence against exact theory',
        padL + plotW / 2,
        padT + mainH / 2,
      );
    }

    // Optional bottom subchart for Gambler's Ruin wealth trajectory
    if (hasSubChart && cfg.ruinPath && cfg.ruinTarget) {
      const subTop = padT + mainH + 26;
      const subH = height - subTop - 16;
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
      ctx.strokeRect(padL, subTop, plotW, subH);

      ctx.fillStyle = '#94a3b8';
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`Latest Wealth Trajectory (0 → ${cfg.ruinTarget})`, padL + 6, subTop + 14);

      const path = cfg.ruinPath;
      const target = cfg.ruinTarget;
      ctx.save();
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      path.forEach((wVal, idx) => {
        const x = padL + (idx / Math.max(1, path.length - 1)) * plotW;
        const y = subTop + subH - (wVal / target) * subH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Header label
    ctx.fillStyle = '#e2e8f0';
    ctx.font = 'bold 12px system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(cfg.title, padL, 18);
  }
}
