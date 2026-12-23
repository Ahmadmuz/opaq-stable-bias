(() => {
  'use strict';

  const R = window.RESEARCH;
  if (!R) { console.error('data.js did not load'); return; }

  const NS = 'http://www.w3.org/2000/svg';
  const FSANS = 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
  const FSERIF = '"Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif';
  const FMONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  const C = {
    card: '#fffdf8', ink: '#1b1c1a', soft: '#5d6060', faint: '#85877f',
    grid: '#e6e4dc', grid2: '#efede5', axis: '#bbb8aa',
    accent: '#4e6a41', accentDark: '#2d4027', blue: '#2f6f8f',
    green: '#5e774e', ochre: '#b07c2f', plum: '#8a4b8a',
    coral: '#b6543c', teal: '#4a8a8a', grey: '#9a9aa1'
  };
  const T2 = Object.fromEntries(R.test2.map(r => [r.name, r]));
  const TIP = Object.fromEntries(R.test2.map(r => [r.name, r]));
  let UID = 0;

  // ------------------------------------------------------------ number helpers
  const f3 = v => {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    const a = Math.abs(v).toFixed(3).replace(/^0\./, '.');
    return (v < 0 ? '−' : '') + a;
  };
  const f2 = v => {
    const a = Math.abs(v).toFixed(2).replace(/^0\./, '.');
    return (v < 0 ? '−' : '') + a;
  };
  const signed3 = v => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(3).replace(/^0\./, '.');
  const axisNum = v => {
    let s = Number(v).toFixed(2).replace(/0+$/, '').replace(/\.$/, '');
    if (s === '-0') s = '0';
    return s.replace(/^-/, '−').replace(/^0\./, '.').replace(/^-\./, '−.');
  };
  const sigmoid = x => 1 / (1 + Math.exp(-x));

  // ------------------------------------------------------------ SVG helpers
  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      for (const k in attrs) {
        const v = attrs[k];
        if (v !== undefined && v !== null && v !== '') node.setAttribute(k, v);
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function txt(parent, x, y, text, attrs) {
    const node = el('text', Object.assign({
      x, y, fill: C.ink, 'font-size': 11.5, 'font-family': FSANS
    }, attrs || {}), parent);
    node.textContent = text;
    return node;
  }

  function line(parent, x1, y1, x2, y2, attrs) {
    return el('line', Object.assign({
      x1, y1, x2, y2, stroke: C.soft, 'stroke-width': 1
    }, attrs || {}), parent);
  }

  function ensureScroll(host) {
    if (host.parentElement && !host.parentElement.classList.contains('chart-scroll')) {
      const wrap = document.createElement('div');
      wrap.className = 'chart-scroll';
      host.parentElement.insertBefore(wrap, host);
      wrap.appendChild(host);
    }
  }

  function makeSvg(host, w, h, title, desc, opts) {
    const o = opts || {};
    host.innerHTML = '';
    if (o.minWidth) {
      ensureScroll(host);
      host.style.minWidth = o.minWidth + 'px';
    }
    const svg = el('svg', {
      viewBox: `0 0 ${w} ${h}`, width: w, height: h,
      role: 'img', 'aria-label': title, preserveAspectRatio: 'xMidYMid meet'
    });
    el('title', {}, svg).textContent = title;
    if (desc) el('desc', {}, svg).textContent = desc;
    if (o.bg !== null) el('rect', { x: 0, y: 0, width: w, height: h, fill: o.bg || C.card }, svg);
    host.appendChild(svg);
    return svg;
  }

  function tipify(node, text) {
    if (text) node.setAttribute('data-tip', text);
    return node;
  }

  // ------------------------------------------------------------ tooltip
  function installTooltip() {
    const tip = document.getElementById('tip');
    if (!tip) return;
    const show = e => {
      const t = e.target && e.target.closest ? e.target.closest('[data-tip]') : null;
      if (!t) return;
      tip.textContent = t.getAttribute('data-tip');
      tip.classList.add('on');
      move(e);
    };
    const move = e => {
      const pad = 10;
      const r = tip.getBoundingClientRect();
      let x = e.clientX + 14;
      let y = e.clientY + 16;
      if (x + r.width > window.innerWidth - pad) x = e.clientX - r.width - 12;
      if (y + r.height > window.innerHeight - pad) y = e.clientY - r.height - 12;
      x = Math.max(pad, x);
      y = Math.max(pad, y);
      tip.style.transform = `translate(${x}px, ${y}px)`;
    };
    document.addEventListener('pointerover', show);
    document.addEventListener('pointermove', e => {
      if (tip.classList.contains('on')) move(e);
    });
    document.addEventListener('pointerout', e => {
      const t = e.target && e.target.closest ? e.target.closest('[data-tip]') : null;
      if (!t) return;
      if (e.relatedTarget && t.contains && t.contains(e.relatedTarget)) return;
      tip.classList.remove('on');
    });
    window.addEventListener('scroll', () => tip.classList.remove('on'), { passive: true });
    window.addEventListener('blur', () => tip.classList.remove('on'));
  }

  // ------------------------------------------------------------ generic curve chart
  function curveChart(hostId, cfg) {
    const host = document.getElementById(hostId);
    if (!host) return null;
    const w = cfg.w || 540;
    const h = cfg.h || 330;
    const m = Object.assign({ l: 52, r: 22, t: 22, b: 42 }, cfg.m || {});
    const svg = makeSvg(host, w, h, cfg.title, cfg.desc, { minWidth: cfg.minWidth || 0 });
    const x0 = m.l, x1 = w - m.r, y0 = m.t, y1 = h - m.b;
    const xd = cfg.xDomain, yd = cfg.yDomain;
    const sx = x => x0 + (x - xd[0]) / (xd[1] - xd[0]) * (x1 - x0);
    const sy = y => y1 - (y - yd[0]) / (yd[1] - yd[0]) * (y1 - y0);
    const xf = cfg.xFmt || axisNum;
    const yf = cfg.yFmt || axisNum;

    (cfg.yTicks || []).forEach(yv => {
      line(svg, x0, sy(yv), x1, sy(yv), { stroke: C.grid2, 'stroke-width': 1 });
      txt(svg, x0 - 9, sy(yv) + 4, yf(yv), {
        fill: C.soft, 'font-size': 10.5, 'font-family': FMONO, 'text-anchor': 'end'
      });
    });
    (cfg.xTicks || []).forEach(xv => {
      line(svg, sx(xv), y0, sx(xv), y1, { stroke: C.grid2, 'stroke-width': 1 });
      txt(svg, sx(xv), y1 + 19, xf(xv), {
        fill: C.soft, 'font-size': 10.5, 'font-family': FMONO, 'text-anchor': 'middle'
      });
    });
    line(svg, x0, y1, x1, y1, { stroke: C.axis, 'stroke-width': 1.2 });

    (cfg.refY || []).forEach(r => {
      line(svg, x0, sy(r.y), x1, sy(r.y), {
        stroke: r.color || '#bdb9ab', 'stroke-width': r.width || 1.1,
        'stroke-dasharray': r.dash || '4 5'
      });
    });
    (cfg.refX || []).forEach(r => {
      line(svg, sx(r.x), y0, sx(r.x), y1, {
        stroke: r.color || '#bdb9ab', 'stroke-width': r.width || 1.1,
        'stroke-dasharray': r.dash || '4 5'
      });
    });

    (cfg.series || []).forEach(s => {
      const xa = s.xStart != null ? s.xStart : xd[0];
      const xb = s.xEnd != null ? s.xEnd : xd[1];
      const n = s.N || 260;
      const pts = [];
      for (let i = 0; i <= n; i++) {
        const x = xa + (xb - xa) * i / n;
        let y = s.fn(x);
        if (!Number.isFinite(y)) continue;
        y = Math.max(yd[0], Math.min(yd[1], y));
        pts.push([sx(x), sy(y)]);
      }
      const d = pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(2) + ' ' + p[1].toFixed(2)).join(' ');
      if (s.area) {
        const base = sy(s.base != null ? s.base : yd[0]);
        const d2 = d + ` L ${sx(xb).toFixed(2)} ${base.toFixed(2)} L ${sx(xa).toFixed(2)} ${base.toFixed(2)} Z`;
        el('path', {
          d: d2, fill: s.fill || '#dce8d2', 'fill-opacity': s.fillOpacity != null ? s.fillOpacity : 0.75, stroke: 'none'
        }, svg);
      }
      el('path', {
        d, fill: 'none', stroke: s.color || C.accent, 'stroke-width': s.width || 2.6,
        'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'stroke-dasharray': s.dash || ''
      }, svg);
    });

    (cfg.dots || []).forEach(p => {
      el('circle', {
        cx: sx(p.x), cy: sy(p.y), r: p.r || 4.2, fill: p.color || C.accent,
        stroke: C.card, 'stroke-width': 1.2
      }, svg);
      if (p.label) {
        txt(svg, sx(p.x) + (p.dx || 0), sy(p.y) + (p.dy != null ? p.dy : -9), p.label, {
          fill: p.labelColor || C.ink, 'font-size': p.size || 10.5, 'font-family': FMONO,
          'font-weight': 600, 'text-anchor': p.anchor || 'middle',
          'paint-order': 'stroke', stroke: C.card, 'stroke-width': 3
        });
      }
    });

    (cfg.annotations || []).forEach(a => {
      txt(svg, sx(a.x) + (a.dx || 0), sy(a.y) + (a.dy || 0), a.text, {
        fill: a.color || C.soft, 'font-size': a.size || 10.5, 'font-family': FSANS,
        'font-weight': a.weight || 600, 'text-anchor': a.anchor || 'start',
        'paint-order': a.halo === false ? '' : 'stroke',
        stroke: a.halo === false ? '' : C.card, 'stroke-width': a.halo === false ? 0 : 3
      });
    });
    return svg;
  }

  // ------------------------------------------------------------ hero sparkline
  function drawSpark(hostId) {
    const host = document.getElementById(hostId);
    if (!host) return;
    const w = 160, h = 64;
    const svg = makeSvg(host, w, h, 'Sigmoid sparkline', '', { bg: null });
    const x0 = 4, x1 = 156, y0 = 6, y1 = 58;
    const sx = x => x0 + (x + 6) / 12 * (x1 - x0);
    const sy = y => y1 - y * (y1 - y0);
    const pts = [];
    for (let i = 0; i <= 80; i++) {
      const x = -6 + 12 * i / 80;
      pts.push([sx(x), sy(sigmoid(x))]);
    }
    const d = pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(2) + ' ' + p[1].toFixed(2)).join(' ');
    const area = d + ` L ${x1} ${y1} L ${x0} ${y1} Z`;
    el('path', { d: area, fill: '#ffffff', 'fill-opacity': 0.075 }, svg);
    line(svg, x0, sy(0.5), x1, sy(0.5), { stroke: '#d9e6cb', 'stroke-opacity': 0.3, 'stroke-width': 1, 'stroke-dasharray': '2 4' });
    el('path', { d, fill: 'none', stroke: '#dcebc9', 'stroke-width': 2.6, 'stroke-linecap': 'round' }, svg);
    el('circle', { cx: sx(0), cy: sy(0.5), r: 3.2, fill: '#f6f2e7', stroke: '#2b3e25', 'stroke-width': 1.2 }, svg);
  }

  // ------------------------------------------------------------ generic dot-row chart
  function dotRows(hostId, rows, opts) {
    const host = document.getElementById(hostId);
    if (!host) return null;
    const o = Object.assign({
      w: 540, rowH: 27, left: 200, right: 60, top: 24, bottom: 36,
      xDomain: [0.48, 0.67], ticks: [0.50, 0.55, 0.60, 0.65], tickFmt: f2,
      refLines: [], minWidth: 0, fmt: f3, labelSize: 11.3
    }, opts || {});
    const n = rows.length;
    const h = o.top + n * o.rowH + o.bottom;
    const svg = makeSvg(host, o.w, h, o.title || 'Dot plot', o.desc || '', { minWidth: o.minWidth });
    const x0 = o.left, x1 = o.w - o.right, yTop = o.top, yBot = o.top + n * o.rowH;
    const sx = x => x0 + (x - o.xDomain[0]) / (o.xDomain[1] - o.xDomain[0]) * (x1 - x0);

    o.ticks.forEach(t => {
      line(svg, sx(t), yTop - 4, sx(t), yBot, { stroke: C.grid2, 'stroke-width': 1 });
      txt(svg, sx(t), yBot + 18, o.tickFmt(t), {
        fill: C.soft, 'font-size': 10.5, 'font-family': FMONO, 'text-anchor': 'middle'
      });
    });
    o.refLines.forEach(r => {
      line(svg, sx(r.x), yTop - 5, sx(r.x), yBot, {
        stroke: r.color || C.soft, 'stroke-width': r.width || 1.2,
        'stroke-dasharray': r.dash || '', 'stroke-opacity': r.opacity != null ? r.opacity : 0.85
      });
    });

    rows.forEach((r, i) => {
      const cy = yTop + (i + 0.5) * o.rowH;
      const col = o.color(r);
      const g = el('g', {}, svg);
      if (o.tip) g.setAttribute('data-tip', o.tip(r));
      el('rect', {
        x: 0, y: cy - o.rowH / 2, width: o.w, height: o.rowH,
        fill: '#ffffff', 'fill-opacity': 0, 'pointer-events': 'all'
      }, g);
      txt(g, x0 - 11, cy + 4, r.label, {
        fill: C.ink, 'font-size': o.labelSize, 'font-family': FSANS,
        'font-weight': o.labelWeight || 500, 'text-anchor': 'end'
      });

      const isBase = o.isBaseline && o.isBaseline(r);
      if (isBase) {
        if (r.lo != null && r.hi != null) {
          line(g, sx(r.lo), cy, sx(r.hi), cy, { stroke: '#c4c0b3', 'stroke-width': 1.3 });
        }
        const cx = sx(r.auc);
        el('path', {
          d: `M ${cx - 5} ${cy - 5} L ${cx + 5} ${cy + 5} M ${cx + 5} ${cy - 5} L ${cx - 5} ${cy + 5}`,
          fill: 'none', stroke: col, 'stroke-width': 1.8, 'stroke-linecap': 'round'
        }, g);
        txt(g, sx(r.hi != null ? r.hi : r.auc) + 7, cy + 4, o.fmt(r.auc), {
          fill: C.soft, 'font-size': 10.6, 'font-family': FMONO
        });
        return;
      }

      const fade = o.fade ? !!o.fade(r) : false;
      const ring = o.passRing ? !!o.passRing(r) : false;
      const rad = o.r || 5.2;
      if (r.lo != null && r.hi != null) {
        line(g, sx(r.lo), cy, sx(r.hi), cy, {
          stroke: col, 'stroke-width': r.isRef ? 1.5 : 1.8,
          'stroke-opacity': fade ? 0.45 : 0.55, 'stroke-linecap': 'round'
        });
      }
      const cx = sx(r.auc);
      el('circle', {
        cx, cy, r: rad, fill: col, 'fill-opacity': fade ? 0.55 : 1,
        stroke: C.card, 'stroke-width': 1.2
      }, g);
      if (ring) {
        el('circle', { cx, cy, r: rad + 3.1, fill: 'none', stroke: C.ink, 'stroke-opacity': 0.55, 'stroke-width': 1.15 }, g);
      }
      if (o.doubleRing && o.doubleRing(r)) {
        el('circle', { cx, cy, r: rad + 5.3, fill: 'none', stroke: C.ink, 'stroke-opacity': 0.82, 'stroke-width': 1.2 }, g);
      }
      txt(g, sx(r.hi != null ? r.hi : r.auc) + 7, cy + 4, o.fmt(r.auc), {
        fill: fade ? C.soft : C.ink, 'font-size': 10.6, 'font-family': FMONO,
        'font-weight': fade ? 500 : 600
      });
    });
    return svg;
  }

  // ------------------------------------------------------------ functions section
  function drawFunctions() {
    curveChart('func-sigmoid', {
      title: 'Sigmoid function', desc: 'S curve from 0 to 1, crossing 0.5 at x = 0.',
      w: 540, h: 330, minWidth: 430,
      xDomain: [-8, 8], yDomain: [0, 1],
      xTicks: [-8, -4, 0, 4, 8], yTicks: [0, 0.25, 0.5, 0.75, 1],
      refY: [{ y: 0.5, color: '#b9b5a5', dash: '4 5' }],
      refX: [{ x: 0, color: '#b9b5a5', dash: '4 5' }],
      series: [{ fn: sigmoid, color: C.accent, width: 2.8 }],
      dots: [
        { x: -2, y: sigmoid(-2), label: '0.12', dy: -11 },
        { x: 0, y: 0.5, label: '0.50', dx: 9, dy: -8, anchor: 'start' },
        { x: 2, y: sigmoid(2), label: '0.88', dy: -11 }
      ]
    });

    curveChart('func-tanh', {
      title: 'Tanh function', desc: 'S curve from -1 to 1, crossing zero at x = 0.',
      w: 540, h: 300, minWidth: 400,
      xDomain: [-4, 4], yDomain: [-1.05, 1.05],
      xTicks: [-4, -2, 0, 2, 4], yTicks: [-1, -0.5, 0, 0.5, 1],
      refY: [
        { y: 1, color: '#c9bfd0', dash: '3 4' },
        { y: -1, color: '#c9bfd0', dash: '3 4' },
        { y: 0, color: '#c5c2b5', dash: '4 5' }
      ],
      series: [{ fn: Math.tanh, color: C.plum, width: 2.8 }],
      dots: [{ x: 0, y: 0, r: 3.6, color: C.plum }],
      annotations: [
        { x: 2.25, y: 1, text: '+1', color: C.plum, dy: -5, size: 10 },
        { x: 2.25, y: -1, text: '−1', color: C.plum, dy: -5, size: 10 }
      ]
    });

    curveChart('func-logit', {
      title: 'Logit function', desc: 'Log-odds from near 0 to near 1; crosses zero at p = 0.5.',
      w: 540, h: 300, minWidth: 400,
      xDomain: [0, 1], yDomain: [-5.3, 5.3],
      xTicks: [0.1, 0.5, 0.9], yTicks: [-4, -2, 0, 2, 4],
      refY: [{ y: 0, color: '#c5c2b5', dash: '4 5' }],
      refX: [{ x: 0.5, color: '#c5c2b5', dash: '4 5' }],
      series: [{ fn: p => Math.log(p / (1 - p)), xStart: 0.012, xEnd: 0.988, color: C.blue, width: 2.8 }],
      dots: [{ x: 0.5, y: 0, r: 3.8, color: C.blue, label: 'p = .5 → 0', dx: 9, dy: -9, anchor: 'start' }]
    });

    curveChart('func-loss', {
      title: 'Logistic loss', desc: 'Loss curves for true label 1 and true label 0.',
      w: 540, h: 320, minWidth: 400,
      xDomain: [0.01, 0.99], yDomain: [0, 5],
      xTicks: [0.1, 0.5, 0.9], yTicks: [0, 1, 2, 3, 4, 5],
      series: [
        { fn: p => -Math.log(p), xStart: 0.012, xEnd: 0.988, color: C.accent, width: 2.6 },
        { fn: p => -Math.log(1 - p), xStart: 0.012, xEnd: 0.988, color: C.ochre, width: 2.6 }
      ],
      annotations: [
        { x: 0.62, y: -Math.log(0.62), text: 'true y = 1', color: C.accent, dy: -10 },
        { x: 0.62, y: -Math.log(1 - 0.62), text: 'true y = 0', color: C.ochre, dy: -10 }
      ]
    });

    curveChart('func-ridge', {
      title: 'Ridge penalty', desc: 'Penalty lambda times w squared for lambda 0.1, 1 and 10.',
      w: 540, h: 300, minWidth: 400,
      xDomain: [-1, 1], yDomain: [0, 10.5],
      xTicks: [-1, -0.5, 0, 0.5, 1], yTicks: [0, 2, 4, 6, 8, 10],
      series: [
        { fn: w => 0.1 * w * w, color: C.blue, width: 2.3, N: 140 },
        { fn: w => 1 * w * w, color: C.accent, width: 2.3, N: 140 },
        { fn: w => 10 * w * w, color: C.coral, width: 2.4, N: 140 }
      ],
      annotations: [
        { x: 0.78, y: 0.1 * 0.78 * 0.78, text: 'λ = .1', color: C.blue, dx: 6, dy: -4 },
        { x: 0.78, y: 1 * 0.78 * 0.78, text: 'λ = 1', color: C.accent, dx: 6, dy: -4 },
        { x: 0.78, y: 10 * 0.78 * 0.78, text: 'λ = 10', color: C.coral, dx: 6, dy: -4 }
      ]
    });

    curveChart('func-normal', {
      title: 'Standard normal distribution', desc: 'Bell curve with mean 0 and standard deviation 1.',
      w: 540, h: 320, minWidth: 430,
      xDomain: [-3.6, 3.6], yDomain: [0, 0.44],
      xTicks: [-3, -2, -1, 0, 1, 2, 3], yTicks: [0, 0.1, 0.2, 0.3, 0.4],
      refX: [
        { x: -2, color: '#c9c6b8', dash: '3 4' }, { x: -1, color: '#98a98c', dash: '4 4' },
        { x: 1, color: '#98a98c', dash: '4 4' }, { x: 2, color: '#c9c6b8', dash: '3 4' }
      ],
      series: [{
        fn: x => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI),
        color: C.accent, width: 2.8, area: true, base: 0, fill: '#dbe7d1', fillOpacity: 0.88
      }],
      annotations: [{ x: 0, y: 0.424, text: '68% of the area is between ±1 SD', dx: 0, dy: 0, anchor: 'middle', color: C.soft, size: 10.3, halo: false }]
    });
  }

  // ------------------------------------------------------------ neural-net card diagram
  function drawNNCard(hostId) {
    const host = document.getElementById(hostId);
    if (!host) return;
    const w = 440, h = 236;
    const svg = makeSvg(host, w, h, 'Neural network diagram', '57 input features, one hidden layer of tanh units, one sigmoid output.', { minWidth: 390 });
    const hidX = 220;
    const inR = { x: 12, y: 72, w: 110, h: 90 };
    const outR = { x: 318, y: 72, w: 110, h: 90 };
    const midY = 118;
    const nodeYs = [];
    for (let i = 0; i < 8; i++) nodeYs.push(64 + i * 19);

    el('rect', { x: hidX - 56, y: 46, width: 112, height: 166, rx: 16, fill: '#f6f3e9', stroke: '#e3dfd0', 'stroke-width': 1 }, svg);
    nodeYs.forEach(y => {
      line(svg, inR.x + inR.w, midY, hidX - 7, y, { stroke: '#b8beb2', 'stroke-width': 1, 'stroke-opacity': 0.65 });
      line(svg, hidX + 7, y, outR.x, midY, { stroke: '#b8beb2', 'stroke-width': 1, 'stroke-opacity': 0.5 });
    });
    el('rect', { x: inR.x, y: inR.y, width: inR.w, height: inR.h, rx: 14, fill: '#eef3e8', stroke: '#c8d7bd', 'stroke-width': 1.2 }, svg);
    el('rect', { x: outR.x, y: outR.y, width: outR.w, height: outR.h, rx: 14, fill: '#eef3e8', stroke: '#c8d7bd', 'stroke-width': 1.2 }, svg);

    txt(svg, 67, 23, '57 INPUTS', { fill: C.accent, 'font-size': 9.6, 'font-weight': 700, 'letter-spacing': 0.06, 'text-anchor': 'middle' });
    txt(svg, hidX, 23, 'HIDDEN LAYER', { fill: C.accent, 'font-size': 9.6, 'font-weight': 700, 'letter-spacing': 0.06, 'text-anchor': 'middle' });
    txt(svg, hidX, 38, 'tanh · 8 to 128 units', { fill: C.soft, 'font-size': 9.8, 'text-anchor': 'middle' });
    txt(svg, 373, 23, 'OUTPUT', { fill: C.accent, 'font-size': 9.6, 'font-weight': 700, 'letter-spacing': 0.06, 'text-anchor': 'middle' });

    txt(svg, 67, 110, '57 features', { fill: C.ink, 'font-size': 14, 'font-weight': 650, 'text-anchor': 'middle' });
    txt(svg, 67, 128, 'question facts +', { fill: C.soft, 'font-size': 9.8, 'text-anchor': 'middle' });
    txt(svg, 67, 141, 'other answers', { fill: C.soft, 'font-size': 9.8, 'text-anchor': 'middle' });

    nodeYs.forEach(y => {
      el('circle', { cx: hidX, cy: y, r: 6.4, fill: C.green, stroke: C.card, 'stroke-width': 1.2 }, svg);
    });

    txt(svg, 373, 100, 'sigmoid', { fill: C.ink, 'font-size': 13, 'font-weight': 650, 'text-anchor': 'middle' });
    txt(svg, 373, 115, 'probability p', { fill: C.soft, 'font-size': 9.8, 'text-anchor': 'middle' });
    const cpts = [];
    for (let i = 0; i <= 30; i++) {
      const t = -4 + 8 * i / 30;
      const px = outR.x + 15 + (outR.w - 30) * i / 30;
      const py = 149 - 16 * sigmoid(t);
      cpts.push((i ? 'L' : 'M') + px.toFixed(1) + ' ' + py.toFixed(1));
    }
    el('path', { d: cpts.join(' '), fill: 'none', stroke: C.accent, 'stroke-width': 1.9, 'stroke-linecap': 'round' }, svg);

    txt(svg, w / 2, 226, 'logistic loss · Adam · learning rate .01 · L2 1e-3', {
      fill: C.soft, 'font-size': 9.8, 'text-anchor': 'middle'
    });
  }

  // ------------------------------------------------------------ KNN card schematic
  function drawKnnCard(hostId) {
    const host = document.getElementById(hostId);
    if (!host) return;
    const w = 560, h = 196;
    const svg = makeSvg(host, w, h, '1-D nearest neighbours schematic', 'A query row and a window of 200 nearest training rows on one pull-rank feature.', { minWidth: 380 });
    const x0 = 40, x1 = w - 30, axisY = 136;
    const sx = r => x0 + r * (x1 - x0);
    const wx1 = sx(0.33), wx2 = sx(0.67);
    el('rect', { x: wx1, y: 48, width: wx2 - wx1, height: 94, rx: 10, fill: C.accent, 'fill-opacity': 0.08, stroke: C.accent, 'stroke-width': 1.2, 'stroke-dasharray': '5 4' }, svg);
    txt(svg, (wx1 + wx2) / 2, 65, 'k = 200 nearest rows', { fill: C.accentDark, 'font-size': 10.3, 'font-weight': 650, 'text-anchor': 'middle' });
    line(svg, x0, axisY, x1, axisY, { stroke: C.axis, 'stroke-width': 1.3 });
    el('path', { d: `M ${x1 - 6} ${axisY - 4} L ${x1 + 1} ${axisY} L ${x1 - 6} ${axisY + 4}`, fill: 'none', stroke: C.axis, 'stroke-width': 1.3 }, svg);

    for (let i = 0; i < 34; i++) {
      const rank = 0.028 + 0.944 * ((i * 0.61803398875 + 0.13) % 1);
      const py = 86 + (((i * 37) % 23) / 23) * 36;
      const top = ((i * 5 + 1) % 3) === 0;
      el('circle', { cx: sx(rank), cy: py, r: 3.5, fill: top ? C.accent : '#b6b7ad', stroke: C.card, 'stroke-width': 0.8, 'fill-opacity': 0.9 }, svg);
    }

    const qx = sx(0.5);
    line(svg, qx, 34, qx, 148, { stroke: C.ink, 'stroke-width': 1.2, 'stroke-dasharray': '3 3', 'stroke-opacity': 0.65 });
    el('path', { d: `M ${qx - 5} 34 L ${qx + 5} 34 L ${qx} 43 Z`, fill: C.ink }, svg);
    txt(svg, qx, 24, 'query row', { fill: C.ink, 'font-size': 11, 'font-weight': 650, 'text-anchor': 'middle' });

    [[0, '0'], [0.5, '0.5'], [1, '1.0']].forEach(t => {
      txt(svg, sx(t[0]), 156, t[1], { fill: C.soft, 'font-size': 10.5, 'font-family': FMONO, 'text-anchor': t[0] === 0 ? 'start' : (t[0] === 1 ? 'end' : 'middle') });
    });
    txt(svg, (x0 + x1) / 2, 181, 'other-answer pull rank (0 → 1)', { fill: C.soft, 'font-size': 10.8, 'text-anchor': 'middle' });
  }

  // ------------------------------------------------------------ model family cards
  function drawModelCards() {
    const logisticOrder = [
      ['logistic ridge 1.0 (current)', 'Ridge 1.0 · simple'],
      ['logistic ridge 0.1', 'Ridge 0.1'],
      ['logistic ridge 10', 'Ridge 10'],
      ['logistic, question facts only', 'Question facts only'],
      ['logistic, other answers only', 'Other answers only'],
      ['logistic with squared terms', 'With squared terms']
    ];
    const logRows = logisticOrder.map(item => {
      const r = T2[item[0]];
      return Object.assign({}, r, {
        label: item[1],
        tip: `${r.name}\nAUC ${f3(r.auc)}  [${f3(r.lo)}, ${f3(r.hi)}]\n${r.pass ? 'Passes the rule vs simple' : 'Does not pass the rule'}${r.notes ? '\n' + r.notes : ''}`
      });
    });
    dotRows('card-logistic', logRows, {
      w: 440, rowH: 27, left: 152, right: 40, top: 14, bottom: 32,
      xDomain: [0.48, 0.585], ticks: [0.50, 0.52, 0.54, 0.56, 0.58],
      refLines: [{ x: 0.50, color: C.ink, width: 1.1, dash: '', opacity: 0.7 }],
      minWidth: 390, color: () => C.blue,
      passRing: r => r.pass, fade: r => !r.pass,
      title: 'Logistic regression variants', desc: 'AUC of six logistic regression variants.',
      tip: r => r.tip
    });

    const linearOrder = [
      ['least-squares line', 'Least-squares line'],
      ['linear discriminant (LDA)', 'Linear discriminant (LDA)'],
      ['Gaussian naive Bayes', 'Gaussian naive Bayes']
    ];
    const linRows = linearOrder.map(item => {
      const r = T2[item[0]];
      return Object.assign({}, r, {
        label: item[1],
        tip: `${r.name}\nAUC ${f3(r.auc)}  [${f3(r.lo)}, ${f3(r.hi)}]\nDid not pass the rule${r.notes ? '\n' + r.notes : ''}`
      });
    });
    dotRows('card-linear', linRows, {
      w: 440, rowH: 28, left: 162, right: 42, top: 14, bottom: 32,
      xDomain: [0.50, 0.56], ticks: [0.50, 0.52, 0.54, 0.56],
      refLines: [{ x: 0.50, color: C.ink, width: 1.1, dash: '', opacity: 0.7 }],
      minWidth: 390, color: () => C.blue, fade: () => true,
      title: 'Linear and probabilistic classifiers', desc: 'AUC of least squares, LDA and Gaussian naive Bayes.',
      tip: r => r.tip
    });

    const treeOrder = [
      ['decision stump', 'Decision stump'],
      ['bagged stumps (40)', 'Bagged stumps (40)'],
      ['boosted stumps (60 rounds)', 'Boosted stumps (60)'],
      ['hist GBDT, 31 leaves', 'Hist GBDT, 31 leaves'],
      ['classic GBDT, depth 3', 'Classic GBDT, depth 3'],
      ['CatBoost, depth 4', 'CatBoost, depth 4']
    ];
    const treeRows = treeOrder.map(item => {
      const r = T2[item[0]];
      const st = r.beats_nn ? 'Passes the rule and beats the small net' : (r.pass ? 'Passes the rule vs simple' : 'Did not pass the rule');
      return Object.assign({}, r, {
        label: item[1],
        tip: `${r.name}\nAUC ${f3(r.auc)}  [${f3(r.lo)}, ${f3(r.hi)}]\n${st}`
      });
    });
    dotRows('card-trees', treeRows, {
      w: 440, rowH: 28, left: 170, right: 46, top: 14, bottom: 32,
      xDomain: [0.46, 0.69], ticks: [0.50, 0.55, 0.60, 0.65],
      refLines: [{ x: 0.50, color: C.ink, width: 1.1, dash: '', opacity: 0.7 }],
      minWidth: 390, color: () => C.green,
      passRing: r => r.pass, fade: r => !r.pass,
      title: 'Selected tree models', desc: 'AUC of six selected decision tree and boosted tree models.',
      tip: r => r.tip
    });

    drawNNCard('card-nn');
    drawKnnCard('card-knn');
  }

  // ------------------------------------------------------------ scoring charts
  function drawReliabilityReal() {
    const host = document.getElementById('chart-reliability-real');
    if (!host) return;
    const w = 500, h = 330, m = { l: 46, r: 18, t: 26, b: 48 };
    const svg = makeSvg(host, w, h, 'Study reliability values', 'Each dot is one study\'s mean Pearson correlation r across its question pairs.', { minWidth: 400 });
    const x0 = m.l, x1 = w - m.r, y0 = m.t, y1 = h - m.b;
    const yd = [-0.2, 0.86];
    const sy = y => y1 - (y - yd[0]) / (yd[1] - yd[0]) * (y1 - y0);
    const ticks = [-0.2, 0, 0.2, 0.4, 0.6, 0.8];
    ticks.forEach(t => {
      line(svg, x0, sy(t), x1, sy(t), { stroke: C.grid2, 'stroke-width': 1 });
      txt(svg, x0 - 8, sy(t) + 4, axisNum(t), { fill: C.soft, 'font-size': 10.4, 'font-family': FMONO, 'text-anchor': 'end' });
    });
    line(svg, x0, y1, x1, y1, { stroke: C.axis, 'stroke-width': 1.2 });

    const haloText = (y, text, fill) => txt(svg, x1 - 2, y, text, {
      fill, 'font-size': 10.1, 'font-weight': 650, 'text-anchor': 'end',
      'paint-order': 'stroke', stroke: C.card, 'stroke-width': 3
    });
    line(svg, x0, sy(R.key.rel_mean), x1, sy(R.key.rel_mean), { stroke: C.ink, 'stroke-width': 1.25 });
    line(svg, x0, sy(R.key.rel_published), x1, sy(R.key.rel_published), { stroke: C.blue, 'stroke-width': 1.25, 'stroke-dasharray': '5 4' });
    line(svg, x0, sy(R.key.rel_line), x1, sy(R.key.rel_line), { stroke: C.accent, 'stroke-width': 1.4, 'stroke-dasharray': '5 4' });
    haloText(sy(R.key.rel_line) - 6, 'reliable line .30', C.accent);
    haloText(sy(R.key.rel_published) - 6, 'published average .126', C.blue);
    haloText(sy(R.key.rel_mean) + 13, 'mean .064', C.ink);

    let best = null;
    R.studies.forEach((s, i) => {
      const u = (i * 0.61803398875 + 0.23) % 1;
      const x = x0 + 24 + u * (x1 - x0 - 48);
      const y = sy(s.r);
      const dot = el('circle', {
        cx: x, cy: y, r: 4.2, fill: '#3f728c', 'fill-opacity': 0.82,
        stroke: C.card, 'stroke-width': 0.9
      }, svg);
      tipify(dot, `${s.name}\nr = ${f3(s.r)}\n${s.questions} questions · ${s.people} people · ${s.pairs} pairs`);
      if (!best || s.r > best.s.r) best = { s, x, y };
    });
    if (best) {
      const right = best.x < w - 120;
      txt(svg, best.x + (right ? 8 : -8), best.y - 7, 'highest ' + f3(best.s.r), {
        fill: C.ink, 'font-size': 10.2, 'font-weight': 650,
        'text-anchor': right ? 'start' : 'end', 'paint-order': 'stroke', stroke: C.card, 'stroke-width': 3
      });
    }
    txt(svg, (x0 + x1) / 2, h - 12, '35 studies (jittered left to right)', { fill: C.soft, 'font-size': 10.6, 'text-anchor': 'middle' });
  }

  function drawSimRecovery() {
    const host = document.getElementById('chart-sim-recovery');
    if (!host) return;
    const w = 500, h = 330, m = { l: 48, r: 22, t: 26, b: 48 };
    const svg = makeSvg(host, w, h, 'Simulation recovery', 'Pearson r between planted bias and measured pull rises with questions per person.', { minWidth: 400 });
    const x0 = m.l, x1 = w - m.r, y0 = m.t, y1 = h - m.b;
    const xd = [0, 25.5], yd = [0, 1.02];
    const sx = x => x0 + (x - xd[0]) / (xd[1] - xd[0]) * (x1 - x0);
    const sy = y => y1 - (y - yd[0]) / (yd[1] - yd[0]) * (y1 - y0);
    [0, 0.2, 0.4, 0.6, 0.8, 1].forEach(t => {
      line(svg, x0, sy(t), x1, sy(t), { stroke: C.grid2, 'stroke-width': 1 });
      txt(svg, x0 - 8, sy(t) + 4, axisNum(t), { fill: C.soft, 'font-size': 10.4, 'font-family': FMONO, 'text-anchor': 'end' });
    });
    R.sim.forEach(p => {
      line(svg, sx(p.n), y0, sx(p.n), y1, { stroke: C.grid2, 'stroke-width': 1 });
      txt(svg, sx(p.n), y1 + 19, String(p.n), { fill: C.soft, 'font-size': 10.5, 'font-family': FMONO, 'text-anchor': 'middle' });
    });
    line(svg, x0, y1, x1, y1, { stroke: C.axis, 'stroke-width': 1.2 });
    line(svg, x0, sy(R.key.rel_line), x1, sy(R.key.rel_line), { stroke: C.accent, 'stroke-width': 1.3, 'stroke-dasharray': '5 4' });
    txt(svg, x0 + 6, sy(R.key.rel_line) - 6, 'reliable line .30', { fill: C.accent, 'font-size': 10.1, 'font-weight': 650, 'paint-order': 'stroke', stroke: C.card, 'stroke-width': 3 });

    const pts = R.sim.map(p => [sx(p.n), sy(p.r)]);
    el('path', {
      d: pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(2) + ' ' + p[1].toFixed(2)).join(' '),
      fill: 'none', stroke: C.accent, 'stroke-width': 2.7, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'
    }, svg);
    R.sim.forEach(p => {
      const cx = sx(p.n), cy = sy(p.r);
      const g = el('g', {}, svg);
      g.setAttribute('data-tip', `${p.n} question${p.n === 1 ? '' : 's'} per person\nRecovery r = ${f3(p.r)}\nNew-half r = ${f3(p.r_new_half)}\nAll 4 scores give the same value.`);
      el('circle', { cx, cy, r: 13, fill: '#fff', 'fill-opacity': 0, 'pointer-events': 'all' }, g);
      el('circle', { cx, cy, r: 4.5, fill: C.accent, stroke: C.card, 'stroke-width': 1.2 }, g);
      txt(g, cx, cy - 11, f3(p.r), {
        fill: C.ink, 'font-size': 10.4, 'font-family': FMONO, 'font-weight': 600,
        'text-anchor': 'middle', 'paint-order': 'stroke', stroke: C.card, 'stroke-width': 3
      });
    });
    txt(svg, (x0 + x1) / 2, h - 11, 'Questions per person', { fill: C.soft, 'font-size': 10.6, 'text-anchor': 'middle' });
  }

  function drawAucScale() {
    const rows = [
      { label: 'One earlier answer', auc: R.key.one, lo: R.key.one_lo, hi: R.key.one_hi, color: '#8a8d88', note: 'Baseline' },
      { label: 'Simple logistic', auc: R.key.simple, lo: R.key.simple_lo, hi: R.key.simple_hi, color: C.blue, note: 'Ridge 1.0 model' },
      { label: 'CatBoost depth 4', auc: R.key.cat4, lo: R.key.cat4_lo, hi: R.key.cat4_hi, color: C.green, note: 'Best single model' },
      { label: 'Tuned net (128 / 600)', auc: R.key.net128, lo: R.key.net128_lo, hi: R.key.net128_hi, color: C.plum, note: 'Best neural net' },
      { label: 'S1 stack', auc: R.key.s1, lo: R.key.s1_lo, hi: R.key.s1_hi, color: C.blue, note: 'Stack: CatBoost d4 + tuned net' },
      { label: 'C3 blend', auc: R.key.c3, lo: R.key.c3_lo, hi: R.key.c3_hi, color: C.ochre, note: 'Best point AUC' }
    ];
    dotRows('chart-auc-scale', rows, {
      w: 500, rowH: 27, left: 180, right: 42, top: 14, bottom: 32,
      xDomain: [0.49, 0.70], ticks: [0.50, 0.55, 0.60, 0.65, 0.70],
      refLines: [
        { x: 0.50, color: C.ink, width: 1.1, dash: '', opacity: 0.7 },
        { x: 0.60, color: C.accent, width: 1.3, dash: '5 5', opacity: 0.85 }
      ],
      minWidth: 390, color: r => r.color,
      title: 'Reference AUCs', desc: 'AUC and 95 percent ranges for six reference models.',
      tip: r => `${r.label}\nAUC ${f3(r.auc)}  [${f3(r.lo)}, ${f3(r.hi)}]\n${r.note}`
    });
  }

  function drawScoring() {
    drawReliabilityReal();
    drawSimRecovery();
    drawAucScale();
  }

  // ------------------------------------------------------------ Test 2 race
  function drawTest2() {
    const famColors = { baseline: '#6f736d', linear: C.blue, trees: C.green, knn: C.ochre, neural: C.plum };
    dotRows('chart-test2', R.test2.map(r => Object.assign({}, r, { label: r.name })), {
      w: 900, rowH: 25.5, left: 286, right: 40, top: 26, bottom: 42,
      xDomain: [0.47, 0.72], ticks: [0.48, 0.52, 0.56, 0.60, 0.64, 0.68], tickFmt: f2,
      refLines: [
        { x: 0.50, color: C.ink, width: 1.1, dash: '', opacity: 0.8 },
        { x: 0.55, color: C.soft, width: 1.2, dash: '2 4', opacity: 0.55 },
        { x: 0.60, color: C.accent, width: 1.5, dash: '5 5', opacity: 0.85 }
      ],
      minWidth: 760, color: r => famColors[r.family],
      isBaseline: r => r.kind === 'baseline',
      passRing: r => r.kind === 'model' && r.pass,
      doubleRing: r => !!r.beats_nn,
      fade: r => r.kind === 'model' && !r.pass,
      labelSize: 11.2,
      title: 'AUC of 23 models and 2 baselines', desc: 'Dot plot of the Test 2 model race with 95 percent bootstrap ranges.',
      tip: r => {
        const status = r.kind === 'baseline' ? 'Baseline' : (r.pass ? (r.beats_nn ? 'Passes rule; beats small net' : 'Passes rule vs simple') : 'Did not pass rule');
        return `${r.name}\nAUC ${f3(r.auc)}  [${f3(r.lo)}, ${f3(r.hi)}]\n${r.familyLabel} · ${status}${r.notes ? '\n' + r.notes : ''}`;
      }
    });
  }

  // ------------------------------------------------------------ feature drivers chart
  function drawDrivers() {
    const host = document.getElementById('chart-drivers');
    if (!host) return;
    const w = 440, h = 300, m = { l: 42, r: 16, t: 26, b: 62 };
    const svg = makeSvg(host, w, h, 'AUC by feature subset', 'AUC for three models using all features, question facts only, other answers only, and without anchor position.', { minWidth: 390 });
    const x0 = m.l, x1 = w - m.r, y0 = m.t, y1 = h - m.b;
    const yd = [0.50, 0.66];
    const sy = v => y1 - (v - yd[0]) / (yd[1] - yd[0]) * (y1 - y0);
    [0.52, 0.56, 0.60, 0.64].forEach(t => {
      line(svg, x0, sy(t), x1, sy(t), { stroke: C.grid2, 'stroke-width': 1 });
      txt(svg, x0 - 8, sy(t) + 4, axisNum(t), { fill: C.soft, 'font-size': 10.4, 'font-family': FMONO, 'text-anchor': 'end' });
    });
    line(svg, x0, y1, x1, y1, { stroke: C.axis, 'stroke-width': 1.2 });
    line(svg, x0, sy(0.60), x1, sy(0.60), { stroke: C.accent, 'stroke-width': 1.35, 'stroke-dasharray': '5 5' });

    const series = [
      { key: 'nn8', label: 'Small net (8 / 120)', color: '#b08ab3', dx: -17 },
      { key: 'cat4', label: 'CatBoost depth 4', color: C.green, dx: 0 },
      { key: 'nn128', label: 'Tuned net (128 / 600)', color: '#7a3f80', dx: 17 }
    ];
    let lx = x0;
    series.forEach(s => {
      el('circle', { cx: lx + 4, cy: 12, r: 4.0, fill: s.color }, svg);
      txt(svg, lx + 11, 15.5, s.label, { fill: C.soft, 'font-size': 9.6, 'font-weight': 600 });
      lx += s.key === 'nn8' ? 102 : (s.key === 'cat4' ? 104 : 140);
    });

    const groupW = (x1 - x0) / R.drivers.length;
    R.drivers.forEach((d, i) => {
      const cx = x0 + (i + 0.5) * groupW;
      const vals = series.map(s => d[s.key]);
      line(svg, cx, sy(Math.max.apply(null, vals)), cx, sy(Math.min.apply(null, vals)), {
        stroke: '#d4d1c5', 'stroke-width': 2.2, 'stroke-linecap': 'round'
      });
      series.forEach(s => {
        const val = d[s.key];
        const px = cx + s.dx, py = sy(val);
        const g = el('g', {}, svg);
        g.setAttribute('data-tip', `${d.label} · ${s.label}\nAUC ${f3(val)}`);
        el('circle', { cx: px, cy: py, r: 14, fill: '#fff', 'fill-opacity': 0, 'pointer-events': 'all' }, g);
        el('circle', { cx: px, cy: py, r: 5.2, fill: s.color, stroke: C.card, 'stroke-width': 1.2 }, g);
      });
      const lines = d.key === 'facts' ? ['Question facts', 'only'] : (d.key === 'other' ? ['Other answers', 'only'] : (d.key === 'noanchor' ? ['Without anchor', 'position'] : [d.short]));
      lines.forEach((ln, k) => {
        txt(svg, cx, y1 + 21 + k * 14, ln, { fill: C.soft, 'font-size': 11.1, 'text-anchor': 'middle' });
      });
    });
  }

  // ------------------------------------------------------------ neural-net heatmap
  function lerp(a, b, t) { return a + (b - a) * t; }
  function nnColor(t) {
    t = Math.max(0, Math.min(1, t));
    let a, b, u;
    if (t <= 0.5) { a = [238, 243, 232]; b = [167, 188, 153]; u = t / 0.5; }
    else { a = [167, 188, 153]; b = [52, 78, 44]; u = (t - 0.5) / 0.5; }
    return `rgb(${Math.round(lerp(a[0], b[0], u))},${Math.round(lerp(a[1], b[1], u))},${Math.round(lerp(a[2], b[2], u))})`;
  }

  function drawNNHeatmap() {
    const host = document.getElementById('chart-nn');
    if (!host) return;
    const w = 720, h = 436, m = { l: 88, r: 110, t: 36, b: 58 };
    const svg = makeSvg(host, w, h, 'Neural-net tuning heatmap', 'AUC for 15 settings: hidden units from 8 to 128 and training steps 120, 300 and 600.', { minWidth: 600 });
    const x0 = m.l, x1 = w - m.r, y0 = m.t, y1 = h - m.b;
    const gap = 6, cols = 3, rows = 5;
    const cw = (x1 - x0 - gap * (cols - 1)) / cols;
    const ch = (y1 - y0 - gap * (rows - 1)) / rows;
    const hiddenList = [8, 16, 32, 64, 128], stepList = [120, 300, 600];
    const lookup = Object.fromEntries(R.nnTune.map(r => [`${r.hidden}|${r.steps}`, r]));
    const vals = R.nnTune.map(r => r.auc);
    const lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);

    txt(svg, x0, 18, 'HIDDEN UNITS', { fill: C.soft, 'font-size': 9.8, 'font-weight': 700, 'letter-spacing': 0.08 });
    txt(svg, x1, 18, 'TRAINING STEPS', { fill: C.soft, 'font-size': 9.8, 'font-weight': 700, 'letter-spacing': 0.08, 'text-anchor': 'end' });

    hiddenList.forEach((hid, r) => {
      const rowY = y0 + r * (ch + gap);
      txt(svg, x0 - 12, rowY + ch / 2 + 4, hid + ' units', { fill: C.ink, 'font-size': 11.3, 'font-weight': 550, 'text-anchor': 'end' });
      stepList.forEach((steps, c) => {
        const cell = lookup[`${hid}|${steps}`];
        const t = (cell.auc - lo) / (hi - lo);
        const colX = x0 + c * (cw + gap);
        const rect = el('rect', {
          x: colX, y: rowY, width: cw, height: ch, rx: 9, fill: nnColor(t),
          stroke: cell.best ? C.ink : 'rgba(255,253,248,0.6)', 'stroke-width': cell.best ? 2 : 1
        }, svg);
        tipify(rect, `${hid} hidden units · ${steps} training steps\nAUC ${f3(cell.auc)}  [${f3(cell.lo)}, ${f3(cell.hi)}]\nPasses vs simple; does not beat CatBoost depth 4${cell.best ? '\nBest net setting' : ''}`);
        const dark = t > 0.70;
        txt(svg, colX + cw / 2, rowY + ch / 2 + (cell.best ? 0 : 5), f3(cell.auc), {
          fill: dark ? '#fbf8ee' : C.ink, 'font-size': 15.5, 'font-family': FMONO,
          'font-weight': 650, 'text-anchor': 'middle'
        });
        if (cell.best) {
          txt(svg, colX + cw / 2, rowY + ch / 2 + 17, 'best net', {
            fill: '#fbf8ee', 'font-size': 9.3, 'font-weight': 650, 'text-anchor': 'middle', 'letter-spacing': 0.04
          });
        }
      });
    });
    stepList.forEach((steps, c) => {
      txt(svg, x0 + c * (cw + gap) + cw / 2, y1 + 23, steps + ' steps', { fill: C.soft, 'font-size': 11.1, 'text-anchor': 'middle' });
    });

    const defs = el('defs', {}, svg);
    const grad = el('linearGradient', { id: 'nnGrad', x1: '0', y1: '0', x2: '0', y2: '1' }, defs);
    el('stop', { offset: '0%', 'stop-color': nnColor(1) }, grad);
    el('stop', { offset: '50%', 'stop-color': nnColor(0.5) }, grad);
    el('stop', { offset: '100%', 'stop-color': nnColor(0) }, grad);
    const bx = 648, by = y0 + 6, bh = 150;
    txt(svg, bx, by - 8, 'AUC', { fill: C.soft, 'font-size': 9.8, 'font-weight': 700, 'letter-spacing': 0.08 });
    el('rect', { x: bx, y: by, width: 11, height: bh, rx: 3, fill: 'url(#nnGrad)', stroke: '#d7d4c7', 'stroke-width': 1 }, svg);
    txt(svg, bx + 19, by + 5, f3(hi), { fill: C.soft, 'font-size': 10.2, 'font-family': FMONO });
    txt(svg, bx + 19, by + bh / 2 + 4, f3((hi + lo) / 2), { fill: C.soft, 'font-size': 10.2, 'font-family': FMONO });
    txt(svg, bx + 19, by + bh + 2, f3(lo), { fill: C.soft, 'font-size': 10.2, 'font-family': FMONO });
  }

  // ------------------------------------------------------------ CatBoost tuning
  function drawCatTune() {
    const host = document.getElementById('chart-cat');
    if (!host) return;
    const rows = R.catTune.slice().sort((a, b) => b.auc - a.auc || b.depth - a.depth);
    const w = 930, rowH = 21.5, top = 26, bottom = 44, left = 330, right = 54;
    const n = rows.length, h = top + n * rowH + bottom;
    const svg = makeSvg(host, w, h, 'CatBoost tuning settings', 'AUC for 32 CatBoost settings sorted from high to low, with depth 4 reference.', { minWidth: 820 });
    const x0 = left, x1 = w - right, yTop = top, yBot = top + n * rowH;
    const xd = [0.632, 0.646];
    const sx = x => x0 + (x - xd[0]) / (xd[1] - xd[0]) * (x1 - x0);
    const colors = { 3: C.blue, 4: '#6b8e5b', 5: C.ochre, 6: C.plum, 7: C.coral, 8: C.teal };

    [0.636, 0.638, 0.640, 0.642, 0.644, 0.646].forEach(t => {
      line(svg, sx(t), yTop - 4, sx(t), yBot, { stroke: C.grid2, 'stroke-width': 1 });
      txt(svg, sx(t), yBot + 19, f3(t), { fill: C.soft, 'font-size': 10.4, 'font-family': FMONO, 'text-anchor': 'middle' });
    });
    const refX = sx(R.key.cat4);
    line(svg, refX, yTop - 6, refX, yBot, { stroke: '#aa9f7c', 'stroke-width': 1.4, 'stroke-dasharray': '5 4' });
    txt(svg, refX - 4, 16, 'depth 4 reference ' + f3(R.key.cat4), { fill: C.soft, 'font-size': 10.2, 'font-weight': 600, 'text-anchor': 'end' });

    rows.forEach((r, i) => {
      const cy = top + (i + 0.5) * rowH;
      const g = el('g', {}, svg);
      g.setAttribute('data-tip', `CatBoost · ${r.setting}\nAUC ${f3(r.auc)}  [${f3(r.lo)}, ${f3(r.hi)}]\nDepth ${r.depth} · passes vs simple\nGap vs CatBoost depth 4: ${signed3(r.gap_ref)} — does not beat it by rule`);
      el('rect', { x: 0, y: cy - rowH / 2, width: w, height: rowH, fill: '#fff', 'fill-opacity': 0, 'pointer-events': 'all' }, g);
      txt(g, x0 - 11, cy + 4, r.setting, { fill: C.ink, 'font-size': 10.9, 'text-anchor': 'end' });
      const cx = sx(r.auc);
      el('circle', { cx, cy, r: 4.5, fill: colors[r.depth] || C.accent, stroke: C.card, 'stroke-width': 1.1 }, g);
      txt(g, cx + 9, cy + 4, f3(r.auc), { fill: C.ink, 'font-size': 10.3, 'font-family': FMONO, 'font-weight': 600 }, g);
    });
  }

  function drawTuning() {
    drawNNHeatmap();
    drawCatTune();
  }

  // ------------------------------------------------------------ ensembles chart
  function drawEnsembles() {
    const rows = R.ensembles.map(e => {
      const gapRef = `Gap vs CatBoost d4: ${signed3(e.d_ref)} [${signed3(e.ref_lo)}, ${signed3(e.ref_hi)}] — ${e.pass_ref ? 'passes by the rule' : 'does not pass'}`;
      const gapNet = `Gap vs tuned net: ${signed3(e.d_net)} [${signed3(e.net_lo)}, ${signed3(e.net_hi)}] — ${e.pass_net ? 'passes by the rule' : 'does not pass'}`;
      return {
        label: e.label, auc: e.auc, lo: e.lo, hi: e.hi,
        color: e.method === 'stack' ? C.blue : C.green,
        isRef: false, pass_ref: e.pass_ref,
        tip: `${e.label}\nAUC ${f3(e.auc)}  [${f3(e.lo)}, ${f3(e.hi)}]\n${e.method === 'stack' ? 'Stack' : 'Blend'} · ${e.round}\n${gapRef}\n${gapNet}`
      };
    }).concat(R.ensRefs.map(rf => ({
      label: rf.label, auc: rf.auc, lo: rf.lo, hi: rf.hi,
      color: '#9a9aa1', isRef: true, pass_ref: false,
      tip: `${rf.label}\nAUC ${f3(rf.auc)}  [${f3(rf.lo)}, ${f3(rf.hi)}]\nReference model`
    }))).sort((a, b) => b.auc - a.auc);

    const host = document.getElementById('chart-ensembles');
    const cfg = {
      w: 940, rowH: 26, left: 302, right: 44, top: 28, bottom: 42,
      xDomain: [0.50, 0.70], ticks: [0.52, 0.56, 0.60, 0.64, 0.68], tickFmt: f2,
      refLines: [{ x: R.key.cat4, color: '#aba89b', width: 1.3, dash: '4 4', opacity: 0.9 }],
      minWidth: 800, color: r => r.color,
      passRing: r => !r.isRef && r.pass_ref,
      labelSize: 11.0,
      title: 'Blends, stacks and references', desc: 'AUC of 12 ensemble candidates and three reference models, sorted high to low.',
      tip: r => r.tip
    };
    const svg = dotRows('chart-ensembles', rows, cfg);
    if (svg && host) {
      const x0 = cfg.left, x1 = cfg.w - cfg.right;
      const xr = x0 + (R.key.cat4 - cfg.xDomain[0]) / (cfg.xDomain[1] - cfg.xDomain[0]) * (x1 - x0);
      txt(svg, xr + 5, 15, 'CatBoost depth 4', { fill: C.faint, 'font-size': 10.1, 'font-weight': 600 });
    }
  }

  // ------------------------------------------------------------ 16-group robustness chart
  function drawGroups() {
    const host = document.getElementById('chart-groups');
    if (!host) return;
    const w = 960, h = 370;
    const svg = makeSvg(host, w, h, 'S1 and C3 across 16 score and study groups', 'Point AUC for five models in 16 groups formed by four scores and four study subsets.', { minWidth: 800 });
    const scoreLabel = { score: 'Score', restr_score: 'Restricted score', adjustment: 'Adjustment', absadjustment: 'Absolute adjustment' };
    const subsetTitle = { all: 'All scores', online: 'Online', lab: 'Lab', class: 'Class' };
    const subsets = ['all', 'online', 'lab', 'class'];
    const lookup = {};
    R.groups.forEach(g => { lookup[`${g.subset}|${g.score}`] = g; });
    const scores = R.groups.filter(g => g.subset === 'all').map(g => g.score);
    const series = [
      { key: 'simple', label: 'Simple logistic', color: '#9a9aa1', dash: '4 3', width: 1.3, dx: -16, dr: 3.6 },
      { key: 'net', label: 'Tuned net (128 / 600)', color: C.plum, dash: '', width: 1.7, dx: -8, dr: 3.8 },
      { key: 'cat', label: 'CatBoost depth 4', color: C.green, dash: '', width: 2.0, dx: 0, dr: 4.0 },
      { key: 's1', label: 'S1 stack', color: C.blue, dash: '', width: 2.0, dx: 8, dr: 4.0 },
      { key: 'c3', label: 'C3 blend', color: C.ochre, dash: '', width: 2.0, dx: 16, dr: 4.0 }
    ];
    const yd = [0.50, 0.74], yTicks = [0.52, 0.58, 0.64, 0.70];
    const outerL = 16, outerR = 16, outerT = 14, outerB = 14, gx = 26, gy = 40;
    const panelW = (w - outerL - outerR - gx) / 2;
    const panelH = (h - outerT - outerB - gy) / 2;

    subsets.forEach((sub, si) => {
      const col = si % 2, row = Math.floor(si / 2);
      const px = outerL + col * (panelW + gx);
      const py = outerT + row * (panelH + gy);
      const x0 = px + 40, x1 = px + panelW - 8;
      const y0 = py + 26, y1 = py + panelH - 24;
      const plotW = x1 - x0;
      const sy = v => y1 - (v - yd[0]) / (yd[1] - yd[0]) * (y1 - y0);
      const cx = j => x0 + plotW * 0.13 + (plotW * 0.74) * (j + 0.5) / 4;
      const refG = lookup[`${sub}|${scores[0]}`];

      el('rect', { x: px, y: py, width: panelW, height: panelH, rx: 11, fill: '#fbf9f3', stroke: '#ece8dc', 'stroke-width': 1 }, svg);
      txt(svg, x0, py + 15, subsetTitle[sub], { fill: C.ink, 'font-size': 11.4, 'font-weight': 650 });
      txt(svg, x1, py + 15, `${refG.rows.toLocaleString('en-US')} rows · ${refG.questions} questions`, { fill: C.faint, 'font-size': 9.6, 'text-anchor': 'end' });

      yTicks.forEach(t => {
        line(svg, x0, sy(t), x1, sy(t), { stroke: C.grid2, 'stroke-width': 1 });
        txt(svg, x0 - 6, sy(t) + 3.4, f2(t), { fill: C.soft, 'font-size': 9.3, 'font-family': FMONO, 'text-anchor': 'end' });
      });
      line(svg, x0, sy(0.50), x1, sy(0.50), { stroke: C.axis, 'stroke-width': 1 });
      line(svg, x0, sy(0.60), x1, sy(0.60), { stroke: '#8fa083', 'stroke-width': 1.25, 'stroke-dasharray': '5 5' });

      const pts = {};
      scores.forEach((score, j) => {
        const g = lookup[`${sub}|${score}`];
        pts[score] = {};
        series.forEach(s => { pts[score][s.key] = [cx(j), sy(g[s.key]), g]; });
      });

      series.forEach(s => {
        const d = scores.map((score, j) => `${j ? 'L' : 'M'}${pts[score][s.key][0].toFixed(2)} ${pts[score][s.key][1].toFixed(2)}`).join(' ');
        el('path', {
          d, fill: 'none', stroke: s.color, 'stroke-width': s.width,
          'stroke-dasharray': s.dash, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
          'stroke-opacity': s.key === 'simple' ? 0.85 : 0.92
        }, svg);
      });

      scores.forEach((score, j) => {
        series.forEach(s => {
          const p = pts[score][s.key];
          const g = p[2];
          const val = g[s.key];
          let tip = `${subsetTitle[sub]} · ${scoreLabel[score]}\n${s.label}: AUC ${f3(val)}`;
          if (s.key === 's1') tip += `\nS1 95% range [${f3(g.s1_lo)}, ${f3(g.s1_hi)}]\n${g.s1_pass_cat ? 'Passes vs CatBoost d4 by rule' : 'Does not pass vs CatBoost d4 by rule'}`;
          if (s.key === 'c3') tip += `\nC3 95% range [${f3(g.c3_lo)}, ${f3(g.c3_hi)}]\n${g.c3_pass_cat ? 'Passes vs CatBoost d4 by rule' : 'Does not pass vs CatBoost d4 by rule'}`;
          const grp = el('g', {}, svg);
          grp.setAttribute('data-tip', tip);
          el('circle', { cx: p[0], cy: p[1], r: 10, fill: '#fff', 'fill-opacity': 0, 'pointer-events': 'all' }, grp);
          el('circle', { cx: p[0], cy: p[1], r: s.dr, fill: s.color, stroke: C.card, 'stroke-width': 1 }, grp);
        });
      });

      scores.forEach((score, j) => {
        txt(svg, cx(j), y1 + 17, scoreLabel[score].replace('Restricted score', 'Restricted').replace('Absolute adjustment', 'Absolute adj.'), {
          fill: C.soft, 'font-size': 9.8, 'text-anchor': 'middle'
        });
      });
      el('rect', { x: x0, y: y0, width: plotW, height: y1 - y0, fill: 'none', stroke: 'none' }, svg);
    });
  }

  // ------------------------------------------------------------ inventory
  const CAT_LABEL = { test2: 'Test 2', nn: 'Net tune', cat: 'CatBoost tune', ens: 'Ensembles', diag: 'Diagnostics' };
  const invState = { filter: 'all', q: '' };

  function badgeFor(row) {
    const map = {
      pass: ['b-pass', 'Passes vs simple'],
      fail: ['b-fail', 'Did not pass'],
      baseline: ['b-baseline', 'Baseline'],
      best: ['b-best', 'Best net'],
      'beat-net': ['b-beat-net', 'Beats net only'],
      diag: ['b-diag', 'Diagnostic']
    };
    if (row.status === 'beats') {
      return row.result.indexOf('depth 4') >= 0 ? ['b-beats', 'Beats depth 4 by rule'] : ['b-beat-net', 'Beats small net'];
    }
    return map[row.status] || ['b-fail', row.result || row.status];
  }

  function renderInventory() {
    const body = document.getElementById('inv-body');
    const status = document.getElementById('inv-status');
    if (!body) return;
    const q = invState.q.toLowerCase();
    const rows = R.inventory.filter(r => {
      if (invState.filter !== 'all' && r.cat !== invState.filter) return false;
      if (!q) return true;
      const hay = `${r.round} ${r.name} ${r.family} ${r.result} ${r.notes} ${CAT_LABEL[r.cat] || r.cat} ${f3(r.auc)}`.toLowerCase();
      return hay.indexOf(q) >= 0;
    });
    body.innerHTML = '';
    if (!rows.length) {
      const tr = document.createElement('tr');
      tr.className = 'empty-row';
      const td = document.createElement('td');
      td.colSpan = 6;
      td.textContent = 'No rows match your search.';
      tr.appendChild(td);
      body.appendChild(tr);
    } else {
      rows.forEach(r => {
        const tr = document.createElement('tr');
        const cRound = document.createElement('td');
        cRound.className = 'col-round'; cRound.textContent = r.round;
        const cName = document.createElement('td');
        cName.className = 'col-name'; cName.textContent = r.name;
        const cFam = document.createElement('td');
        cFam.className = 'col-family'; cFam.textContent = r.family || CAT_LABEL[r.cat] || '—';
        const cAuc = document.createElement('td');
        cAuc.className = 'col-auc';
        if (r.auc == null) {
          cAuc.textContent = '—';
        } else {
          const b = document.createElement('b'); b.textContent = f3(r.auc); cAuc.appendChild(b);
          const ci = document.createElement('span'); ci.className = 'ci';
          ci.textContent = r.lo != null && r.hi != null ? `[${f3(r.lo)}, ${f3(r.hi)}]` : 'no 95% range';
          cAuc.appendChild(ci);
        }
        const cRes = document.createElement('td');
        cRes.className = 'col-result';
        const bd = badgeFor(r);
        const sp = document.createElement('span');
        sp.className = 'badge ' + bd[0]; sp.textContent = bd[1];
        cRes.appendChild(sp);
        const cNotes = document.createElement('td');
        cNotes.className = 'col-notes'; cNotes.textContent = r.notes || '';
        [cRound, cName, cFam, cAuc, cRes, cNotes].forEach(c => tr.appendChild(c));
        body.appendChild(tr);
      });
    }
    if (status) {
      status.textContent = `Showing ${rows.length} of ${R.inventory.length} rows` + (invState.filter !== 'all' ? ` · ${CAT_LABEL[invState.filter]}` : '') + (q ? ` · search “${invState.q}”` : '');
    }
  }

  function setupInventory() {
    const filters = document.getElementById('inv-filters');
    const search = document.getElementById('inv-search');
    if (filters) {
      const counts = { all: R.inventory.length };
      R.inventory.forEach(r => { counts[r.cat] = (counts[r.cat] || 0) + 1; });
      filters.querySelectorAll('.filter-btn').forEach(btn => {
        const f = btn.getAttribute('data-filter');
        const c = btn.querySelector('.count');
        if (c) c.textContent = counts[f] != null ? counts[f] : 0;
        btn.addEventListener('click', () => {
          invState.filter = f;
          filters.querySelectorAll('.filter-btn').forEach(b => {
            const on = b === btn;
            b.classList.toggle('is-active', on);
            b.setAttribute('aria-pressed', on ? 'true' : 'false');
          });
          renderInventory();
        });
      });
    }
    if (search) {
      search.addEventListener('input', () => {
        invState.q = search.value.trim();
        renderInventory();
      });
    }
    renderInventory();
  }

  // ------------------------------------------------------------ downloads
  function saveBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.rel = 'noopener';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  function downloadSvg(btn) {
    const sel = btn.getAttribute('data-dl');
    const host = sel ? document.querySelector(sel) : null;
    const svg = host ? host.querySelector('svg') : null;
    if (!svg) return;
    const clone = svg.cloneNode(true);
    clone.setAttribute('xmlns', NS);
    clone.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
    const ser = new XMLSerializer().serializeToString(clone);
    const xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + ser;
    saveBlob(new Blob([xml], { type: 'image/svg+xml;charset=utf-8' }), (host.id || 'chart') + '.svg');
    const orig = btn.getAttribute('data-label') || btn.textContent;
    btn.setAttribute('data-label', orig);
    btn.textContent = 'Saved ✓';
    setTimeout(() => { btn.textContent = orig; }, 1200);
  }

  function svgToPngBlob(svg, scale) {
    return new Promise((resolve, reject) => {
      const vb = svg.viewBox && svg.viewBox.baseVal;
      const w = vb && vb.width ? vb.width : (parseFloat(svg.getAttribute('width')) || 800);
      const h = vb && vb.height ? vb.height : (parseFloat(svg.getAttribute('height')) || 600);
      const clone = svg.cloneNode(true);
      clone.setAttribute('xmlns', NS);
      clone.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
      clone.setAttribute('width', w);
      clone.setAttribute('height', h);
      const xml = new XMLSerializer().serializeToString(clone);
      const img = new Image();
      img.onload = () => {
        try {
          const canvas = document.createElement('canvas');
          canvas.width = Math.max(1, Math.round(w * scale));
          canvas.height = Math.max(1, Math.round(h * scale));
          const ctx = canvas.getContext('2d');
          ctx.fillStyle = C.card;
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
          if (canvas.toBlob) {
            canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('PNG encode failed')), 'image/png');
          } else {
            const data = canvas.toDataURL('image/png').split(',')[1];
            const bin = atob(data);
            const bytes = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
            resolve(new Blob([bytes], { type: 'image/png' }));
          }
        } catch (err) { reject(err); }
      };
      img.onerror = () => reject(new Error('Could not render SVG as an image'));
      img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(xml);
    });
  }

  function downloadPng(btn) {
    const sel = btn.getAttribute('data-png');
    const host = sel ? document.querySelector(sel) : null;
    const svg = host ? host.querySelector('svg') : null;
    if (!svg || btn.disabled) return;
    const orig = btn.getAttribute('data-label') || btn.textContent;
    btn.setAttribute('data-label', orig);
    btn.disabled = true;
    btn.textContent = 'PNG…';
    svgToPngBlob(svg, 2).then(blob => {
      saveBlob(blob, (host.id || 'chart') + '.png');
      btn.textContent = 'Saved ✓';
      setTimeout(() => { btn.textContent = orig; btn.disabled = false; }, 1200);
    }).catch(err => {
      console.error('PNG download failed', err);
      btn.textContent = 'Try SVG';
      setTimeout(() => { btn.textContent = orig; btn.disabled = false; }, 1800);
    });
  }

  function installDownloads() {
    document.addEventListener('click', e => {
      if (!e.target || !e.target.closest) return;
      const png = e.target.closest('[data-png]');
      if (png) { downloadPng(png); return; }
      const btn = e.target.closest('[data-dl]');
      if (btn) downloadSvg(btn);
    });
  }

  // ------------------------------------------------------------ init
  function init() {
    installTooltip();
    drawSpark('spark-sigmoid');
    drawFunctions();
    drawModelCards();
    drawScoring();
    drawTest2();
    drawDrivers();
    drawTuning();
    drawEnsembles();
    drawGroups();
    setupInventory();
    installDownloads();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
