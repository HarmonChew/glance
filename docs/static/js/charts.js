// Interactive SVG charts for the Glance whitepaper:
// legend, responsive SVG, hover tooltips, collapsible data table.
(function () {
  const NS = 'http://www.w3.org/2000/svg';

  const el = (tag, attrs = {}, text) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text != null) node.textContent = text;
    return node;
  };

  function makeTable(headers, rows) {
    const details = document.createElement('details');
    details.className = 'chart-table';
    const summary = document.createElement('summary');
    summary.textContent = 'Show data';
    const table = document.createElement('table');
    const tr = table.createTHead().insertRow();
    headers.forEach((h) => {
      const th = document.createElement('th');
      th.textContent = h;
      tr.appendChild(th);
    });
    const tbody = table.createTBody();
    rows.forEach((r) => {
      const row = tbody.insertRow();
      r.forEach((cell) => { row.insertCell().textContent = String(cell); });
    });
    details.append(summary, table);
    return details;
  }

  // -------------------------------------------------------------------------
  // Chart 1: Compute-Fair Inference Frontier (Inference GFLOPs vs Elo vs DM 136M)
  // -------------------------------------------------------------------------
  function buildFrontier(fig) {
    const caption = fig.querySelector('figcaption');
    const SERIES = [
      {
        name: 'Glance 190M (3e19 FLOPs)',
        color: '#2563eb',
        points: [
          { label: '190M 1ply+won', gflops: 24.7, elo: -207, se: 18, note: 'Direct vs DM 136M' },
          { label: '190M blend3ply3+won', gflops: 322, elo: 89, se: 15, note: 'Direct vs DM 136M' },
          { label: '190M bfs48b4+won', gflops: 1187, elo: 224, se: 18, note: 'Direct vs DM 136M (+198 vs DM 270M)' },
        ],
      },
      {
        name: 'Glance 60M (1e19 FLOPs)',
        color: '#059669',
        points: [
          { label: '60M 1ply+won', gflops: 7.8, elo: -306, se: 22, note: 'Direct vs DM 136M' },
          { label: '60M blend8+won', gflops: 70, elo: -89, se: 16, note: 'Direct vs DM 136M' },
          { label: '60M blend3ply3+won', gflops: 101, elo: 0, se: 14, note: 'Direct vs DM 136M (136W/128D/136L)' },
        ],
      },
    ];
    const REFS = [
      { label: 'DeepMind 136M (1-ply, 1.7e21)', gflops: 647, elo: 0, color: '#dc2626' },
    ];

    const legend = document.createElement('div');
    legend.className = 'chart-legend';
    [
      ['#2563eb', 'Glance 190M (3e19 train FLOPs)'],
      ['#059669', 'Glance 60M (1e19 train FLOPs)'],
      ['#dc2626', 'DeepMind 136M (reference)'],
    ].forEach(([c, txt]) => {
      const span = document.createElement('span');
      const dot = document.createElement('span');
      dot.style.cssText = `width:10px;height:10px;border-radius:50%;background:${c};display:inline-block;`;
      span.append(dot, document.createTextNode(txt));
      legend.appendChild(span);
    });

    const plot = document.createElement('div');
    plot.className = 'chart-plot';
    const tip = document.createElement('div');
    tip.className = 'chart-tooltip';
    tip.hidden = true;
    plot.appendChild(tip);

    const rows = [];
    SERIES.forEach((s) => s.points.forEach((p) => rows.push([p.label, p.gflops, `${p.elo >= 0 ? '+' : ''}${p.elo} ± ${p.se}`, p.note])));
    REFS.forEach((r) => rows.push([r.label, r.gflops, `${r.elo >= 0 ? '+' : ''}${r.elo}`, 'Reference anchor']));
    const table = makeTable(['Player', 'Inference GFLOPs/move', 'Elo vs DM 136M', 'Notes'], rows);

    fig.insertBefore(legend, caption);
    fig.insertBefore(plot, caption);
    fig.insertBefore(table, caption);

    const draw = () => {
      const W = Math.max(340, plot.clientWidth || 680);
      const H = 350;
      const M = { top: 22, right: 28, bottom: 48, left: 58 };
      const pw = W - M.left - M.right;
      const ph = H - M.top - M.bottom;

      const xMin = Math.log10(5);
      const xMax = Math.log10(2000);
      const yMin = -350;
      const yMax = 280;
      const sx = (g) => M.left + ((Math.log10(g) - xMin) / (xMax - xMin)) * pw;
      const sy = (e) => M.top + (1 - (e - yMin) / (yMax - yMin)) * ph;

      const old = plot.querySelector('svg');
      if (old) old.remove();
      const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` });

      // Grid Y
      [-300, -200, -100, 0, 100, 200].forEach((y) => {
        const py = sy(y);
        svg.appendChild(el('line', {
          x1: M.left, x2: W - M.right, y1: py, y2: py,
          stroke: y === 0 ? '#94a3b8' : '#e2e8f0',
          'stroke-dasharray': y === 0 ? '4 4' : '',
          'stroke-width': y === 0 ? 1.3 : 1,
        }));
        svg.appendChild(el('text', {
          x: M.left - 8, y: py + 4, 'text-anchor': 'end', class: 'chart-tick',
        }, y === 0 ? '0' : (y > 0 ? `+${y}` : `${y}`)));
      });

      // Grid X
      [10, 30, 100, 300, 1000].forEach((g) => {
        const px = sx(g);
        svg.appendChild(el('line', { x1: px, x2: px, y1: M.top, y2: H - M.bottom, stroke: '#f1f5f9' }));
        svg.appendChild(el('text', {
          x: px, y: H - M.bottom + 18, 'text-anchor': 'middle', class: 'chart-tick',
        }, String(g)));
      });

      svg.appendChild(el('text', {
        x: M.left + pw / 2, y: H - 8, 'text-anchor': 'middle', class: 'chart-axis-title',
      }, 'Inference Compute per Move (GFLOPs, log scale)'));
      svg.appendChild(el('text', {
        x: 15, y: M.top + ph / 2, 'text-anchor': 'middle', class: 'chart-axis-title',
        transform: `rotate(-90 15 ${M.top + ph / 2})`,
      }, 'Elo relative to DeepMind 136M'));

      const showTip = (evt, title, lines) => {
        tip.innerHTML = `<div class="chart-tooltip-title">${title}</div>` +
          lines.map((l) => `<div>${l}</div>`).join('');
        tip.hidden = false;
        const rect = plot.getBoundingClientRect();
        const x = evt.clientX - rect.left + 12;
        const y = evt.clientY - rect.top - 10;
        tip.style.left = `${Math.min(x, W - tip.offsetWidth - 8)}px`;
        tip.style.top = `${Math.max(4, y)}px`;
      };
      const hideTip = () => { tip.hidden = true; };

      // Series lines + points
      SERIES.forEach((s) => {
        const d = s.points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.gflops)} ${sy(p.elo)}`).join(' ');
        svg.appendChild(el('path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2.2 }));
        s.points.forEach((p) => {
          const cx = sx(p.gflops);
          const cy = sy(p.elo);
          // Error bar
          svg.appendChild(el('line', {
            x1: cx, x2: cx, y1: sy(p.elo - p.se), y2: sy(p.elo + p.se),
            stroke: s.color, 'stroke-width': 1.2, opacity: 0.55,
          }));
          const dot = el('circle', {
            cx, cy, r: p.label.includes('bfs48') ? 6.5 : 4.8,
            fill: s.color, stroke: '#ffffff', 'stroke-width': 1.8, style: 'cursor:pointer',
          });
          dot.addEventListener('mousemove', (e) => showTip(e, p.label, [
            `Elo vs DM 136M: <strong>${p.elo >= 0 ? '+' : ''}${p.elo} ± ${p.se}</strong>`,
            `Inference: <strong>~${p.gflops} GFLOPs/move</strong>`,
            p.note,
          ]));
          dot.addEventListener('mouseleave', hideTip);
          svg.appendChild(dot);
        });
      });

      // Highlight label for flagship point
      const flag = SERIES[0].points.at(-1);
      svg.appendChild(el('text', {
        x: sx(flag.gflops) - 10, y: sy(flag.elo) - 10, 'text-anchor': 'end',
        'font-size': 11.5, 'font-weight': 700, fill: '#1d4ed8',
      }, '190M bfs48b4+won (+224 vs 136M, +198 vs 270M)'));

      // DeepMind reference diamonds
      REFS.forEach((r) => {
        const cx = sx(r.gflops);
        const cy = sy(r.elo);
        const diamond = el('polygon', {
          points: `${cx},${cy - 6} ${cx + 6},${cy} ${cx},${cy + 6} ${cx - 6},${cy}`,
          fill: r.color, stroke: '#ffffff', 'stroke-width': 1.5, style: 'cursor:pointer',
        });
        diamond.addEventListener('mousemove', (e) => showTip(e, r.label, [
          `Elo vs DM 136M: <strong>${r.elo >= 0 ? '+' : ''}${r.elo}</strong>`,
          `Inference: <strong>~${r.gflops} GFLOPs/move</strong> (1-ply, ~30 legal moves)`,
        ]));
        diamond.addEventListener('mouseleave', hideTip);
        svg.appendChild(diamond);
        svg.appendChild(el('text', {
          x: cx, y: cy + (r.gflops > 1000 ? 18 : -11),
          'text-anchor': r.gflops > 1000 ? 'end' : 'middle',
          'font-size': 11, fill: r.color, 'font-weight': 600,
        }, r.label.split(' (')[0]));
      });

      plot.insertBefore(svg, tip);
    };

    draw();
    window.addEventListener('resize', draw);
  }

  // -------------------------------------------------------------------------
  // Chart 2: IsoFLOP Scaling Ladder (Training FLOPs vs Val KL across sizes)
  // -------------------------------------------------------------------------
  function buildIsoflop(fig) {
    const caption = fig.querySelector('figcaption');
    const MODELS = [
      { name: '2.6M (6×160)', color: '#94a3b8', pts: [[1e17, 0.874], [3e17, 0.844]] },
      { name: '6.6M (8×224)', color: '#64748b', pts: [[1e17, 0.875], [3e17, 0.796], [1e18, 0.763]] },
      { name: '16.7M (10×320)', color: '#0ea5e9', pts: [[1e17, 1.077], [3e17, 0.816], [1e18, 0.734]] },
      { name: '28.8M (12×384)', color: '#8b5cf6', pts: [[1e17, 1.284], [3e17, 0.895], [1e18, 0.736]] },
      { name: '59.5M (14×512)', color: '#059669', pts: [[1e18, 0.784], [3e18, 0.687], [1e19, 0.6375]] },
      { name: '106M (16×640)', color: '#d97706', pts: [[1e18, 0.877], [3e18, 0.715], [1e19, 0.6388]] },
      { name: '190M (20×768)', color: '#2563eb', pts: [[1e18, 1.050], [3e18, 0.783], [1e19, 0.6574], [3e19, 0.6044]] },
      { name: '310M (24×896)', color: '#dc2626', pts: [[3e19, 0.6099]] },
    ];

    const legend = document.createElement('div');
    legend.className = 'chart-legend';
    MODELS.forEach((m) => {
      const span = document.createElement('span');
      const sw = document.createElement('span');
      sw.style.cssText = `width:12px;height:3px;background:${m.color};display:inline-block;border-radius:2px;`;
      span.append(sw, document.createTextNode(m.name));
      legend.appendChild(span);
    });

    const plot = document.createElement('div');
    plot.className = 'chart-plot';
    const tip = document.createElement('div');
    tip.className = 'chart-tooltip';
    tip.hidden = true;
    plot.appendChild(tip);

    const rows = [];
    MODELS.forEach((m) => m.pts.forEach(([c, kl]) => rows.push([m.name, c.toExponential(0), kl.toFixed(4)])));
    const table = makeTable(['Model Size', 'Training FLOPs', 'Validation KL ↓'], rows);

    fig.insertBefore(legend, caption);
    fig.insertBefore(plot, caption);
    fig.insertBefore(table, caption);

    const draw = () => {
      const W = Math.max(340, plot.clientWidth || 680);
      const H = 340;
      const M = { top: 20, right: 26, bottom: 48, left: 56 };
      const pw = W - M.left - M.right;
      const ph = H - M.top - M.bottom;

      const xMin = 16.9;
      const xMax = 19.65;
      const yMin = 0.58;
      const yMax = 1.15;
      const sx = (c) => M.left + ((Math.log10(c) - xMin) / (xMax - xMin)) * pw;
      const sy = (kl) => M.top + (1 - (Math.min(yMax, kl) - yMin) / (yMax - yMin)) * ph;

      const old = plot.querySelector('svg');
      if (old) old.remove();
      const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` });

      [0.60, 0.70, 0.80, 0.90, 1.00, 1.10].forEach((y) => {
        const py = sy(y);
        svg.appendChild(el('line', { x1: M.left, x2: W - M.right, y1: py, y2: py, stroke: '#e2e8f0' }));
        svg.appendChild(el('text', { x: M.left - 8, y: py + 4, 'text-anchor': 'end', class: 'chart-tick' }, y.toFixed(2)));
      });

      [[1e17, '1e17'], [3e17, '3e17'], [1e18, '1e18'], [3e18, '3e18'], [1e19, '1e19'], [3e19, '3e19']].forEach(([c, lbl]) => {
        const px = sx(c);
        svg.appendChild(el('line', { x1: px, x2: px, y1: M.top, y2: H - M.bottom, stroke: '#f1f5f9' }));
        svg.appendChild(el('text', { x: px, y: H - M.bottom + 18, 'text-anchor': 'middle', class: 'chart-tick' }, lbl));
      });

      svg.appendChild(el('text', {
        x: M.left + pw / 2, y: H - 8, 'text-anchor': 'middle', class: 'chart-axis-title',
      }, 'Training Compute (FLOPs, log scale)'));
      svg.appendChild(el('text', {
        x: 15, y: M.top + ph / 2, 'text-anchor': 'middle', class: 'chart-axis-title',
        transform: `rotate(-90 15 ${M.top + ph / 2})`,
      }, 'Validation KL ↓ (EMA weights)'));

      MODELS.forEach((m) => {
        const visible = m.pts.filter(([, kl]) => kl <= yMax);
        if (visible.length > 1) {
          const d = visible.map(([c, kl], i) => `${i === 0 ? 'M' : 'L'} ${sx(c)} ${sy(kl)}`).join(' ');
          svg.appendChild(el('path', { d, fill: 'none', stroke: m.color, 'stroke-width': 2.1 }));
        }
        visible.forEach(([c, kl]) => {
          const dot = el('circle', {
            cx: sx(c), cy: sy(kl), r: 4.5, fill: m.color, stroke: '#fff', 'stroke-width': 1.5, style: 'cursor:pointer',
          });
          dot.addEventListener('mousemove', (evt) => {
            tip.innerHTML = `<div class="chart-tooltip-title">${m.name}</div>` +
              `<div>Compute: <strong>${c.toExponential(0)} FLOPs</strong></div>` +
              `<div>Val KL: <strong>${kl.toFixed(4)}</strong></div>`;
            tip.hidden = false;
            const rect = plot.getBoundingClientRect();
            tip.style.left = `${Math.min(evt.clientX - rect.left + 12, W - tip.offsetWidth - 8)}px`;
            tip.style.top = `${Math.max(4, evt.clientY - rect.top - 10)}px`;
          });
          dot.addEventListener('mouseleave', () => { tip.hidden = true; });
          svg.appendChild(dot);
        });
      });

      plot.insertBefore(svg, tip);
    };

    draw();
    window.addEventListener('resize', draw);
  }

  // -------------------------------------------------------------------------
  // Chart 3: External Stockfish UCI_Elo Gauntlet Anchor
  // -------------------------------------------------------------------------
  function buildGauntlet(fig) {
    const caption = fig.querySelector('figcaption');
    const BARS = window.GAUNTLET_DATA || [
      { label: 'DeepMind 9M (1-ply)', elo: 2551, se: 52, color: '#94a3b8', note: '100 games, quiet CPU' },
      { label: 'DeepMind 270M (1-ply)', elo: 2729, se: 54, color: '#64748b', note: '100 games, high host CPU load' },
      { label: 'DeepMind 136M (1-ply)', elo: 2763, se: 54, color: '#dc2626', note: '100 games, quiet CPU' },
      { label: 'Glance 190M bfs48b4+won', elo: 3002, se: 59, color: '#2563eb', note: '100 games (58W/2D/0L ≤2500; 13W/3D/4L @2800; 11D/9L @3190)' },
    ];

    const plot = document.createElement('div');
    plot.className = 'chart-plot';
    const table = makeTable(
      ['Player', 'Gauntlet Elo (Stockfish 19 UCI_Elo)', 'Notes'],
      BARS.map((b) => [b.label, `${b.elo} ± ${b.se}`, b.note]),
    );
    fig.insertBefore(plot, caption);
    fig.insertBefore(table, caption);

    const draw = () => {
      const W = Math.max(340, plot.clientWidth || 680);
      const rowH = 44;
      const M = { top: 16, right: 82, bottom: 38, left: 195 };
      const H = M.top + M.bottom + BARS.length * rowH;
      const pw = W - M.left - M.right;

      const xMin = 2300;
      const xMax = Math.max(3100, ...BARS.map((b) => b.elo + b.se + 60));
      const sx = (v) => M.left + ((v - xMin) / (xMax - xMin)) * pw;

      const old = plot.querySelector('svg');
      if (old) old.remove();
      const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` });

      for (let t = 2400; t <= xMax; t += 200) {
        const px = sx(t);
        svg.appendChild(el('line', { x1: px, x2: px, y1: M.top, y2: H - M.bottom, stroke: '#e2e8f0' }));
        svg.appendChild(el('text', { x: px, y: H - M.bottom + 18, 'text-anchor': 'middle', class: 'chart-tick' }, String(t)));
      }

      BARS.forEach((b, i) => {
        const cy = M.top + i * rowH + rowH / 2;
        svg.appendChild(el('text', {
          x: M.left - 10, y: cy + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#1e293b',
          'font-weight': b.color === '#2563eb' ? 700 : 500,
        }, b.label));
        svg.appendChild(el('rect', {
          x: M.left, y: cy - 11, width: Math.max(4, sx(b.elo) - M.left), height: 22,
          rx: 4, fill: b.color, opacity: 0.9,
        }));
        // Error bar
        svg.appendChild(el('line', {
          x1: sx(b.elo - b.se), x2: sx(b.elo + b.se), y1: cy, y2: cy,
          stroke: '#0f172a', 'stroke-width': 1.8,
        }));
        svg.appendChild(el('text', {
          x: sx(b.elo + b.se) + 8, y: cy + 4, 'font-size': 12, 'font-weight': 700, fill: '#0f172a',
        }, `${b.elo} ± ${b.se}`));
      });

      plot.appendChild(svg);
    };

    draw();
    window.addEventListener('resize', draw);
  }

  function mount() {
    const f1 = document.getElementById('chart-frontier');
    if (f1 && !f1.dataset.mounted) { f1.dataset.mounted = '1'; buildFrontier(f1); }
    const f2 = document.getElementById('chart-isoflop');
    if (f2 && !f2.dataset.mounted) { f2.dataset.mounted = '1'; buildIsoflop(f2); }
    const f3 = document.getElementById('chart-gauntlet');
    if (f3 && !f3.dataset.mounted) { f3.dataset.mounted = '1'; buildGauntlet(f3); }
  }

  if (document.documentElement.dataset.contentRendered !== undefined) mount();
  document.addEventListener('content:rendered', mount);
})();
