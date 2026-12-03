// SPDX-License-Identifier: GPL-3.0-or-later
// Interactive Chessground game viewer for flagship checkmate wins
// (190M bfs48b4+won vs DeepMind 270M).
import { Chessground } from 'https://cdn.jsdelivr.net/npm/chessground@9.2.1/+esm';

function mount() {
  const host = document.getElementById('chess-demo-root');
  if (!host || host.dataset.mounted) return;
  host.dataset.mounted = '1';

  fetch('static/data/games.json', { cache: 'no-cache' })
    .then((r) => r.json())
    .then((games) => initDemo(host, games))
    .catch((err) => {
      host.innerHTML = `<p class="has-text-danger">Could not load games.json: ${err.message}</p>`;
    });
}

function initDemo(host, games) {
  let gameIdx = 0;
  let ply = 0;
  let flipped = false;
  let playTimer = null;

  host.innerHTML = `
    <div class="chess-demo">
      <div class="chess-label chess-label-board" id="demo-board-label"></div>
      <div class="chess-label chess-label-panel">Move Record (click any move)</div>
      <div class="chess-board-wrap">
        <div class="chess-board" id="demo-board"></div>
      </div>
      <div class="chess-panel">
        <div class="chess-panel-body" id="demo-panel-body"></div>
      </div>
      <div class="chess-nav">
        <button class="button is-small" id="btn-prev-game" title="Previous game">&laquo; Game</button>
        <span class="chess-count" id="game-count"></span>
        <button class="button is-small" id="btn-next-game" title="Next game">Game &raquo;</button>
        <button class="button is-small is-light" id="btn-flip" title="Flip board">Flip</button>
      </div>
      <div class="chess-actions">
        <button class="button is-small" id="btn-start" title="Start">|&lsaquo;</button>
        <button class="button is-small" id="btn-prev" title="Previous move">&lsaquo; Prev</button>
        <button class="button is-small is-link is-light" id="btn-autoplay" title="Auto-play">Play</button>
        <button class="button is-small" id="btn-next" title="Next move">Next &rsaquo;</button>
        <button class="button is-small" id="btn-end" title="Checkmate">&rsaquo;|</button>
      </div>
    </div>
  `;

  const boardEl = host.querySelector('#demo-board');
  const labelEl = host.querySelector('#demo-board-label');
  const panelEl = host.querySelector('#demo-panel-body');
  const countEl = host.querySelector('#game-count');
  const autoBtn = host.querySelector('#btn-autoplay');

  const cg = Chessground(boardEl, {
    viewOnly: true,
    coordinates: true,
    animation: { enabled: true, duration: 180 },
  });
  // Re-measure if the board's size changes after mount (fonts, layout, window).
  if (window.ResizeObserver) new ResizeObserver(() => cg.redrawAll()).observe(boardEl);

  function stopAutoplay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      autoBtn.textContent = 'Play';
    }
  }

  function renderBoard() {
    const g = games[gameIdx];
    const orientation = flipped ? (g.oursWhite ? 'black' : 'white') : (g.oursWhite ? 'white' : 'black');
    const lastMove = ply > 0 ? [g.uci[ply - 1].slice(0, 2), g.uci[ply - 1].slice(2, 4)] : undefined;
    cg.set({
      fen: g.fens[ply],
      orientation,
      lastMove,
    });
    const status = ply === g.san.length ? `Checkmate (${g.result})` : `Ply ${ply} / ${g.san.length}`;
    labelEl.textContent = `${g.opening} — ${status}`;
    countEl.textContent = `Game ${gameIdx + 1} / ${games.length}`;

    panelEl.querySelectorAll('.move-btn').forEach((b) => {
      const p = Number(b.dataset.ply);
      b.classList.toggle('is-current', p === ply);
    });
    const active = panelEl.querySelector('.move-btn.is-current');
    if (active) active.scrollIntoView({ block: 'nearest' });
  }

  function renderGame() {
    stopAutoplay();
    const g = games[gameIdx];
    ply = g.openingPlies; // start at the first non-book position
    let movesHtml = '';
    for (let i = 0; i < g.san.length; i++) {
      if (i % 2 === 0) {
        movesHtml += `<span class="move-num">${Math.floor(i / 2) + 1}.</span>`;
      }
      const cls = i < g.openingPlies ? 'move-btn is-opening' : 'move-btn';
      movesHtml += `<button class="${cls}" data-ply="${i + 1}">${g.san[i]}</button>`;
    }
    panelEl.innerHTML = `
      <div class="game-meta">
        <div class="game-meta-title">${g.title}</div>
        <div class="game-meta-sub">
          ${g.opening} &middot; ${g.plies} plies &middot; ${g.termination} (${g.result})
          &middot; <span style="color:#64748b;">grey = ECO book (${g.openingPlies} plies)</span>
        </div>
      </div>
      <div class="move-list">${movesHtml}</div>
    `;
    panelEl.querySelectorAll('.move-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        stopAutoplay();
        ply = Number(btn.dataset.ply);
        renderBoard();
      });
    });
    renderBoard();
  }

  host.querySelector('#btn-prev-game').addEventListener('click', () => {
    gameIdx = (gameIdx - 1 + games.length) % games.length;
    flipped = false;
    renderGame();
  });
  host.querySelector('#btn-next-game').addEventListener('click', () => {
    gameIdx = (gameIdx + 1) % games.length;
    flipped = false;
    renderGame();
  });
  host.querySelector('#btn-flip').addEventListener('click', () => {
    flipped = !flipped;
    renderBoard();
  });
  host.querySelector('#btn-start').addEventListener('click', () => {
    stopAutoplay();
    ply = 0;
    renderBoard();
  });
  host.querySelector('#btn-prev').addEventListener('click', () => {
    stopAutoplay();
    if (ply > 0) { ply--; renderBoard(); }
  });
  host.querySelector('#btn-next').addEventListener('click', () => {
    stopAutoplay();
    const max = games[gameIdx].san.length;
    if (ply < max) { ply++; renderBoard(); }
  });
  host.querySelector('#btn-end').addEventListener('click', () => {
    stopAutoplay();
    ply = games[gameIdx].san.length;
    renderBoard();
  });
  autoBtn.addEventListener('click', () => {
    if (playTimer) {
      stopAutoplay();
      return;
    }
    const max = games[gameIdx].san.length;
    if (ply >= max) ply = games[gameIdx].openingPlies;
    autoBtn.textContent = 'Pause';
    playTimer = setInterval(() => {
      if (ply >= games[gameIdx].san.length) {
        stopAutoplay();
        return;
      }
      ply++;
      renderBoard();
    }, 550);
  });

  renderGame();
}

if (document.documentElement.dataset.contentRendered !== undefined) mount();
document.addEventListener('content:rendered', mount);
