## Abstract

<div class="tldr">
Glance is a 190M-parameter chess transformer that reads a position once and scores every legal move. With best-first search, it scored <strong>+198 ± 17 Elo</strong> against DeepMind's 270M searchless model over 400 games. The Glance checkpoint used about <strong>0.9% of the estimated training FLOPs</strong> of the released DeepMind checkpoint. The players used similar estimated inference FLOPs per move.
</div>

DeepMind showed that a transformer trained on Stockfish evaluations could play strong chess by scoring each legal move once, with a separate transformer pass for each candidate. Glance shares the work across moves. AlphaZero-style networks such as Leela Chess Zero already score every move in one pass, but as move probabilities. Glance predicts a Stockfish-style value for each move instead. It encodes the board in one pass, then spends the saved compute on a small search that follows promising lines. The experiment asks how much playing strength that trade buys.

<div class="metric-strip">
  <div class="metric-card">
    <div class="metric-value">+198 ± 17</div>
    <div class="metric-label">Elo vs DeepMind 270M<br>255 wins, 96 draws, 49 losses</div>
  </div>
  <div class="metric-card">
    <div class="metric-value">3 × 10<sup>19</sup></div>
    <div class="metric-label">Estimated training FLOPs<br>vs 3.4 × 10<sup>21</sup> for DeepMind 270M</div>
  </div>
  <div class="metric-card">
    <div class="metric-value">1,187 vs 1,283</div>
    <div class="metric-label">Estimated GFLOPs per move<br>Glance with search vs DeepMind 270M</div>
  </div>
</div>

## Results

| Glance player | Opponent | Wins | Draws | Losses | Relative Elo |
|---|---|---:|---:|---:|---:|
| 190M, best-first (48 boards) | DeepMind 270M, one ply | 255 | 96 | 49 | **+198 ± 17** |
| 190M, best-first (48 boards) | DeepMind 136M, one ply | 275 | 77 | 48 | **+224 ± 18** |
| 190M, fixed three-ply (13 boards) | DeepMind 270M, one ply | 139 | 112 | 149 | −9 ± 15 |
| 190M, one ply with conversion rules | DeepMind 136M, one ply | 55 | 76 | 269 | −207 ± 18 |

Each final match used 200 opening lines from DeepMind's opening book, sampled with seed 0 and played from both colors. The games were clock-free. Stockfish adjudicated unfinished games at the 400-ply cap using depth 12 and a ±3-pawn threshold. It adjudicated three games in the flagship 48-board match against DeepMind 270M. Elo comes from the game score with draws worth half a point. The ± values are one standard error from per-game scores. [Game-level results](static/data/head-to-head.csv)

### Playing strength at a fixed search budget

On the same 190M checkpoint, swapping fixed three-ply search for best-first search gained **+66 ± 14 Elo** at a nominal budget of 13 board evaluations. Increasing best-first search to 48 boards gained **+207 ± 17 Elo** against the same three-ply baseline. The fixed search examines the top three moves and the top three replies to each. The 60M checkpoint gained **+78 ± 15 Elo** from the 13-board swap and averaged **0.976 seconds per move** on one CPU thread in a 10-position sample (median 0.980, maximum 1.006). All three comparisons used 400 games.

The 190M network solved **8,686 of 10,000** ChessBench puzzles at one ply, compared with **9,426 of 10,000** for DeepMind 270M. On 200 positions starting at least five pawns ahead, with Stockfish given 100,000 nodes per reply, best-first search raised the 190M player's win rate from **190/200 to 199/200**. Both players used the same conversion rules.

<figure class="chart-fig" id="chart-frontier">
  <figcaption><strong>Figure 1.</strong> Direct results against DeepMind 136M at estimated inference costs. The 13-board best-first players were tested against their own fixed three-ply baselines in the comparisons above.</figcaption>
</figure>

### What the compute estimates cover

The training comparison is between Glance's final 190M run (**3 × 10<sup>19</sup> FLOPs**) and DeepMind's released 6.4-million-step 270M checkpoint (**about 3.4 × 10<sup>21</sup> FLOPs**). Glance's budget counts roughly 400 FLOPs per parameter per board seen. The DeepMind estimate counts about six FLOPs per parameter per token, plus attention, across 79 tokens and 4,096 examples per step. These figures cover the checkpoint training budgets. The full research program also included model sweeps and exploratory runs.

For inference, we estimate 24.7 GFLOPs per 190M board evaluation and multiply by the search budget of 48. For DeepMind 270M we estimate 1,283 GFLOPs at about 30 legal moves. The DeepMind cost varies with the number of legal moves, and Glance can stop search early. The conversion rules may request additional evaluations in some player configurations. In the 270M match, the logged averages were **0.524 seconds per move for Glance** and **0.184 seconds for DeepMind** with four game workers on the RTX 3090 Ti. FLOP estimates and elapsed time measure different costs.

### Stockfish gauntlet

The original 100-game gauntlet put the 190M best-first player at **3002 ± 59** on the nominal Stockfish 19 `UCI_Elo` scale. We then played 200 games on fresh, color-paired openings concentrated around the model's estimated strength. They yielded **2997 ± 27**, with a combined estimate of **2998 ± 24**. Stockfish used a 60-second clock with a 0.6-second increment per move. Glance used its search budget. All settings, including 3190, used `UCI_LimitStrength`. The fitted estimate applies to this benchmark protocol. [Stockfish strength settings](https://official-stockfish.github.io/docs/stockfish-wiki/Stockfish-FAQ.html#how-do-skill-level-and-uci-elo-work)

| Stockfish setting | Wins | Draws | Losses |
|---|---:|---:|---:|
| 1900 | 20 | 0 | 0 |
| 2200 | 19 | 1 | 0 |
| 2500 | 19 | 1 | 0 |
| 2800 | 51 | 20 | 9 |
| 3000 | 21 | 34 | 25 |
| 3190 | 0 | 42 | 38 |
| **Total** | **130** | **98** | **72** |

<figure class="chart-fig" id="chart-gauntlet">
  <figcaption><strong>Figure 2.</strong> The 100-game protocol for Glance and the DeepMind baselines. The Glance 300-game estimate above includes the extension. Host CPU load varied across runs. [Game-level Glance results and run labels](static/data/stockfish-gauntlet.csv).</figcaption>
</figure>

## Demo

Replay four selected checkmates from the 400-game match against DeepMind 270M. Glance won 255 games and delivered checkmate in each win.

<div id="chess-demo-root"></div>

## Method

<figure class="method-fig" id="fig-arch">
  <img src="static/images/architecture.svg" alt="Board tokens feed the transformer, move queries read the encoded board, and best-first search sends selected positions back to the transformer">
  <figcaption><strong>Figure 3.</strong> One board evaluation supplies a value for every legal move. Search uses those values to choose which positions to evaluate next.</figcaption>
</figure>

### One board pass, one value per legal move

Glance encodes positions from the side to move. It uses 64 square tokens, with special square tokens for castling rights and en passant, plus one token for the halfmove clock. The 190M model uses 20 transformer layers of width 768, with pre-layer normalization, 32 channels per attention head and SwiGLU feed-forward layers. For each layer and head, the attention bias between two squares is indexed by their relative rank and file. A 15 × 15 table covers the offsets, with three additional entries for interactions with the clock token.

Each legal move becomes a query built from its origin, destination and promotion piece. One cross-attention layer lets each query read the shared board representation. The head predicts a 64-bin distribution for the Stockfish-derived move value. During training, HL-Gauss spreads each scalar target across nearby bins with a Gaussian with a standard deviation of 0.75 bin widths. During play, the mean of the predicted distribution is the initial action value, Q₀, from the mover's perspective. A value of 0.5 represents a draw. ChessBench supplies 15.3 billion annotated moves. Grouping by position gives about 528 million boards, so a single forward pass can learn from all the supplied moves for that board. [Ruoss et al., NeurIPS 2024](https://arxiv.org/abs/2402.04494)

### Best-first search on the model's own values

Each search edge starts with Q₀ and zero visits. Best-first search expands the most promising path until it reaches its board budget or solves the root within the explored tree.

1. **Select a leaf.** The search adds a visit bonus to each move's current value Q. The bonus is `0.25 × P × sqrt(1 + total visits) / (1 + move visits)`, where P is the softmax of the initial move values divided by 0.05.
2. **Evaluate and back up.** One forward pass evaluates all legal moves at the selected position. The parent move gets one minus the best child value because the opponent is now to move. Checkmates and draws found by the rules get exact values and propagate when they settle an edge.
3. **Choose the root move.** For unsettled moves, the final ranking averages the initial and backed-up values. The `+won` rules recognize mate in one and, when the best value reaches 0.95, prefer progress among similarly valued moves. They avoid repetition and favor moves that reset the halfmove clock.
4. **Batch on GPU.** In `bfs48b4+won`, 48 is the board budget including the root, and four is the maximum number of leaves evaluated in one batch. Temporary visits steer the next selection away from pending paths. On the 60M development match, four-leaf batches cut latency from 0.562 to 0.177 seconds per move. The observed strength difference was +33 ± 21 Elo at 200 games.

### Choosing a model size

We compared different model sizes at fixed training budgets and selected models using validation KL, a measure of how closely their move-value distributions matched the targets. Across five budgets from 10<sup>17</sup> to 10<sup>19</sup> FLOPs, the fitted best size grew approximately as compute to the power of 0.55–0.67. This range comes from fitting different budget subsets. At 3 × 10<sup>18</sup>, the smallest tested model was best, leaving the low end of the curve unsampled. At 10<sup>19</sup>, 60M and 106M were close. At 3 × 10<sup>19</sup>, 190M reached 0.6044 validation KL and 310M reached 0.6099 on different GPUs. Their direct one-ply match was +7 ± 15 Elo for 310M.

<figure class="chart-fig" id="chart-isoflop">
  <figcaption><strong>Figure 4.</strong> Selected validation KL results by model size and estimated training compute. The fits compare model sizes at the same budget. The lines here track individual sizes across budgets.</figcaption>
</figure>

## Related work

- **AlphaZero and Leela Chess Zero.** AlphaZero's network reads a position once and outputs a probability for every move plus one value for the position. Monte Carlo tree search then uses those outputs, and Leela Chess Zero is the open-source continuation. Glance's visit bonus follows AlphaZero's PUCT form. Glance differs in what the pass predicts: a value distribution for every move, learned from Stockfish labels instead of self-play, with a search budget of tens of boards rather than thousands. [Silver et al., Science 2018](https://www.science.org/doi/10.1126/science.aar6404) · [Leela Chess Zero](https://lczero.org)
- **Chessformer.** The Leela Chess Zero team's transformer also encodes the board once and scores all moves through attention between origin and destination squares. Its 240M policy network, with no search, exceeded the Elo of DeepMind's 270M model at about 30 times fewer FLOPs. Its value-based agents evaluate the position after each legal move, one pass per move. Glance moves the per-move values into the shared pass and spends the saved compute on search. [Monroe et al., 2024](https://arxiv.org/abs/2409.12272)
- **Searchless chess.** Ruoss et al. trained transformers on ChessBench and played by running one pass for each legal move. That design is the per-move baseline in the comparisons here. [Ruoss et al., NeurIPS 2024](https://arxiv.org/abs/2402.04494)

## What didn't work

- **One pass at equal label counts.** At 8.9M parameters, the one-pass query model reached 0.760 validation KL compared with 0.912 for a per-move model at comparable GPU time. At matched numbers of move labels, the one-pass model scored about 1.39 versus 0.91. Moves from the same board share information, so a move label and a new position measure different exposures.
- **Smaller batches and modified loss.** A batch of 256 gained +32 ± 11 Elo over 1,024 at 10<sup>18</sup> FLOPs. At 3 × 10<sup>18</sup>, the difference was −5 ± 11 Elo. Top-move weighting, a ranking term and an auxiliary board-value head also failed to meet the project's playing-strength criterion.
- **Mean backup at a small search budget.** In a 200-game development match at 13 boards, averaging search returns instead of using minimax scored −51 ± 22 Elo. The experiment used the 60M checkpoint and one opening sample.
- **Self-play fine-tuning.** One 60M candidate trained on search labels from 4,096 self-play games scored +17 Elo against its parent over 400 games. The 95% opening-pair bootstrap interval was −9 to +42 Elo. Development KL fell from 0.573 to 0.365 while move-value error stayed flat and agreement with the search teacher fell from 76.7% to 74.9%. One possible explanation is that the categorical targets became sharper without improving move choices.

## Reproducibility

The experiments ran on one workstation with an RTX 3090 and 3090 Ti. The 190M checkpoint trained on the 3090. The final best-first matches ran on the 3090 Ti with PyTorch 2.14, CUDA 13 and bfloat16 autocast. Training used AdamW, 1,024 boards per optimizer step, exponential moving-average weights and a warmup–stable–decay schedule. The 190M run extended its 10<sup>19</sup>-FLOP checkpoint from the start of learning-rate decay and finished at step 384,898. The JAX-to-PyTorch port matched the reference test sequences and differed by at most 0.0001 percentage points in predicted move values on the parity sample.

The release includes the 60M and 190M inference weights. The repository README lists the CPU quickstart, and the reproducibility guide gives the training and evaluation commands. The [head-to-head records](static/data/head-to-head.csv) and [gauntlet records](static/data/stockfish-gauntlet.csv) contain the per-game scores behind the reported margins.
