# Reproduce the Glance results

Use the [CPU quickstart](README.md#run-glance-on-cpu) to check installation. For the original GPU experiments, use Python 3.12 and PyTorch 2.14.1 with CUDA 13. Install the appropriate PyTorch build before installing the remaining [requirements](requirements.txt). Device selectors accept `cpu`, `cuda`, `cuda:N`, and the original hardware names `3090` and `ti`.

On Linux with a CUDA 13-compatible NVIDIA driver, use:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.1+cu130'
python -m pip install -r requirements.txt
```

## Check the code and data

```sh
python test_encode.py
python test_model.py
python test_engine.py
python test_losses.py
python download.py benchmark --min-free-gb 1
python test_chessbench.py data/chessbench/test/action_value_data.bag
```

The `benchmark` download contains the original opening book, puzzle set, and action-value test bag. Remove `--limit` from the quickstart to evaluate all 10,000 puzzles. Run the one-ply action-value metrics with:

```sh
python evaluate.py chessbench --ckpt dist/glance-190m.pt
```

`evaluate.py table --positions positions.jsonl` scores an optional table of positions with Stockfish move evaluations. Each JSONL row has `fen`, `best_move`, `candidates` (objects with `uci`) and `move_cp` (UCI to centipawns). The original table came from a separate project and is not included.

## Port the 270M baseline

DeepMind's published checkpoint contains JAX parameters. Prepare the upstream code and checkpoint, then run the export in a separate CPU JAX environment.

```sh
python download.py dm270m --min-free-gb 5
unzip -q data/checkpoints/270M.zip -d data/checkpoints
mkdir -p data/third_party
git clone https://github.com/google-deepmind/searchless_chess.git data/third_party/searchless_chess
git -C data/third_party/searchless_chess checkout 90ae0e6b121673fc3079aaeffa047580bb600c0a
python3.12 -m venv .venv-jax
.venv-jax/bin/python -m pip install -r requirements-jax.txt
JAX_PLATFORMS=cpu .venv-jax/bin/python port_deepmind.py export --model 270M
OMP_NUM_THREADS=1 python port_deepmind.py check --model 270M
```

The export uses the 6.4M-step `params` tree. The parity check verifies move ordering, tokenization, and log-probabilities on eight built-in boards and writes `data/checkpoints/270M.pt`. The original check used 30 additional FENs. Use `--positions path/to/positions.jsonl --boards 30` on export to add FENs from a JSONL file.

## Run the headline match

Install Stockfish 19 for depth-12 adjudication at the ply cap. Put the executable on PATH as `stockfish` or set the environment variable `STOCKFISH` to its path. Run the full match with the two checkpoints and the opening book.

```sh
mkdir -p logs
python match.py 'dist/glance-190m.pt:bfs48b4+won' 'data/checkpoints/270M.pt:1ply' \
  --openings 200 --seed 0 --max-plies 400 --device cuda --workers 4 \
  --save logs/glance-vs-dm270m.jsonl
```

For a CPU smoke test, use `--device cpu --workers 1 --openings 1 --max-plies 20`. Each opening is played from both colors. The original full run used an RTX 3090 Ti and bfloat16 autocast. CPU results and timings can differ from the original GPU run. The [head-to-head records](docs/static/data/head-to-head.csv) show the 255 wins, 96 draws, and 49 losses in the original match. Full move lists for that match are in [flagship-games.jsonl](bench/flagship-games.jsonl).

The original Stockfish gauntlet used `play.py gauntlet` with `--player bfs48b4+won --elo 1900,2200,2500,2800,3190 --openings 10 --seed 0 --max-plies 400`. The 200-game extension used a seed of 200 to sample fresh openings and assigned 30 pairs at 2800, 40 at 3000, and 30 at 3190. The [gauntlet records](docs/static/data/stockfish-gauntlet.csv) give the exact opening and color for every game. Clocked Stockfish results depend on available CPU time.

## Train the released models

Download the public data and build the grouped board arrays. These are the full-scale commands. Action shards total about 1.1 TB before conversion. The converter verifies each shard before deleting its raw file. The grouped arrays occupy about 109 GB.

```sh
python download.py states actions
python prepare_data.py states
python prepare_data.py actions
python group_data.py boards
python group_data.py group
```

Both checkpoint families used one GPU, batch 1,024, microbatch 256, holdout hash bucket 255, seed 0, 64 value bins, AdamW, and EMA. Initialize each family at its first row, then resume succeeding rows from the previous run's `decay-start.pt`. The extension resumes the optimizer, data stream, EMA, and original warmup length.

| Family | Depth × width | Heads | Learning rate | Total steps | Eval interval |
|---|---|---:|---:|---:|---:|
| 60M | 14 × 512 | 16 | 3.536e−4 | 41,063 | 5,200 |
| 60M | 14 × 512 | 16 | 3.536e−4 | 123,188 | 15,400 |
| 60M | 14 × 512 | 16 | 3.536e−4 | 410,628 | 51,400 |
| 190M | 20 × 768 | 24 | 2.887e−4 | 12,830 | 1,700 |
| 190M | 20 × 768 | 24 | 2.887e−4 | 38,490 | 4,900 |
| 190M | 20 × 768 | 24 | 2.887e−4 | 128,299 | 16,100 |
| 190M | 20 × 768 | 24 | 2.887e−4 | 384,898 | 9,700 |

For each row, substitute its values for `LAYERS`, `WIDTH`, `HEADS`, `LR`, `STEPS`, and `EVAL_EVERY`. Use a different output directory for each row. For a resumed stage, copy `decay-start.pt` from the preceding stage to `$OUT/last.pt` and add `--resume`.

The grouped reader memory-maps arrays for all 256 buckets. If your shell has a low open-file limit, raise it with `ulimit -n 8192` before training.

```sh
python train.py --source grouped --holdout 255 --block 65536 \
  --arch board --head query --query-layers 1 --bias disp2d --ffn-mult 4 --buckets 64 \
  --layers "$LAYERS" --width "$WIDTH" --heads "$HEADS" --lr "$LR" \
  --batch 1024 --micro 256 --warmup 0.01 --decay 0.2 --final-lr 0.1 --wd 0.1 --ema 0.999 \
  --compile --seed 0 --steps "$STEPS" --eval-every "$EVAL_EVERY" --ckpt-minutes 20 \
  --device cuda --out "$OUT"
```

The evaluation uses 10,000 validation boards, 10,000 test boards and the first 1,000 puzzles by default. The whitepaper's self-play section describes an exploratory run and gives its recorded result.

Once training finishes, export the EMA weights and architecture configuration:

```sh
python export_weights.py "$OUT/final.pt" dist/glance-190m.pt
```
