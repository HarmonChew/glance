# Glance

Glance is a chess transformer trained on Stockfish action values from DeepMind's ChessBench. It encodes each board once, scores every legal move, and uses those values to guide best-first search. In a 400-game match, the 190M model with a 48-board search budget scored **+198 ± 17 Elo** against DeepMind's 270M one-ply model at similar estimated inference FLOPs per move.

AlphaZero-style engines such as Leela Chess Zero also read the board once, but they output move probabilities. Glance outputs a value for every move and spends the compute it saves on a small search. The whitepaper's related-work section covers the differences.

[Whitepaper](https://glance.harmonchew.dev/) · [Play it in your browser](https://hchess.harmonchew.dev/) · [Reproduction guide](REPRODUCE.md) · [Head-to-head records](docs/static/data/head-to-head.csv) · [Stockfish gauntlet records](docs/static/data/stockfish-gauntlet.csv)

## Run Glance on CPU

Use Python 3.12. The commands below use the PyTorch CPU wheel on Linux.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu'
python -m pip install -r requirements.txt
```

Download the weights from the [`v1.0` release](https://github.com/HarmonChew/glance/releases/tag/v1.0) into `dist/` and verify them against [SHA256SUMS](SHA256SUMS). The 60M file is 238 MB and the 190M file is 761 MB.

| Release asset | Player | Use |
|---|---|---|
| `glance-60m.pt` | `bfs13+won` | CPU quickstart |
| `glance-190m.pt` | `bfs48b4+won` | Flagship match configuration |

```sh
mkdir -p dist
curl -L -o dist/glance-60m.pt https://github.com/HarmonChew/glance/releases/download/v1.0/glance-60m.pt
(cd dist && sha256sum -c --ignore-missing ../SHA256SUMS)
```

Then run it:

```sh
python evaluate.py move --ckpt dist/glance-60m.pt --player bfs13+won
python download.py puzzles --min-free-gb 0
python evaluate.py puzzles --ckpt dist/glance-60m.pt --limit 20
```

The first command prints a UCI move from the starting position. Pass `--fen '…'` to use another position. The last command checks the first 20 ChessBench puzzles using the one-ply model. Glance inference uses PyTorch and the chess rules implemented in python-chess.

## Use it in a chess GUI or on Lichess

[uci.py](uci.py) runs Glance as a UCI engine, so chess GUIs, cutechess-cli and lichess-bot can load it. In a GUI, add the venv's Python as the command and `uci.py` as its argument, or run it directly:

```sh
python uci.py --weights dist/glance-60m.pt --player bfs13+won
```

Glance spends a fixed search budget on every move and has no clock management. Below `--low-time` milliseconds on its own clock (10 s by default) it plays the one-pass `1ply+won` move instead. The reported score converts the predicted win chance to centipawns and is approximate.

To run it as a Lichess bot, install [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) and start from [lichess-bot.yml.example](lichess-bot.yml.example).

## Read the whitepaper

Run a local server and open [localhost:8000](http://localhost:8000) for the charts and four game replays. The page loads JavaScript and styles from public CDNs.

```sh
python -m http.server 8000 --directory docs --bind 127.0.0.1
```

## Source and licenses

- [model.py](model.py) and [encode.py](encode.py) implement the network and board encoding. The network class is `BoardNet`. `PerMoveNet` is the per-move baseline.
- [engine.py](engine.py) implements search and the rules for converting won positions.
- [train.py](train.py) and [REPRODUCE.md](REPRODUCE.md) describe training from ChessBench.
- [evaluate.py](evaluate.py), [match.py](match.py), [play.py](play.py), and [conversion.py](conversion.py) implement the evaluation protocols.

See [NOTICE.md](NOTICE.md) for asset licenses and acknowledgments and [CITATION.cff](CITATION.cff) for citation information.
