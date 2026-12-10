# chess-model

**KF-bot** (Khoi's Friend Bot) is a chess engine that learns in two stages on one consumer GPU
(the code is the `chessnet` package):

1. **Supervised pretraining** on strong human games from the Lichess database: the
   network learns to predict the move played and the game result.
2. **Self-play reinforcement learning** (AlphaZero-style): the network plays itself
   with Monte Carlo tree search, and trains on the search results and game outcomes.

Starting from human games skips the months of random play that self-play from
scratch would need on a single GPU.

## Setup

Uses the `chess` conda env (Python 3.9):

```
conda activate chess
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Run all commands from the repository root.

## 1. Get games

Download a monthly file of rated standard games from <https://database.lichess.org/>
(recent months are about 30 GB compressed). Then encode the games you want into
training shards:

```
python -m chessnet.prepare_data data/pgn/lichess_db_standard_rated_2024-01.pgn.zst ^
    --out data/supervised --min-elo 2000 --max-games 1000000
```

- `--min-elo 2000` keeps games where both players are rated 2000 or more.
- Bullet is skipped by default (`--min-time 180`).
- One million games is about 80 million positions, roughly 9 GB on disk.
- Running it again on another file adds more shards to the same folder.

## 2. Supervised training

```
python -m chessnet.train_supervised --data data/supervised --out runs/supervised --epochs 2
```

The default network is 10 residual blocks × 128 channels (7.2M parameters). On an
RTX 4070 Laptop GPU it trains at about 9,000 positions/s, so 80M positions take
about 2.5 hours per epoch. Add `--resume` to continue after stopping.

The last shard is held out: watch the `validation` line. Top-1 move accuracy around
50% on 2000+ games is a good result.

## 3. Self-play

```
python -m chessnet.selfplay --init runs/supervised/model.pt --run runs/selfplay --sup-data data/supervised
```

Each generation plays `--games` games with `--workers` processes, trains on the
last `--window` generations, and every `--eval-every` generations plays a match
against the starting network (logged in `runs/selfplay/log.jsonl`).

- Stop it with Ctrl+C, and run the same command again to resume.
- `--sup-data` mixes 20% human positions into each batch, which stops the network
  from forgetting what it learned from human games early on.
- If the GPU is not busy, use more workers. If the CPU is the limit, use fewer
  workers with more `--parallel-games` each.

### Training against Stockfish instead

```
python -m chessnet.selfplay --run runs/selfplay --sup-data data/supervised --opponent stockfish ^
    --stockfish-path tools/stockfish_dl/stockfish/stockfish-windows-x86-64-universal.exe --stockfish-elo 1800
```

The bot plays half its games as White and half as Black against Stockfish limited to
a rating (`UCI_Elo`). After each round the level goes up 100 if the bot scored over
60%, down 100 under 40%, so the games stay competitive. The bot's own moves are
recorded with its search results as before. In Stockfish's positions, a full-strength
Stockfish (`--teacher-nodes`) picks the move the network learns. Every game is saved
as `runs/selfplay/data/gen_*_games.json`. `scripts/run_pipeline.cmd` uses this mode and
downloads Stockfish 19 if needed.

### Rating against Stockfish

```
python -m chessnet.rate runs/selfplay/latest.pt --stockfish-path <stockfish.exe>
```

This plays 16 games at each of several Stockfish levels and fits the rating that best
explains the results, with a 95% interval. Stockfish's levels are calibrated against
other engines, so this is an engine-scale rating, not a Lichess or FIDE rating.

## 4. Test it

```
# match two players: checkpoints, "random", or "stockfish"
python -m chessnet.arena runs/selfplay/latest.pt runs/supervised/model.pt --games 100 --sims 200
python -m chessnet.arena runs/selfplay/latest.pt stockfish --stockfish-path C:/tools/stockfish.exe --stockfish-elo 1500

# play it yourself in the terminal
python -m chessnet.play runs/selfplay/latest.pt --color white --sims 400

# use it from any UCI chess GUI
python -m chessnet.uci runs/selfplay/latest.pt
```

### Play in the browser

The website's play page runs KF-bot entirely in the visitor's browser (onnxruntime-web
plus a TypeScript port of the encoding and search). To publish a newer network:

```
pip install onnx onnxruntime
python -m chessnet.export_web runs/selfplay/latest.pt --out web/kfbot.onnx --test web/kfbot_test.json
```

This writes the network as ONNX with float16 weights (about 15 MB) and checks it against
PyTorch. Copy `web/kfbot.onnx` to the website's `public/kfbot/kfbot.onnx`, and run the
website's `node scripts/check-kfbot.ts <path to kfbot_test.json>` to confirm that the
browser code reads positions exactly as the Python code does.

## How it works

**[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** explains the whole process in detail:
board encoding, the network, both training stages, the search tree with a worked
example, the losses, and where the time goes.

| File | What it does |
|---|---|
| `chessnet/encoding.py` | Board → 14 packed 64-bit words, seen from the side to move; 1,880-move policy index |
| `chessnet/model.py` | Residual network with squeeze-excitation, policy + win/draw/loss heads; fast CUDA-graph inference |
| `chessnet/prepare_data.py` | Streams Lichess PGN files, filters games, writes shuffled shards |
| `chessnet/train_supervised.py` | Trains on shards loaded straight onto the GPU |
| `chessnet/mcts.py` | Batched PUCT search over many games at once, with tree reuse |
| `chessnet/selfplay.py` | Self-play workers, replay window, training loop, evaluation |
| `chessnet/arena.py` | Matches and Elo estimates against other nets, random play or Stockfish |
| `chessnet/export_web.py` | Exports a checkpoint to ONNX for the website's in-browser play page |

`machinelearning.py` and `board.ipynb` are the original random self-play environment.
