# How KF-bot learns chess

KF-bot (Khoi's Friend Bot) is the bot's name; its code lives in the `chessnet` Python package.

This document explains, step by step, how this project turns a neural network that
knows nothing into a chess player. Every number below is the actual setting used in
the code, with the file where it lives.

- [1. The big picture](#1-the-big-picture)
- [2. How a chess position becomes numbers](#2-how-a-chess-position-becomes-numbers)
- [3. The neural network](#3-the-neural-network)
- [4. Stage 1: learning from human games](#4-stage-1-learning-from-human-games)
- [5. Stage 2: learning by playing itself](#5-stage-2-learning-by-playing-itself)
- [6. The search tree in detail](#6-the-search-tree-in-detail)
- [7. From a finished search to training data](#7-from-a-finished-search-to-training-data)
- [8. Training on self-play data](#8-training-on-self-play-data)
- [9. Why this works: the tree as a teacher](#9-why-this-works-the-tree-as-a-teacher)
- [10. Where the time goes: CPU vs GPU](#10-where-the-time-goes-cpu-vs-gpu)
- [11. Reading the logs](#11-reading-the-logs)
- [12. Settings reference](#12-settings-reference)
- [13. Glossary](#13-glossary)
- [14. Possible improvements](#14-possible-improvements)

---

## 1. The big picture

The engine is one neural network plus a search procedure.

- The **network** looks at a single position and instantly gives two answers:
  - **policy:** how likely each legal move is to be the best one;
  - **value:** how likely the side to move is to win, draw or lose.
- The **search** (Monte Carlo tree search, MCTS) calls the network hundreds of times
  to look ahead along real move sequences, and reaches a better decision than the
  network's first impression.

Learning happens in two stages:

```
STAGE 1: SUPERVISED                     STAGE 2: SELF-PLAY (repeats forever)
───────────────────                     ────────────────────────────────────
912k human games (both 2000+)           ┌─► play 1,024 games against itself,
        │                               │   searching before every move
        ▼                               │           │
network learns to predict               │           ▼
 • the move the human played            │   save (position, search result,
 • who won the game                     │         final game result)
        │                               │           │
        ▼                               │           ▼
 runs/supervised/model.pt ──────────────┤   train the network to match the
                                        │   search and the game results
                                        │           │
                                        └───────────┘  (one "generation")
```

Stage 1 gives the network reasonable instincts quickly. Stage 2 lets it improve beyond
the humans it copied, using its own search as a teacher.

---

## 2. How a chess position becomes numbers

*Code: `chessnet/encoding.py`, `unpack` in `chessnet/model.py`*

### Always from the side to move

The network always sees the board **from the point of view of the player about to
move**, as if that player were White moving up the board. When Black is to move, the
board is flipped vertically and the colours are swapped. So "my pieces" and "their
pieces" mean the same thing in every position, and the network does not have to learn
everything twice (once for White and once for Black).

### The 20 input planes

The network's input is a stack of twenty 8×8 grids ("planes"):

| Planes | Content |
|---|---|
| 0–5 | My pawns, knights, bishops, rooks, queens, king (1 where the piece is, 0 elsewhere) |
| 6–11 | Their pawns, knights, bishops, rooks, queens, king |
| 12 | The en-passant target square, only if an en-passant capture is actually legal |
| 13–16 | Castling rights: my kingside, my queenside, their kingside, their queenside (whole plane 1 or 0) |
| 17 | 1 if this position has occurred before in the game (repetition) |
| 18 | Halfmove clock / 100 (progress towards the 50-move draw rule) |
| 19 | All ones (helps the convolutions detect the board edge) |

### Compact storage

Storing 20 × 64 numbers per position would make datasets huge. Instead each position
is stored as **14 64-bit integers** (112 bytes): 12 "bitboards" (one bit per square for
each piece type and colour), one bitboard for en passant, and one integer packing the
castling flags, repetition flag and halfmove clock. The 72 million supervised positions
take about 8 GB this way. The bits are expanded into planes **on the GPU** in `unpack`,
just before they enter the network.

### Moves as numbers: the 1,880-move list

The network's policy output is a list of **1,880 numbers, one per possible move**. The
list contains every move that could ever be legal for the side to move:

| Kind | Count |
|---|---|
| Queen-style moves (any distance in 8 directions, from every square) | 1,456 |
| Knight jumps | 336 |
| Pawn promotions from the 7th rank (3 directions × 8 files, 4 pieces each) | 88 |
| **Total** | **1,880** |

Rooks, bishops, kings, pawn pushes, captures and castling are all covered by the
queen-style moves (castling is the king moving two squares). Because the board is
always seen from the side to move, Black's moves are mirrored into the same list.

In any real position only 20–40 of the 1,880 entries are legal. During search the
illegal entries are simply ignored and the legal ones are renormalised to sum to 100%.

---

## 3. The neural network

*Code: the `ChessNet` class in `chessnet/model.py`*

```
20 input planes (8×8)
      │
  3×3 convolution → 128 channels, batch norm, ReLU                ("stem")
      │
  10 × residual block:                                              ("tower")
      3×3 conv → BN → ReLU → 3×3 conv → BN → squeeze-excitation → + input → ReLU
      │
      ├──────────────────────────────┐
      ▼                              ▼
 POLICY HEAD                    VALUE HEAD
 1×1 conv → 32 ch, BN, ReLU     1×1 conv → 32 ch, BN, ReLU
 flatten (2,048)                flatten (2,048) → 128 → ReLU
 linear → 1,880 move logits     linear → 3 logits: [loss, draw, win]
```

- **Residual blocks** let information flow through many layers without fading. Each
  3×3 convolution sees a square and its neighbours. Stacking 20 of them (10 blocks × 2)
  lets information travel across the whole board, so the network can relate, say, a
  bishop on a2 to a king on g8.
- **Squeeze-excitation** gives each block a global summary of the board (average of
  every channel) and lets it re-weight its channels based on that summary. It is cheap
  and is used by strong engines such as Leela Chess Zero.
- **Policy head:** 1,880 raw scores ("logits"). A softmax turns them into probabilities.
- **Value head:** three probabilities: loss, draw, win, for the side to move. A single
  number is computed from them for the search: **value = P(win) − P(loss)**, between
  −1 (certain loss) and +1 (certain win). Predicting draws separately is more
  informative than one number, because "50% win, 50% loss" and "100% draw" both average
  to 0 but are very different positions.

Size: **7.2 million parameters** (10 blocks × 128 channels). Change with
`--blocks` and `--channels` in supervised training.

---

## 4. Stage 1: learning from human games

### 4.1 Data

*Code: `chessnet/prepare_data.py`*

The pipeline downloads one month of rated games from the Lichess database (January
2019: 33.9 million games, 10 GB compressed) and keeps only games where:

- **both players are rated 2000 or more** (`--min-elo 2000`);
- the game is not bullet: base time + 40 × increment ≥ 180 seconds (`--min-time 180`),
  the same formula Lichess uses to classify speeds;
- the game ended normally or on time (abandoned games and rule violations are skipped);
- the game lasted at least 10 plies (half-moves).

That left **912,451 games and 72.1 million positions**. For every position in every
game, three things are stored:

| Field | Meaning |
|---|---|
| `packed` | the position (14 integers, see section 2) |
| `move` | index (0–1,879) of the move the human played |
| `result` | the final result **for the player to move**: +1 won, 0 drew, −1 lost |

The positions are shuffled within shards of 1 million and written to
`data/supervised/shard_*.npz`. The last shard is held out for validation: the network
never trains on it, so it measures how well the network generalises to new games.

### 4.2 What the network learns

*Code: `chessnet/train_supervised.py`, `compute_loss` in `chessnet/model.py`*

For each position the network makes its two predictions, and two errors are measured:

- **Policy loss** (cross-entropy): how surprised the network was by the human's move.
  If it gave the played move probability *p*, the loss is −log(*p*). Giving the right
  move 50% costs 0.69; giving it 5% costs 3.0.
- **Value loss** (cross-entropy): how surprised it was by the game result. If it said
  55% win and the player did win, the loss is −log(0.55) = 0.60.

```
total loss = policy loss + 0.5 × value loss
```

The value loss is weighted by 0.5 because a human game result is a noisy label: a
player can be winning in a position and still lose the game 30 moves later through a
blunder. Over millions of positions the network still learns which positions tend to
be won, but it should not chase every individual result too hard.

### 4.3 Training settings

| Setting | Value | Why |
|---|---|---|
| Batch | 1,024 positions | big enough to use the GPU well |
| Optimiser | AdamW, weight decay 1e-4 | standard, robust |
| Learning rate | warm up over 500 steps to 1e-3, then cosine decay to 5e-5 | big steps early, fine adjustments late |
| Passes over the data | 2 (140,544 steps) | |
| Gradient clipping | 5.0 | protects against occasional huge updates |
| Precision | bfloat16 autocast, channels-last memory layout | about 20% faster on this GPU |

The data is loaded **straight onto the GPU** one shard at a time (115 MB per million
positions), and batches are cut from it there. No CPU data-loading workers are needed.

### 4.4 What the numbers mean

- **acc:** how often the network's top move equals the human's move. Around 50% on
  2000+ games is good: humans themselves often have several reasonable choices.
- **policy:** typically falls from about 7.5 (random guessing among 1,880 moves) to
  about 1.6–1.8.
- **value:** starts around 1.0 and falls slowly to about 0.8. It cannot go much lower,
  because many game results are not decided by the position (see 4.2).

At the end, `runs/supervised/model.pt` is a network that plays roughly like the
average 2000-rated player *on instinct*. With search added at play time it plays
noticeably better.

---

## 5. Stage 2: learning by playing itself

*Code: `chessnet/selfplay.py`*

Self-play runs in **generations**. Each generation does three things:

```
┌───────────────────────────────────────────────────────────────────────┐
│ 1. PLAY     4 worker processes × 192 games in flight each              │
│             1,024 games total, using the newest network                │
│             every move: search, record, play                           │
│             output: runs/selfplay/data/gen_XXXXX_wYY.npz               │
├───────────────────────────────────────────────────────────────────────┤
│ 2. TRAIN    on the last 8 generations of games (+20% human positions)  │
│             output: runs/selfplay/latest.pt                            │
├───────────────────────────────────────────────────────────────────────┤
│ 3. EVALUATE every 5 generations: 64-game match vs the starting network │
│             output: a line in runs/selfplay/log.jsonl                  │
└───────────────────────────────────────────────────────────────────────┘
```

Inside a single game, every move goes through the same cycle:

```
position ──► SEARCH (hundreds of network calls) ──► visit counts per move
                                                         │
                         ┌───────────────────────────────┤
                         ▼                               ▼
              record position + visit shares       choose a move
              (only for "full" searches)           play it, reuse the tree
                                                         │
                                          game over? ──► attach the result
                                                         to every recorded position
```

Sections 6–8 go through each part in detail.

---

## 6. The search tree in detail

*Code: `chessnet/mcts.py`*

### 6.1 What the tree stores

Each **node** is a position. Each **edge** out of it is a legal move, and stores:

| Symbol | Meaning |
|---|---|
| **P** | prior: the network's probability for this move |
| **N** | visit count: how many simulations went through this move |
| **W** | total value collected through this move |
| **Q = W / N** | average value: how good this move has proven so far |

All values at a node are from the point of view of **the player choosing the move at
that node**.

### 6.2 One simulation

A search is a number of **simulations** (400 for a full search). Each simulation:

```
1. SELECT    start at the root; at each node pick the edge with the best score
             (formula below); follow it, playing the move on the board;
             stop when reaching a position not yet in the tree

2. EVALUATE  if the game is over there: score it exactly by the rules
               checkmate       → −1 for the side to move (they have lost)
               stalemate, insufficient material, 50-move rule,
               or a repetition → 0
             otherwise: add the position to the batch for the network,
             which returns its policy (priors for the new node's moves)
             and its value

3. BACKUP    walk back up the path; add the value to every edge's N and W,
             flipping the sign at each level
```

**Why the sign flips:** a value of +0.4 means "good for the side to move". The edge
leading *into* that position belongs to the opponent, for whom it is −0.4. One level
higher it is +0.4 again, and so on. `_backup` does this.

**Repetition inside the search:** a position that repeats an earlier one is scored as
a draw immediately, even though a real draw needs three repetitions. It is a standard
shortcut (Leela Chess Zero uses it too): if either side can force a repeat, the
position is effectively a draw, and searching the loop further wastes simulations.

**No playouts:** classic MCTS played random games to the end to score a position. Here
the network's value estimate replaces that, which is far more accurate and much
cheaper.

### 6.3 Choosing which move to explore: the PUCT formula

At each node the search picks the edge with the highest score (`Node.select`):

```
score(move) = Q(move)  +  U(move)

U(move) = c_puct × P(move) × √(max(total visits at node, 1)) / (1 + N(move))
c_puct = 1.75
```

- **Q** is *exploitation*: prefer moves that have scored well.
- **U** is *exploration*: prefer moves the network likes (high P) that have few visits
  (low N). U shrinks as a move is visited more. It grows slowly as the node's total
  visits grow, so a neglected move eventually gets another look.

**First-play urgency (FPU):** an unvisited move has no Q yet. It gets an assumed Q of

```
FPU = (node value + sum of values collected here) / (1 + total visits)
      − 0.3 × √(sum of priors of the moves already visited)
```

That is "slightly worse than the average result at this node so far". The penalty
grows as more of the network's probability has already been explored. The effect: the
search digs deeper into promising moves instead of trying every unlikely move once.

### 6.4 A worked example

The root position (White to move) has value 0.1 according to the network, and four
moves with priors Nf3 0.40, Qh5 0.30, d4 0.20, other 0.10. Qh5 is a trap: it loses
the queen.

**Simulation 1.** Nothing is visited yet, so √(max(0, 1)) = 1 and FPU = 0.1:

| Move | Q (FPU) | U = 1.75 × P × 1 / 1 | Score |
|---|---|---|---|
| Nf3 | 0.10 | 0.70 | **0.80** ← chosen |
| Qh5 | 0.10 | 0.525 | 0.625 |
| d4 | 0.10 | 0.35 | 0.45 |
| other | 0.10 | 0.175 | 0.275 |

The position after Nf3 scores −0.15 for Black, so Nf3 receives +0.15.

**Simulation 2.** FPU = (0.1 + 0.15)/2 − 0.3 × √0.40 = −0.065:

| Move | Q | U | Score |
|---|---|---|---|
| Nf3 | 0.15 | 1.75 × 0.40 × 1 / 2 = 0.35 | **0.50** ← chosen |
| Qh5 | −0.065 | 0.525 | 0.46 |
| d4 | −0.065 | 0.35 | 0.285 |

The search continues below Nf3 and that path returns +0.05: Nf3 now has N = 2, Q = 0.10.

**Simulation 3.** √2 = 1.414, FPU = (0.1 + 0.2)/3 − 0.19 = −0.09:

| Move | Q | U | Score |
|---|---|---|---|
| Nf3 | 0.10 | 1.75 × 0.40 × 1.414 / 3 = 0.33 | 0.43 |
| Qh5 | −0.09 | 1.75 × 0.30 × 1.414 / 1 = 0.74 | **0.65** ← chosen |

Qh5 gets explored. The network looks at the position after Qh5, recognises that
Black's reply traps the queen, and the value comes back as **−0.6** for White.

**Simulation 4.** √3 = 1.732, FPU = (0.1 − 0.4)/4 − 0.3 × √0.70 = −0.33:

| Move | Q | U | Score |
|---|---|---|---|
| Nf3 | 0.10 | 0.40 | **0.50** ← chosen |
| d4 | −0.33 | 0.61 | 0.28 |
| other | −0.33 | 0.30 | −0.02 |
| Qh5 | −0.60 | 0.45 | −0.15 |

Qh5 has dropped to the bottom after a single visit. Over the remaining simulations the
visits flow to whichever of Nf3 and d4 keeps returning good values. Qh5 is revisited
only rarely, when its U bonus has grown large enough to justify checking it again.

After 400 simulations the visit counts might look like this:

| Move | Network prior | Visits | Visit share |
|---|---|---|---|
| d4 | 20% | 240 | 60% |
| Nf3 | 40% | 140 | 35% |
| other | 10% | 12 | 3% |
| Qh5 | 30% | 8 | 2% |

The **visit shares are the tree's verdict**. They are better than the network's priors
because they are based on what actually happens a few moves later.

### 6.5 Searching many games at once

A single search is sequential: each simulation depends on the previous one. To give the
GPU large batches anyway, each worker runs **192 games side by side**. In each round,
every game runs the SELECT step until it reaches a new position. All of those positions
(up to 192) go to the GPU in **one batch**. Then every game runs its BACKUP. This
repeats until every game has finished its simulations for the current move.

---

## 7. From a finished search to training data

*Code: `play_games` in `chessnet/selfplay.py`*

### 7.1 Full and fast searches (playout cap randomisation)

Full searches are expensive, so each move flips a coin:

- **25% of moves get a full search** (400 simulations, with exploration noise). These
  positions are **recorded** as training examples.
- **75% get a fast search** (80 simulations, no noise). They are played but **not
  recorded**.

This idea comes from KataGo. Games still move quickly, and every training example comes
from a high-quality search.

### 7.2 Exploration noise

Before a full search, random **Dirichlet noise** (α = 0.3) is mixed into the root's
priors at 25% strength:

```
P(move) = 0.75 × network prior + 0.25 × random noise
```

Without it, the network would only ever explore moves it already likes. Occasionally the
noise boosts an overlooked move enough that the search discovers it is good, and the
network learns something new.

### 7.3 Choosing the move to play

- **First 30 plies:** a move is **sampled** in proportion to its visit count (a move
  with 60% of visits is played 60% of the time). This makes openings varied, so the
  network does not train on the same game over and over.
- **After that:** the **most-visited move** is played.

### 7.4 Tree reuse

After a move is played, the subtree below it becomes the new root. Everything already
explored there is kept, so the next search starts with a head start.

### 7.5 Ending games early

- **Resignation:** if the best move's Q is below **−0.9** (the side to move expects to
  lose almost surely), that side resigns. This saves the long, uninformative endings of
  lost games.
- **Resignation check:** in **20% of games resignation is disabled**, so the network
  keeps seeing positions where a "lost" game was actually saved. Without this, a wrong
  belief that some position is lost could never be corrected.
- **Length cap:** a game reaching 400 plies is scored as a draw.
- **Draws by rule:** threefold repetition, the 50-move rule, stalemate and insufficient
  material end the game as a draw.

### 7.6 What gets saved

For each recorded position:

| Field | Content |
|---|---|
| `packed` | the position |
| `pol_idx`, `pol_prob` | the 64 most-visited moves and their visit shares (rarely more than 64 moves get visits; the rest are negligible) |
| `result` | filled in when the game ends: +1 / 0 / −1 **for the player who was to move** in that position |

---

## 8. Training on self-play data

*Code: `train_generation` in `chessnet/selfplay.py`, `compute_loss` in `chessnet/model.py`*

### 8.1 The loss

Same two losses as in stage 1, but the policy target is now the tree's visit shares
instead of a single human move:

```
policy loss = − Σ over moves  (visit share) × log(network probability)
value loss  = − log(network's probability for the actual game result)
total loss  = policy loss + value loss
```

Using the numbers from section 6.4, if the network still has its original priors:

| Move | Visit share | Network prob | Share × −log(prob) |
|---|---|---|---|
| d4 | 0.60 | 0.20 | **0.97** |
| Nf3 | 0.35 | 0.40 | 0.32 |
| other | 0.03 | 0.10 | 0.07 |
| Qh5 | 0.02 | 0.30 | 0.02 |
| | | **policy loss** | **1.38** |

The biggest term is d4, which the tree liked far more than the network did, so training
mostly pushes d4 up. Probabilities must sum to 1, so raising d4 automatically lowers the
others, including Qh5. If the network matched the visit shares exactly, the loss would
reach its minimum, 0.86 in this example. That minimum is not 0 because the target is
itself spread over several moves.

For the value: if the network said 55% win / 30% draw / 15% loss and that player went on
to win, the value loss is −log(0.55) = 0.60, and training pushes "win" up for positions
like this one.

### 8.2 What it trains on

- **Replay window:** the games from the **last 8 generations**. Older games were played
  by a weaker network and become less useful; the newest positions are mixed with
  recent ones so the network does not overfit to a single generation.
- **How much:** enough steps that each new position is seen about **3 times** on
  average over its life in the window (`--reuse 3`).
- **20% human positions:** each batch of 1,024 has 204 positions from the
  supervised data (one-hot policy target on the human move). Early self-play games are
  low quality, and this stops the network from forgetting the general knowledge it got
  from human games.
- **Learning rate:** constant 2e-4 (AdamW), lower than stage 1. This is fine-tuning,
  not learning from scratch.

### 8.3 Evaluation

Every 5 generations, the new network plays a **64-game match against the starting
(supervised) network**:

- 32 random two-ply openings (one random move by each side), each played twice with
  colours swapped, so neither side benefits from a lucky opening or colour.
- 100 simulations per move, no noise, always the most-visited move.
- The score (win = 1, draw = ½) is converted to an **Elo difference**:
  Elo = −400 × log₁₀(1/score − 1). A score of 0.64 is about +100 Elo; 0.76 is about
  +200.

Checkpoints are kept every 10 generations in `runs/selfplay/gen_XXXXX.pt`;
`latest.pt` is always the newest.

---

## 9. Why this works: the tree as a teacher

The search is a **teacher built from the student itself**. It uses only the network's
own judgements, but it uses them more carefully: along actual move sequences, several
moves deep. That reliably produces better decisions than the network's first
impression. Training then makes the first impression closer to the careful decision.

```
network ──guides──► search ──finds better moves──► training targets
   ▲                                                       │
   └────────────── network learns to match them ◄──────────┘
```

Each turn of the loop helps the next:

- a **better policy** means the search wastes fewer simulations on bad moves;
- a **better value** means more accurate scores at the end of each path;
- so the next search is a better teacher.

This is called **policy improvement**: search turns a policy into a better one, and
training distils the better policy back into the network.

### Two teachers, and why both are needed

| Teacher | Teaches | Where its knowledge comes from |
|---|---|---|
| The search tree | which move to play (policy) | the network, thinking longer |
| The game result | how good a position is (value) | the rules of chess |

If the network learned only from its own search, it could become confidently wrong: all
of its judgements would come from the same flawed evaluations. The game result is decided
by the rules (checkmate is checkmate), so the value target ties the whole system to
reality. Checkmates and draws inside the search are also scored by the rules, not by the
network.

### Why not simpler reinforcement learning (e.g. PPO)?

Methods like PPO learn only from the final result of each game. That is one number for
about 80 moves, and they only learn about moves they actually played. The search instead
gives a detailed target at **every** recorded position, covering moves the network never
intended to play. In games like chess, where the rules allow perfect lookahead, this is
far more efficient. That is why AlphaZero, Leela Chess Zero and KataGo all use search.

### Why start from human games?

Self-play from scratch starts with random instincts, so for a long time the "teacher" is
calculating with nonsense. That took AlphaZero thousands of TPUs. Copying strong humans
first means the search is a useful teacher from the first generation, which makes
self-play feasible on a single laptop GPU.

---

## 10. Where the time goes: CPU vs GPU

### Supervised training is GPU-bound

The data is already prepared and sits on the GPU, so the GPU is busy all the time
(about 95% utilisation). Measured on an RTX 4070 Laptop GPU: **about 9,000 positions
per second**.

### Self-play is mostly CPU-bound

For each simulation, only the network evaluation runs on the GPU. Everything else is
Python on the CPU:

| Step | Runs on |
|---|---|
| walk down the tree, pick moves (PUCT) | CPU |
| play moves on the board (python-chess) | CPU |
| generate legal moves, check for mate and draws | CPU |
| encode the board into 14 integers | CPU |
| **network evaluation** | **GPU** |
| back the value up the path | CPU |

Measured: the CPU prepares about **1,750 positions per second per worker** (roughly
0.5 ms each), while the GPU could evaluate 15,000–22,000 per second in large batches.

### What the code does about it

- **Many games per worker** (192), so each GPU call gets a large batch.
- **Several worker processes** (4), each running its own games on its own CPU core.
- **CUDA graphs:** for small batches, the cost of launching about 100 separate GPU
  operations per network call dominated (about 12 ms regardless of batch size). The
  `Evaluator` in `model.py` records the whole network call once per batch size and
  replays it in a single launch, which makes small batches about 3× faster.
- **bfloat16 weights and channels-last layout** for search: about 20% faster again.
- **Running sums in each node**, so choosing a move needs about half as many numpy
  operations.

### Practical tips

- Use Windows power mode **Best performance**. In "Best power efficiency" mode the GPU
  was held at about 38 W of its 80 W limit.
- Close programs that use CPU constantly (emulators, games) before self-play.
- Each self-play worker needs about 1.5 GB of RAM. Use fewer workers if memory is short.

---

## 11. Reading the logs

### `runs/train_supervised.log`

```
step  11,200/140,544  policy 1.667  value 0.854  acc 0.476  lr 9.86e-04  9,645 pos/s
validation after pass 1: policy ...  value ...  acc ...
```

- `acc` should climb past 0.45 quickly and approach about 0.5 by the end.
- If validation is much worse than training, the network is memorising (overfitting);
  with 72 million positions this is unlikely.

### `runs/selfplay.log`

The numbers below are made up, to show the format:

```
generation 3: playing 1024 games with 4 workers
  played 1024 games (410 white / 210 draw / 404 black, avg 95 plies, 520 resigned), 24,000 positions in 1800s
  trained 70 steps on 70,000 positions: policy 1.20 value 0.85 acc 0.62 (20s)
  vs starting net: 22W 30D 12L, score 0.578, Elo +55
```

- **Policy loss** in self-play cannot reach 0, because the target is spread over several
  moves (section 8.1). Compare it between generations, not with the supervised loss.
  **acc** here means "the network's top move is the search's most-visited move".
- **Value loss** should slowly fall as the network learns to judge its own games.
- **vs starting net** is the most important line: the Elo should rise over generations.
  Expect noise of ±60 Elo with 64 games; look at the trend over many evaluations.
- **White / draw / black:** a healthy run has a slight white advantage and a growing
  share of draws as play improves.

### `runs/selfplay/log.jsonl`

One JSON line per generation with all of the above, convenient for plotting.

---

## 12. Settings reference

### Supervised (`python -m chessnet.train_supervised`)

| Flag | Default | Meaning |
|---|---|---|
| `--blocks` / `--channels` | 10 / 128 | network size |
| `--epochs` | 1 (pipeline uses 2) | passes over the data |
| `--batch` | 1024 | positions per step |
| `--lr` | 1e-3 | peak learning rate |
| `--value-weight` | 0.5 | weight of the value loss |
| `--resume` | off | continue from `last.pt` |

### Self-play (`python -m chessnet.selfplay`)

| Flag | Default | Meaning |
|---|---|---|
| `--games` | 1024 | games per generation |
| `--workers` | 4 | worker processes |
| `--parallel-games` | 192 | games in flight per worker |
| `--sims` / `--fast-sims` | 400 / 80 | simulations for full / fast searches |
| `--full-prob` | 0.25 | share of moves given a full (recorded) search |
| `--temperature`, `--temp-plies` | 1.0, 30 | sample moves for the first 30 plies |
| `--resign`, `--no-resign-frac` | −0.9, 0.2 | resignation threshold; share of games that never resign |
| `--max-plies` | 400 | games longer than this are draws |
| `--window` | 8 | generations of games to train on |
| `--reuse` | 3 | average times each new position is trained on |
| `--lr` | 2e-4 | learning rate |
| `--sup-data`, `--sup-frac` | none, 0.2 | human data mixed into each batch |
| `--eval-every`, `--eval-games`, `--eval-sims` | 5, 64, 100 | evaluation matches |

### Search constants (`chessnet/mcts.py`)

| Constant | Value | Meaning |
|---|---|---|
| `c_puct` | 1.75 | strength of the exploration bonus |
| `fpu_reduction` | 0.3 | how much worse an unvisited move is assumed to be |
| `dirichlet_alpha` | 0.3 | shape of the exploration noise |
| `noise_fraction` | 0.25 | how much noise is mixed into the root priors |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **Ply** | a half-move: one move by one side. 80 plies = 40 full moves. |
| **Policy** | the network's probability for each move. |
| **Value** | the network's estimate of the result, from −1 (loss) to +1 (win), for the side to move. |
| **WDL** | win / draw / loss: the three probabilities the value head outputs. |
| **Logit** | a raw score before softmax turns scores into probabilities. |
| **Cross-entropy** | the loss used for both heads: −log(probability the network gave to the right answer), or a weighted sum of these for a spread-out target. |
| **MCTS** | Monte Carlo tree search: the lookahead procedure in section 6. |
| **Simulation / playout** | one walk down the tree, one network evaluation, one backup. |
| **Prior (P)** | the network's policy probability for a move, used to guide the search. |
| **Visit count (N)** | how many simulations went through a move. |
| **Q** | the average value of a move, from its simulations so far. |
| **PUCT** | the formula Q + U used to choose which move to explore. |
| **FPU** | first-play urgency: the assumed Q of a move not yet visited. |
| **Dirichlet noise** | random noise added to root priors so the search tries unexpected moves. |
| **Temperature** | how random move selection is. 1 = in proportion to visits; 0 = always the most visited. |
| **Generation** | one round of play → train → (sometimes) evaluate. |
| **Replay window** | the recent generations of games used for training. |
| **Playout cap randomisation** | giving only some moves a full search and recording only those. |
| **Elo** | a rating scale: +100 Elo means scoring about 64% against the other player. |
| **Epoch / pass** | one full pass over the training data. |
| **CUDA graph** | a recorded sequence of GPU operations that can be replayed with a single launch. |

---

## 14. Possible improvements

Roughly from cheapest to most work:

1. **Mix the search's Q into the value target**, e.g. (game result + root Q) / 2. Less
   noisy than the game result alone.
2. **Gumbel AlphaZero** (DeepMind, 2022): a different way of choosing root moves that
   still improves the policy with only 16–64 simulations. Each training example would
   cost about 6–12× less CPU.
3. **Bigger network** (e.g. 15 × 192): since self-play is CPU-bound, the GPU has spare
   capacity, and a stronger network makes every simulation count for more.
4. **Opponent pool:** sometimes play against older generations, to prevent forgetting
   and strategy cycles.
5. **Search in C++ or Rust:** the approach Leela Chess Zero takes. Removes the Python
   bottleneck so the GPU becomes the limit.
6. **Fully GPU self-play:** chess rules and MCTS written as GPU array operations
   (the `pgx` and `mctx` libraries for JAX). Requires WSL2 on Windows.
7. **Stockfish-labelled data:** train the value head on Stockfish evaluations of many
   positions. Not self-play, but the cheapest way to add strength.
