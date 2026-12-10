"""Self-play reinforcement learning, starting from a supervised checkpoint.

Each generation:
  1. worker processes play games against themselves with MCTS using the latest
     network, and save (position, visit distribution, final result) records;
  2. the network trains on the last few generations of records (optionally
     mixed with some supervised data so it does not forget human knowledge);
  3. every few generations it plays a match against the starting network.

Example:
    python -m chessnet.selfplay --init runs/supervised/model.pt --run runs/selfplay \
        --sup-data data/supervised

Stop with Ctrl+C at any time; rerunning the same command resumes at the last
finished generation.

Speed tricks: tree reuse between moves, many games per worker batched on the GPU,
resignation, and playout-cap randomization (only a quarter of moves get a full
search and become training targets; the rest are played quickly).
"""
import argparse
import glob
import json
import os
import time
from multiprocessing import get_context
from types import SimpleNamespace

import chess
import numpy as np
import torch

from .encoding import encode_board, move_to_index, pack_array
from .mcts import MCTS, advance, choose_move
from .model import compute_loss, get_device, load_checkpoint, save_checkpoint, to_device_packed

TOP_K = 64  # visit distributions are stored as the K most visited moves


def game_result(board):
    """+1 White won, -1 Black won, 0 draw, None ongoing. Claimable draws end the game."""
    if board.is_checkmate():
        return -1 if board.turn == chess.WHITE else 1
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.halfmove_clock >= 100 or board.is_repetition(3)):
        return 0
    return None


def play_games(worker_id, checkpoint, num_games, out_path, cfg, seed):
    """Worker process: play `num_games` games and save the training records.

    With cfg["opponent"] == "stockfish", the bot plays half its games as White and
    half as Black against Stockfish limited to cfg["sf_elo"]. Positions where
    Stockfish moves are recorded with the move a full-strength Stockfish picks
    (cfg["teacher_nodes"] nodes) as a one-hot policy target. Every game's moves
    are also saved next to the records, as <out>_games.json, for viewing.
    """
    torch.set_num_threads(1)
    device = get_device()
    model, _ = load_checkpoint(checkpoint, device)
    rng = np.random.default_rng(seed)
    mcts = MCTS(model, device, rng=rng)
    vs_stockfish = cfg.get("opponent") == "stockfish"
    sf = teacher = None
    if vs_stockfish:
        from .arena import StockfishPlayer  # arena imports this module, so import late

        sf = StockfishPlayer(cfg["sf_path"], cfg["sf_elo"], cfg["sf_time"], cfg["sf_engines"])
        if cfg["teacher_nodes"]:
            teacher = StockfishPlayer(cfg["sf_path"], 0, None, cfg["sf_engines"], nodes=cfg["teacher_nodes"])

    from .live import LiveWriter, game_snapshot

    live = LiveWriter(f"train_w{worker_id:02d}")
    from . import BOT_NAME

    sf_name = "Stockfish 19" if vs_stockfish else BOT_NAME

    def live_games():
        snaps = []
        for g in sorted(games, key=lambda g: g.id)[:3]:  # the three oldest games, so boards stay put
            bot_white = g.bot is None or g.bot == chess.WHITE
            bot_black = g.bot is None or g.bot == chess.BLACK
            snaps.append(game_snapshot(
                g.board, BOT_NAME if bot_white else sf_name, BOT_NAME if bot_black else sf_name,
                eval_white=g.eval, label=f"training, worker {worker_id + 1}",
                white_rating=None if bot_white else cfg.get("sf_elo"),
                black_rating=None if bot_black else cfg.get("sf_elo")))
        return snaps

    packed_out, idx_out, prob_out, result_out = [], [], [], []
    games_out = []
    stats = {"games": 0, "white": 0, "black": 0, "draw": 0, "plies": 0, "resigned": 0, "false_resign_checks": 0,
             "bot_wins": 0, "bot_draws": 0, "bot_losses": 0, "teacher_positions": 0}
    started = 0
    games = []
    t0 = last = time.time()

    def finish(g, white_result, resigned=False):
        stats["games"] += 1
        stats["plies"] += g.board.ply()
        stats["white" if white_result > 0 else "black" if white_result < 0 else "draw"] += 1
        stats["resigned"] += int(resigned)
        if g.bot is not None:
            bot_score = white_result if g.bot == chess.WHITE else -white_result
            stats["bot_wins" if bot_score > 0 else "bot_losses" if bot_score < 0 else "bot_draws"] += 1
        for enc, pidx, pprob, turn in g.records:
            packed_out.append(enc)
            idx_out.append(pidx)
            prob_out.append(pprob)
            result_out.append(white_result if turn == chess.WHITE else -white_result)
        games_out.append({"bot": None if g.bot is None else ("white" if g.bot == chess.WHITE else "black"),
                          "sf_elo": cfg.get("sf_elo") if vs_stockfish else None,
                          "result": "1-0" if white_result > 0 else "0-1" if white_result < 0 else "1/2-1/2",
                          "resigned": resigned, "moves": g.uci})

    def after_move(g, move):
        """Push a move; return True if the game is still going."""
        g.board.push(move)
        g.uci.append(move.uci())
        result = game_result(g.board)
        if result is None and g.board.ply() >= cfg["max_plies"]:
            result = 0
        if result is not None:
            finish(g, result)
            return False
        return True

    def one_hot(index):
        pidx = np.zeros(TOP_K, np.int16)
        pprob = np.zeros(TOP_K, np.float16)
        pidx[0], pprob[0] = index, 1.0
        return pidx, pprob

    while started < num_games or games:
        while len(games) < cfg["parallel_games"] and started < num_games:
            bot = (chess.WHITE if started % 2 == 0 else chess.BLACK) if vs_stockfish else None
            games.append(SimpleNamespace(id=started, board=chess.Board(), root=None, records=[], uci=[], bot=bot,
                                         eval=None,
                                         may_resign=rng.random() >= cfg["no_resign_frac"]))
            started += 1
        bot_turn = [g for g in games if g.bot is None or g.board.turn == g.bot]
        sf_turn = [g for g in games if g.bot is not None and g.board.turn != g.bot]
        still_playing = []

        # --- the bot's moves: search, record, play ---
        if bot_turn:
            full = [rng.random() < cfg["full_prob"] for _ in bot_turn]
            sims = [cfg["sims"] if f else cfg["fast_sims"] for f in full]
            roots = mcts.search([g.board for g in bot_turn], [g.root for g in bot_turn], sims, noise=full)
            for g, root, is_full in zip(bot_turn, roots, full):
                board = g.board
                if is_full and root.N.sum() > 0:
                    order = np.argsort(-root.N)[:TOP_K]
                    order = order[root.N[order] > 0]
                    pidx = np.zeros(TOP_K, np.int16)
                    pprob = np.zeros(TOP_K, np.float16)
                    pidx[: len(order)] = root.idx[order]
                    pprob[: len(order)] = root.N[order] / root.N[order].sum()
                    g.records.append((encode_board(board), pidx, pprob, board.turn))

                best = int(np.argmax(root.N)) if root.N.sum() > 0 else 0
                if g.may_resign and root.N[best] > 0 and root.q(best) < cfg["resign"]:
                    finish(g, -1 if board.turn == chess.WHITE else 1, resigned=True)
                    continue

                temperature = cfg["temperature"] if board.ply() < cfg["temp_plies"] else 0.0
                i = choose_move(root, temperature, rng)
                q = root.q(i) if root.N[i] > 0 else root.v
                g.eval = q if board.turn == chess.WHITE else -q
                g.root = root.children[i]
                if after_move(g, root.moves[i]):
                    still_playing.append(g)

        # --- Stockfish's moves: optional teacher target, then the limited engine plays ---
        if sf_turn:
            boards = [g.board for g in sf_turn]
            targets = teacher.choose(boards, None) if teacher else [None] * len(boards)
            moves = sf.choose(boards, None)
            for g, move, target in zip(sf_turn, moves, targets):
                if target is not None:
                    g.records.append((encode_board(g.board), *one_hot(move_to_index(target, g.board.turn)),
                                      g.board.turn))
                    stats["teacher_positions"] += 1
                g.root = advance(g.root, move)
                if after_move(g, move):
                    still_playing.append(g)
        games = still_playing
        live.update(live_games)

        if time.time() - last > 60:
            last = time.time()
            extra = (f", bot {stats['bot_wins']}W {stats['bot_draws']}D {stats['bot_losses']}L vs Stockfish "
                     f"{cfg['sf_elo']}" if vs_stockfish else "")
            print(f"  [worker {worker_id}] {stats['games']}/{num_games} games, {len(result_out):,} positions, "
                  f"{mcts.evaluations / (last - t0):,.0f} evals/s{extra}", flush=True)

    live.close()
    if sf:
        sf.close()
    if teacher:
        teacher.close()
    with open(out_path.replace(".npz", "_games.json"), "w") as f:
        json.dump(games_out, f)
    np.savez(out_path, packed=pack_array(packed_out), pol_idx=np.array(idx_out, np.int16).reshape(-1, TOP_K),
             pol_prob=np.array(prob_out, np.float16).reshape(-1, TOP_K), result=np.array(result_out, np.int8))
    stats["positions"] = len(result_out)
    stats["seconds"] = time.time() - t0
    return stats


def load_selfplay(paths, device):
    parts = [np.load(p) for p in paths]
    parts = [d for d in parts if len(d["result"])]
    cat = lambda k: np.concatenate([d[k] for d in parts])
    return (
        to_device_packed(cat("packed"), device),
        torch.from_numpy(cat("pol_idx").astype(np.int64)).to(device),
        torch.from_numpy(cat("pol_prob").astype(np.float32)).to(device),
        torch.from_numpy(cat("result").astype(np.int64)).to(device),
    )


def load_supervised_as_soft(path, device):
    """A supervised shard in the self-play target format (one-hot visit distributions)."""
    d = np.load(path)
    n = len(d["move"])
    idx = np.zeros((n, TOP_K), np.int64)
    idx[:, 0] = d["move"]
    prob = np.zeros((n, TOP_K), np.float32)
    prob[:, 0] = 1.0
    return (to_device_packed(d["packed"], device), torch.from_numpy(idx).to(device),
            torch.from_numpy(prob).to(device), torch.from_numpy(d["result"].astype(np.int64)).to(device))


def train_generation(args, model, opt, run_dir, gen, device, rng):
    data_dir = os.path.join(run_dir, "data")
    window = [p for p in glob.glob(os.path.join(data_dir, "gen_*_w*.npz"))
              if int(os.path.basename(p)[4:9]) > gen - args.window]
    new = [p for p in window if int(os.path.basename(p)[4:9]) == gen]
    data = load_selfplay(window, device)
    n = len(data[3])
    n_new = sum(len(np.load(p)["result"]) for p in new)
    sup = None
    sup_shards = sorted(glob.glob(os.path.join(args.sup_data, "shard_*.npz"))) if args.sup_data else []
    if sup_shards and args.sup_frac > 0:
        sup = load_supervised_as_soft(sup_shards[rng.integers(len(sup_shards))], device)
    sup_batch = int(args.batch * args.sup_frac) if sup else 0
    self_batch = args.batch - sup_batch
    steps = max(1, int(n_new * args.reuse / self_batch))

    model.train()
    totals = {"policy": 0.0, "value": 0.0, "acc": 0.0}
    for _ in range(steps):
        i = torch.randint(0, n, (self_batch,), device=device)
        batch = [t[i] for t in data]
        if sup:
            j = torch.randint(0, len(sup[3]), (sup_batch,), device=device)
            batch = [torch.cat([a, b[j]]) for a, b in zip(batch, sup)]
        packed, pol_idx, pol_prob, result = batch
        loss, stats = compute_loss(model, packed, result, pol_idx=pol_idx, pol_prob=pol_prob)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        for k in totals:
            totals[k] += stats[k]
    model.eval()
    del data, sup
    return {"steps": steps, "window_positions": n, **{k: v / steps for k, v in totals.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", help="starting checkpoint (needed for a new run)")
    ap.add_argument("--run", default="runs/selfplay", help="run folder; reused to resume")
    ap.add_argument("--generations", type=int, default=1000)
    ap.add_argument("--games", type=int, default=1024, help="games per generation")
    ap.add_argument("--workers", type=int, default=4, help="each worker needs about 1.5 GB of RAM")
    ap.add_argument("--parallel-games", type=int, default=192, help="games in flight per worker")
    ap.add_argument("--sims", type=int, default=400, help="playouts for a full search")
    ap.add_argument("--fast-sims", type=int, default=80, help="playouts for a quick search")
    ap.add_argument("--full-prob", type=float, default=0.25, help="share of moves given a full search")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--temp-plies", type=int, default=30, help="sample moves for this many plies, then play the best")
    ap.add_argument("--resign", type=float, default=-0.9, help="resign below this expected score")
    ap.add_argument("--no-resign-frac", type=float, default=0.2)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--window", type=int, default=8, help="train on the last N generations")
    ap.add_argument("--reuse", type=float, default=3.0, help="times each new position is trained on, on average")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--sup-data", default="", help="supervised shard folder to mix in")
    ap.add_argument("--sup-frac", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=5, help="match against the starting net every N gens (0 = off)")
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--eval-sims", type=int, default=100)
    ap.add_argument("--opponent", choices=["self", "stockfish"], default="self",
                    help="play against itself, or against strength-limited Stockfish")
    ap.add_argument("--stockfish-path", default="tools/stockfish_dl/stockfish/stockfish-windows-x86-64-universal.exe")
    ap.add_argument("--stockfish-elo", type=int, default=1800, help="starting Stockfish level (UCI_Elo)")
    ap.add_argument("--level-step", type=int, default=100,
                    help="raise the level this much after a round where the bot scores over 60%%, lower under 40%%")
    ap.add_argument("--stockfish-time", type=float, default=0.1, help="seconds per Stockfish move")
    ap.add_argument("--teacher-nodes", type=int, default=20000,
                    help="full-strength Stockfish search size for the policy target in its positions (0 = off)")
    ap.add_argument("--sf-engines", type=int, default=2, help="Stockfish processes per worker (and as many teachers)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = get_device()
    run_dir = args.run
    os.makedirs(os.path.join(run_dir, "data"), exist_ok=True)
    state_path = os.path.join(run_dir, "state.json")
    latest = os.path.join(run_dir, "latest.pt")
    first = os.path.join(run_dir, "gen_00000.pt")

    if os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)
        print(f"resuming run {run_dir} after generation {state['gen']}")
    else:
        if not args.init:
            raise SystemExit("new run: pass --init <checkpoint> (e.g. runs/supervised/model.pt)")
        model, _ = load_checkpoint(args.init, device)
        save_checkpoint(first, model)
        save_checkpoint(latest, model)
        state = {"gen": 0}
        with open(state_path, "w") as f:
            json.dump(state, f)

    model, ck = load_checkpoint(latest, device)
    model = model.to(memory_format=torch.channels_last)
    opt =torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if "optimizer" in ck:
        opt.load_state_dict(ck["optimizer"])
        for group in opt.param_groups:
            group["lr"] = args.lr
    rng = np.random.default_rng(args.seed + state["gen"])
    cfg = {k: getattr(args, k) for k in ("parallel_games", "sims", "fast_sims", "full_prob", "temperature",
                                          "temp_plies", "resign", "no_resign_frac", "max_plies")}
    vs_stockfish = args.opponent == "stockfish"
    if vs_stockfish:
        cfg.update(opponent="stockfish", sf_path=os.path.abspath(args.stockfish_path), sf_time=args.stockfish_time,
                   sf_engines=args.sf_engines, teacher_nodes=args.teacher_nodes)
        state.setdefault("sf_elo", args.stockfish_elo)
    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    ctx = get_context("spawn")

    for gen in range(state["gen"] + 1, args.generations + 1):
        t0 = time.time()
        if vs_stockfish:
            cfg["sf_elo"] = state["sf_elo"]
            print(f"generation {gen}: opponent Stockfish {cfg['sf_elo']}", flush=True)
        per_worker = [args.games // args.workers + (1 if w < args.games % args.workers else 0)
                      for w in range(args.workers)]
        jobs = [(w, latest, n, os.path.join(run_dir, "data", f"gen_{gen:05d}_w{w:02d}.npz"), cfg,
                 args.seed * 100003 + gen * 101 + w) for w, n in enumerate(per_worker) if n > 0]
        if all(os.path.exists(job[3]) for job in jobs):
            # Games for this generation finished before an interruption: train on them.
            print(f"generation {gen}: reusing {len(jobs)} finished game files", flush=True)
            positions = sum(len(np.load(job[3])["result"]) for job in jobs)
            results = [{"games": args.games, "white": 0, "black": 0, "draw": 0, "plies": 0, "resigned": 0,
                        "false_resign_checks": 0, "positions": positions}]
        else:
            print(f"generation {gen}: playing {args.games} games with {len(jobs)} workers", flush=True)
            with ctx.Pool(len(jobs)) as pool:
                results = pool.starmap(play_games, jobs)
        keys = {k for r in results for k in r if k != "seconds"}
        play = {k: sum(r.get(k, 0) for r in results) for k in keys}
        play_time = time.time() - t0
        print(f"  played {play['games']} games ({play['white']} white / {play['draw']} draw / {play['black']} black, "
              f"avg {play['plies'] / max(1, play['games']):.0f} plies, {play['resigned']} resigned), "
              f"{play['positions']:,} positions in {play_time:.0f}s", flush=True)
        level_entry = None
        if vs_stockfish:
            n = play.get("bot_wins", 0) + play.get("bot_draws", 0) + play.get("bot_losses", 0)
            if n:
                from .arena import elo_from_score  # arena imports this module, so import late

                score = (play["bot_wins"] + 0.5 * play["bot_draws"]) / n
                old = state["sf_elo"]
                if score > 0.6:
                    state["sf_elo"] = min(3190, old + args.level_step)
                elif score < 0.4:
                    state["sf_elo"] = max(1320, old - args.level_step)
                level_entry = {"sf_elo": old, "score": score, "next_sf_elo": state["sf_elo"]}
                print(f"  vs Stockfish {old}: {play['bot_wins']}W {play['bot_draws']}D {play['bot_losses']}L "
                      f"(score {score:.3f}, performance about {old + elo_from_score(score):.0f}); "
                      f"next level {state['sf_elo']}", flush=True)

        t1 = time.time()
        train = train_generation(args, model, opt, run_dir, gen, device, rng)
        print(f"  trained {train['steps']} steps on {train['window_positions']:,} positions: "
              f"policy {train['policy']:.3f} value {train['value']:.3f} acc {train['acc']:.3f} "
              f"({time.time() - t1:.0f}s)", flush=True)
        gen_path = os.path.join(run_dir, f"gen_{gen:05d}.pt")
        save_checkpoint(gen_path, model)
        save_checkpoint(latest, model, optimizer=opt.state_dict())
        entry = {"gen": gen, "play": play, "train": train, "play_seconds": play_time,
                 "train_seconds": time.time() - t1}
        if level_entry:
            entry["stockfish"] = level_entry

        if args.eval_every and gen % args.eval_every == 0:
            from .arena import run_match

            m = run_match(gen_path, first, games=args.eval_games, sims=args.eval_sims, verbose=False)
            print(f"  vs starting net: {m['wins']}W {m['draws']}D {m['losses']}L, "
                  f"score {m['score']:.3f}, Elo {m['elo']:+.0f}", flush=True)
            entry["eval_vs_start"] = m

        log.write(json.dumps(entry) + "\n")
        log.flush()
        previous = os.path.join(run_dir, f"gen_{gen - 1:05d}.pt")
        if (gen - 1) % 10 != 0 and os.path.exists(previous):  # keep every 10th generation
            os.remove(previous)
        state["gen"] = gen
        with open(state_path, "w") as f:
            json.dump(state, f)


if __name__ == "__main__":
    main()
