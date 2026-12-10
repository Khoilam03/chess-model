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

from .encoding import encode_board, pack_array
from .mcts import MCTS, choose_move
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
    """Worker process: play `num_games` self-play games and save the training records."""
    torch.set_num_threads(1)
    device = get_device()
    model, _ = load_checkpoint(checkpoint, device)
    rng = np.random.default_rng(seed)
    mcts = MCTS(model, device, rng=rng)

    packed_out, idx_out, prob_out, result_out = [], [], [], []
    stats = {"games": 0, "white": 0, "black": 0, "draw": 0, "plies": 0, "resigned": 0, "false_resign_checks": 0}
    started = 0
    games = []
    t0 = last = time.time()

    def finish(g, white_result, resigned=False):
        stats["games"] += 1
        stats["plies"] += g.board.ply()
        stats["white" if white_result > 0 else "black" if white_result < 0 else "draw"] += 1
        stats["resigned"] += int(resigned)
        for enc, pidx, pprob, turn in g.records:
            packed_out.append(enc)
            idx_out.append(pidx)
            prob_out.append(pprob)
            result_out.append(white_result if turn == chess.WHITE else -white_result)

    while started < num_games or games:
        while len(games) < cfg["parallel_games"] and started < num_games:
            games.append(SimpleNamespace(board=chess.Board(), root=None, records=[],
                                         may_resign=rng.random() >= cfg["no_resign_frac"]))
            started += 1
        full = [rng.random() < cfg["full_prob"] for _ in games]
        sims = [cfg["sims"] if f else cfg["fast_sims"] for f in full]
        roots = mcts.search([g.board for g in games], [g.root for g in games], sims, noise=full)

        still_playing = []
        for g, root, is_full in zip(games, roots, full):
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
            board.push(root.moves[i])
            g.root = root.children[i]
            result = game_result(board)
            if result is None and board.ply() >= cfg["max_plies"]:
                result = 0
            if result is not None:
                finish(g, result)
            else:
                still_playing.append(g)
        games = still_playing

        if time.time() - last > 60:
            last = time.time()
            print(f"  [worker {worker_id}] {stats['games']}/{num_games} games, {len(result_out):,} positions, "
                  f"{mcts.evaluations / (last - t0):,.0f} evals/s", flush=True)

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
    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    ctx = get_context("spawn")

    for gen in range(state["gen"] + 1, args.generations + 1):
        t0 = time.time()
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
        play = {k: sum(r[k] for r in results) for k in results[0] if k != "seconds"}
        play_time = time.time() - t0
        print(f"  played {play['games']} games ({play['white']} white / {play['draw']} draw / {play['black']} black, "
              f"avg {play['plies'] / max(1, play['games']):.0f} plies, {play['resigned']} resigned), "
              f"{play['positions']:,} positions in {play_time:.0f}s", flush=True)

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
