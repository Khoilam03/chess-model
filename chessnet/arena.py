"""Play a match between two players and estimate the Elo difference.

A player is a checkpoint path, "random", or "stockfish" (needs --stockfish-path).
All games run at once so model players get batched GPU searches. Games are
played in pairs from the same random opening with colours swapped.

Examples:
    python -m chessnet.arena runs/supervised/model.pt random --games 20
    python -m chessnet.arena runs/selfplay/latest.pt runs/supervised/model.pt --games 100 --sims 200
    python -m chessnet.arena runs/selfplay/latest.pt stockfish --stockfish-path C:/tools/stockfish.exe --stockfish-elo 1500
"""
import argparse
import math
import os
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np

from .mcts import MCTS, advance, choose_move, value_to_cp
from .model import get_device, load_checkpoint
from .selfplay import game_result


class RandomPlayer:
    name = "random"

    def __init__(self, rng):
        self.rng = rng

    def choose(self, boards, ids):
        return [list(b.legal_moves)[self.rng.integers(b.legal_moves.count())] for b in boards]

    def observe(self, gid, move):
        pass

    def close(self):
        pass


class ModelPlayer:
    def __init__(self, path, sims, device):
        self.name = path
        model, _ = load_checkpoint(path, device)
        self.mcts = MCTS(model, device)
        self.sims = sims
        self.roots = {}

    def choose(self, boards, ids):
        roots = self.mcts.search(boards, [self.roots.get(g) for g in ids], [self.sims] * len(boards),
                                 [False] * len(boards))
        moves = []
        self.info = {}
        for g, root, board in zip(ids, roots, boards):
            self.roots[g] = root
            i = choose_move(root, 0.0, None)
            moves.append(root.moves[i])
            # what the search thought, for game records: top 3 moves and the evaluation for White
            total = max(float(root.N.sum()), 1.0)
            q = root.q(i) if root.N[i] > 0 else root.v
            self.info[g] = {
                "eval_white": round(q if board.turn == chess.WHITE else -q, 3),
                "cands": [{"san": board.san(root.moves[j]), "share": round(float(root.N[j]) / total, 3),
                           "prior": round(float(root.P[j]), 3)} for j in np.argsort(-root.N)[:3]],
            }
        return moves

    def observe(self, gid, move):
        self.roots[gid] = advance(self.roots.get(gid), move)

    def close(self):
        pass


class StockfishPlayer:
    """One or more single-threaded Stockfish processes; games are spread over them in parallel."""

    def __init__(self, path, elo, movetime, engines=1, nodes=None):
        path = os.path.abspath(path)  # Windows cannot start a program from a relative path with "/"
        self.engines = [chess.engine.SimpleEngine.popen_uci(path) for _ in range(max(1, engines))]
        for e in self.engines:
            e.configure({"Threads": 1, "Hash": 16})
            if elo:
                e.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        version = self.engines[0].id.get("name", "Stockfish")
        self.name = f"{version} ({elo})" if elo else version
        self.elo = elo or None
        self.version = version
        self.limit = chess.engine.Limit(nodes=nodes) if nodes else chess.engine.Limit(time=movetime)
        self.pool = ThreadPoolExecutor(len(self.engines))

    def choose(self, boards, ids):
        n = len(self.engines)
        chunks = [list(range(k, len(boards), n)) for k in range(n)]

        def run(k):
            return [(i, self.engines[k].play(boards[i], self.limit).move) for i in chunks[k]]

        moves = [None] * len(boards)
        for part in self.pool.map(run, range(n)):
            for i, move in part:
                moves[i] = move
        return moves

    def observe(self, gid, move):
        pass

    def close(self):
        self.pool.shutdown()
        for e in self.engines:
            e.quit()


def make_player(spec, sims, device, rng, stockfish_path=None, stockfish_elo=0, stockfish_time=0.05,
                stockfish_engines=1):
    if spec == "random":
        return RandomPlayer(rng)
    if spec == "stockfish":
        if not stockfish_path:
            raise SystemExit("--stockfish-path is required for a stockfish player")
        return StockfishPlayer(stockfish_path, stockfish_elo, stockfish_time, stockfish_engines)
    return ModelPlayer(spec, sims, device)


def elo_from_score(score):
    if score <= 0:
        return -float("inf")
    if score >= 1:
        return float("inf")
    return -400 * math.log10(1 / score - 1)


def end_reason(board):
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient material"
    if board.is_repetition(3):
        return "threefold repetition"
    if board.halfmove_clock >= 100:
        return "the 50-move rule"
    return "the move limit"


def run_match(a, b, games=20, sims=200, seed=0, verbose=True, opening_plies=2, record=False,
              names=None, **player_kw):
    """Returns results from the point of view of player a. With record=True the
    result also holds every game ("games"): players, result and each move with,
    for model moves, the search's top candidates and evaluation."""
    device = get_device()
    rng = np.random.default_rng(seed)
    pa = make_player(a, sims, device, rng, **player_kw)
    pb = make_player(b, sims, device, rng, **player_kw)
    label = {id(pa): (names or {}).get("a", pa.name), id(pb): (names or {}).get("b", pb.name)}
    active = []
    for pair in range((games + 1) // 2):
        opening = chess.Board()
        for _ in range(opening_plies):
            moves = list(opening.legal_moves)
            opening.push(moves[rng.integers(len(moves))])
        for swap in (False, True):
            if len(active) < games:
                white, black = (pb, pa) if swap else (pa, pb)
                board = chess.Board()
                log = []
                for move in opening.move_stack:  # replay so the opening is recorded too
                    san = board.san(move)
                    board.push(move)
                    log.append({"san": san, "uci": move.uci(), "fen": board.fen(), "eval_white": 0.0,
                                "cp_white": 0, "cands": [], "note": "random opening move"})
                active.append({"id": len(active), "board": board, "white": white, "black": black, "log": log})

    wins = draws = losses = 0
    finished = []
    from .live import LiveWriter, game_snapshot

    live = LiveWriter("match")
    evals = {}

    def live_games():
        short = lambda p: getattr(p, "version", label[id(p)])  # rating shows in its own badge
        return [game_snapshot(g["board"], short(g["white"]), short(g["black"]), evals.get(g["id"]),
                              label=f"match game {g['id'] + 1} of {games}",
                              white_rating=getattr(g["white"], "elo", None),
                              black_rating=getattr(g["black"], "elo", None)) for g in active[:12]]

    while active:
        groups = {}
        for g in active:
            player = g["white"] if g["board"].turn == chess.WHITE else g["black"]
            groups.setdefault(id(player), (player, []))[1].append(g)
        for player, group in groups.values():
            moves = player.choose([g["board"] for g in group], [g["id"] for g in group])
            info = getattr(player, "info", {})
            for g, move in zip(group, moves):
                if isinstance(player, ModelPlayer) and g["id"] in info:
                    evals[g["id"]] = info[g["id"]]["eval_white"]
                if record:
                    meta = info.get(g["id"])
                    last = g["log"][-1]["eval_white"] if g["log"] else 0.0
                    entry = {"san": g["board"].san(move), "uci": move.uci(), "cands": [],
                             "eval_white": last}
                    if meta is not None and isinstance(player, ModelPlayer):
                        entry.update(meta)
                    else:
                        entry["note"] = f"played by {label[id(player)]}"
                g["board"].push(move)
                if record:
                    entry["fen"] = g["board"].fen()
                    entry["cp_white"] = value_to_cp(entry["eval_white"])
                    g["log"].append(entry)
                pa.observe(g["id"], move)
                pb.observe(g["id"], move)
        still = []
        for g in active:
            r = game_result(g["board"])
            if r is None and g["board"].ply() >= 500:
                r = 0
            if r is None:
                still.append(g)
                continue
            a_white = g["white"] is pa
            a_score = 0 if r == 0 else (1 if (r > 0) == a_white else -1)
            wins += a_score > 0
            losses += a_score < 0
            draws += a_score == 0
            res = "1-0" if r > 0 else "0-1" if r < 0 else "1/2-1/2"
            if record:
                finished.append({"id": g["id"], "white": label[id(g["white"])], "black": label[id(g["black"])],
                                 "a_white": a_white, "a_score": a_score, "result": res,
                                 "reason": end_reason(g["board"]), "moves": g["log"]})
            if verbose:
                print(f"game {g['id'] + 1}: {'A' if a_white else 'B'} white, result {res} "
                      f"({g['board'].ply()} plies)", flush=True)
        active = still
        live.update(live_games)
    live.close()
    pa.close()
    pb.close()
    total = wins + draws + losses
    score = (wins + 0.5 * draws) / total
    out = {"wins": wins, "draws": draws, "losses": losses, "score": score, "elo": elo_from_score(score)}
    if record:
        out["games"] = sorted(finished, key=lambda x: x["id"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--sims", type=int, default=200, help="MCTS playouts per move for model players")
    ap.add_argument("--stockfish-path")
    ap.add_argument("--stockfish-elo", type=int, default=0, help="limit Stockfish strength (1320 and up)")
    ap.add_argument("--stockfish-time", type=float, default=0.05, help="seconds per Stockfish move")
    ap.add_argument("--stockfish-engines", type=int, default=4, help="Stockfish processes run in parallel")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    m = run_match(args.a, args.b, games=args.games, sims=args.sims, seed=args.seed,
                  stockfish_path=args.stockfish_path, stockfish_elo=args.stockfish_elo,
                  stockfish_time=args.stockfish_time, stockfish_engines=args.stockfish_engines)
    print(f"\nA = {args.a}\nB = {args.b}")
    print(f"A: {m['wins']} wins, {m['draws']} draws, {m['losses']} losses; score {m['score']:.3f}; "
          f"Elo difference {m['elo']:+.0f}")


if __name__ == "__main__":
    main()
