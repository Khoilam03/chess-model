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

import chess
import chess.engine
import numpy as np

from .mcts import MCTS, advance, choose_move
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
        for g, root in zip(ids, roots):
            self.roots[g] = root
            moves.append(root.moves[choose_move(root, 0.0, None)])
        return moves

    def observe(self, gid, move):
        self.roots[gid] = advance(self.roots.get(gid), move)

    def close(self):
        pass


class StockfishPlayer:
    def __init__(self, path, elo, movetime):
        self.name = f"stockfish{'@' + str(elo) if elo else ''}"
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        if elo:
            self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        self.limit = chess.engine.Limit(time=movetime)

    def choose(self, boards, ids):
        return [self.engine.play(b, self.limit).move for b in boards]

    def observe(self, gid, move):
        pass

    def close(self):
        self.engine.quit()


def make_player(spec, sims, device, rng, stockfish_path=None, stockfish_elo=0, stockfish_time=0.05):
    if spec == "random":
        return RandomPlayer(rng)
    if spec == "stockfish":
        if not stockfish_path:
            raise SystemExit("--stockfish-path is required for a stockfish player")
        return StockfishPlayer(stockfish_path, stockfish_elo, stockfish_time)
    return ModelPlayer(spec, sims, device)


def elo_from_score(score):
    if score <= 0:
        return -float("inf")
    if score >= 1:
        return float("inf")
    return -400 * math.log10(1 / score - 1)


def run_match(a, b, games=20, sims=200, seed=0, verbose=True, opening_plies=2, **player_kw):
    """Returns results from the point of view of player a."""
    device = get_device()
    rng = np.random.default_rng(seed)
    pa = make_player(a, sims, device, rng, **player_kw)
    pb = make_player(b, sims, device, rng, **player_kw)
    active = []
    for pair in range((games + 1) // 2):
        opening = chess.Board()
        for _ in range(opening_plies):
            moves = list(opening.legal_moves)
            opening.push(moves[rng.integers(len(moves))])
        for swap in (False, True):
            if len(active) < games:
                white, black = (pb, pa) if swap else (pa, pb)
                active.append({"id": len(active), "board": opening.copy(), "white": white, "black": black})

    wins = draws = losses = 0
    while active:
        groups = {}
        for g in active:
            player = g["white"] if g["board"].turn == chess.WHITE else g["black"]
            groups.setdefault(id(player), (player, []))[1].append(g)
        for player, group in groups.values():
            moves = player.choose([g["board"] for g in group], [g["id"] for g in group])
            for g, move in zip(group, moves):
                g["board"].push(move)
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
            if verbose:
                print(f"game {g['id'] + 1}: {'A' if a_white else 'B'} white, result "
                      f"{'1-0' if r > 0 else '0-1' if r < 0 else '1/2-1/2'} ({g['board'].ply()} plies)", flush=True)
        active = still
    pa.close()
    pb.close()
    total = wins + draws + losses
    score = (wins + 0.5 * draws) / total
    return {"wins": wins, "draws": draws, "losses": losses, "score": score, "elo": elo_from_score(score)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--sims", type=int, default=200, help="MCTS playouts per move for model players")
    ap.add_argument("--stockfish-path")
    ap.add_argument("--stockfish-elo", type=int, default=0, help="limit Stockfish strength (1320 and up)")
    ap.add_argument("--stockfish-time", type=float, default=0.05, help="seconds per Stockfish move")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    m = run_match(args.a, args.b, games=args.games, sims=args.sims, seed=args.seed,
                  stockfish_path=args.stockfish_path, stockfish_elo=args.stockfish_elo,
                  stockfish_time=args.stockfish_time)
    print(f"\nA = {args.a}\nB = {args.b}")
    print(f"A: {m['wins']} wins, {m['draws']} draws, {m['losses']} losses; score {m['score']:.3f}; "
          f"Elo difference {m['elo']:+.0f}")


if __name__ == "__main__":
    main()
