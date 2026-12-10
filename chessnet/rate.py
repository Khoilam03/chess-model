"""Estimate a checkpoint's rating by playing Stockfish at several fixed strengths.

Example:
    python -m chessnet.rate runs/selfplay/latest.pt --stockfish-path tools/stockfish_dl/stockfish/stockfish-windows-x86-64-universal.exe

Stockfish's UCI_Elo setting limits its strength to a target rating (1320 to 3190).
The bot plays `--games` games against each level (half with each colour, from
random two-ply openings). The rating that best explains all the results (maximum
likelihood under the Elo model) is reported with a 95% interval.

Stockfish calibrates UCI_Elo against computer engines (the CCRL rating list) at
about 60 seconds + 0.6 seconds a move, so the estimate is an engine-scale rating:
it is not the same as a Lichess or FIDE rating. Short thinking times make limited
Stockfish weaker than its label; `--stockfish-time 1.0` is close to that pace.
"""
import argparse
import json
import math
import os
import time

from . import BOT_NAME
from .arena import run_match


def expected(r, opp):
    return 1.0 / (1.0 + 10 ** ((opp - r) / 400.0))


def fit_rating(results):
    """results: list of (opponent rating, score 0/0.5/1). Returns (best, low, high)."""

    def loglik(r):
        total = 0.0
        for opp, s in results:
            p = min(max(expected(r, opp), 1e-9), 1 - 1e-9)
            total += s * math.log(p) + (1 - s) * math.log(1 - p)
        return total

    grid = [r / 2 for r in range(0, 2 * 4000)]
    values = [loglik(r) for r in grid]
    best_i = max(range(len(grid)), key=values.__getitem__)
    best = grid[best_i]
    inside = [r for r, v in zip(grid, values) if v >= values[best_i] - 1.92]  # 95% likelihood interval
    return best, min(inside), max(inside)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--stockfish-path", required=True)
    ap.add_argument("--levels", default="1500,1800,2100,2400", help="Stockfish UCI_Elo levels, comma separated")
    ap.add_argument("--games", type=int, default=16, help="games per level")
    ap.add_argument("--sims", type=int, default=400, help="search simulations per move for the bot")
    ap.add_argument("--stockfish-time", type=float, default=1.0, help="seconds per Stockfish move")
    ap.add_argument("--stockfish-engines", type=int, default=8, help="Stockfish processes run in parallel")
    ap.add_argument("--name", default=BOT_NAME, help="the bot's name in recorded games")
    ap.add_argument("--out", default="runs/rating.json", help="results and all games, as JSON")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",")]
    per_level, results, games = [], [], []
    for k, level in enumerate(levels):
        t0 = time.time()
        m = run_match(args.model, "stockfish", games=args.games, sims=args.sims, seed=args.seed + k,
                      verbose=False, record=True, names={"a": args.name},
                      stockfish_path=args.stockfish_path, stockfish_elo=level,
                      stockfish_time=args.stockfish_time, stockfish_engines=args.stockfish_engines)
        for g in m["games"]:
            score = 1.0 if g["a_score"] > 0 else 0.5 if g["a_score"] == 0 else 0.0
            results.append((level, score))
            g["level"] = level
            games.append(g)
        perf = level + m["elo"] if math.isfinite(m["elo"]) else None
        per_level.append({"level": level, "wins": m["wins"], "draws": m["draws"], "losses": m["losses"],
                          "score": m["score"], "performance": perf})
        print(f"Stockfish {level}: {m['wins']}W {m['draws']}D {m['losses']}L, score {m['score']:.3f}, "
              f"performance {perf:.0f}" if perf is not None else
              f"Stockfish {level}: {m['wins']}W {m['draws']}D {m['losses']}L, score {m['score']:.3f}",
              f"({time.time() - t0:.0f}s)", flush=True)

    best, low, high = fit_rating(results)
    print(f"\nestimated rating: {best:.0f} (95% interval {low:.0f} to {high:.0f}), "
          f"from {len(results)} games against Stockfish")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"model": args.model, "sims": args.sims, "stockfish_time": args.stockfish_time,
                   "rating": best, "low": low, "high": high, "levels": per_level, "games": games}, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
