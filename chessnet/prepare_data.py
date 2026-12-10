"""Turn a Lichess PGN dump (.pgn or .pgn.zst) into training shards.

Example:
    python -m chessnet.prepare_data data/lichess_db_standard_rated_2024-01.pgn.zst \
        --out data/supervised --min-elo 2000 --max-games 1000000

Each shard is an .npz with
    packed  (N, 14) uint64  position, see encoding.encode_board
    move    (N,)    int16   policy index of the move played
    result  (N,)    int8    game result for the side to move: -1, 0, 1
Positions inside a shard are shuffled. Re-running with another PGN appends
new shards to the same folder.
"""
import argparse
import glob
import io
import os
import re
import time
from collections import deque
from multiprocessing import get_context

import chess
import numpy as np

from .encoding import NUM_PACKED, encode_board, move_to_index, pack_array

RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}
_COMMENT = re.compile(r"\{[^}]*\}")
_VARIATION = re.compile(r"\([^()]*\)")
_MOVE_NUMBER = re.compile(r"\d+\.+")
_NAG = re.compile(r"\$\d+")
_ANNOTATION = re.compile(r"[?!]+$")


def open_pgn(path):
    if path.endswith(".zst"):
        import zstandard

        raw = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(open(path, "rb"))
        return io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def iter_games(fh):
    """Yield (headers dict, movetext) without running a full PGN parser."""
    headers, moves = {}, []
    for line in fh:
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            if moves:
                yield headers, " ".join(moves)
                headers, moves = {}, []
            space = line.find(" ")
            if space > 1:
                headers[line[1:space]] = line[space + 1 : -1].strip('"')
        else:
            moves.append(line)
    if moves:
        yield headers, " ".join(moves)


def keep_game(h, min_elo, min_time):
    if h.get("Result") not in RESULTS:
        return False
    if h.get("Variant", "Standard") != "Standard":
        return False
    try:
        if min(int(h["WhiteElo"]), int(h["BlackElo"])) < min_elo:
            return False
    except (KeyError, ValueError):
        return False
    tc = h.get("TimeControl", "-")
    if tc != "-":  # "-" is correspondence: keep
        base, _, inc = tc.partition("+")
        try:
            if int(base) + 40 * int(inc or 0) < min_time:  # Lichess's own speed formula
                return False
        except ValueError:
            return False
    return h.get("Termination", "Normal") in ("Normal", "Time forfeit")


def game_positions(movetext, white_result):
    text = _COMMENT.sub(" ", movetext)
    while "(" in text:
        stripped = _VARIATION.sub(" ", text)
        if stripped == text:
            break
        text = stripped
    text = _MOVE_NUMBER.sub(" ", _NAG.sub(" ", text))
    board = chess.Board()
    packed, moves, results = [], [], []
    for tok in text.split():
        if tok in RESULTS or tok == "*":
            break
        tok = _ANNOTATION.sub("", tok)
        if not tok:
            continue
        move = board.parse_san(tok)
        packed.append(encode_board(board))
        moves.append(move_to_index(move, board.turn))
        results.append(white_result if board.turn == chess.WHITE else -white_result)
        board.push(move)
    return packed, moves, results


def process_batch(batch, min_plies):
    packed, moves, results = [], [], []
    games = 0
    for movetext, white_result in batch:
        try:
            p, m, r = game_positions(movetext, white_result)
        except (ValueError, KeyError):  # illegal / unparsable SAN
            continue
        if len(m) < min_plies:
            continue
        packed += p
        moves += m
        results += r
        games += 1
    return pack_array(packed), np.array(moves, np.int16), np.array(results, np.int8), games


class ShardWriter:
    def __init__(self, out_dir, shard_size, seed=0):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.index = len(glob.glob(os.path.join(out_dir, "shard_*.npz")))
        self.parts = []
        self.count = 0
        self.rng = np.random.default_rng(seed + self.index)

    def add(self, packed, move, result):
        if len(move):
            self.parts.append((packed, move, result))
            self.count += len(move)
        while self.count >= self.shard_size:
            self._write(self.shard_size)

    def _write(self, n):
        packed = np.concatenate([p[0] for p in self.parts])
        move = np.concatenate([p[1] for p in self.parts])
        result = np.concatenate([p[2] for p in self.parts])
        perm = self.rng.permutation(n)
        path = os.path.join(self.out_dir, f"shard_{self.index:05d}.npz")
        np.savez(path, packed=packed[:n][perm], move=move[:n][perm], result=result[:n][perm])
        print(f"  wrote {path} ({n:,} positions)", flush=True)
        self.index += 1
        self.parts = [(packed[n:], move[n:], result[n:])] if len(move) > n else []
        self.count = len(move) - n

    def close(self, min_size):
        if self.count >= min_size:
            self._write(self.count)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn", help=".pgn or .pgn.zst file")
    ap.add_argument("--out", default="data/supervised")
    ap.add_argument("--min-elo", type=int, default=2000, help="both players must be at least this")
    ap.add_argument("--min-time", type=int, default=180, help="min base+40*increment seconds (180 skips bullet)")
    ap.add_argument("--min-plies", type=int, default=10)
    ap.add_argument("--max-games", type=int, default=0, help="stop after this many kept games (0 = all)")
    ap.add_argument("--shard-size", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--batch-games", type=int, default=500)
    args = ap.parse_args()

    writer = ShardWriter(args.out, args.shard_size)
    scanned = kept = games_done = positions = 0
    start = last_print = time.time()
    pending = deque()

    def collect(result):
        nonlocal games_done, positions
        packed, move, res, games = result
        games_done += games
        positions += len(move)
        writer.add(packed, move, res)

    with get_context("spawn").Pool(args.workers) as pool, open_pgn(args.pgn) as fh:
        batch = []
        for headers, movetext in iter_games(fh):
            scanned += 1
            if keep_game(headers, args.min_elo, args.min_time):
                kept += 1
                batch.append((movetext, RESULTS[headers["Result"]]))
            if len(batch) >= args.batch_games or (batch and args.max_games and kept >= args.max_games):
                pending.append(pool.apply_async(process_batch, (batch, args.min_plies)))
                batch = []
                while len(pending) > args.workers * 3:  # bound memory: don't read ahead forever
                    collect(pending.popleft().get())
            if time.time() - last_print > 15:
                last_print = time.time()
                rate = scanned / (last_print - start)
                print(f"scanned {scanned:,} games ({rate:,.0f}/s), kept {kept:,}, "
                      f"encoded {games_done:,} games / {positions:,} positions", flush=True)
            if args.max_games and kept >= args.max_games:
                break
        if batch:
            pending.append(pool.apply_async(process_batch, (batch, args.min_plies)))
        while pending:
            collect(pending.popleft().get())
    writer.close(min_size=1)
    print(f"done in {time.time() - start:.0f}s: scanned {scanned:,}, kept {kept:,}, "
          f"encoded {games_done:,} games / {positions:,} positions -> {args.out}")


if __name__ == "__main__":
    main()
