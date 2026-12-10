"""Minimal UCI engine, so any chess GUI (Arena, Cute Chess, BanksiaGUI...) can play the model.

Point the GUI at a batch file containing, for example:
    C:\\Users\\you\\anaconda3\\envs\\chess\\python.exe -m chessnet.uci C:\\path\\to\\model.pt
with the working folder set to this repository.
Search size is fixed by the "Playouts" option; time controls are ignored.
"""
import sys

import chess
import numpy as np

from . import BOT_NAME
from .mcts import MCTS, choose_move, value_to_cp
from .model import get_device, load_checkpoint


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m chessnet.uci <checkpoint.pt>")
    path = sys.argv[1]
    playouts = 400
    mcts = None
    board = chess.Board()

    def send(line):
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        cmd = parts[0]
        if cmd == "uci":
            send(f"id name {BOT_NAME}")
            send("id author chess-model")
            send(f"option name Playouts type spin default {playouts} min 1 max 100000")
            send("uciok")
        elif cmd == "isready":
            if mcts is None:
                device = get_device()
                model, _ = load_checkpoint(path, device)
                mcts = MCTS(model, device, rng=np.random.default_rng())
            send("readyok")
        elif cmd == "setoption" and len(parts) >= 5 and parts[2].lower() == "playouts":
            playouts = max(1, int(parts[4]))
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            if len(parts) > 1 and parts[1] == "startpos":
                board = chess.Board()
                rest = parts[2:]
            else:
                end = parts.index("moves") if "moves" in parts else len(parts)
                board = chess.Board(" ".join(parts[2:end]))
                rest = parts[end:]
            if rest and rest[0] == "moves":
                for uci in rest[1:]:
                    board.push_uci(uci)
        elif cmd == "go":
            if mcts is None:
                device = get_device()
                model, _ = load_checkpoint(path, device)
                mcts = MCTS(model, device, rng=np.random.default_rng())
            root = mcts.search([board], [None], [playouts], [False])[0]
            i = choose_move(root, 0.0, None)
            q = root.q(i) if root.N[i] > 0 else root.v
            send(f"info depth 1 nodes {int(root.N.sum())} score cp {value_to_cp(q)}")
            send(f"bestmove {root.moves[i].uci()}")
        elif cmd == "quit":
            break


if __name__ == "__main__":
    main()
