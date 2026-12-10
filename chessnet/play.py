"""Play against a checkpoint in the terminal.

    python -m chessnet.play runs/supervised/model.pt --color white --sims 400

Enter moves as SAN (Nf3, exd5, O-O) or UCI (g1f3). Commands: undo, quit.
"""
import argparse

import chess
import numpy as np

from .mcts import MCTS, choose_move, value_to_cp
from .model import get_device, load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--color", choices=["white", "black"], default="white", help="your colour")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--fen", default=chess.STARTING_FEN)
    args = ap.parse_args()

    device = get_device()
    model, _ = load_checkpoint(args.model, device)
    mcts = MCTS(model, device, rng=np.random.default_rng())
    board = chess.Board(args.fen)
    human = chess.WHITE if args.color == "white" else chess.BLACK

    while not board.is_game_over(claim_draw=True):
        print()
        print(board if human == chess.WHITE else board.transform(chess.flip_vertical).transform(chess.flip_horizontal))
        if board.turn == human:
            text = input("your move: ").strip()
            if text == "quit":
                return
            if text == "undo":
                for _ in range(min(2, len(board.move_stack))):
                    board.pop()
                continue
            try:
                move = board.parse_san(text)
            except ValueError:
                try:
                    move = chess.Move.from_uci(text)
                except ValueError:
                    move = None
                if move not in board.legal_moves:
                    print("illegal or unreadable move")
                    continue
            board.push(move)
        else:
            root = mcts.search([board], [None], [args.sims], [False])[0]
            i = choose_move(root, 0.0, None)
            move = root.moves[i]
            q = root.q(i) if root.N[i] > 0 else root.v
            print(f"model plays {board.san(move)}  (eval {value_to_cp(q) / 100:+.2f} for the model, "
                  f"{int(root.N.sum())} playouts)")
            board.push(move)
    print()
    print(board)
    print("game over:", board.result(claim_draw=True))


if __name__ == "__main__":
    main()
