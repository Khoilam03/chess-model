# machinelearning.py
import chess
import random

class ChessEnv:
    def __init__(self):
        self.board = chess.Board()

    def reset(self):
        """Reset to starting position and return the board."""
        self.board.reset()
        return self.board

    def legal_moves(self):
        """Return a list of legal moves as UCI strings."""
        return [move.uci() for move in self.board.legal_moves]

    def step(self, move_uci):
        """
        Push the given UCI move string onto the board.
        """
        move = chess.Move.from_uci(move_uci)
        self.board.push(move)
        return self.board, self.board.is_game_over(), self.board.outcome()

    def get_svg(self, size=400):
        """Return the current board as an SVG string."""
        import chess.svg
        return chess.svg.board(self.board, size=size)


def random_self_play():
    env = ChessEnv()
    env.reset()
    while not env.board.is_game_over():
        move = random.choice(env.legal_moves())
        env.step(move)
    return env.board, env.board.result()


if __name__ == "__main__":
    final_board, result = random_self_play()
    print("Final result:", result)
    print(final_board)