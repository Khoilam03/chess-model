"""Board and move encoding shared by every stage.

Everything is seen from the side to move: when Black is to move, the board is
flipped vertically and the colours swapped, so the network always plays "up the
board" as if it were White. This halves what it has to learn.

A position is stored compactly as 14 unsigned 64-bit integers (see
encode_board); model.unpack turns a batch of them into input planes on the GPU.
This keeps datasets small (112 bytes a position) and avoids CPU-side tensor work.
"""
import chess
import numpy as np

PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
NUM_PACKED = 14  # 12 piece bitboards, 1 en-passant bitboard, 1 word of flags
NUM_PLANES = 20  # 12 pieces, en passant, 4 castling, repetition, 50-move clock, ones

_QUEEN_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
_KNIGHT_JUMPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def _build_move_table():
    """Every move that can ever be legal for the side to move (as White)."""
    moves = []
    for frm in range(64):
        f, r = chess.square_file(frm), chess.square_rank(frm)
        for df, dr in _QUEEN_DIRS:
            for d in range(1, 8):
                nf, nr = f + df * d, r + dr * d
                if not (0 <= nf < 8 and 0 <= nr < 8):
                    break
                moves.append(chess.Move(frm, chess.square(nf, nr)))
        for df, dr in _KNIGHT_JUMPS:
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                moves.append(chess.Move(frm, chess.square(nf, nr)))
        if r == 6:  # pawn promotions from the 7th rank
            for df in (-1, 0, 1):
                nf = f + df
                if 0 <= nf < 8:
                    for piece in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
                        moves.append(chess.Move(frm, chess.square(nf, 7), promotion=piece))
    return moves


def _mirror_move(m):
    return chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion)


MOVES = _build_move_table()
NUM_MOVES = len(MOVES)  # 1880
_INDEX = {
    chess.WHITE: {m: i for i, m in enumerate(MOVES)},
    chess.BLACK: {_mirror_move(m): i for i, m in enumerate(MOVES)},
}


def move_to_index(move, turn):
    """Policy index of a real move played by `turn`."""
    return _INDEX[turn][move]


def index_to_move(index, turn):
    m = MOVES[index]
    return m if turn == chess.WHITE else _mirror_move(m)


def legal_indices(board, moves=None):
    """Legal moves and their policy indices, as (list of Move, int64 array)."""
    if moves is None:
        moves = list(board.legal_moves)
    table = _INDEX[board.turn]
    return moves, np.fromiter((table[m] for m in moves), dtype=np.int64, count=len(moves))


def encode_board(board, repetition=None):
    """Pack a position into 14 Python ints (values fit in uint64).

    0-5   our pawns..king, 6-11 their pawns..king (flipped if Black to move)
    12    en-passant target square, only if an en-passant capture is legal
    13    flags: bits 0-3 castling (our O-O, our O-O-O, their O-O, their O-O-O),
          bit 4 position seen before, bits 8-15 halfmove clock (capped at 255)
    """
    us = board.turn
    them = not us
    flip = us == chess.BLACK
    out = []
    for color in (us, them):
        for pt in PIECE_TYPES:
            bb = board.pieces_mask(pt, color)
            out.append(chess.flip_vertical(bb) if flip else bb)
    ep = 0
    if board.ep_square is not None and board.has_legal_en_passant():
        ep = 1 << (chess.square_mirror(board.ep_square) if flip else board.ep_square)
    out.append(ep)
    if repetition is None:
        repetition = board.is_repetition(2)
    flags = (
        int(board.has_kingside_castling_rights(us))
        | int(board.has_queenside_castling_rights(us)) << 1
        | int(board.has_kingside_castling_rights(them)) << 2
        | int(board.has_queenside_castling_rights(them)) << 3
        | int(repetition) << 4
        | min(board.halfmove_clock, 255) << 8
    )
    out.append(flags)
    return out


def pack_array(encoded):
    """List of encode_board outputs -> (N, 14) uint64 array."""
    return np.array(encoded, dtype=np.uint64).reshape(-1, NUM_PACKED)
