"""Batched PUCT Monte Carlo tree search.

`MCTS.search` runs one tree per board and steps all of them in lockstep: each
round picks one leaf per tree, evaluates every leaf in a single GPU batch, then
backs the values up. With a few hundred games in flight the GPU gets big
batches even though each tree is searched sequentially.

Values are from the point of view of the side to move at a node. Edge statistics
N/W at a node are from the point of view of the player choosing at that node.
"""
import math

import numpy as np

from .encoding import encode_board, legal_indices, pack_array
from .model import Evaluator


class Node:
    __slots__ = ("moves", "idx", "P", "N", "W", "Q", "unvisited", "total", "wsum", "visited_p",
                 "children", "v", "terminal", "pending")

    def __init__(self, terminal=None, pending=None):
        self.moves = None  # set on expansion
        self.idx = self.P = self.N = self.W = self.Q = self.unvisited = self.children = None
        self.total = self.wsum = self.visited_p = 0.0  # running sums, so select() stays cheap
        self.v = 0.0
        self.terminal = terminal  # game-theoretic value for the side to move, or None
        self.pending = pending  # legal moves, found before the node is evaluated

    @property
    def expanded(self):
        return self.moves is not None

    def expand(self, moves, idx, priors, value):
        n = len(moves)
        self.moves, self.idx, self.P, self.v = moves, idx, priors, value
        self.N = np.zeros(n, np.float32)
        self.W = np.zeros(n, np.float32)
        self.Q = np.zeros(n, np.float32)
        self.unvisited = np.ones(n, np.float32)
        self.children = [None] * n
        self.pending = None

    def record(self, i, value):
        n = self.N[i] + 1.0
        self.N[i] = n
        self.W[i] += value
        self.Q[i] = self.W[i] / n
        self.total += 1.0
        self.wsum += value
        if n == 1.0:
            self.unvisited[i] = 0.0
            self.visited_p += float(self.P[i])

    def select(self, c_puct, fpu_reduction):
        # Unvisited moves are assumed a bit worse than this node's average so far.
        fpu = (self.v + self.wsum) / (1.0 + self.total) - fpu_reduction * math.sqrt(self.visited_p)
        u_scale = c_puct * math.sqrt(max(self.total, 1.0))
        return int(np.argmax(self.Q + self.unvisited * fpu + self.P * u_scale / (1.0 + self.N)))

    def q(self, i):
        return float(self.Q[i])


def make_node(board, in_search):
    """New node for `board`. Inside the search, a single repetition counts as a draw."""
    moves = list(board.legal_moves)
    if not moves:
        return Node(terminal=-1.0 if board.is_check() else 0.0)
    if (board.is_insufficient_material() or board.halfmove_clock >= 100
            or board.is_repetition(2 if in_search else 3)):
        return Node(terminal=0.0)
    return Node(pending=moves)


def advance(root, move):
    """Subtree after `move`, for tree reuse (None if not searched)."""
    if root is None or not root.expanded:
        return None
    try:
        return root.children[root.moves.index(move)]
    except ValueError:
        return None


def choose_move(root, temperature, rng):
    """Index into root.moves: proportional to visits^(1/T), or most visited if T == 0."""
    N = root.N
    if N.sum() == 0:
        return int(np.argmax(root.P))
    if temperature <= 0:
        return int(np.argmax(N))
    p = N.astype(np.float64) ** (1.0 / temperature)
    p /= p.sum()
    return int(rng.choice(len(p), p=p))


def value_to_cp(q):
    """Rough centipawn equivalent of an expected score in [-1, 1], for display."""
    q = max(-0.999, min(0.999, q))
    return int(round(111.71 * math.tan(1.5620688 * q)))


class MCTS:
    def __init__(self, model, device, c_puct=1.75, fpu_reduction=0.3, dirichlet_alpha=0.3,
                 noise_fraction=0.25, policy_temperature=1.0, rng=None):
        self.evaluator = Evaluator(model, device)
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.alpha = dirichlet_alpha
        self.noise_fraction = noise_fraction
        self.policy_temperature = policy_temperature
        self.rng = rng or np.random.default_rng()
        self.evaluations = 0

    def evaluate(self, encoded):
        self.evaluations += len(encoded)
        return self.evaluator(pack_array(encoded))

    def _backup(self, path, value):
        v = -value  # the edge into the leaf belongs to the opponent of the leaf's side to move
        for node, i in reversed(path):
            node.record(i, v)
            v = -v

    def _expand(self, leaves):
        logits, values = self.evaluate([leaf[2] for leaf in leaves])
        for k, (node, path, _, moves, idx) in enumerate(leaves):
            lg = logits[k, idx] / self.policy_temperature
            p = np.exp(lg - lg.max())
            p /= p.sum()
            v = float(values[k])
            node.expand(moves, idx, p.astype(np.float32), v)
            self._backup(path, v)

    def _descend(self, board, root):
        node, path = root, []
        while node.expanded:
            i = node.select(self.c_puct, self.fpu_reduction)
            board.push(node.moves[i])
            path.append((node, i))
            child = node.children[i]
            if child is None:
                child = node.children[i] = make_node(board, in_search=True)
            node = child
            if node.terminal is not None:
                break
        leaf = None
        if node.terminal is not None:
            self._backup(path, node.terminal)
        else:
            moves, idx = legal_indices(board, node.pending)
            # a non-terminal node inside the search cannot be a repetition (it would be a draw)
            leaf = (node, path, encode_board(board, repetition=False if path else None), moves, idx)
        for _ in path:
            board.pop()
        return leaf

    def _add_noise(self, root):
        eta = self.rng.dirichlet([self.alpha] * len(root.moves))
        root.P = ((1 - self.noise_fraction) * root.P + self.noise_fraction * eta).astype(np.float32)
        root.visited_p = float(root.P[root.N > 0].sum())

    def search(self, boards, roots, sims, noise):
        """Search every board. roots[i] may be a reused subtree or None. sims[i]
        is the number of new playouts. Returns the (expanded) roots."""
        roots = [r if r is not None and r.terminal is None else make_node(b, in_search=False)
                 for b, r in zip(boards, roots)]
        leaves = []
        for b, r in zip(boards, roots):
            if r.terminal is not None:
                raise ValueError("search called on a finished game:\n" + str(b))
            if not r.expanded:
                moves, idx = legal_indices(b, r.pending)
                leaves.append((r, [], encode_board(b), moves, idx))
        if leaves:
            self._expand(leaves)
        remaining = []
        for r, n, add_noise in zip(roots, sims, noise):
            if add_noise:
                self._add_noise(r)
            remaining.append(n if len(r.moves) > 1 else 0)
        while True:
            leaves = []
            active = False
            for g, r in enumerate(roots):
                if remaining[g] <= 0:
                    continue
                remaining[g] -= 1
                active = True
                leaf = self._descend(boards[g], r)
                if leaf is not None:
                    leaves.append(leaf)
            if leaves:
                self._expand(leaves)
            if not active:
                return roots
