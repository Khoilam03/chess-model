"""Export a checkpoint for the browser: an ONNX model that takes input planes and
returns (policy logits, value), as used by the website's play page.

    python -m chessnet.export_web runs/selfplay/latest.pt --out web/kfbot.onnx --test web/kfbot_test.json

- input  "planes": float32 (B, 20, 8, 8), built the same way as model.unpack
- output "policy": float32 (B, 1880) logits over encoding.MOVES
- output "value":  float32 (B,) P(win) - P(loss) for the side to move

Weights are stored as float16 (half the download) and cast back to float32 when
the model loads, so the browser computes in float32.
"""
import argparse
import json
import os

import chess
import numpy as np
import torch

from .encoding import encode_board, legal_indices, pack_array
from .model import load_checkpoint, to_device_packed, unpack


class WebNet(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, planes):
        logits, wdl = self.model(planes)
        p = torch.softmax(wdl, 1)
        return logits, p[:, 2] - p[:, 0]


def halve_weights(path):
    """Store large float32 initializers as float16, each followed by a Cast back to float32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(path)
    g = m.graph
    casts, keep = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 256:
            half = numpy_helper.from_array(arr.astype(np.float16), init.name + "_fp16")
            keep.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def test_positions(count, seed):
    """Positions from random games, with a few repetitions and castling/en-passant cases."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        board = chess.Board()
        moves = []
        for _ in range(int(rng.integers(0, 120))):
            legal = list(board.legal_moves)
            if not legal or board.is_game_over(claim_draw=False):
                break
            m = legal[int(rng.integers(len(legal)))]
            board.push(m)
            moves.append(m.uci())
        if board.is_game_over(claim_draw=False):
            continue
        out.append((moves, board))
    # a shuffle of knights back and forth: the position repeats
    b = chess.Board()
    seq = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"]
    for u in seq:
        b.push_uci(u)
    out.append((seq, b))
    # en passant available
    b = chess.Board()
    seq = ["e2e4", "a7a6", "e4e5", "d7d5"]
    for u in seq:
        b.push_uci(u)
    out.append((seq, b))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default="web/kfbot.onnx")
    ap.add_argument("--test", default=None, help="also write test positions with expected planes and outputs")
    ap.add_argument("--test-count", type=int, default=40)
    args = ap.parse_args()

    device = torch.device("cpu")
    model, ck = load_checkpoint(args.checkpoint, device)
    net = WebNet(model).eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    dummy = torch.zeros(1, 20, 8, 8)
    torch.onnx.export(net, (dummy,), args.out, input_names=["planes"], output_names=["policy", "value"],
                      dynamic_axes={"planes": {0: "batch"}, "policy": {0: "batch"}, "value": {0: "batch"}},
                      opset_version=17, dynamo=False)
    halve_weights(args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")

    if args.test:
        cases = test_positions(args.test_count, 0)
        packed = pack_array([encode_board(b) for _, b in cases])
        planes = unpack(to_device_packed(packed, device))
        with torch.no_grad():
            logits, value = net(planes)
        import onnxruntime as ort

        sess = ort.InferenceSession(args.out)
        o_logits, o_value = sess.run(None, {"planes": planes.numpy()})
        print(f"onnx vs torch: max logit diff {np.abs(o_logits - logits.numpy()).max():.4f}, "
              f"max value diff {np.abs(o_value - value.numpy()).max():.4f}")
        items = []
        for k, (moves, b) in enumerate(cases):
            _, idx = legal_indices(b)
            items.append({
                "moves": moves,
                "fen": b.fen(),
                "planes": "".join(f"{v:g}," for v in planes[k].flatten().tolist()),
                "legal_idx": sorted(int(i) for i in idx),
                "best_idx": int(idx[np.argmax(o_logits[k, idx])]),
                "value": float(o_value[k]),
            })
        with open(args.test, "w") as f:
            json.dump({"checkpoint": os.path.basename(args.checkpoint), "positions": items}, f)
        print(f"wrote {len(items)} test positions to {args.test}")


if __name__ == "__main__":
    main()
