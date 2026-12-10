"""Supervised pretraining: predict the human move and the game result.

Example:
    python -m chessnet.train_supervised --data data/supervised --out runs/supervised --epochs 2

Shards are loaded whole onto the GPU (about 115 MB per million positions) and
batches are cut from them there, so no DataLoader workers are needed. The last
shard is held out for validation when there is more than one.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from .model import ChessNet, compute_loss, get_device, load_checkpoint, save_checkpoint, to_device_packed


def load_shard(path, device):
    d = np.load(path)
    return (
        to_device_packed(d["packed"], device),
        torch.from_numpy(d["move"].astype(np.int64)).to(device),
        torch.from_numpy(d["result"].astype(np.int64)).to(device),
    )


def shard_len(path):
    with np.load(path) as d:
        return len(d["result"])


@torch.no_grad()
def validate(model, shard, batch_size, max_positions=200_000):
    model.eval()
    packed, move, result = shard
    n = min(len(move), max_positions)
    totals = {"policy": 0.0, "value": 0.0, "acc": 0.0}
    batches = 0
    for i in range(0, n - batch_size + 1, batch_size):
        _, stats = compute_loss(model, packed[i : i + batch_size], result[i : i + batch_size], move=move[i : i + batch_size])
        for k in totals:
            totals[k] += stats[k]
        batches += 1
    model.train()
    return {k: v / max(batches, 1) for k, v in totals.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/supervised")
    ap.add_argument("--out", default="runs/supervised")
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--value-weight", type=float, default=0.5,
                    help="human game results are noisy; weigh value loss below policy")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = get_device()
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    shards = sorted(glob.glob(os.path.join(args.data, "shard_*.npz")))
    if not shards:
        raise SystemExit(f"no shards in {args.data}; run chessnet.prepare_data first")
    val_path = shards[-1] if len(shards) > 1 else None
    train_paths = shards[:-1] if val_path else shards
    sizes = {p: shard_len(p) for p in train_paths}
    steps_per_epoch = sum(n // args.batch for n in sizes.values())
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    print(f"{len(train_paths)} train shards, {sum(sizes.values()):,} positions, "
          f"{total_steps:,} steps on {device}" + (f", validating on {os.path.basename(val_path)}" if val_path else ""))

    last_path = os.path.join(args.out, "last.pt")
    step = 0
    if args.resume and os.path.exists(last_path):
        model, ck = load_checkpoint(last_path, device)
        step = ck["step"]
        print(f"resuming at step {step:,}")
    else:
        model, ck = ChessNet(args.blocks, args.channels).to(device), None
    model = model.to(memory_format=torch.channels_last)  # faster convolutions on tensor cores
    model.train()
    print(f"model: {model.config}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_factor(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        progress = min(1.0, (s - args.warmup) / max(1, total_steps - args.warmup))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    if ck is not None and "optimizer" in ck:
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])

    val_shard = load_shard(val_path, device) if val_path else None
    log_file = open(os.path.join(args.out, "log.jsonl"), "a")

    def save(path):
        save_checkpoint(path, model, step=step, optimizer=opt.state_dict(), scheduler=sched.state_dict(), args=vars(args))

    running = {"policy": 0.0, "value": 0.0, "acc": 0.0}
    seen = 0
    t0 = time.time()
    counter = 0  # batches visited this run, including skipped ones on resume
    epoch = 0
    while step < total_steps:
        order = rng.permutation(len(train_paths))
        for si in order:
            path = train_paths[si]
            nb = sizes[path] // args.batch
            if counter + nb <= step:  # whole shard already trained before resume
                counter += nb
                continue
            packed, move, result = load_shard(path, device)
            perm = torch.randperm(len(move), device=device)
            for b in range(nb):
                counter += 1
                if counter <= step:
                    continue
                idx = perm[b * args.batch : (b + 1) * args.batch]
                loss, stats = compute_loss(model, packed[idx], result[idx], move=move[idx], value_weight=args.value_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                step += 1
                for k in running:
                    running[k] += stats[k]
                seen += 1
                if step % args.log_every == 0:
                    rate = seen * args.batch / (time.time() - t0)
                    avg = {k: v / seen for k, v in running.items()}
                    print(f"step {step:>7,}/{total_steps:,}  policy {avg['policy']:.3f}  value {avg['value']:.3f}  "
                          f"acc {avg['acc']:.3f}  lr {sched.get_last_lr()[0]:.2e}  {rate:,.0f} pos/s", flush=True)
                    log_file.write(json.dumps({"step": step, **avg}) + "\n")
                    log_file.flush()
                    running = {k: 0.0 for k in running}
                    seen = 0
                    t0 = time.time()
                if step % args.save_every == 0:
                    save(last_path)
                if step >= total_steps:
                    break
            del packed, move, result, perm
            if step >= total_steps:
                break
        epoch += 1
        if val_shard is not None:
            v = validate(model, val_shard, args.batch)
            print(f"validation after pass {epoch}: policy {v['policy']:.3f}  value {v['value']:.3f}  acc {v['acc']:.3f}", flush=True)
            log_file.write(json.dumps({"step": step, "val": v}) + "\n")
            log_file.flush()
        save(last_path)

    save(last_path)
    best = os.path.join(args.out, "model.pt")
    save_checkpoint(best, model, step=step)
    print(f"finished: {best}")


if __name__ == "__main__":
    main()
