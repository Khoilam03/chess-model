"""Residual policy/value network, input unpacking, loss, and checkpoints."""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NUM_MOVES, NUM_PLANES


def unpack(packed):
    """(B, 14) int64 tensor of packed positions -> (B, 20, 8, 8) float planes.

    Square s = rank * 8 + file, so view(8, 8) is [rank][file]. Arithmetic
    right-shift on negative int64 values still leaves the wanted bit at bit 0.
    """
    b = packed.shape[0]
    dev = packed.device
    bits = (packed[:, :13, None] >> torch.arange(64, device=dev)) & 1  # (B, 13, 64)
    flags = packed[:, 13]
    castling = (flags[:, None] >> torch.arange(4, device=dev)) & 1  # (B, 4)
    repetition = (flags >> 4) & 1
    halfmove = ((flags >> 8) & 255).float() / 100.0
    scalars = torch.cat(
        [castling.float(), repetition[:, None].float(), halfmove[:, None], torch.ones(b, 1, device=dev)], 1
    )  # (B, 7)
    planes = torch.cat([bits.float(), scalars[:, :, None].expand(b, 7, 64)], 1)
    return planes.view(b, NUM_PLANES, 8, 8)


def to_device_packed(array, device):
    """uint64 numpy array -> int64 tensor on device (same bits)."""
    return torch.from_numpy(np.ascontiguousarray(array).view(np.int64)).to(device)


class SqueezeExcite(nn.Module):
    def __init__(self, channels, ratio=4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // ratio)
        self.fc2 = nn.Linear(channels // ratio, 2 * channels)

    def forward(self, x):
        s = F.relu(self.fc1(x.mean((2, 3))))
        w, b = self.fc2(s).chunk(2, dim=1)
        return x * torch.sigmoid(w)[:, :, None, None] + b[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SqueezeExcite(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        return F.relu(x + y)


class ChessNet(nn.Module):
    """Outputs policy logits over NUM_MOVES and WDL logits ordered [loss, draw, win]
    from the side to move's point of view."""

    def __init__(self, blocks=10, channels=128):
        super().__init__()
        self.config = {"blocks": blocks, "channels": channels}
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True)
        )
        self.tower = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Flatten(), nn.Linear(32 * 64, NUM_MOVES),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Flatten(), nn.Linear(32 * 64, 128), nn.ReLU(inplace=True), nn.Linear(128, 3),
        )

    def forward(self, planes):
        x = self.tower(self.stem(planes))
        return self.policy_head(x), self.value_head(x)


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def compute_loss(model, packed, result, move=None, pol_idx=None, pol_prob=None, value_weight=1.0):
    """Policy cross-entropy (hard target `move`, or soft target given as padded
    index/probability pairs) plus WDL cross-entropy. `result` is -1/0/1 for the
    side to move. Returns (loss, stats dict)."""
    with autocast(packed.device):
        logits, wdl = model(unpack(packed))
    logits, wdl = logits.float(), wdl.float()
    if move is not None:
        policy_loss = F.cross_entropy(logits, move)
        target_move = move
    else:
        target = torch.zeros_like(logits).scatter_add_(1, pol_idx, pol_prob)
        policy_loss = -(target * F.log_softmax(logits, 1)).sum(1).mean()
        target_move = target.argmax(1)
    value_loss = F.cross_entropy(wdl, result + 1)
    loss = policy_loss + value_weight * value_loss
    with torch.no_grad():
        acc = (logits.argmax(1) == target_move).float().mean()
    return loss, {"policy": policy_loss.item(), "value": value_loss.item(), "acc": acc.item()}


def save_checkpoint(path, model, **extra):
    tmp = f"{path}.tmp"
    torch.save({"config": model.config, "model": model.state_dict(), **extra}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device):
    """Returns (model, raw checkpoint dict). The model is in eval mode."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ChessNet(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
