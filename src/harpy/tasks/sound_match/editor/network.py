"""Small per-edit improvement regressor. Imported only with the learn extra."""

import io
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from harpy._serialization import write_new_bytes
from harpy.tasks.sound_match.inverse_artifacts import state_sha256
from harpy.tasks.sound_match.inverse_features import CONDITION_SIZE

from .core import FEATURES, N_ACTIONS

WIDTH = 3 * FEATURES + CONDITION_SIZE + N_ACTIONS + 2
ARCHITECTURE = "harpy.edit-value-mlp/1"
PILOT_SEED = 1729


class EditNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(WIDTH, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(WIDTH, dtype=torch.float32))
        self.layers = nn.Sequential(
            nn.Linear(WIDTH, 96, dtype=torch.float32),
            nn.LayerNorm(96, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(96, 64, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(64, N_ACTIONS, dtype=torch.float32),
        )

    def forward(self, inputs):
        return self.layers(((inputs - self.center) / self.scale).clamp(-5, 5))

    @torch.inference_mode()
    def values(self, inputs: np.ndarray) -> np.ndarray:
        values = self(torch.from_numpy(inputs)[None])[0].numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predicted edit values")
        return values


def load_network(path: Path, expected_state: str | None = None):
    model = EditNetwork()
    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("Cannot read editor weights") from error
    template = model.state_dict()
    if not isinstance(weights, dict) or weights.keys() != template.keys():
        raise ValueError("Unrecognized editor state")
    for key, target in template.items():
        value = weights[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != target.shape
            or value.dtype != target.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid editor tensor {key}")
    if (weights["scale"] <= 0).any() or (
        expected_state is not None and state_sha256(weights) != expected_state
    ):
        raise ValueError("Editor normalization or tensor identity mismatch")
    model.load_state_dict(weights, strict=True)
    return model.eval()


def fit(data, path: Path, *, seed: int, epochs: int):
    """Regress the measured change for the sampled action only. No teacher ranking."""
    torch.manual_seed(seed)
    model = EditNetwork()
    x, actions, rewards = (torch.from_numpy(v) for v in data)
    if not torch.isfinite(x).all() or not torch.isfinite(rewards).all():
        raise ValueError("Nonfinite training samples")
    model.center.copy_(x.mean(dim=0))
    model.scale.copy_(x.std(dim=0, unbiased=False).clamp_min(0.05))
    initial = state_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    history = []
    updates = 0
    for _ in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(x)).split(128):
            estimate = model(x[batch]).gather(1, actions[batch, None]).squeeze(1)
            loss = F.huber_loss(estimate, rewards[batch], delta=0.15)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            total += loss.item() * len(batch)
        history.append(total / len(x))
    state = model.state_dict()
    digest = state_sha256(state)
    if initial == digest:
        raise RuntimeError("Training failed to update parameters")
    buffer = io.BytesIO()
    torch.save(dict(state), buffer)
    write_new_bytes(path, buffer.getvalue())
    loaded = load_network(path, digest)
    if not np.array_equal(loaded.values(data[0][0]), model.eval().values(data[0][0])):
        raise RuntimeError("Reloaded editor outputs differ")
    return {
        "seed": seed,
        "updates": updates,
        "epoch_training_loss": history,
        "initial_state_sha256": initial,
        "state_sha256": digest,
    }
