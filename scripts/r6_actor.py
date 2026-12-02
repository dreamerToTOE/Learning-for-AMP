"""CPU-only frozen G1 Actor runtime. Requires only PyTorch and the exported file."""

import os

import torch
from torch import nn


def require_cpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError('Run with CUDA_VISIBLE_DEVICES="" and no CUDA context')


class Actor(nn.Module):
    def __init__(self, observation_size):
        super().__init__()
        if observation_size not in (237, 238):
            raise ValueError(f"Unexpected G1 observation size: {observation_size}")
        self.observation_size = observation_size
        cpu_float = {"device": "cpu", "dtype": torch.float32}
        self.network = nn.Sequential(nn.Linear(observation_size, 1024, **cpu_float), nn.ReLU(),
                                     nn.Linear(1024, 512, **cpu_float), nn.ReLU(),
                                     nn.Linear(512, 29, **cpu_float))
        self.register_buffer("observation_mean", torch.zeros(observation_size, **cpu_float))
        self.register_buffer("observation_std", torch.ones(observation_size, **cpu_float))
        self.register_buffer("action_mean", torch.zeros(29, **cpu_float))
        self.register_buffer("action_std", torch.ones(29, **cpu_float))

    @property
    def target_low(self):
        return self.action_mean - self.action_std

    @property
    def target_high(self):
        return self.action_mean + self.action_std

    def unclipped_action(self, observation):
        if observation.ndim not in (1, 2) or observation.shape[-1] != self.observation_size:
            raise ValueError(f"Expected a vector or batch of {self.observation_size} features")
        if observation.device.type != "cpu" or observation.dtype != torch.float32:
            raise ValueError("Expected a CPU float32 observation")
        if not torch.isfinite(observation).all():
            raise ValueError("Observation contains NaN or infinity")
        observation = ((observation - self.observation_mean) / self.observation_std).clamp(-10.0, 10.0)
        target = self.network(observation) * self.action_std + self.action_mean
        if not torch.isfinite(target).all():
            raise FloatingPointError("Actor returned a non-finite joint target")
        return target

    def forward(self, observation):
        return self.unclipped_action(observation).clamp(self.target_low, self.target_high)


def load_actor(path):
    require_cpu()
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["format"] != "g1_actor_v1":
        raise ValueError("Unsupported standalone actor export")
    actor = Actor(bundle["observation_size"])
    actor.load_state_dict(bundle["state_dict"], strict=True)
    if (not all(torch.isfinite(tensor).all() for tensor in actor.state_dict().values())
            or (actor.observation_std <= 0).any() or (actor.action_std <= 0).any()):
        raise ValueError("Invalid weights or normalization scales in actor export")
    return actor.requires_grad_(False).eval()
