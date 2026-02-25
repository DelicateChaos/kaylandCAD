#!/usr/bin/env python3
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModelConfig:
    name: str


class model(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(self):
        pass
