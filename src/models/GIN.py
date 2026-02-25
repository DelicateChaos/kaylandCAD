#!/usr/bin/env python3
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv
from utils import EdgeMLP, batch_metrics
from torch.nn import Linear, Sequential, ReLU


@dataclass(frozen=True)
class Config:
    in_dim: int
    hid: int
    out_dim: int
    dropout: float
    name: str = "GIN"
    layers: int = 1
    train_eps: bool = True
    edge_mlp: bool = False


class model(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

        self.convs = torch.nn.ModuleList()
        for i in range(cfg.layers):
            mlp_in = cfg.in_dim if i == 0 else cfg.hid
            mlp_out = cfg.out_dim if i == cfg.layers - 1 else cfg.hid
            mlp = Sequential(
                Linear(mlp_in, cfg.hid),
                ReLU(),
                Linear(cfg.hid, mlp_out),
            )
            self.convs.append(GINConv(mlp, train_eps=cfg.train_eps))

        self.dropout = cfg.dropout
        self.edge_mlp = EdgeMLP(cfg.out_dim) if cfg.edge_mlp else None

    def forward(self, x, edge_index):
        z = x
        for i, conv in enumerate(self.convs):
            z = conv(z, edge_index)
            if i != len(self.convs) - 1:
                z = F.relu(z)
                z = F.dropout(z, p=self.dropout, training=self.training)
        return z

    def score(self, z, edge_label_index):
        src, dst = edge_label_index[0], edge_label_index[1]
        if self.edge_mlp is None:
            return (z[src] * z[dst]).sum(dim=1)
        return self.edge_mlp(z[src], z[dst])

    def _loss(self, data):
        z = self(data.x, data.edge_index)
        logits = self.score(z, data.edge_label_index)
        y = data.edge_label
        loss = F.binary_cross_entropy_with_logits(logits, y)
        metrics = batch_metrics(logits, y)
        return loss, metrics

    # -------------- tasks ---------------

    def make_optimizer(self, train_cfg):
        return torch.optim.AdamW(
            self.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
        )

    def train_step(self, batch, optimizer):
        self.train()
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = self._loss(batch)
        loss.backward()
        optimizer.step()
        return {"loss": float(loss.detach())} | metrics

    @torch.no_grad()
    def eval_step(self, data):
        self.eval()
        loss, metrics = self._loss(data)
        return {"loss": float(loss.detach())} | metrics

    @torch.no_grad()
    def predict_step(self, data):
        self.eval()
        z = self(data.x, data.edge_index)
        return self.score(z, data.edge_label_index)
