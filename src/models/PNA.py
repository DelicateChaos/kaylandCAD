#!/usr/bin/env python3
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import PNAConv
from utils import batch_metrics
from utils import EdgeMLP
from torch_geometric.utils import degree


@dataclass(frozen=True)
class Config:
    in_dim: int
    hid: int
    out_dim: int
    dropout: float

    name: str = "PNA"
    layers: int = 2

    deg: torch.Tensor | None = None  # degree histogram tensor (required by PNAConv)
    aggregators: tuple[str, ...] = ("mean", "min", "max", "std")
    scalers: tuple[str, ...] = ("identity", "amplification", "attenuation")
    towers: int = 1
    pre_layers: int = 1
    post_layers: int = 1
    divide_input: bool = False
    edge_dim: int | None = None
    train_norm: bool = False

    edge_mlp: bool = False


class model(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

        if cfg.deg is None:
            raise ValueError(
                "Config.deg must be provided for PNAConv (degree histogram)."
            )

        self.convs = nn.ModuleList()
        for i in range(cfg.layers):
            in_dim = cfg.in_dim if i == 0 else cfg.hid
            out_dim = cfg.out_dim if i == cfg.layers - 1 else cfg.hid
            self.convs.append(
                PNAConv(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    aggregators=list(cfg.aggregators),
                    scalers=list(cfg.scalers),
                    deg=cfg.deg,
                    edge_dim=cfg.edge_dim,
                    towers=cfg.towers,
                    pre_layers=cfg.pre_layers,
                    post_layers=cfg.post_layers,
                    train_norm=cfg.train_norm,
                    divide_input=cfg.divide_input,
                )
            )

        self.dropout = cfg.dropout

        self.edge_mlp = None
        if cfg.edge_mlp:
            self.edge_mlp = EdgeMLP(cfg.out_dim)

    def forward(self, x, edge_index, edge_attr=None):
        z = x
        for i, conv in enumerate(self.convs):
            z = conv(z, edge_index, edge_attr)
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
        z = self(data.x, data.edge_index, getattr(data, "edge_attr", None))
        logits = self.score(z, data.edge_label_index)
        y = data.edge_label
        loss = F.binary_cross_entropy_with_logits(logits, y)
        metrics = batch_metrics(logits, y)
        return loss, metrics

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
        z = self(data.x, data.edge_index, getattr(data, "edge_attr", None))
        return self.score(z, data.edge_label_index)

    @staticmethod
    def get_degree_histogram(loader):
        r"""Returns the degree histogram to be used as input for the :obj:`deg`
        argument in :class:`PNAConv`.
        """
        deg_histogram = torch.zeros(1, dtype=torch.long)
        for data in loader:
            deg = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
            deg_bincount = torch.bincount(deg, minlength=deg_histogram.numel())
            deg_histogram = deg_histogram.to(deg_bincount.device)
            if deg_bincount.numel() > deg_histogram.numel():
                deg_bincount[: deg_histogram.size(0)] += deg_histogram
                deg_histogram = deg_bincount
            else:
                assert deg_bincount.numel() == deg_histogram.numel()
                deg_histogram += deg_bincount

        return deg_histogram
