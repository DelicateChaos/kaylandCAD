#!/usr/bin/env python3
#!/usr/bin/env python3
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from utils import EdgeMLP, batch_metrics


@dataclass(frozen=True)
class Config:
    in_dim: int
    hid: int
    out_dim: int
    dropout: float
    name: str = "GATv2"
    layers: int = 1
    heads: int = 4
    attn_dropout: float = 0.0
    concat: bool = True
    edge_mlp: bool = False


class model(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.dropout = cfg.dropout

        self.convs = nn.ModuleList()

        for i in range(cfg.layers):
            in_ch = cfg.in_dim if i == 0 else cfg.hid

            if i == cfg.layers - 1:
                out_ch = cfg.out_dim
                heads = 1
                concat = False
            else:
                heads = cfg.heads
                concat = cfg.concat
                out_ch = cfg.hid // heads if concat else cfg.hid

            self.convs.append(
                GATv2Conv(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    heads=heads,
                    concat=concat,
                    dropout=cfg.attn_dropout,
                    add_self_loops=True,
                    bias=True,
                )
            )

            in_ch = out_ch * heads if concat else out_ch

        if cfg.edge_mlp:
            self.edge_mlp = EdgeMLP(cfg.out_dim)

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
        if not self.cfg.edge_mlp:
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
