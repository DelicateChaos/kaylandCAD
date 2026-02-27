#!/usr/bin/env python3
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Embedding, Linear, ModuleList, ReLU, Sequential

from torch_geometric.nn import GPSConv, GATv2Conv
from torch_geometric.nn.attention import PerformerAttention

from utils import batch_metrics
from utils import EdgeMLP


@dataclass(frozen=True)
class Config:
    in_dim: int  # not used (kept for compatibility)
    hid: int  # channels
    out_dim: int  # final node embedding dim for scoring
    dropout: float
    name: str = "GraphGPS"
    layers: int = 2
    edge_mlp: bool = False

    # GraphGPS required knobs
    heads: int = 4
    attn_type: str = "multihead"  # "multihead" or "performer"
    attn_dropout: float = 0.0
    redraw_interval: Optional[int] = (
        None  # if None and attn_type=="performer", will default to 1000
    )


class RedrawProjection:
    def __init__(self, model: torch.nn.Module, redraw_interval: Optional[int] = None):
        self.model = model
        self.redraw_interval = redraw_interval
        self.num_last_redraw = 0

    def redraw_projections(self):
        if not self.model.training or self.redraw_interval is None:
            return
        if self.num_last_redraw >= self.redraw_interval:
            fast_attentions = [
                m for m in self.model.modules() if isinstance(m, PerformerAttention)
            ]
            for fa in fast_attentions:
                fa.redraw_projection_matrix()
            self.num_last_redraw = 0
            return
        self.num_last_redraw += 1


class model(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

        # self.node_emb = Embedding(cfg.num_node_embeddings, cfg.hid - cfg.pe_dim)
        # self.pe_lin = Linear(cfg.pe_in_dim, cfg.pe_dim)
        self.node_lin = Linear(cfg.in_dim, cfg.hid)
        # self.pe_norm = BatchNorm1d(cfg.pe_in_dim)

        # self.edge_emb = Embedding(cfg.num_edge_embeddings, cfg.hid)

        self.convs = ModuleList()
        for _ in range(cfg.layers):
            concat = True
            heads = cfg.heads

            if concat:
                out_ch = cfg.hid // heads
                if out_ch * heads != cfg.hid:
                    raise ValueError("hid must be divisible by heads when concat=True.")
            else:
                out_ch = cfg.hid

            local_gnn = GATv2Conv(
                in_channels=cfg.hid,
                out_channels=out_ch,
                heads=heads,
                concat=concat,
                dropout=cfg.attn_dropout,
                add_self_loops=True,
                bias=True,
            )

            conv = GPSConv(
                cfg.hid,
                local_gnn,
                heads=heads,
                attn_type=cfg.attn_type,
                attn_kwargs={"dropout": cfg.dropout},
            )

            self.convs.append(conv)

        self.proj_out = Linear(cfg.hid, cfg.out_dim)
        self.dropout = cfg.dropout

        self.redraw_projection = RedrawProjection(
            self.convs,
            redraw_interval=(
                cfg.redraw_interval
                if cfg.redraw_interval is not None
                else (1000 if cfg.attn_type == "performer" else None)
            ),
        )

        if cfg.edge_mlp:
            self.edge_mlp = EdgeMLP(cfg.out_dim)
        else:
            self.edge_mlp = None

    def forward(self, data):
        x = data.x  # [N, 2]
        if x.dim() != 2:
            x = x.view(x.size(0), -1)
        x = x.to(dtype=torch.float)

        # x already is positional encoding; learn an embedding from it
        h = self.node_lin(x)  # Linear(2, hid)

        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)

        for conv in self.convs:
            h = conv(h, data.edge_index, batch)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        return self.proj_out(h)

    def score(self, z, edge_label_index):
        src, dst = edge_label_index[0], edge_label_index[1]
        if self.edge_mlp is None:
            return (z[src] * z[dst]).sum(dim=1)
        return self.edge_mlp(z[src], z[dst])

    def _loss(self, data):
        self.redraw_projection.redraw_projections()
        z = self(data)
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
        z = self(data)
        return self.score(z, data.edge_label_index)
