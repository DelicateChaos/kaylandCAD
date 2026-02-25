#!/usr/bin/env python3
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset
import numpy as np
from utils import *
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import knn_graph


class Delaunay:

    @dataclass
    class Config:
        n_samples: int = 10000
        val_frac: float = 0.2
        n_points: int = 32
        num_features: int = 2
        batch_size: int = 1
        num_workers: int = 0
        shuffle: bool = True
        msg_type: str = "knn"
        k: int = 8

    class _Dataset(Dataset):
        def __init__(self, cfg: "Delaunay.Config"):
            self.cfg = cfg

        def __len__(self):
            return self.cfg.n_samples

        def __getitem__(self, idx):
            pts, edges = get_sample_graph(self.cfg.n_points)
            n = pts.shape[0]

            adj = np.zeros((n, n), dtype=np.int64)
            adj[edges[:, 0], edges[:, 1]] = 1
            adj[edges[:, 1], edges[:, 0]] = 1

            iu = np.triu_indices(n, k=1)
            pairs = np.stack(iu, axis=1)
            labels = adj[iu].astype(np.float32)

            x = torch.tensor(pts, dtype=torch.float32)

            if self.cfg.msg_type == "dense":
                edge_index = edge_index_dense(n, device=x.device)
            elif self.cfg.msg_type == "knn":
                edge_index = edge_index_knn(x, k=self.cfg.k)
            else:
                raise ValueError(self.cfg.msg_type)

            edge_label_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
            edge_label = torch.tensor(labels, dtype=torch.float32)

            return Data(
                x=x,
                edge_index=edge_index,
                edge_label_index=edge_label_index,
                edge_label=edge_label,
                num_nodes=n,
            )

    @staticmethod
    def loader(cfg: "Delaunay.Config"):
        ds = Delaunay._Dataset(cfg)
        return DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=cfg.shuffle,
            num_workers=cfg.num_workers,
            pin_memory=True,
            drop_last=True,
        )
