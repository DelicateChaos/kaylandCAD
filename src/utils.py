#!/usr/bin/env python3

from pathlib import Path
import json
import math
from matplotlib.animation import FuncAnimation, PillowWriter
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
import torch
from scipy.spatial import Delaunay


def get_sample_graph(n):
    """
    The sample deluny triangulation points.
    """

    def delaunay_edges(pts_xy: np.ndarray) -> np.ndarray:
        tri = Delaunay(pts_xy)
        tris = tri.simplices
        edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)
        return edges

    x = np.random.randint(low=0, high=100, size=(n, 1))
    y = np.random.randint(low=0, high=100, size=(n, 1))
    # lbl = np.random.choice(a=labels, size=(n, 1))
    points = np.concatenate([x, y], axis=1)
    edges = delaunay_edges(points)
    return points, edges


def edge_index_dense(n: int, device=None) -> torch.Tensor:
    idx = torch.arange(n, device=device)
    row = idx.repeat_interleave(n)
    col = idx.repeat(n)
    mask = row != col
    return torch.stack([row[mask], col[mask]], dim=0).long()


def edge_index_knn(x: torch.Tensor, k: int) -> torch.Tensor:
    n = x.size(0)
    k = min(k, n - 1)
    d = torch.cdist(x, x)
    d.fill_diagonal_(float("inf"))
    nn_idx = torch.topk(d, k, largest=False).indices  # (n, k)
    src = torch.arange(n, device=x.device).unsqueeze(1).expand(n, k).reshape(-1)
    dst = nn_idx.reshape(-1)
    edge_index = torch.stack([src, dst], dim=0).long()
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    return edge_index


def edge_accuracy(logits, labels):
    p = (logits.sigmoid() >= 0.5).float()
    return (p == labels).float().mean().item()


def edge_mcc(logits, labels, threshold=0.5, eps=1e-8):
    probs = logits.sigmoid()
    preds = (probs >= threshold).float()

    tp = ((preds == 1) & (labels == 1)).sum().float()
    tn = ((preds == 0) & (labels == 0)).sum().float()
    fp = ((preds == 1) & (labels == 0)).sum().float()
    fn = ((preds == 0) & (labels == 1)).sum().float()

    numerator = tp * tn - fp * fn
    denominator = torch.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps

    return (numerator / denominator).item()


@torch.no_grad()
def visualize_existing_predictions(
    name,
    model,
    data,
    save_dir,
    threshold=0.5,
    pred_color="red",
    true_color="blue",
    pred_lw=2.0,
    true_lw=2.0,
):
    model.eval()

    g = data[0]
    device = next(model.parameters()).device
    g = g.to(device)

    x = g.x.detach().cpu()
    pairs = g.edge_label_index.t().contiguous()  # (E, 2)
    y = g.edge_label

    logits = model.predict_step(g).detach().cpu()
    probs = logits.sigmoid().detach().cpu()

    pred_edges = pairs[probs >= threshold]  # (E_pred, 2)
    true_edges = pairs[torch.as_tensor(y, dtype=torch.long) == 1]

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{name}_eval.png"

    plt.figure(figsize=(8, 8))
    plt.scatter(x[:, 0], x[:, 1], s=10, color="black")

    for a, b in true_edges:
        x1, y1 = x[a]
        x2, y2 = x[b]
        plt.plot([x1, x2], [y1, y2], color=true_color, linewidth=true_lw)

    for a, b in pred_edges:
        x1, y1 = x[a]
        x2, y2 = x[b]
        plt.plot(
            [x1, x2], [y1, y2], color=pred_color, linewidth=pred_lw, linestyle="--"
        )

    plt.title(f"{name}: Pred ({pred_color}), True ({true_color})")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    return out_path


class EdgeMLP(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * h, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, 1),
        )

    def forward(self, hu: torch.Tensor, hv: torch.Tensor):
        z = torch.cat([hu, hv, (hu - hv).abs(), (hu * hv)], dim=-1)
        return self.net(z).squeeze(-1)


def batch_metrics(logits, y):
    # acc = edge_accuracy(logits, y)
    mcc = edge_mcc(logits, y)
    metrics = {}
    # metrics["acc"] = acc
    metrics["mcc"] = mcc
    return metrics


@torch.no_grad()
def render_pred_frame(
    model,
    batch,
    threshold=0.5,
    pred_color="red",
    true_color="blue",
    pred_lw=2.0,
    true_lw=2.0,
):
    model.eval()
    g = batch[0]
    device = next(model.parameters()).device
    g = g.to(device)

    x = g.x.detach().cpu()
    pairs = g.edge_label_index.t().contiguous().detach().cpu()
    y = g.edge_label.detach().cpu()

    logits = model.predict_step(g)
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    probs = logits.sigmoid().detach().cpu()

    pred_edges = pairs[probs >= threshold]
    true_edges = pairs[torch.as_tensor(y, dtype=torch.long) == 1]

    return x, pred_edges, true_edges


def save_pred_png(name, model, batch, save_dir, **kwargs):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{name}_eval.png"

    x, pred_edges, true_edges = render_pred_frame(model, batch, **kwargs)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(x[:, 0], x[:, 1], s=10)

    for a, b in true_edges.tolist():
        x1, y1 = x[a]
        x2, y2 = x[b]
        ax.plot([x1, x2], [y1, y2], linewidth=kwargs.get("true_lw", 2.0))

    for a, b in pred_edges.tolist():
        x1, y1 = x[a]
        x2, y2 = x[b]
        ax.plot(
            [x1, x2], [y1, y2], linewidth=kwargs.get("pred_lw", 2.0), linestyle="--"
        )

    ax.set_title(name)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def save_pred_gif(
    name,
    model,
    ckpt_paths,
    batch,
    save_dir,
    duration=7,
    threshold=0.5,
    pred_color="red",
    true_color="blue",
    pred_lw=2.0,
    true_lw=2.0,
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{name}_eval.gif"

    device = next(model.parameters()).device
    x0 = None
    true_edges0 = None

    fig, ax = plt.subplots(figsize=(8, 8))
    (node_scatter,) = ax.plot([], [], linestyle="", marker="o", markersize=2)
    true_lines = []
    pred_lines = []

    def _init_static():
        nonlocal x0, true_edges0, true_lines
        x, _, true_edges = render_pred_frame(
            model,
            batch,
            threshold=threshold,
            pred_color=pred_color,
            true_color=true_color,
            pred_lw=pred_lw,
            true_lw=true_lw,
        )
        x0 = x
        true_edges0 = true_edges

        node_scatter.set_data(x0[:, 0].numpy(), x0[:, 1].numpy())

        for a, b in true_edges0.tolist():
            x1, y1 = x0[a]
            x2, y2 = x0[b]
            (ln,) = ax.plot([x1, x2], [y1, y2], color=true_color, linewidth=true_lw)
            true_lines.append(ln)

        ax.axis("equal")
        return [node_scatter, *true_lines]

    def _set_pred_lines(pred_edges):
        nonlocal pred_lines
        for ln in pred_lines:
            ln.remove()
        pred_lines = []
        for a, b in pred_edges.tolist():
            x1, y1 = x0[a]
            x2, y2 = x0[b]
            (ln,) = ax.plot(
                [x1, x2],
                [y1, y2],
                color=pred_color,
                linewidth=pred_lw,
                linestyle="--",
            )
            pred_lines.append(ln)

    def _update(i):
        ckpt = torch.load(ckpt_paths[i], map_location=device)
        model.load_state_dict(ckpt["model"])
        _, pred_edges, _ = render_pred_frame(
            model,
            batch,
            threshold=threshold,
            pred_color=pred_color,
            true_color=true_color,
            pred_lw=pred_lw,
            true_lw=true_lw,
        )
        _set_pred_lines(pred_edges)
        ax.set_title(f"{name} | frame {i+1}/{len(ckpt_paths)}")
        return [node_scatter, *true_lines, *pred_lines]

    fps_max = 50  # Max throughput of a gif

    n_frames = len(ckpt_paths)

    n_frames = len(ckpt_paths)
    fps = min(fps_max, max(1, int(round(n_frames / duration))))
    interval_ms = max(1, int(round(1000 / fps)))

    _init_static()
    ani = FuncAnimation(fig, _update, frames=n_frames, interval=interval_ms, blit=False)
    ani.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


def plot_metrics(metrics_jsonl, out_path, name):
    import json
    import math
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    rows = []
    with Path(metrics_jsonl).open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    splits = {}
    for r in rows:
        splits.setdefault(r["split"], {}).setdefault(r["epoch"], []).append(r)

    keys = sorted(
        {
            k
            for r in rows
            for k, v in r.items()
            if k not in ("epoch", "split") and isinstance(v, (int, float))
        }
    )

    def epoch_mean(split, key):
        xs, ys = [], []
        for e in sorted(splits.get(split, {}).keys()):
            vals = [
                d.get(key)
                for d in splits[split][e]
                if isinstance(d.get(key), (int, float)) and math.isfinite(d.get(key))
            ]
            if vals:
                xs.append(e)
                ys.append(float(np.mean(vals)))
        return xs, ys

    n = len(keys)
    fig, axes = plt.subplots(n, 1, figsize=(8, 3 * n), squeeze=False)
    axes = axes.flatten()

    for i, k in enumerate(keys):
        ax = axes[i]
        for split in ("train", "val"):
            x, y = epoch_mean(split, k)
            if x:
                ax.plot(x, y, label=split)
        ax.set_title(k)
        ax.set_xlabel("epoch")
        ax.legend()

    fig.suptitle(f"{name} Metrics", fontsize=14)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
