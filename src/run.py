#!/usr/bin/env python3

# Main file for running

from __future__ import annotations
from dataclasses import dataclass, asdict, field, is_dataclass
from pathlib import Path
import json, time, hashlib, os, subprocess
import torch
import torch.nn as nn
from typing import Any

from torch.utils.data import random_split
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from models import *
import math, time
from collections import defaultdict
import numpy as np

from utils import visualize_existing_predictions, save_pred_gif, plot_metrics


def to_jsonable(x):
    if is_dataclass(x):
        return {k: to_jsonable(v) for k, v in asdict(x).items()}
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, type):
        return f"{x.__module__}.{x.__qualname__}"
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def cfg_hash(cfg) -> str:
    payload = json.dumps(
        to_jsonable(cfg), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha1(payload).hexdigest()[:10]


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def append_jsonl(path: Path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n")


def pretty_print_cfg(cfg: RunConfig):
    def _fmt(obj):
        if is_dataclass(obj):
            items = asdict(obj)
            return (
                "{\n"
                + ",\n".join(f"  {k}: {_fmt(v)}" for k, v in items.items())
                + "\n}"
            )
        if isinstance(obj, dict):
            return (
                "{\n" + ",\n".join(f"  {k}: {_fmt(v)}" for k, v in obj.items()) + "\n}"
            )
        if isinstance(obj, (list, tuple)):
            return "[" + ", ".join(_fmt(v) for v in obj) + "]"
        if isinstance(obj, type):
            return f"{obj.__module__}.{obj.__qualname__}"
        return repr(obj)

    print("=" * 60)
    print("Run Configuration")
    print("=" * 60)
    print(_fmt(cfg))
    print("=" * 60)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    lr: float
    weight_decay: float


@dataclass(frozen=True)
class RunConfig:
    seed: int
    data_cfg: Any
    model_cfg: Any
    train: TrainConfig
    tags: dict = field(default_factory=dict)
    data_class: Any = None
    model_class: Any = None


def make_run_dir(cfg: RunConfig, base="runs") -> Path:
    rid = f"{cfg.model_cfg.name}_{time.strftime('%y%m%d_%H%M%S')}"
    d = Path(base) / rid
    (d / "artifacts").mkdir(parents=True, exist_ok=False)
    write_json(d / "config.json", to_jsonable(cfg))
    write_json(
        d / "env.json",
        {
            "torch": torch.__version__,
            "cudnn": torch.backends.cudnn.version(),
            "device_count": torch.cuda.device_count(),
        },
    )
    return d


def set_seeds(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_run(cfg: RunConfig, run_dir: Path):
    set_seeds(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pretty_print_cfg(cfg)

    model = cfg.model_class(cfg.model_cfg)
    model.to(device)
    optimizer = model.make_optimizer(cfg.train)

    metrics_path = run_dir / "metrics.jsonl"

    # ds = cfg.data_class(cfg.data_cfg)
    ds = cfg.data_class._Dataset(cfg.data_cfg)

    n_val = int(round(len(ds) * cfg.data_cfg.val_frac))
    n_train = len(ds) - n_val
    g = torch.Generator().manual_seed(cfg.seed)

    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=g)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data_cfg.batch_size,
        shuffle=True,
        num_workers=cfg.data_cfg.num_workers,
        drop_last=True,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data_cfg.batch_size,
        shuffle=False,
        num_workers=cfg.data_cfg.num_workers,
        drop_last=False,
        pin_memory=True,
    )

    best_val = float("inf")
    test_batch = next(iter(val_loader))

    def _agg_update(agg, d):
        agg["_n"] += 1
        for k, v in d.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                agg[k] += float(v)

    def _agg_mean(agg):
        n = max(1, int(agg.get("_n", 0)))
        return {k: (v / n) for k, v in agg.items() if k != "_n"}

    def _log_epoch(split, means, elapsed_s):
        core = " ".join([f"{k}={means[k]:.6f}" for k in sorted(means.keys())])
        print(f"{split} {core} time={elapsed_s:.1f}s | ", end="")

    try:
        for epoch in range(cfg.train.epochs):

            # -------- verbose --------

            print(f"[epoch {epoch:03d}] ", end="")

            # -------- train --------
            t0 = time.time()
            model.train()
            train_agg = defaultdict(float)
            for data in train_loader:
                data = data.to(device)
                train_dict = model.train_step(data, optimizer)
                append_jsonl(
                    metrics_path, {"epoch": epoch, "split": "train", **train_dict}
                )
                _agg_update(train_agg, train_dict)

            train_means = _agg_mean(train_agg)
            _log_epoch("train", train_means, time.time() - t0)

            # -------- val --------
            t0 = time.time()
            model.eval()
            val_agg = defaultdict(float)
            with torch.no_grad():
                for data in val_loader:
                    data = data.to(device)
                    val_dict = model.eval_step(data)
                    append_jsonl(
                        metrics_path, {"epoch": epoch, "split": "val", **val_dict}
                    )
                    _agg_update(val_agg, val_dict)

            val_means = _agg_mean(val_agg)
            val_loss = float(val_means.get("loss", float("inf")))
            _log_epoch("val", val_means, time.time() - t0)

            # -------- verbose -------

            print()

            # -------- checkpoint --------
            torch.save(
                {"model": model.state_dict(), "epoch": epoch},
                run_dir / "artifacts" / f"epoch_{epoch:04d}.pt",
            )
            if val_loss < best_val:
                best_val = val_loss
                ckpt = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "cfg": to_jsonable(cfg),
                    "epoch": epoch,
                    "best_val": best_val,
                }
                torch.save(ckpt, run_dir / "artifacts" / "best.pt")

            # --------- graph -----------
            # if epoch % 10 == 0 or epoch == cfg.train.epochs - 1:
            #     visualize_existing_predictions(
            #         cfg.model_cfg.name + str(epoch),
            #         model,
            #         test_batch,
            #         run_dir / "artifacts" / "figures",
            #     )

    finally:
        print("\nStopping training... Plotting Graphs...")
        fig_dir = run_dir / "artifacts" / "figures"
        ckpts = sorted((run_dir / "artifacts").glob("epoch_*.pt"))
        save_pred_gif(cfg.model_cfg.name, model, ckpts, test_batch, fig_dir)
        plot_metrics(
            run_dir / "metrics.jsonl", fig_dir / "metrics_loss.png", cfg.model_cfg.name
        )
        print("Figures Created")
        return run_dir


def run(cfg: RunConfig):
    run_dir = make_run_dir(cfg)
    train_one_run(cfg, run_dir)
    return run_dir
