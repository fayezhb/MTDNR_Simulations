"""Uniform entry point for all six formal sweeps and the validation-only pilot."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from benchmark import run_method
from config import MTL_METHODS, TL_METHODS, Settings
from dgp import Environment

SETTINGS = ("homogeneous", "heterogeneous")
ROW_FIELDS = ("mode", "sweep", "setting", "value", "repeat", "method",
              "rmse", "mean_task_mse", "train_seconds", "source_seconds",
              "target_seconds", "joint_seconds", "epochs_json")
TASK_FIELDS = ("mode", "sweep", "setting", "value", "repeat", "method",
               "task", "rmse", "mse", "n_eval")


def _arg_parser(mode: str, sweep: str, values: tuple[int, ...], defaults: Settings) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"{mode} vary {sweep}; defaults are prescribed in config.py and entry scripts")
    p.add_argument("--values", nargs="+", type=int, default=list(values), help="Override sweep grid (smoke runs)")
    p.add_argument("--repeats", type=int, default=defaults.repeats)
    p.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    p.add_argument("--methods", nargs="+", default=list(MTL_METHODS if mode == "MTL" else TL_METHODS))
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--output", type=Path, help="New results directory; defaults to results/<mode>/<sweep>/<timestamp>")
    p.add_argument("--k", type=int, default=defaults.k)
    p.add_argument("--d", type=int, default=defaults.d)
    p.add_argument("--n-source", type=int, default=defaults.n_source)
    p.add_argument("--n-target", type=int, default=defaults.n_target)
    p.add_argument("--master-seed", type=int, default=defaults.master_seed)
    p.add_argument("--shared-width", type=int, default=defaults.shared_width)
    p.add_argument("--head-width", type=int, default=defaults.head_width)
    p.add_argument("--shared-depth", type=int, default=defaults.shared_depth)
    p.add_argument("--head-depth", type=int, default=defaults.head_depth)
    p.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    p.add_argument("--max-epochs", type=int, default=defaults.max_epochs)
    p.add_argument("--hmb-max-epochs", type=int, default=defaults.hmb_max_epochs)
    p.add_argument("--dsnr-epochs", type=int, default=defaults.dsnr_epochs)
    p.add_argument("--eval-split", choices=("test", "val"), default="test",
                   help="val is for pilot exploration only; formal reporting uses test")
    return p


def _summary(results: list[dict], target: Path) -> None:
    groups = {}
    for row in results:
        key = (row["setting"], row["value"], row["method"])
        groups.setdefault(key, []).append(row)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("setting", "value", "method", "repeats",
            "mean_rmse", "se_rmse", "mean_training_seconds", "se_training_seconds"))
        writer.writeheader()
        for (setting, value, method), items in sorted(groups.items()):
            a = np.array([r["rmse"] for r in items], dtype=float)
            times = np.array([r["train_seconds"] for r in items], dtype=float)
            writer.writerow({"setting": setting, "value": value, "method": method,
                "repeats": len(items), "mean_rmse": float(a.mean()),
                "se_rmse": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else "",
                "mean_training_seconds": float(times.mean()),
                "se_training_seconds": float(times.std(ddof=1) / np.sqrt(len(times))) if len(times) > 1 else ""})


def main(mode: str, sweep: str, values: tuple[int, ...], defaults: Settings | None = None,
         argv: list[str] | None = None) -> Path:
    torch.set_num_threads(int(os.environ.get("MTDNR_TORCH_THREADS", "1")))
    defaults = defaults or Settings()
    args = _arg_parser(mode, sweep, values, defaults).parse_args(argv)
    allowed = MTL_METHODS if mode == "MTL" else TL_METHODS
    if not args.methods or len(set(args.methods)) != len(args.methods) or any(m not in allowed for m in args.methods):
        raise ValueError(f"Valid methods for {mode}: {', '.join(allowed)}")
    if not args.values or len(set(args.values)) != len(args.values):
        raise ValueError("Sweep values must be nonempty and distinct")
    if mode == "MTL" and sweep not in ("K", "d", "n_k"):
        raise ValueError("Unknown MTL sweep")
    if mode == "TL" and sweep not in ("K", "d", "n_0"):
        raise ValueError("Unknown TL sweep")
    cfg = replace(defaults, k=args.k, d=args.d, n_source=args.n_source,
                  n_target=args.n_target, repeats=args.repeats, master_seed=args.master_seed,
                  shared_width=args.shared_width, head_width=args.head_width,
                  shared_depth=args.shared_depth, head_depth=args.head_depth,
                  learning_rate=args.learning_rate, max_epochs=args.max_epochs,
                  hmb_max_epochs=args.hmb_max_epochs, dsnr_epochs=args.dsnr_epochs)
    cfg.validate()
    for value in args.values:
        cfg.with_value(sweep, value)
    if args.eval_split == "val" and args.repeats != 1:
        raise ValueError("Pilot validation-only evaluation is designed for exactly one repeat")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    root = Path(__file__).resolve().parent
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.output or (root / "results" / mode / sweep / timestamp)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"mode": mode, "sweep": sweep, "values": args.values, "settings": args.settings,
                "methods": args.methods, "eval_split": args.eval_split, "device": str(device),
                "effective_defaults": cfg.as_dict(), "created_utc": timestamp,
                "python": platform.python_version(), "numpy": np.__version__,
                "torch": torch.__version__, "command": sys.argv,
                "seed_scheme": "SeedSequence(master, purpose, setting, d, repeat, task/method); K omitted from DGP seed"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    all_rows: list[dict] = []
    envs: dict[tuple[str, int], Environment] = {}
    total = len(args.settings) * len(args.values) * args.repeats * len(args.methods)
    count = 0
    started = time.perf_counter()
    next_report = 0.05
    print(f"Starting {mode} vary {sweep}: {total} fits, device={device}; results={out}", flush=True)
    with (out / "replications.csv").open("w", newline="", encoding="utf-8", buffering=1) as fr, \
         (out / "tasks.csv").open("w", newline="", encoding="utf-8", buffering=1) as ft:
        result_writer, task_writer = csv.DictWriter(fr, ROW_FIELDS), csv.DictWriter(ft, TASK_FIELDS)
        result_writer.writeheader()
        task_writer.writeheader()
        for setting in args.settings:
            for value in args.values:
                current = cfg.with_value(sweep, value)
                key = setting, current.d
                if key not in envs:
                    envs[key] = Environment(setting, current.d, current.master_seed, current.noise_std)
                    max_k = max([cfg.k, *args.values]) if sweep == "K" else cfg.k
                    (out / f"environment_{setting}_d{current.d}.json").write_text(
                        json.dumps(envs[key].record(max_k), indent=2), encoding="utf-8")
                env = envs[key]
                for repeat in range(current.repeats):
                    # No K in data seeds: for a given repeat, tasks 1..K are
                    # bitwise identical across different K values.
                    data = {k: env.generate_task(k, current.n_source, repeat)
                            for k in range(1, current.k + 1)}
                    if mode == "TL":
                        data[0] = env.generate_task(0, current.n_target, repeat)
                    for method in args.methods:
                        score, individual = run_method(current, env, data, mode, method,
                                                        repeat, device, args.eval_split)
                        label = {"mode": mode, "sweep": sweep, "setting": setting,
                                 "value": value, "repeat": repeat, "method": method}
                        row = {**label, "rmse": score["mean_task_rmse"],
                               "mean_task_mse": score["mean_task_mse"],
                               "train_seconds": score["train_seconds"],
                               "source_seconds": score["source_seconds"],
                               "target_seconds": score["target_seconds"],
                               "joint_seconds": score["joint_seconds"],
                               "epochs_json": json.dumps(score["epochs"])}
                        result_writer.writerow(row)
                        all_rows.append(row)
                        for each in individual:
                            task_writer.writerow({**label, **each})
                        count += 1
                        fraction = count / total
                        if fraction >= next_report or count == total:
                            elapsed = time.perf_counter() - started
                            eta = elapsed * (total - count) / count
                            print(f"{100 * fraction:.1f}% ({count}/{total}); elapsed={timedelta(seconds=round(elapsed))}; "
                                  f"ETA={timedelta(seconds=round(eta))}; latest={setting}, "
                                  f"{sweep}={value}, rep={repeat}, {method}", flush=True)
                            while next_report <= fraction:
                                next_report += 0.05
    _summary(all_rows, out / "summary.csv")
    print(f"Completed; outputs: {out}", flush=True)
    return out
