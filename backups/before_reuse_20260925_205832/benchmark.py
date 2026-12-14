"""Fit each benchmark without test-label access; return one row per evaluation task."""
from __future__ import annotations

import gc
import time
from typing import Mapping

import numpy as np
import torch

from config import Settings
from dgp import Environment, TaskData, keyed_seed
from dsnr_adapter import fit_dsnr, predict_dsnr
from hmb_adapter import fit_hmb, predict_hmb
from models.nets import MTDNRNet, SingleNet, TrueRepNet
from training import fit, predict, seed_all


def _timed(device: torch.device, function):
    if device.type == "cuda":
        torch.cuda.synchronize()
    before = time.perf_counter()
    value = function()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return value, time.perf_counter() - before


def _pooled(data: Mapping[int, TaskData], split: str) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.concatenate([getattr(data[k], split)[j] for k in sorted(data)], axis=0)
                 for j in range(2))


def _latent(data: TaskData, env: Environment, split: str):
    x, y = getattr(data, split)
    return env.phi(x), y


def _model_seed(cfg: Settings, mode: str, setting: str, repeat: int, method: str, task: int = 0) -> int:
    # Independent of K so shared tasks and initialization have stable identities.
    method_code = {
        "MTDNR": 1, "STL": 2, "POOL": 3, "DSNR": 4, "MTL-HMB": 5,
        "True-Rep-NN": 6, "Target-Only": 7, "SRC-POOL-FT": 8, "ALL-POOL-FT": 9,
    }[method]
    return keyed_seed(cfg.master_seed, 31, 1 if mode == "MTL" else 2,
                      1 if setting == "homogeneous" else 2, cfg.d, repeat, method_code, task)


def run_method(cfg: Settings, env: Environment, data: Mapping[int, TaskData],
               mode: str, method: str, repeat: int, device: torch.device,
               eval_split: str = "test") -> tuple[dict, list[dict]]:
    if eval_split not in {"val", "test"} or mode not in {"MTL", "TL"}:
        raise ValueError("Invalid evaluation split or mode")
    source = {k: data[k] for k in range(1, cfg.k + 1)}
    selected = list(source) if mode == "MTL" else [0]
    seed = _model_seed(cfg, mode, env.setting, repeat, method)
    stage = {"source_seconds": 0.0, "target_seconds": 0.0, "joint_seconds": 0.0}
    epochs: dict[str, int] = {}

    if method == "MTDNR":
        def pretrain():
            seed_all(seed)
            network = MTDNRNet(cfg, cfg.k)
            return fit(network, {k - 1: source[k].train for k in source},
                       {k - 1: source[k].val for k in source},
                       cfg, device, seed, taskwise=True)
        (source_model, _, epochs["source"]), stage["source_seconds"] = _timed(device, pretrain)
        if mode == "MTL":
            def pred(k, x):
                return predict(source_model, x, device, task=k - 1)
        else:
            def target_fit():
                seed_all(_model_seed(cfg, mode, env.setting, repeat, method, task=777))
                target_model = SingleNet(cfg)
                target_model.representation.load_state_dict(source_model.representation.state_dict())
                model, _, best = fit(target_model, {0: data[0].train}, {0: data[0].val},
                                     cfg, device, seed + 1001,
                                     trainable=lambda name, param: not name.startswith("representation."))
                return model, best
            (target_model, epochs["target"]), stage["target_seconds"] = _timed(device, target_fit)
            def pred(k, x):
                return predict(target_model, x, device)

    elif method in {"STL", "Target-Only"}:
        independent = {}
        for k in selected:
            kseed = _model_seed(cfg, mode, env.setting, repeat, method, task=k)
            def one_task():
                seed_all(kseed)
                return fit(SingleNet(cfg), {0: data[k].train}, {0: data[k].val}, cfg, device, kseed)
            (independent[k], _, epochs[str(k)]), elapsed = _timed(device, one_task)
            stage["source_seconds" if mode == "MTL" else "target_seconds"] += elapsed
        def pred(k, x):
            return predict(independent[k], x, device)

    elif method == "POOL":
        if mode != "MTL":
            raise ValueError("POOL belongs to MTL; TL uses pooled fine-tuning baselines")
        def pool_fit():
            seed_all(seed)
            return fit(SingleNet(cfg), {0: _pooled(source, "train")},
                       {0: _pooled(source, "val")}, cfg, device, seed)
        (pool_model, _, epochs["joint"]), stage["joint_seconds"] = _timed(device, pool_fit)
        def pred(k, x):
            return predict(pool_model, x, device)

    elif method in {"SRC-POOL-FT", "ALL-POOL-FT"}:
        if mode != "TL":
            raise ValueError("Pooled transfer baselines belong to TL")
        pretraining = source if method == "SRC-POOL-FT" else data
        def pool_fit():
            seed_all(seed)
            return fit(SingleNet(cfg), {0: _pooled(pretraining, "train")},
                       {0: _pooled(pretraining, "val")}, cfg, device, seed)
        (pool_model, _, epochs["pretrain"]), stage["source_seconds" if method == "SRC-POOL-FT" else "joint_seconds"] = _timed(device, pool_fit)
        def finetune():
            seed_all(_model_seed(cfg, mode, env.setting, repeat, method, task=777))
            fresh = SingleNet(cfg)
            if method == "SRC-POOL-FT":
                fresh.representation.load_state_dict(pool_model.representation.state_dict())
            else:
                fresh.load_state_dict(pool_model.state_dict())
            model, _, best = fit(
                fresh, {0: data[0].train}, {0: data[0].val}, cfg, device, seed + 1001,
                trainable=(lambda name, param: not name.startswith("representation."))
                if method == "SRC-POOL-FT" else None,
            )
            return model, best
        (target_model, epochs["target"]), stage["target_seconds"] = _timed(device, finetune)
        def pred(k, x):
            return predict(target_model, x, device)

    elif method == "DSNR":
        def dsnr_fit():
            return fit_dsnr([source[k].train for k in source], cfg, device, seed)
        nets, stage["source_seconds"] = _timed(device, dsnr_fit)
        epochs["source"] = cfg.dsnr_epochs
        def pred(k, x):
            # For target prediction only the target TRAIN covariates enter the index.
            return predict_dsnr(nets, data[k].train[0], x, device)

    elif method == "MTL-HMB":
        included = source if mode == "MTL" else data
        def hmb_fit():
            return fit_hmb(included, cfg, device, seed)
        (hmb_model, indexes, _, epochs["joint"]), stage["joint_seconds"] = _timed(device, hmb_fit)
        def pred(k, x):
            return predict_hmb(hmb_model, indexes[k], x, device)

    elif method == "True-Rep-NN":
        independent = {}
        for k in selected:
            kseed = _model_seed(cfg, mode, env.setting, repeat, method, task=k)
            def oracle_fit():
                seed_all(kseed)
                return fit(TrueRepNet(cfg), {0: _latent(data[k], env, "train")},
                           {0: _latent(data[k], env, "val")}, cfg, device, kseed)
            (independent[k], _, epochs[str(k)]), elapsed = _timed(device, oracle_fit)
            stage["source_seconds" if mode == "MTL" else "target_seconds"] += elapsed
        def pred(k, x):
            return predict(independent[k], env.phi(x), device)

    else:
        raise ValueError(f"Unknown method: {method}")

    # The test split is accessed for the first time here, after training.
    rows = []
    for k in selected:
        x, y = getattr(data[k], eval_split)
        prediction = pred(k, x)
        rows.append({"task": k, "rmse": float(np.sqrt(np.mean((prediction - y) ** 2))),
                     "mse": float(np.mean((prediction - y) ** 2)), "n_eval": len(y)})
    result = {**stage,
              "train_seconds": sum(stage.values()),
              "mean_task_rmse": float(np.mean([r["rmse"] for r in rows])),
              "mean_task_mse": float(np.mean([r["mse"] for r in rows])),
              "epochs": epochs}
    del pred
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result, rows
