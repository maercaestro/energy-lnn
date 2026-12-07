"""Single training entry point shared by all ablation arms."""
from __future__ import annotations

import copy
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from . import REPO_ROOT
from .data import Dataset, load_dataset
from .losses import contrastive_divergence, cop_ranking
from .metrics import auroc

from eblnn.src.model import EBLNN_Generative  # noqa: E402
from eblnn.src.sampler import LangevinSampler, ReplayBuffer  # noqa: E402


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return name


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict, input_size: int, target_size: int, device: str) -> EBLNN_Generative:
    m = cfg["model"]
    return EBLNN_Generative(
        input_size=input_size, hidden_size=m["hidden_size"], phys_output_size=target_size,
        ebm_hidden_dims=m["ebm_hidden_dims"], mixed_memory=m["mixed_memory"],
    ).to(device)


def deep_update(base: dict, patch: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in patch.items():
        out[key] = deep_update(out[key], value) if isinstance(value, dict) and key in out else value
    return out


def _even_subset(n: int, k: int | None) -> np.ndarray:
    if k is None or k >= n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, k).astype(int))


def build_train_loader(ds: Dataset, arm: dict, cfg: dict, seed: int, limit: int | None):
    hx, hy = ds.scaled("hist", "train")
    keep = _even_subset(len(hx), limit)
    parts_x, parts_y = [hx[keep]], [hy[keep]]
    parts_h = [np.zeros(len(keep), dtype=np.float32)]
    if arm["use_synthetic"]:
        sx, sy = ds.scaled("synth", "train")
        keep = _even_subset(len(sx), limit)
        parts_x.append(sx[keep])
        parts_y.append(sy[keep])
        parts_h.append(np.ones(len(keep), dtype=np.float32))
    tensors = [torch.from_numpy(np.concatenate(p)) for p in (parts_x, parts_y, parts_h)]
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*tensors), batch_size=cfg["data"]["batch_size"],
                        shuffle=True, generator=generator)
    return loader, generator


@torch.no_grad()
def predict(model, x: np.ndarray, device: str, batch: int = 256):
    """Return (forecast, energy) for scaled windows."""
    model.eval()
    preds, energies = [], []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).to(device)
        phys, e_seq, _ = model(xb)
        preds.append(phys.cpu().numpy())
        energies.append(e_seq.squeeze(-1).mean(1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(energies)


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    status = run("status", "--porcelain", "--", "eblnn", "ablation-cop")
    return {"commit": run("rev-parse", "HEAD"), "dirty_model_or_ablation_code": bool(status)}


class Trainer:
    def __init__(self, cfg: dict, arm_name: str, seed: int, ds: Dataset, out_dir: Path,
                 limit: int | None = None) -> None:
        self.cfg, self.arm_name, self.seed, self.ds, self.out = cfg, arm_name, seed, ds, out_dir
        self.arm = cfg["arms"][arm_name]
        self.device = resolve_device(cfg["training"]["device"])
        seed_everything(seed)
        n_feat = len(ds.manifest["feature_names"])
        self.model = build_model(cfg, n_feat, len(ds.manifest["target_columns"]), self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["training"]["learning_rate"])
        e = cfg["eblnn"]
        self.buffer = ReplayBuffer(e["buffer_capacity"], (cfg["data"]["seq_len"], n_feat), self.device)
        lan = e["langevin"]
        self.sampler = LangevinSampler(self.model.energy, n_steps=lan["n_steps"],
                                       step_size=lan["step_size"], noise_scale=lan["noise_scale"],
                                       clip_x=lan["clip_x"])
        self.loader, self.loader_gen = build_train_loader(ds, self.arm, cfg, seed, limit)
        self.val_hist = ds.scaled("hist", "val")
        self.val_synth = ds.scaled("synth", "val")
        self.history: dict[str, list] = {}
        self.best = float("inf")
        self.best_epoch = 0
        self.stale = 0
        self.epoch = 0

    def _fantasy(self, count: int) -> torch.Tensor:
        x_init, idx = self.buffer.sample(count, buffer_prob=self.cfg["eblnn"]["buffer_prob"])
        x_init = x_init.to(self.device)
        self.model.eval()
        x_neg = self.sampler.sample(x_init)
        self.model.train()
        self.buffer.update(idx, x_neg.cpu())
        return x_neg

    def _train_epoch(self) -> dict:
        e, beta = self.cfg["eblnn"], float(self.arm["beta"])
        pairing, margin = self.cfg["cop"]["pairing"], self.cfg["cop"]["margin"]
        keys = ("loss", "pred", "cd", "cop", "e_pos", "e_neg", "e_cop")
        totals = dict.fromkeys(keys, 0.0)
        counts = dict.fromkeys(keys, 0)
        self.model.train()
        for x, y, h in self.loader:
            x, y, h = x.to(self.device), y.to(self.device), h.to(self.device)
            phys, e_seq, _ = self.model(x)
            energy = e_seq.squeeze(-1).mean(1)
            safe = h < 0.5
            n_safe = int(safe.sum())
            l_pred = F.mse_loss(phys, y)
            if n_safe > 0:
                e_neg = self.model.energy(self._fantasy(n_safe))
                l_cd, cdm = contrastive_divergence(energy[safe], e_neg, e["l2_reg"],
                                                   e["energy_clamp"], e["cd_margin"])
            else:
                l_cd, cdm = energy.new_zeros(()), None
            l_cop = cop_ranking(energy[safe], energy[~safe], margin, pairing)
            loss = l_pred + e["alpha"] * l_cd + beta * l_cop
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["training"]["grad_clip"])
            self.optimizer.step()

            totals["loss"] += loss.item(); counts["loss"] += 1
            totals["pred"] += l_pred.item(); counts["pred"] += 1
            if cdm is not None:
                for k, v in (("cd", l_cd.item()), ("e_pos", cdm["e_pos"]), ("e_neg", cdm["e_neg"])):
                    totals[k] += v; counts[k] += 1
            if (~safe).any():
                totals["cop"] += l_cop.item(); counts["cop"] += 1
                totals["e_cop"] += energy[~safe].mean().item(); counts["e_cop"] += 1
        return {k: (totals[k] / counts[k] if counts[k] else float("nan")) for k in keys}

    def _validate(self) -> dict:
        (hx, hy), (sx, sy) = self.val_hist, self.val_synth
        hp, he = predict(self.model, hx, self.device)
        sp, se = predict(self.model, sx, self.device)
        return {
            "val_hist_forecast_mse": float(np.mean((hp - hy) ** 2)),
            "val_synth_forecast_mse": float(np.mean((sp - sy) ** 2)),
            "val_e_hist": float(he.mean()), "val_e_synth": float(se.mean()),
            "val_synth_auroc": auroc(he, se),
        }

    def _log(self, row: dict) -> None:
        for k, v in row.items():
            self.history.setdefault(k, []).append(v)

    def state(self) -> dict:
        return {
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "buffer": (self.buffer._buffer.cpu(), self.buffer._size, self.buffer._ptr),
            "history": self.history, "best": self.best, "best_epoch": self.best_epoch,
            "stale": self.stale, "epoch": self.epoch,
            "rng": {"torch": torch.get_rng_state(), "loader": self.loader_gen.get_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }

    def load_state(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        buf, size, ptr = state["buffer"]
        self.buffer._buffer = buf.to(self.device)
        self.buffer._size, self.buffer._ptr = size, ptr
        self.history, self.best = state["history"], state["best"]
        self.best_epoch, self.stale, self.epoch = state["best_epoch"], state["stale"], state["epoch"]
        torch.set_rng_state(state["rng"]["torch"])
        self.loader_gen.set_state(state["rng"]["loader"])
        if state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])

    def fit(self, resume: bool = False) -> dict:
        t = self.cfg["training"]
        self.out.mkdir(parents=True, exist_ok=True)
        last, best_path = self.out / "last_state.pt", self.out / "best_model.pth"
        if resume and last.exists():
            self.load_state(torch.load(last, map_location="cpu", weights_only=False))
            print(f"Resumed from epoch {self.epoch}", flush=True)
        start = time.time()
        while self.epoch < t["epochs"] and self.stale < t["patience"]:
            t0 = time.time()
            tr = self._train_epoch()
            va = self._validate()
            self.epoch += 1
            improved = va["val_hist_forecast_mse"] < self.best - t["min_delta"]
            if improved:
                self.best, self.best_epoch, self.stale = va["val_hist_forecast_mse"], self.epoch, 0
                torch.save(self.model.state_dict(), best_path)
            else:
                self.stale += 1
            self._log({**{f"train_{k}": v for k, v in tr.items()}, **va,
                       "epoch_seconds": time.time() - t0})
            print(f"[{self.arm_name} s{self.seed}] ep {self.epoch:3d}{'*' if improved else ' '} "
                  f"pred={tr['pred']:.4f} cd={tr['cd']:+.3f} cop={tr['cop']:.3f} "
                  f"val_mse={va['val_hist_forecast_mse']:.5f} Ehist={va['val_e_hist']:+.2f} "
                  f"Esyn={va['val_e_synth']:+.2f} ({time.time() - t0:.0f}s)", flush=True)
            torch.save(self.state(), last.with_suffix(".tmp"))
            os.replace(last.with_suffix(".tmp"), last)
        np.savez(self.out / "history.npz", **{k: np.asarray(v, dtype=np.float64)
                                               for k, v in self.history.items()})
        return {"epochs_run": self.epoch, "best_epoch": self.best_epoch,
                "best_val_hist_forecast_mse": self.best,
                "stopped_early": self.stale >= t["patience"],
                "train_wall_seconds_this_session": time.time() - start}


def train_run(cfg: dict, arm: str, seed: int, data_dir: Path, out_dir: Path,
              resume: bool = False, limit: int | None = None) -> dict:
    ds = load_dataset(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(cfg, arm, seed, ds, out_dir, limit)
    manifest = {
        "arm": arm, "seed": seed, "arm_config": cfg["arms"][arm],
        "config": cfg, "limit_windows_smoke": limit,
        "dataset_array_sha256": ds.manifest["array_sha256"],
        "dataset_source_sha256": ds.manifest["source_sha256"],
        "n_train_windows": len(trainer.loader.dataset),
        "n_parameters": sum(p.numel() for p in trainer.model.parameters()),
        "initial_weights_sha256": __import__("hashlib").sha256(b"".join(
            p.detach().cpu().numpy().tobytes() for p in trainer.model.parameters())).hexdigest(),
        "device": trainer.device,
        "device_name": torch.cuda.get_device_name(0) if trainer.device == "cuda" else platform.processor(),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "git": git_info(), "status": "running",
    }
    if not (resume and (out_dir / "run_manifest.json").exists()):
        (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    summary = trainer.fit(resume=resume)
    manifest.update(summary, status="trained")
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
