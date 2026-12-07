"""The fourteen disturbance probes of Study A, applied in standardised space.

Randomness is drawn from a generator keyed only by ``probe_seed`` and the probe
name, so every arm and every training seed sees exactly the same perturbation
realisation (the archived Study A used the global torch RNG instead).
"""
from __future__ import annotations

import zlib

import numpy as np


def probe_names(cfg_eval: dict) -> list[str]:
    names = [f"noise_sigma_{s:g}" for s in cfg_eval["noise_sigmas"]]
    names += [f"bias_{s:g}sd" for s in cfg_eval["bias_shifts"]]
    for feature in cfg_eval["drift_features"]:
        names += [f"drift_{feature}_{r:g}" for r in cfg_eval["drift_rates"]]
    return names


def probe_family(name: str) -> str:
    if name.startswith("noise"):
        return "gaussian_noise"
    if name.startswith("bias"):
        return "positive_bias"
    return "temperature_drift" if "current_temp" in name else "oxygen_drift"


def severity_label(name: str, seq_len: int = 30) -> str:
    if name.startswith("noise"):
        return f"noise {name.split('_')[-1]} SD"
    if name.startswith("bias"):
        return f"bias +{name[len('bias_'):-2]} SD"
    rate = float(name.rsplit("_", 1)[-1])
    return f"{'temp' if 'current_temp' in name else 'O2'} drift end +{rate * seq_len:g} SD"


def apply_probe(x: np.ndarray, name: str, cfg_eval: dict, feature_names: list[str]) -> np.ndarray:
    """Return a perturbed copy of scaled windows ``x`` with shape (N, T, F)."""
    out = x.copy()
    if name.startswith("noise_sigma_"):
        sigma = float(name.rsplit("_", 1)[-1])
        rng = np.random.default_rng([cfg_eval["probe_seed"], zlib.crc32(name.encode())])
        out += rng.standard_normal(out.shape).astype(out.dtype) * sigma
    elif name.startswith("bias_"):
        out += float(name[len("bias_"):-2])
    elif name.startswith("drift_"):
        rest = name[len("drift_"):]
        feature, rate = rest.rsplit("_", 1)
        idx = feature_names.index(feature)
        ramp = np.linspace(0, float(rate) * out.shape[1], out.shape[1], dtype=out.dtype)
        out[:, :, idx] += ramp[None, :]
    else:
        raise ValueError(f"Unknown probe {name!r}.")
    return out
