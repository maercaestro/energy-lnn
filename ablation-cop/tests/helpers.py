from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from ablation_cop.data import SCENARIOS, SENSOR_ORDER  # noqa: E402


def tiny_config(tmp: Path, n_hist: int = 900, n_per_scn: int = 400) -> dict:
    """Write miniature CSVs (one gap in the historical sample IDs) and a matching config."""
    rng = np.random.default_rng(0)
    ids = np.arange(1, n_hist + 1)
    ids[n_hist // 2:] += 7  # gap that no window may cross
    hist = pd.DataFrame(rng.normal(size=(n_hist, len(SENSOR_ORDER))).cumsum(0) * 0.05 + 10.0,
                        columns=SENSOR_ORDER)
    hist.insert(0, "Date", ids)
    hist.to_csv(tmp / "hist.csv", index=False)
    frames = []
    for k, name in enumerate(SCENARIOS):
        f = pd.DataFrame(rng.normal(size=(n_per_scn, len(SENSOR_ORDER))) + 30.0 + 5 * k, columns=SENSOR_ORDER)
        f["scenario"] = name
        frames.append(f)
    pd.concat(frames, ignore_index=True).to_csv(tmp / "edge.csv", index=False)
    return {
        "data": {"real_csv": str(tmp / "hist.csv"), "edge_csv": str(tmp / "edge.csv"), "seq_len": 10,
                 "horizon": 1, "stride": 10, "val_size": 0.1, "test_size": 0.1, "batch_size": 16},
        "model": {"hidden_size": 8, "ebm_hidden_dims": [8], "mixed_memory": True},
        "training": {"epochs": 1, "learning_rate": 1e-3, "patience": 5, "min_delta": 1e-4,
                     "grad_clip": 1.0, "device": "cpu"},
        "eblnn": {"alpha": 1.0, "l2_reg": 0.1, "cd_margin": 0.0, "energy_clamp": 20.0,
                  "buffer_capacity": 64, "buffer_prob": 0.75,
                  "langevin": {"n_steps": 2, "step_size": 0.01, "noise_scale": 0.005, "clip_x": 3.0}},
        "cop": {"margin": 1.0, "pairing": "all_pairs"},
        "arms": {"H": {"use_synthetic": False, "beta": 0.0},
                 "A0": {"use_synthetic": True, "beta": 0.0},
                 "A1": {"use_synthetic": True, "beta": 1.0}},
    }
