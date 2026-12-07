"""Unified, leakage-controlled data pipeline for the COP ablation.

Historical data follow the corrected ``forecast-real-v1`` protocol of Study A:
chronological 80/10/10 split of source rows *before* windowing, windows never
cross a partition boundary or a gap in the integer sample ID, and scalers are
fitted on historical training windows only. Synthetic COP scenarios are split
chronologically *within each scenario* with the same fractions and windowed
inside each partition, so no window or generated trajectory segment spans two
partitions.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SENSOR_COLUMNS = {
    "fuel_flow": "FGFlow",
    "draft_pressure": "DraftP",
    "current_temp": "OutletT",
    "inflow_temp": "InletT",
    "inflow_rate": "InletFlow",
    "current_o2": "ExcessO2",
    "damper_position": "OP_Damper",
    "fuel_pressure": "FGPressure",
    "bridgewall_temp": "Bridgewall",
}
FEATURE_NAMES = list(SENSOR_COLUMNS)
SENSOR_ORDER = list(SENSOR_COLUMNS.values())
TARGET_COLUMNS = ["OutletT", "ExcessO2"]
SPLITS = ("train", "val", "test")
SCENARIOS = [
    "S1_flame_out", "S2_air_leak", "S3_tube_rupture",
    "S4_positive_pressure", "S5_fuel_trip", "S6_fuel_contamination",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


def split_bounds(n: int, val_size: float, test_size: float) -> dict[str, tuple[int, int]]:
    """Chronological row boundaries; identical arithmetic to Study A."""
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError("val_size and test_size must be positive and sum to less than 1.")
    train_end = int(n * (1 - val_size - test_size))
    val_end = int(n * (1 - test_size))
    return {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, n)}


def window_starts(ids: np.ndarray, seq_len: int, horizon: int, stride: int):
    """Window start offsets inside contiguous ID runs, plus the run index of each."""
    breaks = np.flatnonzero(np.diff(ids) != 1) + 1
    edges = np.r_[0, breaks, len(ids)]
    starts, runs = [], []
    for run, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        chosen = list(range(left, right - seq_len - horizon + 1, stride))
        starts.extend(chosen)
        runs.extend([run] * len(chosen))
    return np.asarray(starts, dtype=np.int64), np.asarray(runs, dtype=np.int64)


def make_windows(x, y, starts, seq_len, horizon):
    rows = starts[:, None] + np.arange(seq_len)
    return x[rows], y[rows + horizon], rows


@dataclass
class Dataset:
    """Raw (physical-unit) arrays, scalers, and provenance for one data build."""

    hist: dict          # split -> {"x", "y", "run", "first_id", "last_id"}
    synth: dict         # split -> {"x", "y", "scenario", "run", "first_row"}
    input_scaler: StandardScaler
    target_scaler: StandardScaler
    manifest: dict

    def scaled(self, kind: str, split: str):
        src = (self.hist if kind == "hist" else self.synth)[split]
        n, t, f = src["x"].shape
        x = self.input_scaler.transform(src["x"].reshape(-1, f)).reshape(n, t, f)
        y = self.target_scaler.transform(
            src["y"].reshape(-1, src["y"].shape[-1])).reshape(src["y"].shape)
        return x.astype(np.float32), y.astype(np.float32)


def build_dataset(cfg: dict, repo_root: Path) -> Dataset:
    d = cfg["data"]
    seq_len, horizon, stride = d["seq_len"], d["horizon"], d["stride"]
    val_size, test_size = d["val_size"], d["test_size"]
    real_path = (repo_root / d["real_csv"]).resolve()
    edge_path = (repo_root / d["edge_csv"]).resolve()

    frame = pd.read_csv(real_path)
    required = ["Date", *SENSOR_ORDER]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Historical CSV is missing columns: {sorted(missing)}")
    if not np.isfinite(frame[required].to_numpy(dtype=np.float64)).all():
        raise ValueError("Historical CSV contains nonfinite values.")
    ids = frame["Date"].to_numpy()
    if not np.equal(ids, np.floor(ids)).all() or np.any(np.diff(ids) <= 0):
        raise ValueError("Date must be strictly increasing unique integer sample IDs.")
    x_all = frame[SENSOR_ORDER].to_numpy(dtype=np.float64)
    y_all = frame[TARGET_COLUMNS].to_numpy(dtype=np.float64)

    hist, hist_ranges = {}, {}
    for split, (lo, hi) in split_bounds(len(frame), val_size, test_size).items():
        sub_ids = ids[lo:hi]
        starts, runs = window_starts(sub_ids, seq_len, horizon, stride)
        if len(starts) == 0:
            raise ValueError(f"No contiguous historical windows in split {split!r}.")
        x, y, rows = make_windows(x_all[lo:hi], y_all[lo:hi], starts, seq_len, horizon)
        hist[split] = {
            "x": x, "y": y, "run": runs,
            "first_id": sub_ids[rows[:, 0]].astype(np.int64),
            "last_id": sub_ids[rows[:, -1] + horizon].astype(np.int64),
        }
        hist_ranges[split] = {
            "source_rows": hi - lo, "first_id": int(sub_ids[0]), "last_id": int(sub_ids[-1]),
            "windows": int(len(starts)),
        }

    edge = pd.read_csv(edge_path)
    missing = set([*SENSOR_ORDER, "scenario"]) - set(edge.columns)
    if missing:
        raise ValueError(f"Synthetic CSV is missing columns: {sorted(missing)}")
    if not np.isfinite(edge[SENSOR_ORDER].to_numpy(dtype=np.float64)).all():
        raise ValueError("Synthetic CSV contains nonfinite values.")
    present = list(dict.fromkeys(edge["scenario"]))
    if sorted(present) != sorted(SCENARIOS):
        raise ValueError(f"Unexpected scenario families: {present}")

    synth = {s: {"x": [], "y": [], "scenario": [], "run": [], "first_row": []} for s in SPLITS}
    synth_ranges = {s: {} for s in SPLITS}
    for k, name in enumerate(SCENARIOS):
        rows_idx = np.flatnonzero(edge["scenario"].to_numpy() == name)
        if not np.array_equal(rows_idx, np.arange(rows_idx[0], rows_idx[0] + len(rows_idx))):
            raise ValueError(f"Scenario {name} rows are not one contiguous block.")
        block = edge.iloc[rows_idx]
        bx = block[SENSOR_ORDER].to_numpy(dtype=np.float64)
        by = block[TARGET_COLUMNS].to_numpy(dtype=np.float64)
        for split, (lo, hi) in split_bounds(len(block), val_size, test_size).items():
            local_ids = np.arange(hi - lo)
            starts, runs = window_starts(local_ids, seq_len, horizon, stride)
            x, y, _ = make_windows(bx[lo:hi], by[lo:hi], starts, seq_len, horizon)
            out = synth[split]
            out["x"].append(x)
            out["y"].append(y)
            out["scenario"].append(np.full(len(starts), k, dtype=np.int64))
            out["run"].append(runs)
            out["first_row"].append(rows_idx[0] + lo + starts)
            synth_ranges[split][name] = {"rows": hi - lo, "windows": int(len(starts)),
                                         "first_row": int(rows_idx[0] + lo)}
    synth = {s: {k: np.concatenate(v) for k, v in parts.items()} for s, parts in synth.items()}

    train_x = hist["train"]["x"].reshape(-1, len(SENSOR_ORDER))
    train_y = hist["train"]["y"].reshape(-1, len(TARGET_COLUMNS))
    input_scaler = StandardScaler().fit(train_x)
    target_scaler = StandardScaler().fit(train_y)

    manifest = {
        "protocol": "cop-ablation-v1",
        "source_sha256": {real_path.name: sha256_file(real_path), edge_path.name: sha256_file(edge_path)},
        "config": d,
        "feature_names": FEATURE_NAMES,
        "sensor_columns": SENSOR_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "scaler_fit": "historical training windows only; applied unchanged to every arm and split",
        "historical_split": hist_ranges,
        "synthetic_split": synth_ranges,
        "n_windows": {
            "historical": {s: int(len(hist[s]["x"])) for s in SPLITS},
            "synthetic": {s: int(len(synth[s]["x"])) for s in SPLITS},
        },
        "input_scaler": {"mean": input_scaler.mean_.tolist(), "scale": input_scaler.scale_.tolist()},
        "target_scaler": {"mean": target_scaler.mean_.tolist(), "scale": target_scaler.scale_.tolist()},
        "distribution_scaled": {},
    }
    ds = Dataset(hist, synth, input_scaler, target_scaler, manifest)
    for kind in ("hist", "synth"):
        for split in SPLITS:
            x, _ = ds.scaled(kind, split)
            flat = x.reshape(-1, x.shape[-1])
            manifest["distribution_scaled"][f"{kind}_{split}"] = {
                "mean": flat.mean(0).round(4).tolist(), "std": flat.std(0).round(4).tolist(),
                "min": flat.min(0).round(4).tolist(), "max": flat.max(0).round(4).tolist(),
            }
    manifest["array_sha256"] = {
        f"{kind}_{split}": array_digest(src[split]["x"], src[split]["y"])
        for kind, src in (("hist", hist), ("synth", synth)) for split in SPLITS
    }
    return ds


def save_dataset(ds: Dataset, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for kind, src in (("hist", ds.hist), ("synth", ds.synth)):
        for split in SPLITS:
            for key, value in src[split].items():
                arrays[f"{kind}_{split}_{key}"] = value
    np.savez_compressed(out_dir / "windows.npz", **arrays)
    (out_dir / "dataset_manifest.json").write_text(json.dumps(ds.manifest, indent=2))
    rows = []
    for split in SPLITS:
        h, s = ds.hist[split], ds.synth[split]
        rows += [dict(source="historical", split=split, scenario="", window=i, run=int(h["run"][i]),
                      first_id=int(h["first_id"][i]), last_target_id=int(h["last_id"][i]))
                 for i in range(len(h["x"]))]
        rows += [dict(source="synthetic", split=split, scenario=SCENARIOS[int(s["scenario"][i])],
                      window=i, run=int(s["run"][i]), first_id=int(s["first_row"][i]),
                      last_target_id=int(s["first_row"][i]) + ds.manifest["config"]["seq_len"])
                 for i in range(len(s["x"]))]
    pd.DataFrame(rows).to_csv(out_dir / "window_index.csv", index=False)


def load_dataset(data_dir: Path) -> Dataset:
    manifest = json.loads((data_dir / "dataset_manifest.json").read_text())
    z = np.load(data_dir / "windows.npz")
    hist = {s: {} for s in SPLITS}
    synth = {s: {} for s in SPLITS}
    for key in z.files:
        kind, split, name = key.split("_", 2)
        (hist if kind == "hist" else synth)[split][name] = z[key]
    ins, tgs = StandardScaler(), StandardScaler()
    for sc, key in ((ins, "input_scaler"), (tgs, "target_scaler")):
        sc.mean_ = np.asarray(manifest[key]["mean"])
        sc.scale_ = np.asarray(manifest[key]["scale"])
        sc.var_ = sc.scale_ ** 2
        sc.n_features_in_ = len(sc.mean_)
    ds = Dataset(hist, synth, ins, tgs, manifest)
    for kind, src in (("hist", hist), ("synth", synth)):
        for split in SPLITS:
            got = array_digest(src[split]["x"], src[split]["y"])
            if got != manifest["array_sha256"][f"{kind}_{split}"]:
                raise ValueError(f"Dataset integrity check failed for {kind}_{split}.")
    return ds
