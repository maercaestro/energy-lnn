"""Frozen held-out evaluation of one trained run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .data import SCENARIOS, SPLITS, load_dataset
from .metrics import auroc, average_precision
from .probes import apply_probe, probe_family, probe_names
from .train import build_model, predict, resolve_device


def rmse_physical(pred_scaled: np.ndarray, target_raw: np.ndarray, target_scaler) -> list[float]:
    pred = pred_scaled * target_scaler.scale_ + target_scaler.mean_
    return np.sqrt(np.mean((pred - target_raw) ** 2, axis=(0, 1))).tolist()


def persistence_rmse(x_raw: np.ndarray, y_raw: np.ndarray, feature_cols: list[int]) -> list[float]:
    """Reference: forecast y(t+h) with the current sensor value at t (not a trained model)."""
    return np.sqrt(np.mean((x_raw[..., feature_cols] - y_raw) ** 2, axis=(0, 1))).tolist()


def evaluate_run(cfg: dict, run_dir: Path, data_dir: Path) -> dict:
    ev = cfg["evaluation"]
    ds = load_dataset(data_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    device = resolve_device(cfg["training"]["device"])
    feature_names = ds.manifest["feature_names"]
    model = build_model(cfg, len(feature_names), len(ds.manifest["target_columns"]), device)
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device))
    model.eval()
    bs = ev["inference_batch_size"]

    xs = {k: {s: ds.scaled(k, s) for s in ("val", "test")} for k in ("hist", "synth")}
    pred, energy = {}, {}
    for k in ("hist", "synth"):
        for s in ("val", "test"):
            pred[(k, s)], energy[(k, s)] = predict(model, xs[k][s][0], device, bs)

    clean = energy[("hist", "test")]
    threshold = float(np.quantile(energy[("hist", "val")], 1.0 - ev["calibration_fpr"]))
    scores = {"hist_val": energy[("hist", "val")], "hist_test": clean,
              "synth_val": energy[("synth", "val")], "synth_test": energy[("synth", "test")],
              "synth_test_scenario": ds.synth["test"]["scenario"]}

    probes = {}
    for name in probe_names(ev):
        perturbed = apply_probe(xs["hist"]["test"][0], name, ev, feature_names)
        _, e = predict(model, perturbed, device, bs)
        scores[f"probe__{name}"] = e
        probes[name] = {
            "family": probe_family(name),
            "auroc": auroc(clean, e), "average_precision": average_precision(clean, e),
            "mean_clean_energy": float(clean.mean()), "mean_probe_energy": float(e.mean()),
            "mean_paired_energy_change": float((e - clean).mean()),
            "fraction_higher_than_clean": float((e > clean).mean()),
            "tpr_at_validation_threshold": float((e > threshold).mean()),
        }

    tscale = ds.target_scaler
    scen_pred, scen_energy = pred[("synth", "test")], energy[("synth", "test")]
    scen_raw_y = ds.synth["test"]["y"]
    scen_ids = ds.synth["test"]["scenario"]
    scenarios = {}
    for k, name in enumerate(SCENARIOS):
        sel = scen_ids == k
        e = scen_energy[sel]
        scenarios[name] = {
            "n_windows": int(sel.sum()),
            "auroc": auroc(clean, e), "average_precision": average_precision(clean, e),
            "prevalence": float(sel.sum() / (sel.sum() + len(clean))),
            "mean_energy": float(e.mean()), "sd_energy": float(e.std(ddof=1)),
            "mean_energy_difference_vs_historical": float(e.mean() - clean.mean()),
            "tpr_at_validation_threshold": float((e > threshold).mean()),
            "forecast_rmse_outlet_temp_c": rmse_physical(scen_pred[sel], scen_raw_y[sel], tscale)[0],
            "forecast_rmse_excess_o2_pct": rmse_physical(scen_pred[sel], scen_raw_y[sel], tscale)[1],
        }

    rmse = rmse_physical(pred[("hist", "test")], ds.hist["test"]["y"], tscale)
    metrics = {
        "arm": manifest["arm"], "seed": manifest["seed"],
        "best_epoch": manifest.get("best_epoch"), "epochs_run": manifest.get("epochs_run"),
        "energy_direction": "higher energy = more abnormal",
        "threshold_calibration": f"{1 - ev['calibration_fpr']:.2f} quantile of validation historical energy",
        "threshold": threshold,
        "false_positive_rate_historical_test": float((clean > threshold).mean()),
        "historical_test": {
            "n_windows": int(len(clean)), "mean_energy": float(clean.mean()),
            "sd_energy": float(clean.std(ddof=1)),
            "forecast_rmse_outlet_temp_c": rmse[0], "forecast_rmse_excess_o2_pct": rmse[1],
            "forecast_horizon_recorded_steps": cfg["data"]["horizon"],
        },
        "probes": probes, "scenarios": scenarios,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(run_dir / "energy_scores.npz", **scores)
    return metrics
