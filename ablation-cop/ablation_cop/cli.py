"""Command-line entry point.

    python -m ablation_cop.cli prepare   [--results-dir DIR]
    python -m ablation_cop.cli train     --arm A1 --seed 42 [--resume] [--smoke]
    python -m ablation_cop.cli evaluate  --arm A1 --seed 42
    python -m ablation_cop.cli artefacts
    python -m ablation_cop.cli aggregate

Run from the ``ablation-cop`` directory. Nothing outside ``--results-dir`` is written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from . import REPO_ROOT
from .baseline import (COP_LIMITS, COP_LIMITS_WITH_LOW_O2, any_rule_alarm, artefact_report,
                       evaluate_rules)
from .data import build_dataset, load_dataset, save_dataset
from .evaluate import evaluate_run, persistence_rmse
from .probes import apply_probe, probe_names
from .train import deep_update, train_run

PKG_ROOT = Path(__file__).resolve().parents[1]
SMOKE_PATCH = {"training": {"epochs": 2, "patience": 2},
               "eblnn": {"langevin": {"n_steps": 3}, "buffer_capacity": 512},
               "evaluation": {"bootstrap": {"replicates": 20}}}
SMOKE_LIMIT = 192


def load_config(path: str | None) -> dict:
    return yaml.safe_load(Path(path or PKG_ROOT / "configs/base.yaml").read_text())


def paths(args, cfg):
    root = Path(args.results_dir or PKG_ROOT / "results" / ("smoke" if getattr(args, "smoke", False)
                                                            else cfg["experiment"]))
    return root, root / "data", root / "analysis"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["prepare", "train", "evaluate", "artefacts", "aggregate"])
    parser.add_argument("--config")
    parser.add_argument("--results-dir")
    parser.add_argument("--arm")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny, fast configuration for pipeline checks; results are not scientific")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.smoke:
        cfg = deep_update(cfg, SMOKE_PATCH)
    root, data_dir, analysis = paths(args, cfg)

    if args.command == "prepare":
        ds = build_dataset(cfg, REPO_ROOT)
        save_dataset(ds, data_dir)
        print(json.dumps(ds.manifest["n_windows"], indent=2))
        print(f"Wrote dataset manifest to {data_dir}")
        return

    if args.command in ("train", "evaluate"):
        if args.arm not in cfg["arms"] or args.seed is None:
            parser.error(f"--arm must be one of {list(cfg['arms'])} and --seed is required")
        run_dir = root / "runs" / args.arm / f"seed_{args.seed}"
        if args.command == "train":
            if (run_dir / "metrics.json").exists() and not args.resume:
                parser.error(f"{run_dir} already holds a finished run; refusing to overwrite")
            train_run(cfg, args.arm, args.seed, data_dir, run_dir, resume=args.resume,
                      limit=SMOKE_LIMIT if args.smoke else None)
        else:
            evaluate_run(cfg, run_dir, data_dir)
        return

    analysis.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(data_dir)

    if args.command == "artefacts":
        report = {
            "artefact_checks": artefact_report(ds.hist, ds.synth),
            "rule_baseline": evaluate_rules(ds.hist["test"]["x"], ds.synth["test"]["x"],
                                            ds.synth["test"]["scenario"]),
        }
        sensors = list(ds.manifest["sensor_columns"].values())
        report["persistence_reference_rmse_historical_test"] = persistence_rmse(
            ds.hist["test"]["x"], ds.hist["test"]["y"],
            [sensors.index(c) for c in ds.manifest["target_columns"]])
        x_test, _ = ds.scaled("hist", "test")
        shape = x_test.shape
        report["rule_baseline_on_disturbance_probes"] = {}
        for name in probe_names(cfg["evaluation"]):
            perturbed = apply_probe(x_test, name, cfg["evaluation"], ds.manifest["feature_names"])
            physical = ds.input_scaler.inverse_transform(perturbed.reshape(-1, shape[-1])).reshape(shape)
            report["rule_baseline_on_disturbance_probes"][name] = {
                rule_set: float(any_rule_alarm(physical, rules).mean())
                for rule_set, rules in (("cop_limits", COP_LIMITS), ("cop_limits_with_low_o2", COP_LIMITS_WITH_LOW_O2))}
        (analysis / "artefacts_and_baseline.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({k: report["artefact_checks"][k] for k in
                          ("logistic_all_features_auroc", "logistic_dynamics_only_auroc", "best_single_feature")}, indent=2))
        return

    if args.command == "aggregate":
        from . import figures, stats
        arms = list(cfg["arms"])
        runs = stats.load_runs(root, arms, cfg["seeds"])
        if not runs:
            raise SystemExit(f"No evaluated runs under {root / 'runs'}")
        table = stats.long_table(runs)
        summary = stats.arm_summary(table)
        contrasts = [("A1", "A0"), ("A0", "H")]
        comparisons = stats.paired_comparisons(runs, table, cfg, data_dir, contrasts)
        table.to_csv(analysis / "per_run_metrics_long.csv", index=False)
        summary.to_csv(analysis / "arm_summary.csv", index=False)
        comparisons.to_csv(analysis / "paired_comparisons.csv", index=False)
        stats.probe_table(summary, cfg).to_csv(analysis / "probe_auroc_by_arm.csv")
        figures.make_all(root, runs, summary, comparisons, cfg, analysis / "figures")
        print(f"Wrote tables and figures to {analysis}")


if __name__ == "__main__":
    main()
