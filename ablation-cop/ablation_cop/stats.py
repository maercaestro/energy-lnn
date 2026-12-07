"""Aggregation and paired statistical comparison across arms and seeds.

With three training seeds per arm, seed-to-seed variation cannot support a
meaningful significance test (the smallest attainable two-sided exact
sign-flip p-value is 0.25). The block bootstrap below resamples *test windows*
conditional on the trained models; it quantifies test-sampling uncertainty
only, not training-seed uncertainty. Both are therefore reported side by side
and no p-values are computed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SCENARIOS, load_dataset
from .metrics import auroc, percentile_interval, resample, temporal_blocks
from .probes import probe_family, probe_names, severity_label


def load_runs(results_dir: Path, arms: list[str], seeds: list[int]) -> dict:
    runs = {}
    for arm in arms:
        for seed in seeds:
            d = results_dir / "runs" / arm / f"seed_{seed}"
            if (d / "metrics.json").exists():
                runs[(arm, seed)] = {
                    "metrics": json.loads((d / "metrics.json").read_text()),
                    "scores": dict(np.load(d / "energy_scores.npz")),
                }
    return runs


def long_table(runs: dict) -> pd.DataFrame:
    rows = []
    for (arm, seed), run in runs.items():
        m = run["metrics"]

        def add(kind, name, metric, value):
            rows.append(dict(arm=arm, seed=seed, kind=kind, name=name, metric=metric, value=value))

        for key in ("false_positive_rate_historical_test", "best_epoch", "epochs_run", "threshold"):
            add("overall", "run", key, m[key])
        for key, value in m["historical_test"].items():
            add("overall", "historical_test", key, value)
        for name, entry in m["probes"].items():
            for key, value in entry.items():
                if key != "family":
                    add("probe", name, key, value)
        for name, entry in m["scenarios"].items():
            for key, value in entry.items():
                add("scenario", name, key, value)
    return pd.DataFrame(rows)


def arm_summary(table: pd.DataFrame) -> pd.DataFrame:
    g = table.groupby(["arm", "kind", "name", "metric"])["value"]
    out = g.agg(mean="mean", sd=lambda v: v.std(ddof=1) if len(v) > 1 else np.nan,
                n_seeds="count", min="min", max="max").reset_index()
    return out


def paired_comparisons(runs: dict, table: pd.DataFrame, cfg: dict, data_dir: Path,
                       contrasts: list[tuple[str, str]]) -> pd.DataFrame:
    """Per-seed and block-bootstrap contrasts of the form (treatment - reference)."""
    ds = load_dataset(data_dir)
    bs = cfg["evaluation"]["bootstrap"]
    seeds = sorted({s for _, s in runs})
    hist_blocks = {L: temporal_blocks(ds.hist["test"]["run"], L) for L in bs["block_lengths"]}
    scen_ids = ds.synth["test"]["scenario"]
    scen_blocks = {
        (L, k): temporal_blocks(np.zeros((scen_ids == k).sum(), dtype=int), L)
        for L in bs["block_lengths"] for k in range(len(SCENARIOS))
    }
    rows = []
    wide = table[table.kind != "overall"].pivot_table(
        index=["kind", "name", "metric"], columns=["arm", "seed"], values="value")

    for treat, ref in contrasts:
        common = [s for s in seeds if (treat, s) in runs and (ref, s) in runs]
        if not common:
            continue
        # Per-seed differences for every scalar metric.
        for (kind, name, metric), vals in wide.iterrows():
            diffs = np.array([vals[(treat, s)] - vals[(ref, s)] for s in common], dtype=float)
            rows.append(dict(contrast=f"{treat}-{ref}", kind=kind, name=name, metric=metric,
                             n_seeds=len(common), mean_diff=np.nanmean(diffs),
                             sd_diff=np.nanstd(diffs, ddof=1) if len(common) > 1 else np.nan,
                             seeds_with_positive_diff=int((diffs > 0).sum()),
                             boot_ci_low=np.nan, boot_ci_high=np.nan, boot_block=np.nan))

        # Paired temporal block bootstrap of the seed-averaged AUROC difference.
        index = {(r["contrast"], r["kind"], r["name"], r["metric"]): i for i, r in enumerate(rows)}
        L = 30 if 30 in bs["block_lengths"] else bs["block_lengths"][0]
        rng = np.random.default_rng(bs["seed"] + L)
        n_rep = bs["replicates"]
        probe_list = probe_names(cfg["evaluation"])
        boot = {("probe", p): np.empty(n_rep) for p in probe_list}
        boot.update({("scenario", s): np.empty(n_rep) for s in SCENARIOS})
        sc = {k: {s: runs[(k, s)]["scores"] for s in common} for k in (treat, ref)}
        for b in range(n_rep):
            ix = resample(hist_blocks[L], rng)
            for p in probe_list:
                vals = {}
                for k in (treat, ref):
                    vals[k] = np.mean([auroc(sc[k][s]["hist_test"][ix], sc[k][s][f"probe__{p}"][ix])
                                       for s in common])
                boot[("probe", p)][b] = vals[treat] - vals[ref]
            for j, name in enumerate(SCENARIOS):
                pos_idx = np.flatnonzero(scen_ids == j)
                pos_ix = pos_idx[resample(scen_blocks[(L, j)], rng)]
                vals = {}
                for k in (treat, ref):
                    vals[k] = np.mean([auroc(sc[k][s]["hist_test"][ix], sc[k][s]["synth_test"][pos_ix])
                                       for s in common])
                boot[("scenario", name)][b] = vals[treat] - vals[ref]
        for (kind, name), draws in boot.items():
            lo, hi = percentile_interval(draws)
            i = index[(f"{treat}-{ref}", kind, name, "auroc")]
            rows[i].update(boot_ci_low=lo, boot_ci_high=hi, boot_block=L)
    return pd.DataFrame(rows)


def probe_table(summary: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Readable AUROC table: probes as rows (severity order), arms as columns."""
    s = summary[(summary.kind == "probe") & (summary.metric == "auroc")]
    out = s.pivot(index="name", columns="arm", values=["mean", "sd"]).reindex(probe_names(cfg["evaluation"]))
    out.insert(0, "label", [severity_label(n) for n in out.index])
    out.insert(0, "family", [probe_family(n) for n in out.index])
    return out
