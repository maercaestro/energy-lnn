"""Publication figures; every figure is produced from saved result files only."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import SCENARIOS
from .probes import probe_names, severity_label

COLORS = {"H": "#7f7f7f", "A0": "#0072B2", "A1": "#D55E00"}
ARM_LABEL = {"H": "H: historical only", "A0": "A0: synthetic, beta=0", "A1": "A1: synthetic, beta=1"}


def _save(fig, folder: Path, name: str) -> None:
    fig.savefig(folder / f"{name}.png", dpi=190, bbox_inches="tight")
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def _grouped(ax, labels, values, arms):
    """values[arm] -> (n_cases, n_seeds) array; bars are means, dots are seeds."""
    width = 0.8 / max(len(arms), 1)
    xs = np.arange(len(labels))
    for i, arm in enumerate(arms):
        v = values[arm]
        pos = xs - 0.4 + width * (i + 0.5)
        ax.bar(pos, np.nanmean(v, axis=1), width=width * 0.9, color=COLORS[arm], alpha=.55, label=ARM_LABEL[arm])
        for j in range(v.shape[1]):
            ax.scatter(pos, v[:, j], s=9, color=COLORS[arm], zorder=3)
    ax.set_xticks(xs, labels, rotation=60, ha="right")


def make_all(root: Path, runs: dict, summary, comparisons, cfg: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(folder / ".mplcache"))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    arms = [a for a in cfg["arms"] if any(k[0] == a for k in runs)]
    seeds = sorted({s for _, s in runs})
    probes = probe_names(cfg["evaluation"])

    def per_seed(kind, name, metric, arm):
        return [runs[(arm, s)]["metrics"][kind + "s"][name][metric] if (arm, s) in runs else np.nan
                for s in seeds]

    # Figure 1: probe AUROC by arm.
    fig, ax = plt.subplots(figsize=(11, 4.2))
    vals = {a: np.array([per_seed("probe", p, "auroc", a) for p in probes]) for a in arms}
    _grouped(ax, [severity_label(p) for p in probes], vals, arms)
    ax.axhline(.5, color="gray", ls="--", lw=1)
    ax.set(ylabel="AUROC (held-out test windows)", ylim=(0.3, 1.02),
           title="Disturbance-probe detection by arm (bars: seed mean; dots: seeds)")
    ax.legend(ncol=3, fontsize=8, loc="lower right")
    _save(fig, folder, "fig1_probe_auroc_by_arm")

    # Figure 2: scenario AUROC and TPR at the validation-calibrated threshold.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, title in ((axes[0], "auroc", "Scenario AUROC"),
                              (axes[1], "tpr_at_validation_threshold", "Scenario TPR at 1% validation-FPR threshold")):
        vals = {a: np.array([per_seed("scenario", s, metric, a) for s in SCENARIOS]) for a in arms}
        _grouped(ax, [s.split("_", 1)[1].replace("_", " ") for s in SCENARIOS], vals, arms)
        ax.set(title=title, ylim=(0, 1.05))
    axes[0].legend(fontsize=7, loc="lower left")
    _save(fig, folder, "fig2_scenario_detection_by_arm")

    # Figure 3: A1 - A0 AUROC difference with bootstrap intervals.
    c = comparisons[(comparisons.contrast == "A1-A0") & (comparisons.metric == "auroc")]
    if len(c):
        names = [n for n in probes if n in set(c.name)] + [s for s in SCENARIOS if s in set(c.name)]
        c = c.set_index(["kind", "name"])
        fig, ax = plt.subplots(figsize=(7, 8))
        y = np.arange(len(names))
        for yi, n in zip(y, names):
            row = c.xs(n, level="name").iloc[0]
            ax.hlines(yi, row.boot_ci_low, row.boot_ci_high, color="#D55E00", lw=2)
            ax.scatter(row.mean_diff, yi, color="#D55E00", zorder=3, s=18)
        ax.axvline(0, color="gray", ls="--", lw=1)
        ax.set(yticks=y, yticklabels=[severity_label(n) if n in probes else n for n in names],
               xlabel="Seed-mean AUROC difference (A1 - A0); bars: block-bootstrap 95% interval",
               title="Effect of COP ranking (conditional on trained models)")
        ax.invert_yaxis()
        _save(fig, folder, "fig3_a1_minus_a0_auroc")

    # Figure 4: energy distributions on the test set (first available seed).
    seed = seeds[0]
    fig, axes = plt.subplots(1, len(arms), figsize=(4.6 * len(arms), 4.2), sharey=False, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        sc = runs[(arm, seed)]["scores"]
        data = [sc["hist_test"]] + [sc["synth_test"][sc["synth_test_scenario"] == k] for k in range(len(SCENARIOS))]
        ax.boxplot(data, orientation="horizontal", showfliers=False, whis=(5, 95), patch_artist=True,
                   tick_labels=["historical"] + [s.split("_", 1)[0] for s in SCENARIOS],
                   boxprops={"facecolor": COLORS[arm], "alpha": .4})
        ax.set(title=f"{ARM_LABEL[arm]} (seed {seed})", xlabel="Sequence energy")
    _save(fig, folder, "fig4_test_energy_distributions")

    # Figure 5: training curves.
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for arm in arms:
        for s in seeds:
            if (arm, s) not in runs:
                continue
            h = np.load(root / "runs" / arm / f"seed_{s}" / "history.npz")
            kw = dict(color=COLORS[arm], alpha=.8, lw=1, label=ARM_LABEL[arm] if s == seeds[0] else None)
            axes[0].plot(h["val_hist_forecast_mse"], **kw)
            axes[1].plot(h["val_e_hist"], **kw)
            axes[2].plot(h["val_e_synth"], **kw)
    axes[0].set(title="Validation forecast MSE (historical)", yscale="log", xlabel="epoch")
    axes[1].set(title="Validation energy: historical", xlabel="epoch")
    axes[2].set(title="Validation energy: synthetic scenarios", xlabel="epoch")
    axes[0].legend(fontsize=7)
    _save(fig, folder, "fig5_training_curves")
