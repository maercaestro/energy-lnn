#!/usr/bin/env python3
"""Generate paper figures from a completed final COP retraining result directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/research/energy_analysis/figures"),
    )
    return parser.parse_args()


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_training(result_dir: Path, output_dir: Path) -> None:
    with np.load(result_dir / "history.npz") as history:
        epochs = np.arange(1, len(history["val_phys"]) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
        axes[0].plot(epochs, history["e_pos"], label="Historical")
        axes[0].plot(epochs, history["e_neg"], label="Langevin negative")
        axes[0].plot(epochs, history["e_hazard"], label="COP scenario")
        axes[0].axvline(59, color="0.35", linestyle="--", linewidth=1, label="Selected epoch")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Mean energy")
        axes[0].set_title("(a) Energy trajectories")
        axes[0].legend(frameon=False, fontsize=8)

        axes[1].plot(epochs, history["train_phys"], label="Training prediction MSE")
        axes[1].plot(epochs, history["val_phys"], label="Validation prediction MSE")
        axes[1].plot(epochs, history["train_cop"], label="Training COP loss")
        axes[1].plot(epochs, history["val_cop"], label="Validation COP loss")
        axes[1].axvline(59, color="0.35", linestyle="--", linewidth=1)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].set_title("(b) Prediction and ranking losses")
        axes[1].legend(frameon=False, fontsize=8)

        fig.tight_layout()
        save_figure(fig, output_dir, "fig1_final_cop_training")


def plot_energies(result_dir: Path, output_dir: Path) -> None:
    labels = [
        "Historical",
        "Flame-out",
        "Air leak",
        "Tube rupture",
        "Positive pressure",
        "Fuel trip",
        "Fuel contamination",
    ]
    keys = [
        "real",
        "S1_flame_out",
        "S2_air_leak",
        "S3_tube_rupture",
        "S4_positive_pressure",
        "S5_fuel_trip",
        "S6_fuel_contamination",
    ]

    with np.load(result_dir / "scenario_energies.npz") as energies:
        values = [energies[key] for key in keys]
        fig, ax = plt.subplots(figsize=(10.5, 4.5))
        box = ax.boxplot(values, patch_artist=True, showfliers=False)
        for index, patch in enumerate(box["boxes"]):
            patch.set_facecolor("#4C78A8" if index == 0 else "#E45756")
            patch.set_alpha(0.8)
        ax.axhline(0, color="0.5", linewidth=0.8)
        ax.set_ylabel("Sequence energy")
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_title("Final checkpoint energy by operating group")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        save_figure(fig, output_dir, "fig2_final_cop_energy")


def main() -> None:
    args = parse_args()
    plot_training(args.result_dir, args.output_dir)
    plot_energies(args.result_dir, args.output_dir)


if __name__ == "__main__":
    main()
