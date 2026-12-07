"""Retrospective analysis of saved energy scores; never loads or executes models.

Run from any directory with the repository's venv Python. Reads tar members in
memory without extracting them. Outputs only to --output. See PAPER_PLAN.md.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "docs/research/energy_analysis/.mplcache"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "docs/research/energy_analysis/.mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [42, 123, 456]
FAMILIES = {
    "gaussian_noise": "Gaussian noise (all sensors)",
    "extrapolation_shift": "Positive bias (all sensors)",
    "drift_current_temp": "Temperature drift",
    "drift_current_o2": "Oxygen drift",
}
COLORS = ["#0072B2", "#D55E00", "#009E73"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def auc(clean, perturbed):
    """Probability perturbed energy exceeds clean energy, with half credit for ties."""
    ordered = np.sort(clean)
    less = np.searchsorted(ordered, perturbed, side="left")
    less_equal = np.searchsorted(ordered, perturbed, side="right")
    return float(np.mean((less + less_equal) / (2.0 * len(clean))))


def load_archive(path):
    runs, scores, scalers, histories, member_hashes = {}, {}, {}, {}, {}
    with tarfile.open(path) as tar:
        names = tar.getnames()

        def read(suffix):
            matches = [n for n in names if n.endswith(suffix)]
            require(len(matches) == 1, f"Expected unique archive member: {suffix}")
            data = tar.extractfile(matches[0]).read()
            member_hashes[matches[0]] = sha(data)
            return data

        for seed in SEEDS:
            prefix = f"/seed_{seed}/"
            runs[seed] = json.loads(read(prefix + "results.json"))
            for filename, dest in [("energy_scores.npz", scores), ("scalers.npz", scalers),
                                   ("history.npz", histories)]:
                with np.load(io.BytesIO(read(prefix + filename)), allow_pickle=False) as z:
                    dest[seed] = {k: z[k].copy() for k in z.files}
            read(prefix + "models/best_model.pth")  # fingerprint bytes, no deserialization
        manifest = json.loads(read("/run_manifest.json"))
    return runs, scores, scalers, histories, member_hashes, manifest


def reconstruct_windows(source, run, archived_scaler):
    frame = pd.read_csv(source)
    cfg = run["config"]["data"]
    metadata = run["protocol_metadata"]
    dates = frame.Date.to_numpy()
    require(np.isfinite(dates).all() and (np.diff(dates) > 0).all(), "Invalid sample IDs")
    require(np.equal(dates, dates.astype(np.int64)).all(), "Noninteger sample IDs")
    n = len(frame)
    cut1 = int(n * (1 - cfg["val_size"] - cfg["test_size"]))
    cut2 = int(n * (1 - cfg["test_size"]))
    columns = list(metadata["sensor_columns"].values())
    windows, splits = {}, {}
    for split, lo, hi in [("train", 0, cut1), ("val", cut1, cut2), ("test", cut2, n)]:
        part = dates[lo:hi]
        edges = np.r_[0, np.flatnonzero(np.diff(part) != 1) + 1, len(part)]
        starts, groups = [], []
        for group, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            ss = list(range(left, right - cfg["seq_len"] - cfg["horizon"] + 1, cfg["stride"]))
            starts.extend(ss)
            groups.extend([group] * len(ss))
        rows = np.asarray(starts)[:, None] + np.arange(cfg["seq_len"])
        windows[split] = (rows + lo, np.asarray(groups))
        splits[split] = dict(first_date=int(part[0]), last_date=int(part[-1]),
                             source_rows=len(part), sequences=len(starts))
        require(splits[split] == metadata["split_ranges"][split], f"Split mismatch: {split}")
    train_rows = windows["train"][0].ravel()
    x = frame[columns].to_numpy()[train_rows]
    y = frame[metadata["target_columns"]].to_numpy()[train_rows + cfg["horizon"]]
    for prefix, values in [("input", x), ("target", y)]:
        fitted = StandardScaler().fit(values)
        for name, expected in [("mean", fitted.mean_), ("scale", fitted.scale_)]:
            np.testing.assert_allclose(archived_scaler[f"{prefix}_{name}"], expected, rtol=1e-10, atol=1e-10)
    rows, groups = windows["test"]
    ids = pd.DataFrame({"window": np.arange(len(rows)), "source_block": groups,
                        "input_first_id": dates[rows[:, 0]].astype(int),
                        "input_last_id": dates[rows[:, -1]].astype(int),
                        "target_last_id": dates[rows[:, -1] + cfg["horizon"]].astype(int)})
    return ids, splits


def temporal_blocks(ids, length):
    blocks = []
    for _, group in ids.groupby("source_block", sort=False):
        indices = group.index.to_numpy()
        blocks.extend(indices[i:i + length] for i in range(0, len(indices), length))
    require(np.array_equal(np.concatenate(blocks), np.arange(len(ids))), "Invalid block partition")
    return blocks


def bootstrap(scores, cases, ids, replicates, lengths, rng_seed):
    output, block_info = {}, {}
    for length in lengths:
        rng = np.random.default_rng(rng_seed + length)
        blocks = temporal_blocks(ids, length)
        block_info[str(length)] = {"n_blocks": len(blocks), "min_size": min(map(len, blocks)),
                                  "max_size": max(map(len, blocks))}
        values = np.empty((replicates, len(cases)))
        for b in range(replicates):
            ix = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
            for c, case in enumerate(cases):
                values[b, c] = np.mean([auc(scores[s]["clean"][ix], scores[s][case][ix]) for s in SEEDS])
        output[length] = values
        print(f"Completed paired block bootstrap: length={length}, replicates={replicates}", flush=True)
    return output, block_info


def savefig(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=190, bbox_inches="tight")
    fig.savefig(folder / (name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def short_label(case, info):
    family, severity = info["family"], info["severity"]
    if family == "gaussian_noise":
        return f"Noise {severity:g} SD"
    if family == "extrapolation_shift":
        return f"Bias +{severity:g} SD"
    return f"{'Temp' if family.endswith('temp') else 'O₂'} drift: end +{30 * severity:g} SD"


def figures(folder, scores, cases, info, per_seed, aggregates, ids, boots):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    labels = [short_label(c, info[c]) for c in cases]
    matrix = per_seed.pivot(index="case", columns="seed", values="auroc").loc[cases, SEEDS].to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 7))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="cividis", aspect="auto")
    for i in range(len(cases)):
        for j in range(3):
            ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center",
                    color="white" if matrix[i,j] < .5 else "black")
    ax.set(xticks=range(3), xticklabels=[f"Seed {s}" for s in SEEDS],
           yticks=range(len(cases)), yticklabels=labels,
           title="Detection varies by disturbance and training seed\nAUROC; chance = 0.5; higher energy = abnormal")
    fig.colorbar(im, ax=ax, label="AUROC", shrink=.8)
    savefig(fig, folder, "fig1_detection_by_seed")

    fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        arrays = [scores[seed]["clean"]] + [scores[seed][c] for c in cases]
        ax.boxplot(arrays, orientation="horizontal", tick_labels=["Clean"] + labels,
                   showfliers=False, whis=(5, 95), patch_artist=True,
                   boxprops={"facecolor": "#c9dfef"}, medianprops={"color": "#D55E00"})
        ax.set(title=f"Seed {seed}", xlabel="Sequence energy (arbitrary units)")
        ax.axvline(np.median(arrays[0]), ls="--", color="#555555", lw=1)
    axes[0].invert_yaxis()
    fig.suptitle("Energy distributions: median, interquartile range and 5–95% whiskers", y=1.01)
    fig.tight_layout()
    savefig(fig, folder, "fig2_energy_distributions")

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for col, family in enumerate(FAMILIES):
        selected = [c for c in cases if info[c]["family"] == family]
        xx = np.array([info[c]["severity"] for c in selected])
        if family.startswith("drift"):
            xx *= 30
        for color, seed in zip(COLORS, SEEDS):
            sub = per_seed[per_seed.seed == seed].set_index("case").loc[selected]
            axes[0,col].plot(xx, sub.mean_delta, "o-", color=color, label=f"Seed {seed}")
            axes[1,col].plot(xx, sub.auroc, "o-", color=color)
        axes[0,col].set(title=FAMILIES[family])
        axes[0,col].axhline(0, color="gray", lw=1, ls="--")
        axes[1,col].axhline(.5, color="gray", lw=1, ls="--")
        axes[1,col].set(ylim=(.3, 1.03), xlabel="Endpoint drift (training SD)" if family.startswith("drift")
                        else "Noise SD / training SD" if family == "gaussian_noise" else "Bias / training SD")
    axes[0,0].set_ylabel("Mean paired energy change")
    axes[1,0].set_ylabel("AUROC")
    axes[0,0].legend(fontsize=9)
    fig.suptitle("Energy and detection responses across disturbance severity")
    fig.tight_layout()
    savefig(fig, folder, "fig3_severity_response")

    selected = ["drift_current_temp_0.05", "drift_current_o2_0.05", "drift_current_o2_0.1"]
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for ax, case in zip(axes, selected):
        for color, seed in zip(COLORS, SEEDS):
            delta = scores[seed][case] - scores[seed]["clean"]
            for gi, (_, group) in enumerate(ids.groupby("source_block", sort=False)):
                ix = group.index.to_numpy()
                ax.plot(ids.input_first_id.to_numpy()[ix], delta[ix], color=color, lw=.7, alpha=.8,
                        label=f"Seed {seed}" if gi == 0 else None)
        ax.axhline(0, color="black", lw=.8, ls="--")
        ax.set(title=short_label(case, info[case]), ylabel="Paired energy change")
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("First recorded sample ID in window (gaps preserved)")
    fig.suptitle("Weak drift responses include local decreases in energy", y=1.01)
    fig.tight_layout()
    savefig(fig, folder, "fig4_drift_by_time")

    fig, ax = plt.subplots(figsize=(10, 8))
    means = aggregates.set_index("case").loc[cases].auroc_mean.to_numpy()
    yy = np.arange(len(cases))
    for offset, color, length in zip([-.2, 0, .2], COLORS, [10, 30, 60]):
        low, high = np.quantile(boots[length], [.025, .975], axis=0)
        # Percentile intervals need not contain the point estimate; draw independently.
        ax.hlines(yy + offset, low, high, color=color, lw=2)
        ax.scatter(means, yy + offset, color=color, s=16, label=f"{length}-window blocks")
    ax.axvline(.5, color="gray", ls="--", label="Chance")
    ax.set(yticks=yy, yticklabels=labels, xlabel="Mean AUROC across three existing seeds",
           title="Approximate paired temporal-block 95% intervals\nConditional on saved models and corruption realizations")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=4, fontsize=9)
    fig.tight_layout()
    savefig(fig, folder, "fig5_temporal_uncertainty")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    oxygen_cases = ["clean", "drift_current_o2_0.05", "drift_current_o2_0.1", "drift_current_o2_0.2"]
    for ax, seed in zip(axes, SEEDS):
        for color, case in zip(["#222222", *COLORS], oxygen_cases):
            values = np.sort(scores[seed][case])
            ax.plot(values, np.arange(1, len(values)+1) / len(values), color=color,
                    label="Clean" if case == "clean" else f"End +{30 * info[case]['severity']:g} SD")
        ax.set(title=f"Seed {seed}", xlabel="Sequence energy (arbitrary units)")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Empirical cumulative probability")
    fig.suptitle("Oxygen drift: overlapping score distributions at the two lower severities")
    fig.tight_layout()
    savefig(fig, folder, "fig6_oxygen_distribution_overlap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "energy-validation-v1.tar.gz")
    parser.add_argument("--source", type=Path, default=ROOT / "dataset/cleaned_furnace_data.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/research/energy_analysis")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261107)
    args = parser.parse_args()
    require(args.bootstrap_replicates >= 100, "At least 100 bootstrap replicates required")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    runs, scores, scalers, histories, hashes, manifest = load_archive(args.archive)
    first = runs[42]
    info = first["energy_validation"]["cases"]
    cases = list(info)
    source_hash = sha(args.source.read_bytes())
    verified = []
    for seed in SEEDS:
        run = runs[seed]
        require(run["seed"] == seed and run["model"] == "eblnn", "Wrong model/seed")
        require(not run["smoke_test"] and run["evaluation_split"] == "test", "Not full test results")
        require(run["config"] == first["config"], "Configs differ across seeds")
        require(run["protocol_metadata"] == first["protocol_metadata"], "Protocols differ")
        require(run["protocol_metadata"]["source_sha256"] == source_hash, "Source hash mismatch")
        require(set(scores[seed]) == {"clean", *cases}, "Unexpected score keys")
        for name, array in scores[seed].items():
            require(array.shape == (run["data_summary"]["test_sequences"],), f"Wrong shape: {name}")
            require(np.isfinite(array).all(), f"Nonfinite scores: {name}")
        for name in scalers[42]:
            np.testing.assert_array_equal(scalers[42][name], scalers[seed][name])
    ids, split_ranges = reconstruct_windows(args.source, first, scalers[42])
    require(len(ids) == len(scores[42]["clean"]), "Window count mismatch")
    ids.to_csv(out / "test_window_ids.csv", index=False)
    rows, family_rows, forecast_rows, overall_rows, scale_rows = [], [], [], [], []
    for seed in SEEDS:
        clean = scores[seed]["clean"]
        labels = np.r_[np.zeros(len(clean)), np.ones(len(clean))]
        for case in cases:
            perturbed = scores[seed][case]
            value = auc(clean, perturbed)
            ap = average_precision_score(labels, np.r_[clean, perturbed])
            np.testing.assert_allclose(value, roc_auc_score(labels, np.r_[clean, perturbed]), atol=1e-12)
            stored = runs[seed]["energy_validation"]["cases"][case]
            np.testing.assert_allclose([value, ap, perturbed.mean()],
                                      [stored["auroc"], stored["average_precision"], stored["mean_energy"]],
                                      rtol=1e-6, atol=1e-7)
            delta = perturbed.astype(float) - clean.astype(float)
            rows.append(dict(seed=seed, case=case, family=info[case]["family"],
                             severity=info[case]["severity"], auroc=value, average_precision=ap,
                             mean_energy=float(perturbed.mean()), mean_delta=float(delta.mean()),
                             median_delta=float(np.median(delta)),
                             fraction_positive_delta=float(np.mean(delta > 0)),
                             paired_delta_q05=float(np.quantile(delta, .05)),
                             paired_delta_q95=float(np.quantile(delta, .95))))
        seed_rows = [r for r in rows if r["seed"] == seed]
        for family in FAMILIES:
            selected = [c for c in cases if info[c]["family"] == family]
            energies = np.stack([scores[seed][c] for c in selected])
            family_rows.append(dict(seed=seed, family=family,
                mean_case_auroc=float(np.mean([r["auroc"] for r in seed_rows if r["family"] == family])),
                mean_case_ap=float(np.mean([r["average_precision"] for r in seed_rows if r["family"] == family])),
                severity_mean_energy_spearman=float(spearmanr(
                    [info[c]["severity"] for c in selected], energies.mean(axis=1)).statistic),
                fraction_windows_nondecreasing=float(np.mean(np.all(np.diff(energies, axis=0) >= 0, axis=0)))))
        pooled_clean = np.tile(clean, len(cases))
        pooled_perturbed = np.concatenate([scores[seed][c] for c in cases])
        pooled_labels = np.r_[np.zeros(len(pooled_clean)), np.ones(len(pooled_perturbed))]
        pooled_auc = auc(pooled_clean, pooled_perturbed)
        pooled_ap = float(average_precision_score(pooled_labels, np.r_[pooled_clean, pooled_perturbed]))
        stored = runs[seed]["energy_validation"]["overall"]
        np.testing.assert_allclose([pooled_auc, pooled_ap], [stored["auroc"], stored["average_precision"]], atol=1e-12)
        overall_rows.append(dict(seed=seed, pooled_auroc=pooled_auc, pooled_ap=pooled_ap,
            equal_family_auroc=float(np.mean([r["mean_case_auroc"] for r in family_rows if r["seed"] == seed]))))
        forecast_rows.append(dict(seed=seed, **runs[seed]["test_metrics"], **runs[seed]["training"]))
        best_index = runs[seed]["training"]["best_epoch"] - 1
        lam = runs[seed]["config"]["eblnn"]["l2_reg"]
        scale_rows.append(dict(seed=seed, best_epoch=best_index + 1, l2_reg=lam,
            ideal_separated_positive=-1/(2*lam), ideal_separated_negative=1/(2*lam),
            epoch_mean_e_pos=float(histories[seed]["e_pos"][best_index]),
            epoch_mean_e_neg=float(histories[seed]["e_neg"][best_index]),
            epoch_mean_cd_gap=float(histories[seed]["cd_gap"][best_index]),
            clean_test_energy_mean=float(clean.mean()), clean_test_energy_sd=float(clean.std(ddof=1))))
    verified += ["All 42 per-case AUROC/AP values match saved JSON and scikit-learn",
                 "All three pooled AUROC/AP summaries match saved JSON",
                 "Finite score arrays and identical configs/protocols/scalers across seeds",
                 "Source SHA-256 matches; all split ranges and 1548 ordered test windows reconstructed",
                 "Archived input/target scalers match reconstructed training-window scalers"]
    # Independent tie and direction checks for optimized AUROC used in bootstrap.
    for c, p in [(np.array([1, 1, 2]), np.array([1, 2, 2])),
                 (np.zeros(4), np.ones(4)), (np.ones(4), np.zeros(4))]:
        np.testing.assert_allclose(auc(c, p), roc_auc_score(np.r_[np.zeros(len(c)), np.ones(len(p))], np.r_[c, p]))
    per_seed = pd.DataFrame(rows)
    family_table = pd.DataFrame(family_rows)
    overall = pd.DataFrame(overall_rows)
    forecast = pd.DataFrame(forecast_rows)
    aggregate = per_seed.groupby("case", sort=False).agg(
        family=("family", "first"), severity=("severity", "first"),
        auroc_mean=("auroc", "mean"), auroc_seed_sd=("auroc", "std"),
        ap_mean=("average_precision", "mean"), ap_seed_sd=("average_precision", "std"),
        mean_delta=("mean_delta", "mean"), mean_positive_fraction=("fraction_positive_delta", "mean")).reset_index()
    print("Archive audit and all stored metric checks passed.", flush=True)
    boots, block_info = bootstrap(scores, cases, ids, args.bootstrap_replicates, [10, 30, 60], args.bootstrap_seed)
    bootstrap_rows = []
    family_indices = [[i for i, c in enumerate(cases) if info[c]["family"] == f] for f in FAMILIES]
    macro_intervals = {}
    for length, values in boots.items():
        for i, case in enumerate(cases):
            lo, hi = np.quantile(values[:,i], [.025, .975])
            bootstrap_rows.append(dict(block_length=length, case=case, low95=lo, high95=hi))
            if length == 30:
                aggregate.loc[aggregate.case == case, "block30_low95"] = lo
                aggregate.loc[aggregate.case == case, "block30_high95"] = hi
        macro = np.mean([values[:, ix].mean(axis=1) for ix in family_indices], axis=0)
        macro_intervals[str(length)] = dict(equal_family_low95=float(np.quantile(macro,.025)),
                                            equal_family_high95=float(np.quantile(macro,.975)))
    units = {"fuel_flow": "Nm3/hour (repository documentation)", "draft_pressure": "mmH2O (repository documentation)",
             "current_temp": "degC", "inflow_temp": "degC", "inflow_rate": "kbbl/day (repository documentation)",
             "current_o2": "O2 percentage points", "damper_position": "percentage points",
             "fuel_pressure": "native pressure unit; confirm with author", "bridgewall_temp": "degC"}
    magnitudes = []
    features = first["protocol_metadata"]["feature_names"]
    for case in cases:
        f, level = info[case]["family"], info[case]["severity"]
        names = [f.removeprefix("drift_")] if f.startswith("drift_") else features
        multiplier = 30 * level if f.startswith("drift_") else level
        for name in names:
            scale = float(scalers[42]["input_scale"][features.index(name)])
            magnitudes.append(dict(case=case, feature=name, unit=units[name], training_sd=scale,
                magnitude_native=multiplier * scale,
                interpretation="endpoint ramp bias" if f.startswith("drift_") else
                    "noise standard deviation" if f == "gaussian_noise" else "constant additive bias"))
    for name, table in [("per_seed_metrics", per_seed), ("case_summary", aggregate),
                        ("family_metrics", family_table), ("overall_metrics", overall),
                        ("forecast_context", forecast), ("bootstrap_intervals", pd.DataFrame(bootstrap_rows)),
                        ("training_energy_scale", pd.DataFrame(scale_rows)),
                        ("physical_magnitudes", pd.DataFrame(magnitudes))]:
        table.to_csv(out / f"{name}.csv", index=False)
    latex = aggregate[["case", "auroc_mean", "auroc_seed_sd", "ap_mean", "block30_low95", "block30_high95"]].copy()
    latex["case"] = [short_label(c, info[c]).replace("O₂", "$O_2$") for c in cases]
    (out / "case_table.tex").write_text(latex.to_latex(index=False, float_format="%.4f", escape=False,
        caption="Retrospective detection: seed means/SD and conditional 95 percent temporal-block AUROC intervals. AP uses balanced labels.",
        label="tab:energy_characterization"))
    figures(out / "figures", scores, cases, info, per_seed, aggregate, ids, boots)
    provenance = dict(archive=str(args.archive.relative_to(ROOT)) if args.archive.is_relative_to(ROOT) else str(args.archive),
        archive_sha256=sha(args.archive.read_bytes()), source_sha256=source_hash, archive_manifest=manifest,
        member_sha256=hashes, current_analysis_git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        analysis_script_sha256=sha(Path(__file__).read_bytes()),
        original_training_commit="Not recorded in archived manifest; current code is not proof of historical source identity",
        versions={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "matplotlib", "scipy", "scikit-learn"]},
        verified_checks=verified, split_ranges=split_ranges,
        pairing_basis="Reconstructed current loader order, matching source hash/splits/counts/scalers; no original window IDs stored",
        bootstrap=dict(replicates=args.bootstrap_replicates, rng_seed=args.bootstrap_seed, blocks=block_info,
                       method="Nonoverlapping gap-aware block resampling, shared indices across seeds/cases; conditional percentile intervals",
                       variable_replicate_sample_size="Short final blocks are retained; each replicate samples the original number of blocks"))
    summary = dict(overall={k: dict(mean=float(overall[k].mean()), seed_sd=float(overall[k].std(ddof=1)))
                           for k in ["pooled_auroc", "pooled_ap", "equal_family_auroc"]},
                   macro_bootstrap=macro_intervals, training_energy_scale=scale_rows,
                   case_metrics=aggregate.to_dict(orient="records"), family_metrics=family_rows,
                   forecast={k: dict(mean=float(forecast[k].mean()), seed_sd=float(forecast[k].std(ddof=1)))
                             for k in ["rmse_temp", "rmse_o2", "mae_temp", "mae_o2"]})
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["overall"], indent=2), flush=True)
    print(f"Saved verified analysis to {out}", flush=True)


if __name__ == "__main__":
    main()
