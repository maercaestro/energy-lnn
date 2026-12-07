# COP-ranking ablation (`ablation-cop/`)

Controlled test of whether COP-informed margin-ranking supervision changes EB-LNN energy behaviour.
Self-contained; never writes outside `results/`. Read `ABLATION_AUDIT.md` first.

| Arm | Data | `beta` |
|---|---|---|
| `H`  | historical only | 0 |
| `A0` | historical + synthetic COP (prediction loss only) | 0 |
| `A1` | same as A0 | 1 |

Seeds 42, 123, 456 → 9 runs (6 for A0/A1 required, 3 for H optional).

## Setup (RunPod or any Linux box)

```bash
git clone https://github.com/maercaestro/energy-lnn.git && cd energy-lnn
python -m venv .venv && source .venv/bin/activate
pip install -r ablation-cop/requirements.txt          # torch must match the pod's CUDA
cd ablation-cop
python -m unittest discover -s tests                  # 27 tests, ~5 s
```

Required inputs (relative to repo root): `dataset/cleaned_furnace_data.csv`, `dataset/edge_cases_cop_v3.csv`, and the unchanged `eblnn/src/` model code.
The COP scenario CSV is not in Git. On an approved machine, provision it separately before preparing the dataset.

## Smoke test (minutes, not a result)

```bash
python -m ablation_cop.cli prepare --smoke
for a in H A0 A1; do python -m ablation_cop.cli train --smoke --arm $a --seed 42 \
  && python -m ablation_cop.cli evaluate --smoke --arm $a --seed 42; done
python -m ablation_cop.cli artefacts --smoke && python -m ablation_cop.cli aggregate --smoke
```

## Full runs (execute only after protocol approval)

```bash
cd ablation-cop
python -m ablation_cop.cli prepare                       # dataset manifest, hashes, splits

# Sequential, six required runs
ARMS="A0 A1" JOBS=1 scripts/run_all.sh

# Concurrent on one pod (recommended): all nine runs, 3 at a time
JOBS=3 scripts/run_all.sh

# Or one run at a time (resumable; re-run the same command after an interruption)
scripts/run_one.sh A1 42
```

`scripts/run_all.sh` finishes with `artefacts` and `aggregate`. Use `tmux`/`nohup` on a pod. Set `OMP_NUM_THREADS` so that `JOBS × threads ≤ vCPUs` (default 2 threads per job).

## Outputs (`results/cop-ablation-v1/`)

- `data/` — `dataset_manifest.json` (hashes, counts, scalers, distributions), `window_index.csv`, `windows.npz`
- `runs/<arm>/seed_<s>/` — `best_model.pth`, `history.npz`, `energy_scores.npz`, `metrics.json`, `run_manifest.json`, logs
- `analysis/` — `per_run_metrics_long.csv`, `arm_summary.csv`, `probe_auroc_by_arm.csv`, `paired_comparisons.csv`, `artefacts_and_baseline.json`, `figures/fig1…fig5` (PNG + SVG)

Then complete `ABLATION_REPORT.md` from these files.

## Design notes

- Checkpoint and early stopping use historical-validation forecast MSE in every arm; detection thresholds use the 99th percentile of validation historical energy only.
- Probe noise is seeded by probe name, so every arm/seed sees identical perturbations.
- `cop.pairing: cyclic` in `configs/base.yaml` reproduces the archived Study B pairing; `all_pairs` is the default.
