# ABLATION_AUDIT.md — repository audit for the COP-ranking ablation

Scope: read-only audit of the existing code, data and archives, plus the design decisions that follow from it.
No existing dataset, checkpoint, script or result was modified. All new files live in `ablation-cop/`.
Audit date: 2026-12-07. Repository commit at audit time: `934a9ee` (working tree has uncommitted manuscript/data additions).

## 1. Where things are

| Component | Location | Notes |
|---|---|---|
| CfC backbone, prediction head, energy head | `eblnn/src/model.py` (`EBLNN_Generative`) | `ncps.torch.CfC`; energy = MLP head per time step, **mean over the window**; 179,459 parameters with 9 inputs |
| Contrastive loss | `eblnn/src/losses.py` (`ContrastiveDivergenceLoss`) | `E+ − E− + l2_reg·(E+² + E−²)`, energies clamped to ±20 |
| Langevin sampler, replay buffer | `eblnn/src/sampler.py` | 20 steps, step 0.01, noise 0.005, clip ±3 (standardised space), buffer 10,000, buffer-init prob 0.75 |
| COP ranking loss | `eblnn/src/train.py` lines 178–215 (Study B only) | Not present in `eblnn-benchmark` |
| Study A trainer / data | `eblnn-benchmark/src/trainers.py`, `src/data_forecast.py` | Chronological `forecast-real-v1`; **rejects synthetic data** |
| Study A analysis | `scripts/research/analyze_energy_archive.py` | Reads saved energies; defines the 14 probes' statistics |
| Probe definitions | `eblnn-benchmark/src/evaluate.py` (`run_energy_evaluation`) | Noise / bias / ramp drift in standardised space |
| Study B data | `dataset/real_furnace_eblnn.csv`, `dataset/edge_cases_cop_v3_eblnn.csv` | 5 *derived* features, same-row snapshot |
| Raw synthetic data | `dataset/edge_cases_cop_v3.csv`, `_meta.json` | 9 raw sensors; 6 × 25,000 rows |
| Archives | `energy-validation-v1.tar.gz` (Study A), `final-cop-retrain-cuda-v1.tar.gz` (Study B) | Checkpoints, scalers, energies, histories |
| Configs | `eblnn-benchmark/config/energy_validation_config.yaml`, `eblnn/config/final_cop_retrain_config.yaml` | |

## 2. Formulation versus implementation

| Item | Manuscript | Source | Resolution here |
|---|---|---|---|
| `L = L_pred + α·[E(E+) − E(E−) + λ·E(E+²+E−²)]` | α=1, λ=0.1 | Same; **λ is the `l2_reg` argument** | Config key `eblnn.l2_reg: 0.1`. (The CSV column `lambda` in the edge-case data is an unrelated air-ratio factor.) |
| COP hinge `max(0, m + E(hist) − E(COP))` | Plain pairwise hinge | Each COP window is paired with **one cycled** historical window of the batch (`train.py` 202–204) | Default `cop.pairing: all_pairs` (matches the written objective); `cyclic` reproduces the archived behaviour |
| "margin = 1" | COP margin | `cop_margin`; the contrastive `margin` stays 0 | `cop.margin: 1.0`, `eblnn.cd_margin: 0.0` |
| CD positives / negatives in Study B | Not stated | With `cop_weight > 0`, positives are *historical only* and the negative count equals the historical count; with `cop_weight = 0` all windows (including synthetic) become positives and the negative count equals the batch size | **A0 as specified here excludes synthetic windows from CD in both arms** so that only `beta` differs (see §5) |
| Checkpoint selection | Not stated | Study B selected on `val_physics + cop_checkpoint_weight · val_cop` — a metric that exists only when COP is on | All arms select on historical-validation forecast MSE alone |
| Study B scenario results | "Full archived dataset" | Scenario energies include training, validation and test windows | Evaluated here on held-out scenario windows only |

## 3. Protocol discrepancies between Study A and Study B (why a new pipeline was needed)

- **Study A**: 9 raw sensors, chronological 80/10/10 split before windowing, gaps respected, horizon-1 forecasting; no synthetic data.
- **Study B**: 5 *derived* features (`fuel_flow`, `air_fuel_ratio`, …), `next_*` targets in the same row (the run's own `trial.json` states: "Legacy same-row snapshot protocol with random sequence splitting"), `test_size 0.2`, random window split (adjacent windows can fall in different partitions).
- Consequently no existing script can train A0 and A1 on the same chronological partitions. `ablation_cop/data.py` builds one pipeline that reproduces Study A's historical counts exactly (12,412 / 1,566 / 1,548 windows; asserted by a test) and adds the synthetic scenarios.
- "Prediction RMSE" versus "forecast RMSE": Study B's reported RMSEs are same-row snapshot predictions and are **not comparable** to Study A forecasting RMSE. All RMSEs here are horizon-1 forecasts in physical units, labelled `forecast_rmse_*`, with a persistence reference stored in `analysis/artefacts_and_baseline.json`.

## 4. Data integrity findings (computed on the real data; `results/cop-ablation-v1/analysis/`)

Historical data: 470,676 rows, integer `Date` sample IDs with **540 gaps** (not wall-clock time). Historical operation is not independently certified safe; it is treated as "unlabelled normal-ish", never as a safety label.

Synthetic data (`edge_cases_cop_v3.csv`, 150,000 rows, 6 scenarios × 25,000, each one contiguous block):

1. **The synthetic scenarios are trivially separable from historical data without any safety semantics.**
   - A logistic regression on window statistics reaches AUROC **1.000** (held-out test windows); using only within-window std and lag-1 autocorrelation (no level information) also reaches **1.000**; 19 single features have AUROC ≥ 0.99, the best being `std_OutletT` (1.000).
   - The cause is temporal structure: historical `OutletT` has lag-1 autocorrelation ≈ **0.69**; every synthetic scenario has ≈ **−0.03 to −0.04** (rows are i.i.d. in this channel). `ExcessO2` is autocorrelated in some scenarios (0.59–0.61 in S1/S3/S4) and not in S2/S6.
   - 100% of test windows in all six scenarios lie outside the historical training range in at least one channel.
2. **Magnitude.** Scaled with historical training statistics, scenario means sit up to 40 SD from historical operation (S3 `OutletT` +40.3 SD, S1 `OutletT` −22.1 SD, S5 `ExcessO2` +22.0 SD); scaled synthetic values span −28 to +44 SD versus ±4 SD historically.
3. **Consequence for the prediction loss.** Because the scaler is fitted on historical training data only (a requirement), synthetic targets are far outside the training scale. In the smoke runs the A0/A1 training forecast MSE is ≈ 90–110 (standardised units) against ≈ 0.3–0.9 for H. This is dominated by synthetic windows and may degrade historical forecasting in A0/A1 relative to H. This is reported as a result, not tuned away.
4. Splits are chronological **within each scenario** (80/10/10 rows) and windowed inside each partition, so no window or trajectory segment crosses a partition boundary. Scenario windows per partition: 3,996 / 498 / 498 (666 / 83 / 83 per scenario).
5. Scenario S6 (fuel contamination) is defined through an effective-LHV ratio that is not observable from the nine sensors.

## 5. Experimental arms

| Arm | Training data | `beta` | CD positives | Notes |
|---|---|---|---|---|
| H | historical only | 0 | all (historical) | Reproduces the Study A training set; separates the effect of adding synthetic data from the effect of `beta` |
| **A0** | historical + synthetic | **0** | **historical only** | Synthetic windows enter the prediction loss only |
| **A1** | historical + synthetic | **1** | historical only | Identical to A0 plus the COP hinge |

A0 and A1 are verified (by unit tests) to share: dataset arrays, partitions, scalers, initial weights per seed, mini-batch order per seed, optimiser, Langevin settings, replay buffer, number of negatives per batch, checkpoint rule. A1 with `beta` forced to 0 reproduces A0's weights exactly.
Seeds 42, 123 and 456; 3 seeds × {A0, A1} = the six required runs, plus 3 H runs (optional).

## 6. Provenance issues and missing items

- The COP document is controlled and withheld; thresholds come from `cop_safety_pilot_config.yaml` and the generator metadata, not from the source document.
- Archived run manifests record paths on a remote machine (`/energy-lnn/...`); the local archives are the authoritative copies (hashes in `docs/research/energy_analysis/provenance.json`).
- Study B's training device is recorded only as `cuda`; the GPU model is not recorded. Its wall time (8.92 h for 79 epochs) is ~3.4× slower per window than Study A (1.7 h for 51 epochs), so absolute speed cannot be transferred between machines.
- `.env`/Weights & Biases are required by the older scripts; the new code does not use them.
- `/Users/.../miniconda3` PyTorch is broken locally (`libtorch_cpu.dylib` missing); the repository `venv/` works (torch 2.12.0, ncps 1.0.1). No CUDA is available on this machine, so no GPU memory has been measured.

## 7. Validation done before any full training

- `python -m unittest discover -s tests` → 27 tests pass (leakage controls, loss mathematics, equality of A0/A1 except `beta`, probe definitions, rule logic, artefact detector).
- Smoke run (`--smoke`: 2 epochs, 192 windows, 3 Langevin steps) completed prepare → train → evaluate → artefacts → aggregate for H, A0, A1 (seed 42) on CPU. Smoke outputs are not results.
- Full-size timing probe (production settings, 20 Langevin steps, batch 64): 0.54 s per batch on this Mac's CPU, 2.3 min per epoch for A1.
