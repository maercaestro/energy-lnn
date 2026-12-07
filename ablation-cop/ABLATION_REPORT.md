# ABLATION_REPORT.md — COP-informed ranking supervision

**Status: protocol and integrity checks only. No training run has been performed; every results section below is intentionally empty and must be generated from `results/cop-ablation-v1/analysis/` after the approved runs finish.**

## 1. Experimental hypothesis

H0: adding the COP margin-ranking term (`beta = 1`) does not change detection of the fourteen disturbance probes or of held-out COP scenario windows, nor held-out forecasting error, relative to the identical model trained with `beta = 0`.
H1 (directional, not assumed): ranking supervision changes energy-based detection. The study is designed so that improvement, degradation and no difference are all observable outcomes. Of particular interest is oxygen drift (end +1.5 and +3 SD), where the unsupervised model was near chance in Study A.

## 2. Controlled variables

Historical data and chronological partitions; synthetic scenario data and per-scenario chronological partitions; nine input features; 30-step windows with stride 30 and horizon 1; scalers (historical training windows only); model (CfC, hidden 128, mixed memory, energy head [128, 64]); prediction targets (`OutletT`, `ExcessO2`); Adam, learning rate 1e-3, batch size 64, ≤200 epochs, patience 20, min delta 1e-4, gradient clip 1.0; Langevin (20 steps, step 0.01, noise 0.005, clip ±3); replay buffer (10,000, init prob 0.75); `alpha = 1`; `lambda = l2_reg = 0.1`; contrastive margin 0; checkpoint rule (historical-validation forecast MSE); random seeds 42, 123, 456 (same initial weights and mini-batch order in A0 and A1 for each seed).

## 3. Independent variable

`beta`: 0 in A0, 1 in A1 (COP margin 1, all-pairs hinge within each mini-batch). Reference arm H trains on historical windows only.

## 4. Dataset integrity checks (completed; see `results/cop-ablation-v1/data/dataset_manifest.json` and `analysis/artefacts_and_baseline.json`)

- Window counts: historical 12,412 / 1,566 / 1,548 (train / validation / test; identical to Study A); synthetic 3,996 / 498 / 498.
- Source hashes and array hashes are stored in the manifest and re-verified on every load.
- Synthetic scenarios are separable from historical windows with AUROC 1.000 by a logistic model, including a model that sees only within-window dynamics, and by single features such as the within-window standard deviation of `OutletT` (1.000). Historical `OutletT` lag-1 autocorrelation is 0.69; synthetic scenarios are ≈ −0.03. See `ABLATION_AUDIT.md` §4.
- Engineering-rule baseline on held-out windows (false-positive rate on historical test windows in parentheses):
  - Independent COP single-sensor limits (0.0000): TPR 1.00 for S3 and S4; 0.00 for S1, S2, S5, S6. Adding the low-O2 alarm (0.0000) also flags S1 and S6 (1.00), but S6 is flagged only through noise in an unrelated channel.
  - Generator acceptance rules (0.0006): TPR 1.00 for S1–S5 by construction (these rules generated the scenarios), so this baseline is circular and shows that perfect classification of the synthetic scenarios is attainable by simple threshold rules. S6 has no sensor rule.
  - Therefore any near-perfect neural AUROC on the synthetic scenarios is **not** evidence of learned process safety semantics.

## 5. Experimental results

*Not yet run.* To be generated: `analysis/probe_auroc_by_arm.csv`, `analysis/arm_summary.csv`, figures `fig1`–`fig5`.

## 6. Statistical comparisons

*Not yet run.* `analysis/paired_comparisons.csv` will contain, for A1 − A0 and A0 − H, the per-seed differences and paired temporal block-bootstrap intervals. With three seeds, no significance test is reported; bootstrap intervals are conditional on the trained models and reflect test-window sampling only.

## 7. Negative findings

To be completed from the results. Already established: the synthetic scenarios do not constitute a hard benchmark (§4).

## 8. Limitations

- Three training seeds per arm; seed-level variability is only descriptively reported.
- Synthetic scenarios are generated from engineering rules and PINN-parameterised balances, with i.i.d.-like channels; they are not observed incidents.
- Historical data are not certified safe; test windows labelled "clean" may contain abnormal operation.
- The scenario test measures held-out *instances of scenario families seen in A1 training* (and unseen families for A0/H), not unseen fault types.
- The COP document is controlled and not reproduced; thresholds come from the pilot config and generator metadata.
- The prediction loss of A0/A1 is dominated by far-out synthetic targets (up to ≈ 44 standardised units); effects on historical forecasting are reported, not tuned.
- GPU results may differ slightly from CPU because of non-deterministic CUDA kernels.

## 9. Scientifically defensible conclusions

*Pending results.* Allowed claims, whatever the outcome, are limited to: the measured change in AUROC / AP / false-positive rate / forecasting RMSE between A1 and A0 under this protocol, with the stated uncertainty. Claims of physical understanding, safety guarantees or generalisation to unseen faults are not supported by this design.
