#!/usr/bin/env bash
# Train and evaluate one (arm, seed). Safe to re-run: resumes from last_state.pt.
#   scripts/run_one.sh A1 42
set -euo pipefail
ARM="${1:?arm (H|A0|A1)}"; SEED="${2:?seed}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RESULTS="${RESULTS_DIR:-results/cop-ablation-v1}"
RUN="${RESULTS}/runs/${ARM}/seed_${SEED}"
mkdir -p "${RUN}"
if [[ ! -f "${RUN}/metrics.json" ]]; then
  "${PY}" -m ablation_cop.cli train --arm "${ARM}" --seed "${SEED}" --resume --results-dir "${RESULTS}" 2>&1 | tee -a "${RUN}/train.log"
  "${PY}" -m ablation_cop.cli evaluate --arm "${ARM}" --seed "${SEED}" --results-dir "${RESULTS}" 2>&1 | tee -a "${RUN}/evaluate.log"
else
  echo "${RUN} already evaluated; skipping."
fi
