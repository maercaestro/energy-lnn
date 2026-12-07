#!/usr/bin/env bash
# Run every arm and seed. JOBS=1 is sequential; JOBS=N runs N processes concurrently.
#   JOBS=3 scripts/run_all.sh                 # all nine runs (H, A0, A1 x seeds 42/123/456)
#   ARMS="A0 A1" JOBS=2 scripts/run_all.sh    # only the two required arms (six runs)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
RESULTS="${RESULTS_DIR:-results/cop-ablation-v1}"
JOBS="${JOBS:-1}"
ARMS="${ARMS:-A0 A1 H}"
SEEDS="${SEEDS:-42 123 456}"
export RESULTS_DIR="${RESULTS}" PYTHON="${PY}"
# Concurrent CPU-bound jobs must not oversubscribe cores.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

[[ -f "${RESULTS}/data/dataset_manifest.json" ]] || "${PY}" -m ablation_cop.cli prepare --results-dir "${RESULTS}"

for seed in ${SEEDS}; do for arm in ${ARMS}; do echo "${arm} ${seed}"; done; done \
  | xargs -P "${JOBS}" -L 1 scripts/run_one.sh

"${PY}" -m ablation_cop.cli artefacts --results-dir "${RESULTS}"
"${PY}" -m ablation_cop.cli aggregate --results-dir "${RESULTS}"
