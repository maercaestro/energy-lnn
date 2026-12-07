"""Controlled COP-ranking ablation for the EB-LNN furnace study.

The package is self-contained: it reads the archived CSVs, never writes into
the original experiment directories, and imports only the unchanged EB-LNN
model and Langevin sampler from the repository's ``eblnn`` package.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
