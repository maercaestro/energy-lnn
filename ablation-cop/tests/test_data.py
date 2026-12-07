from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import PKG, tiny_config  # noqa: F401
from ablation_cop.data import (SCENARIOS, SPLITS, build_dataset, load_dataset, save_dataset,
                               split_bounds, window_starts)


class DataIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = tiny_config(self.tmp)
        self.ds = build_dataset(self.cfg, Path("/"))

    def test_split_arithmetic_matches_study_a(self):
        self.assertEqual(split_bounds(470676, 0.1, 0.1), {"train": (0, 376540), "val": (376540, 423608),
                                                          "test": (423608, 470676)})

    def test_windows_never_cross_gap_or_partition(self):
        ids = np.r_[np.arange(0, 50), np.arange(60, 100)]
        starts, runs = window_starts(ids, seq_len=10, horizon=1, stride=10)
        for s, r in zip(starts, runs):
            span = ids[s:s + 11]
            self.assertTrue(np.all(np.diff(span) == 1))
        self.assertEqual(set(runs), {0, 1})

    def test_historical_partitions_are_chronological_and_disjoint(self):
        h = self.ds.hist
        self.assertLess(h["train"]["last_id"].max(), h["val"]["first_id"].min())
        self.assertLess(h["val"]["last_id"].max(), h["test"]["first_id"].min())

    def test_synthetic_partitions_are_disjoint_within_each_scenario(self):
        s = self.ds.synth
        for k in range(len(SCENARIOS)):
            span = {sp: (s[sp]["first_row"][s[sp]["scenario"] == k].min(),
                         s[sp]["first_row"][s[sp]["scenario"] == k].max() + self.cfg["data"]["seq_len"] + 1)
                    for sp in SPLITS}
            self.assertLessEqual(span["train"][1], span["val"][0])
            self.assertLessEqual(span["val"][1], span["test"][0])

    def test_scalers_use_historical_training_windows_only(self):
        flat = self.ds.hist["train"]["x"].reshape(-1, self.ds.hist["train"]["x"].shape[-1])
        np.testing.assert_allclose(self.ds.input_scaler.mean_, flat.mean(0))
        scaled, _ = self.ds.scaled("hist", "train")
        np.testing.assert_allclose(scaled.reshape(-1, scaled.shape[-1]).mean(0), 0, atol=1e-5)
        synth_scaled, _ = self.ds.scaled("synth", "train")
        self.assertGreater(np.abs(synth_scaled).mean(), 3)  # synthetic data did not leak into the scaler

    def test_deterministic_and_tamper_evident(self):
        again = build_dataset(self.cfg, Path("/"))
        self.assertEqual(self.ds.manifest["array_sha256"], again.manifest["array_sha256"])
        out = self.tmp / "data"
        save_dataset(self.ds, out)
        load_dataset(out)
        arrays = dict(np.load(out / "windows.npz"))
        arrays["hist_test_x"] = arrays["hist_test_x"] + 1.0
        np.savez_compressed(out / "windows.npz", **arrays)
        with self.assertRaises(ValueError):
            load_dataset(out)

    @unittest.skipUnless((PKG.parent / "dataset/cleaned_furnace_data.csv").exists()
                         and (PKG.parent / "dataset/edge_cases_cop_v3.csv").exists(), "archived CSVs not present")
    def test_real_data_reproduces_study_a_window_counts(self):
        import yaml
        cfg = yaml.safe_load((PKG / "configs/base.yaml").read_text())
        ds = build_dataset(cfg, PKG.parent)
        self.assertEqual(ds.manifest["n_windows"]["historical"], {"train": 12412, "val": 1566, "test": 1548})


if __name__ == "__main__":
    unittest.main()
