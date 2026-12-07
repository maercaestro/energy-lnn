from __future__ import annotations

import unittest

import numpy as np

from helpers import PKG  # noqa: F401
from ablation_cop.baseline import artefact_report, evaluate_rules, rule_alarm
from ablation_cop.data import FEATURE_NAMES, SENSOR_ORDER
from ablation_cop.metrics import auroc, temporal_blocks
from ablation_cop.probes import apply_probe, probe_family, probe_names

EV = {"noise_sigmas": [0.1, 0.25, 0.5, 1.0, 2.0], "bias_shifts": [1.0, 2.0, 3.0],
      "drift_features": ["current_temp", "current_o2"], "drift_rates": [0.05, 0.1, 0.2], "probe_seed": 5}


class ProbeTests(unittest.TestCase):
    def test_fourteen_probes_in_four_families(self):
        names = probe_names(EV)
        self.assertEqual(len(names), 14)
        self.assertEqual({probe_family(n) for n in names},
                         {"gaussian_noise", "positive_bias", "temperature_drift", "oxygen_drift"})

    def test_noise_is_reproducible_across_calls_and_distinct_across_probes(self):
        x = np.zeros((20, 30, 9), dtype=np.float32)
        a = apply_probe(x, "noise_sigma_0.5", EV, FEATURE_NAMES)
        b = apply_probe(x, "noise_sigma_0.5", EV, FEATURE_NAMES)
        c = apply_probe(x, "noise_sigma_0.25", EV, FEATURE_NAMES)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a * 0.5, c))
        self.assertAlmostEqual(float(a.std()), 0.5, delta=0.03)

    def test_bias_and_drift_endpoints(self):
        x = np.zeros((4, 30, 9), dtype=np.float32)
        np.testing.assert_allclose(apply_probe(x, "bias_3sd", EV, FEATURE_NAMES), 3.0)
        d = apply_probe(x, "drift_current_o2_0.05", EV, FEATURE_NAMES)
        j = FEATURE_NAMES.index("current_o2")
        self.assertAlmostEqual(float(d[0, -1, j]), 1.5, places=5)  # endpoint +1.5 SD
        self.assertEqual(float(d[0, 0, j]), 0.0)
        others = np.delete(d, j, axis=2)
        self.assertEqual(float(np.abs(others).max()), 0.0)
        self.assertAlmostEqual(float(apply_probe(x, "drift_current_temp_0.2", EV, FEATURE_NAMES)[0, -1,
                                                  FEATURE_NAMES.index("current_temp")]), 6.0, places=5)

    def test_probe_does_not_modify_input(self):
        x = np.ones((2, 30, 9), dtype=np.float32)
        apply_probe(x, "bias_1sd", EV, FEATURE_NAMES)
        self.assertEqual(float(x.min()), 1.0)


class MetricTests(unittest.TestCase):
    def test_auroc_ties_and_extremes(self):
        self.assertEqual(auroc(np.zeros(5), np.zeros(5)), 0.5)
        self.assertEqual(auroc(np.zeros(5), np.ones(5)), 1.0)
        self.assertEqual(auroc(np.ones(5), np.zeros(5)), 0.0)

    def test_blocks_do_not_cross_runs(self):
        runs = np.array([0, 0, 0, 0, 0, 1, 1, 1])
        blocks = temporal_blocks(runs, 3)
        self.assertTrue(all(len(set(runs[b])) == 1 for b in blocks))
        self.assertEqual(np.concatenate(blocks).tolist(), list(range(8)))


class BaselineTests(unittest.TestCase):
    def window(self, **overrides):
        base = {c: 0.0 for c in SENSOR_ORDER}
        base.update(overrides)
        return np.array([[[base[c] for c in SENSOR_ORDER]] * 30])

    def test_conjunction_and_any_timestep_semantics(self):
        rule = [("OutletT", "<", 250.0), ("ExcessO2", "<", 1.0)]
        both = self.window(OutletT=200.0, ExcessO2=0.5)
        only_one = self.window(OutletT=200.0, ExcessO2=3.0)
        self.assertTrue(rule_alarm(both, rule)[0])
        self.assertFalse(rule_alarm(only_one, rule)[0])
        spike = only_one.copy()
        spike[0, 7, SENSOR_ORDER.index("ExcessO2")] = 0.5
        self.assertTrue(rule_alarm(spike, rule)[0])

    def test_delta_t_condition(self):
        w = self.window(OutletT=290.0, InletT=285.0)
        self.assertTrue(rule_alarm(w, [("DELTA_T", "<", 10.0)])[0])
        self.assertFalse(rule_alarm(self.window(OutletT=320.0, InletT=285.0), [("DELTA_T", "<", 10.0)])[0])

    def test_s6_is_marked_not_expressible_for_generator_rules(self):
        hist = np.zeros((6, 30, 9)) + 1.0
        synth = np.zeros((12, 30, 9)) + 1.0
        ids = np.repeat(np.arange(6), 2)
        out = evaluate_rules(hist, synth, ids)
        self.assertFalse(out["generator_rules"]["scenarios"]["S6_fuel_contamination"]["expressible"])
        self.assertIsNone(out["generator_rules"]["scenarios"]["S6_fuel_contamination"]["own_rule_tpr"])

    def test_artefact_report_flags_trivial_separation_by_dynamics(self):
        rng = np.random.default_rng(0)

        def split(n):
            smooth = np.cumsum(rng.normal(size=(n, 30, 9)), axis=1) * 0.3 + 10
            iid = rng.normal(size=(n, 30, 9)) * 3 + 10  # same level, no temporal structure
            return {"x": smooth}, {"x": iid, "scenario": np.arange(n) % 6}

        hist, synth = {}, {}
        for sp in ("train", "val", "test"):
            hist[sp], synth[sp] = split(60)
        report = artefact_report(hist, synth)
        self.assertGreater(report["logistic_dynamics_only_auroc"], 0.95)


if __name__ == "__main__":
    unittest.main()
