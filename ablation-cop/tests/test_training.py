from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from helpers import PKG, tiny_config
from ablation_cop.data import build_dataset
from ablation_cop.losses import contrastive_divergence, cop_ranking
from ablation_cop.train import Trainer, build_train_loader

from eblnn.src.losses import ContrastiveDivergenceLoss  # noqa: E402


class LossTests(unittest.TestCase):
    def test_cop_all_pairs_hand_computed(self):
        safe, cop = torch.tensor([0.0, 1.0]), torch.tensor([0.5, 3.0])
        # hinge(1 + safe_i - cop_j) = [[0.5, 0], [1.5, 0]] -> mean 0.5
        self.assertAlmostEqual(cop_ranking(safe, cop, 1.0, "all_pairs").item(), 0.5)

    def test_cop_zero_when_separated_or_class_missing(self):
        safe, cop = torch.tensor([-5.0, -4.0]), torch.tensor([2.0, 3.0])
        self.assertEqual(cop_ranking(safe, cop, 1.0).item(), 0.0)
        self.assertEqual(cop_ranking(safe, torch.empty(0), 1.0).item(), 0.0)
        self.assertEqual(cop_ranking(torch.empty(0), cop, 1.0).item(), 0.0)

    def test_cop_cyclic_matches_archived_formula(self):
        safe, cop = torch.tensor([0.0, 1.0]), torch.tensor([0.5, 0.2, 0.0])
        ref = safe[torch.arange(3) % 2]
        expected = torch.relu(1.0 + ref - cop).mean()
        self.assertAlmostEqual(cop_ranking(safe, cop, 1.0, "cyclic").item(), expected.item())

    def test_cop_gradient_pushes_cop_up_and_safe_down(self):
        safe = torch.tensor([0.0, 0.5], requires_grad=True)
        cop = torch.tensor([0.2, 0.4], requires_grad=True)
        cop_ranking(safe, cop, 1.0).backward()
        self.assertTrue((cop.grad < 0).all() and (safe.grad > 0).all())

    def test_contrastive_divergence_matches_archived_implementation(self):
        torch.manual_seed(0)
        pos, neg = torch.randn(16), torch.randn(16) + 1
        ours, _ = contrastive_divergence(pos, neg, 0.1, 20.0, 0.0)
        theirs, _ = ContrastiveDivergenceLoss(l2_reg=0.1, margin=0.0, energy_clamp=20.0)(pos, neg)
        self.assertAlmostEqual(ours.item(), theirs.item(), places=6)


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = tiny_config(self.tmp)
        self.ds = build_dataset(self.cfg, Path("/"))

    def test_base_config_arms_differ_only_in_beta(self):
        base = yaml.safe_load((PKG / "configs/base.yaml").read_text())
        a0, a1 = base["arms"]["A0"], base["arms"]["A1"]
        self.assertEqual({k for k in a0 if a0[k] != a1[k]} - {"description"}, {"beta"})
        self.assertEqual((a0["beta"], a1["beta"]), (0.0, 1.0))
        self.assertEqual((base["eblnn"]["alpha"], base["eblnn"]["l2_reg"], base["cop"]["margin"]), (1.0, 0.1, 1.0))
        self.assertEqual(base["seeds"], [42, 123, 456])

    def test_same_seed_gives_same_init_and_same_data_order(self):
        a0 = Trainer(self.cfg, "A0", 42, self.ds, self.tmp / "a0")
        a1 = Trainer(self.cfg, "A1", 42, self.ds, self.tmp / "a1")
        for p, q in zip(a0.model.parameters(), a1.model.parameters()):
            self.assertTrue(torch.equal(p, q))
        first0 = next(iter(a0.loader))
        first1 = next(iter(a1.loader))
        for u, v in zip(first0, first1):
            self.assertTrue(torch.equal(u, v))
        other = Trainer(self.cfg, "A1", 123, self.ds, self.tmp / "b")
        self.assertFalse(torch.equal(next(iter(other.loader))[0], first1[0]))

    def test_h_arm_excludes_synthetic_and_a_arms_include_it(self):
        loader_h, _ = build_train_loader(self.ds, self.cfg["arms"]["H"], self.cfg, 1, None)
        loader_a, _ = build_train_loader(self.ds, self.cfg["arms"]["A0"], self.cfg, 1, None)
        self.assertEqual(float(loader_h.dataset.tensors[2].sum()), 0.0)
        self.assertEqual(int(loader_a.dataset.tensors[2].sum()), len(self.ds.synth["train"]["x"]))
        self.assertEqual(len(loader_a.dataset) - len(loader_h.dataset), len(self.ds.synth["train"]["x"]))

    def _one_epoch_weights(self, arm, beta=None):
        cfg = copy.deepcopy(self.cfg)
        if beta is not None:
            cfg["arms"][arm]["beta"] = beta
        t = Trainer(cfg, arm, 7, self.ds, self.tmp / f"{arm}{beta}")
        t._train_epoch()
        return torch.cat([p.detach().flatten() for p in t.model.parameters()])

    def test_beta_zero_is_deterministic_and_beta_changes_the_update(self):
        w0a, w0b = self._one_epoch_weights("A0"), self._one_epoch_weights("A0")
        w1 = self._one_epoch_weights("A1")
        self.assertTrue(torch.equal(w0a, w0b))
        self.assertFalse(torch.equal(w0a, w1))
        # A1 with beta forced to zero must reproduce A0 exactly: beta is the only difference.
        self.assertTrue(torch.equal(w0a, self._one_epoch_weights("A1", beta=0.0)))

    def test_cd_positives_and_negatives_use_historical_count_only(self):
        from unittest import mock
        seen = []
        import ablation_cop.train as train_mod
        real = train_mod.contrastive_divergence

        def spy(e_pos, e_neg, *a, **k):
            seen.append((len(e_pos), len(e_neg)))
            return real(e_pos, e_neg, *a, **k)

        for arm in ("A0", "A1"):
            seen.clear()
            t = Trainer(self.cfg, arm, 3, self.ds, self.tmp / f"cd{arm}")
            expected = [int((h < 0.5).sum()) for _, _, h in t.loader]
            t.loader_gen.manual_seed(3)
            with mock.patch.object(train_mod, "contrastive_divergence", spy):
                t._train_epoch()
            self.assertEqual([p for p, _ in seen], [n for n in expected if n > 0])
            self.assertEqual([p for p, _ in seen], [n for _, n in seen])


if __name__ == "__main__":
    unittest.main()
