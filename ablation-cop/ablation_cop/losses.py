"""Training objective used by every arm of the ablation.

    L = L_pred + alpha * L_CD + beta * L_COP

``L_CD`` uses *only historical* windows as positives and a Langevin negative
batch whose size equals the number of historical windows in the mini-batch.
Both quantities are independent of ``beta`` and of the arm, so the arms differ
only through the COP hinge term.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def contrastive_divergence(e_pos: torch.Tensor, e_neg: torch.Tensor, l2_reg: float,
                           energy_clamp: float | None, margin: float = 0.0):
    """Same arithmetic as ``eblnn.src.losses.ContrastiveDivergenceLoss``."""
    if energy_clamp is not None:
        e_pos = e_pos.clamp(-energy_clamp, energy_clamp)
        e_neg = e_neg.clamp(-energy_clamp, energy_clamp)
    pos, neg = e_pos.mean(), e_neg.mean()
    loss = F.relu(pos - neg + margin) if margin > 0 else pos - neg
    if l2_reg > 0:
        loss = loss + l2_reg * (e_pos.pow(2).mean() + e_neg.pow(2).mean())
    return loss, {"e_pos": pos.item(), "e_neg": neg.item(), "cd_gap": (neg - pos).item()}


def cop_ranking(e_safe: torch.Tensor, e_cop: torch.Tensor, margin: float,
                pairing: str = "all_pairs") -> torch.Tensor:
    """Hinge max(0, m + E(historical) - E(COP)).

    ``all_pairs`` averages over every historical/COP pair in the mini-batch and
    matches the written objective. ``cyclic`` reproduces the pairing of the
    archived Study B trainer (each COP window against one cycled historical
    window). Returns zero when either class is absent from the batch.
    """
    if e_safe.numel() == 0 or e_cop.numel() == 0:
        return e_safe.new_zeros(())
    if pairing == "all_pairs":
        return F.relu(margin + e_safe[:, None] - e_cop[None, :]).mean()
    if pairing == "cyclic":
        ref = e_safe[torch.arange(len(e_cop), device=e_cop.device) % len(e_safe)]
        return F.relu(margin + ref - e_cop).mean()
    raise ValueError(f"Unknown COP pairing {pairing!r}.")
