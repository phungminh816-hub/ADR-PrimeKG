"""Phase 4.3: Loss functions for ADR link prediction (BCEWithLogitsLoss & Asymmetric Loss)."""

import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    """Binary Asymmetric Loss (ASL) operating safely in float32 under mixed precision."""

    def __init__(self, gamma_pos=1.0, gamma_neg=4.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(self, logits, targets):
        logits_f = logits.float()
        targets_f = targets.float()
        xs_pos = torch.sigmoid(logits_f)
        xs_neg = 1.0 - xs_pos

        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets_f * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets_f) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * targets_f
            pt1 = xs_neg * (1.0 - targets_f)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets_f + self.gamma_neg * (1.0 - targets_f)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            loss = loss * one_sided_w

        return -loss.mean()


def build_loss(loss_cfg):
    loss_type = loss_cfg.get("type", "bce").lower()
    if loss_type == "bce":
        return nn.BCEWithLogitsLoss()
    if loss_type == "asl":
        return AsymmetricLoss(
            gamma_pos=loss_cfg.get("asl_gamma_pos", 1.0),
            gamma_neg=loss_cfg.get("asl_gamma_neg", 4.0),
            clip=loss_cfg.get("asl_clip", 0.05),
        )
    raise ValueError(f"Unsupported loss type: {loss_type}")
