from __future__ import annotations

import torch


def adain_color_fix(content: torch.Tensor, reference: torch.Tensor,
                    eps: float = 1e-6) -> torch.Tensor:
    c = content.reshape(content.shape[0], content.shape[1], -1)
    r = reference.reshape(reference.shape[0], reference.shape[1], -1)
    c_mean = c.mean(dim=-1, keepdim=True)
    c_std = c.std(dim=-1, keepdim=True) + eps
    r_mean = r.mean(dim=-1, keepdim=True)
    r_std = r.std(dim=-1, keepdim=True)
    out = (c - c_mean) / c_std * r_std + r_mean
    out = out.reshape(content.shape)
    return out.clamp(0.0, 1.0)
