from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from .masks import OPDRegionMasks

_TEACHER_ALIASES = {"text": "ocr"}


def masked_mean_nonnegative(value: torch.Tensor, mask: torch.Tensor,
                             dims: tuple[int, ...],
                             eps: float = 1e-8) -> torch.Tensor:
    """Masked mean over ``dims``; empty masks yield a genuine ``0.0``."""
    v = value.float()
    m = mask.float()
    num = (v * m).sum(dim=dims)
    den = m.sum(dim=dims)
    return torch.where(den > eps, num / den.clamp_min(eps),
                       torch.zeros_like(num))


@dataclass(frozen=True)
class OPDLossWeights:
    alpha_text: float = 1.0
    alpha_face: float = 1.0
    alpha_gen: float = 1.0
    lambda_anchor: float = 0.0

    def __post_init__(self):
        for name in ("alpha_text", "alpha_face", "alpha_gen",
                     "lambda_anchor"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"OPDLossWeights.{name} must be >= 0")


@dataclass(frozen=True)
class OPDLossOutput:
    loss: torch.Tensor
    per_teacher_loss: dict[str, torch.Tensor]
    per_teacher_weighted_loss: dict[str, torch.Tensor]
    mask_mass: dict[str, torch.Tensor]


def _check_field(name: str, tensor: torch.Tensor) -> None:
    if tensor.ndim != 5:
        raise ValueError(f"{name} must be [B, C, T, H, W], got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor.float()).all():
        raise ValueError(f"{name} contains non-finite values")


def _canonical_teachers(teacher_fields: Mapping[str, torch.Tensor]
                        ) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in teacher_fields.items():
        canonical = _TEACHER_ALIASES.get(key, key)
        if canonical in out:
            raise ValueError(f"Duplicate teacher after normalization: {key}")
        out[canonical] = value
    return out


def region_wise_opd_loss(
        *,
        student_field: torch.Tensor,
        teacher_fields: Mapping[str, torch.Tensor],
        masks: OPDRegionMasks,
        weights: OPDLossWeights = OPDLossWeights(),
        disable_region_weight: bool = False,
        eps: float = 1e-8) -> OPDLossOutput:
    """Region-wise multi-teacher on-policy distillation loss (Eq. 3)."""
    _check_field("student_field", student_field)
    teachers = _canonical_teachers(teacher_fields)
    for name, field in teachers.items():
        _check_field(f"teacher_fields[{name!r}]", field)
        if tuple(field.shape) != tuple(student_field.shape):
            raise ValueError(
                f"teacher_fields[{name!r}] shape {tuple(field.shape)} != "
                f"student_field {tuple(student_field.shape)}")

    valid = masks.valid
    region_for = {
        "ocr": valid if disable_region_weight else masks.text,
        "face": valid if disable_region_weight else masks.face,
        "general": valid if disable_region_weight else masks.general,
    }
    alpha_for = {
        "ocr": float(weights.alpha_text),
        "face": float(weights.alpha_face),
        "general": float(weights.alpha_gen),
    }

    terms = []
    per_teacher_loss: dict[str, torch.Tensor] = {}
    per_teacher_weighted: dict[str, torch.Tensor] = {}
    mask_mass: dict[str, torch.Tensor] = {}

    for name in ("ocr", "face", "general"):
        if name not in teachers:
            continue
        alpha = alpha_for[name]
        if alpha <= 0.0:
            continue
        mask = region_for[name]
        err2 = (student_field.float()
                - teachers[name].detach().float()).pow(2)
        term = masked_mean_nonnegative(
            err2, mask.expand_as(err2), dims=(1, 2, 3, 4),
            eps=eps).mean()
        per_teacher_loss[name] = term.detach()
        per_teacher_weighted[name] = term * alpha
        mask_mass[name] = mask.float().mean().detach()
        terms.append(term * alpha)

    if weights.lambda_anchor > 0.0 and "general" in teachers:
        err2 = (student_field.float()
                - teachers["general"].detach().float()).pow(2)
        term = masked_mean_nonnegative(
            err2, masks.anchor.expand_as(err2), dims=(1, 2, 3, 4),
            eps=eps).mean()
        per_teacher_loss["anchor"] = term.detach()
        per_teacher_weighted["anchor"] = term * float(weights.lambda_anchor)
        mask_mass["anchor"] = masks.anchor.float().mean().detach()
        terms.append(term * float(weights.lambda_anchor))

    if not terms:
        raise ValueError(
            "No active non-zero-weight teacher terms in region_wise_opd_loss")

    loss = torch.stack(terms).sum()
    return OPDLossOutput(
        loss=loss,
        per_teacher_loss=per_teacher_loss,
        per_teacher_weighted_loss=per_teacher_weighted,
        mask_mass=mask_mass,
    )
