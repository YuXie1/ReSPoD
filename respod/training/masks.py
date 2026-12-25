from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from ..utils.geometry import SRGeometry


def _coverage_1d(length: int, cell_size: int, valid_extent: float,
                 offset: int = 0) -> torch.Tensor:
    idx = torch.arange(length, dtype=torch.float32)
    start = cell_size * idx + offset
    cov = (valid_extent - start) / cell_size
    return cov.clamp(0.0, 1.0)


def valid_latent_cell_weights(geometry: SRGeometry, *,
                              device=None,
                              dtype=torch.float32) -> torch.Tensor:
    """Fraction of each latent cell covered by the original unpadded clip.

    Returns ``[1, 1, T_lat, H_lat, W_lat]`` in ``[0, 1]``.  Wan2.2's causal VAE
    maps latent cell ``k >= 1`` to HR frames ``[4k - 3, 4k]`` while cell ``0``
    covers frame ``0``.
    """
    t_lat, h_lat, w_lat = geometry.latent_grid
    stride_t, stride_h, stride_w = geometry.vae_stride
    target_h, target_w = geometry.target_hw
    original_frames = int(geometry.original_frames)

    cov_t = torch.zeros(t_lat, dtype=dtype)
    if original_frames >= 1:
        cov_t[0] = 1.0
    for k in range(1, t_lat):
        first = stride_t * k - (stride_t - 1)
        cov_t[k] = min(max(
            (original_frames - first) / stride_t, 0.0), 1.0)

    cov_h = _coverage_1d(h_lat, stride_h, float(target_h))
    cov_w = _coverage_1d(w_lat, stride_w, float(target_w))

    weights = (cov_t[:, None, None].to(dtype)
               * cov_h[None, :, None].to(dtype)
               * cov_w[None, None, :].to(dtype))
    weights = weights.reshape(1, 1, t_lat, h_lat, w_lat)
    if device is not None:
        weights = weights.to(device)
    return weights.to(dtype)


def _normalize_box(box, target_w: int, target_h: int):
    x0, y0, x1, y1 = (float(v) for v in box)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (min(max(x0, 0.0), float(target_w)),
            min(max(y0, 0.0), float(target_h)),
            min(max(x1, 0.0), float(target_w)),
            min(max(y1, 0.0), float(target_h)))


def build_latent_box_mask(
        boxes_by_frame: Optional[Sequence[Sequence[Sequence[float]]]],
        geometry: SRGeometry, *, dilation_ratio: float = 0.15,
        snap_to_patch: bool = False,
        device=None, dtype=torch.float32) -> torch.Tensor:
    """Project per-frame HR ``[x0, y0, x1, y1]`` boxes onto the latent grid.

    Returns ``[1, 1, T_lat, H_lat, W_lat]`` FP32 with ``1.0`` inside dilated
    boxes.  Frame ``f`` maps to latent time ``0`` when ``f == 0`` and to
    ``(f - 1) // stride_t + 1`` otherwise.
    """
    t_lat, h_lat, w_lat = geometry.latent_grid
    stride_t, stride_h, stride_w = geometry.vae_stride
    patch_t, patch_h, patch_w = geometry.patch_size
    target_h, target_w = geometry.target_hw
    mask = torch.zeros(1, 1, t_lat, h_lat, w_lat, dtype=dtype)
    if boxes_by_frame is None:
        return mask.to(device) if device is not None else mask

    for frame_idx, boxes in enumerate(boxes_by_frame):
        if not boxes:
            continue
        t_idx = 0 if frame_idx == 0 else (frame_idx - 1) // stride_t + 1
        if t_idx >= t_lat:
            continue
        for box in boxes:
            x0, y0, x1, y1 = _normalize_box(box, target_w, target_h)
            lx0, lx1 = x0 / stride_w, x1 / stride_w
            ly0, ly1 = y0 / stride_h, y1 / stride_h
            pad_w = dilation_ratio * (lx1 - lx0)
            pad_h = dilation_ratio * (ly1 - ly0)
            if snap_to_patch:
                xa = math.floor((lx0 - pad_w) / patch_w) * patch_w
                xb = math.ceil((lx1 + pad_w) / patch_w) * patch_w
                ya = math.floor((ly0 - pad_h) / patch_h) * patch_h
                yb = math.ceil((ly1 + pad_h) / patch_h) * patch_h
            else:
                xa = math.floor(lx0 - pad_w)
                xb = math.ceil(lx1 + pad_w)
                ya = math.floor(ly0 - pad_h)
                yb = math.ceil(ly1 + pad_h)
            xa = int(min(max(xa, 0), w_lat))
            xb = int(min(max(xb, 0), w_lat))
            ya = int(min(max(ya, 0), h_lat))
            yb = int(min(max(yb, 0), h_lat))
            if xb > xa and yb > ya:
                mask[0, 0, t_idx, ya:yb, xa:xb] = 1.0
    return mask.to(device) if device is not None else mask


@dataclass(frozen=True)
class OPDRegionMasks:
    text: torch.Tensor
    face: torch.Tensor
    general: torch.Tensor
    anchor: torch.Tensor
    valid: torch.Tensor


def build_opd_region_masks(
        *, text_boxes_by_frame,
        face_boxes_by_frame,
        geometry: SRGeometry,
        dilation_ratio: float = 0.15,
        snap_to_patch: bool = False,
        device=None) -> OPDRegionMasks:
    valid = valid_latent_cell_weights(geometry, device=device)
    m_text_raw = build_latent_box_mask(
        text_boxes_by_frame, geometry, dilation_ratio=dilation_ratio,
        snap_to_patch=snap_to_patch, device=device)
    m_face_raw = build_latent_box_mask(
        face_boxes_by_frame, geometry, dilation_ratio=dilation_ratio,
        snap_to_patch=snap_to_patch, device=device)

    m_text = m_text_raw.clamp(0.0, 1.0)
    m_face = (m_face_raw.clamp(0.0, 1.0) * (1.0 - m_text)).clamp(0.0, 1.0)
    m_gen = (1.0 - (m_text + m_face).clamp(0.0, 1.0)).clamp(0.0, 1.0)

    return OPDRegionMasks(
        text=m_text * valid,
        face=m_face * valid,
        general=m_gen * valid,
        anchor=valid,
        valid=valid,
    )
