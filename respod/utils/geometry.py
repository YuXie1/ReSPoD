from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class SRGeometry:
    native_hw: Tuple[int, int]
    target_hw: Tuple[int, int]
    padded_hw: Tuple[int, int]
    original_frames: int
    padded_frames: int
    vae_stride: Tuple[int, int, int]
    patch_size: Tuple[int, int, int]
    latent_grid: Tuple[int, int, int]
    token_grid: Tuple[int, int, int]

    @property
    def native_padded_hw(self) -> Tuple[int, int]:
        return self.padded_hw[0] // 4, self.padded_hw[1] // 4

    @property
    def seq_len(self) -> int:
        return math.prod(self.token_grid)


def build_sr_geometry(native_hw: Tuple[int, int], num_frames: int,
                      vae_stride=(4, 16, 16), patch_size=(1, 2, 2)
                      ) -> SRGeometry:
    native_h, native_w = int(native_hw[0]), int(native_hw[1])
    target_h, target_w = native_h * 4, native_w * 4
    padded_h = ((target_h + 31) // 32) * 32
    padded_w = ((target_w + 31) // 32) * 32
    padded_frames = ((num_frames - 1 + 3) // 4) * 4 + 1
    latent_t = (padded_frames - 1) // 4 + 1
    latent_grid = (latent_t, padded_h // 16, padded_w // 16)
    token_grid = (latent_grid[0], latent_grid[1] // patch_size[1],
                  latent_grid[2] // patch_size[2])
    return SRGeometry(
        native_hw=(native_h, native_w),
        target_hw=(target_h, target_w),
        padded_hw=(padded_h, padded_w),
        original_frames=int(num_frames),
        padded_frames=padded_frames,
        vae_stride=tuple(vae_stride),
        patch_size=tuple(patch_size),
        latent_grid=latent_grid,
        token_grid=token_grid,
    )


def temporal_windows(total_frames: int, max_frames: int = 81,
                    overlap: int = 0) -> List[Tuple[int, int]]:
    max_frames = int(max_frames)
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    overlap = int(overlap)
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= max_frames:
        raise ValueError("overlap must be smaller than max_frames")
    if total_frames <= 0:
        return []
    if overlap == 0:
        windows = []
        start = 0
        while start < total_frames:
            end = min(start + max_frames, total_frames)
            windows.append((start, end))
            start = end
        return windows
    if total_frames <= max_frames:
        return [(0, total_frames)]
    step = max_frames - overlap
    starts = list(range(0, total_frames - max_frames + 1, step))
    if starts[-1] != total_frames - max_frames:
        starts.append(total_frames - max_frames)
    return [(s, s + max_frames) for s in starts]


def derive_window_seed(seed: int, dataset: str, clip_id: str,
                       chunk_index: int) -> int:
    payload = json.dumps(
        [int(seed), str(dataset), str(clip_id), int(chunk_index), "latent"],
        ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],
                          "big") % (2 ** 63 - 1)
