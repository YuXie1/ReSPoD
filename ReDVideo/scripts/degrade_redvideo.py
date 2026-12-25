#!/usr/bin/env python3
"""Generate 4x degraded LR frames for ReDVideo following the RealBasicVSR pipeline.

Reproduces the paired LR frames in ReDVideo (or degrades custom HR frame folders)
using fixed per-clip seeds:
    seed = int(sha256(f"ReDVideo_diag_deg:{clip_id}")[:8], 16)
    degrade_native_x4(pix, seed=seed, config="native_x4_standard")

Usage:
    python scripts/degrade_redvideo.py --root . --out-dir ./reproduced_lr --workers 8
    python scripts/degrade_redvideo.py --root . --out-dir ./reproduced_lr --clips ReDVideo_0001
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def _natural_key(name: str):
    import re
    parts = []
    for s in re.split(r"(\d+)", Path(name).stem):
        if not s:
            continue
        parts.append((0, int(s)) if s.isdigit() else (1, s.lower()))
    return tuple(parts)


def seed_for(clip_id: str) -> int:
    return int(hashlib.sha256(f"ReDVideo_diag_deg:{clip_id}".encode("utf-8")).hexdigest()[:8], 16)


def _complete_pngs(directory: Path, n_frames: int) -> bool:
    if not directory.is_dir():
        return False
    return all((directory / f"{i:08d}.png").is_file() for i in range(n_frames))


def degrade_one(task: tuple[str, str, Dict[str, Any], bool]) -> Dict[str, Any]:
    root_s, out_root_s, row, overwrite = task
    import torch
    from degradation.degradation import degrade_native_x4

    root = Path(root_s)
    out_root = Path(out_root_s)
    cid = row["clip_id"]
    fc = int(row["frame_count"])
    hr_dir = root / "HR" / cid
    out_dir = out_root / cid

    if not overwrite and _complete_pngs(out_dir, fc):
        return {"clip_id": cid, "status": "skipped"}

    t0 = time.time()
    frames = []
    for i in range(fc):
        p = hr_dir / f"{i:08d}.png"
        if not p.is_file():
            return {"clip_id": cid, "status": "failed", "error": f"missing HR frame {p}"}
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
        frames.append(torch.from_numpy(arr))

    pix = torch.stack(frames, dim=1).unsqueeze(0).float() / 127.5 - 1.0
    seed = seed_for(cid)
    res = degrade_native_x4(pix, seed=seed, config="native_x4_standard")
    deg = res.native_lr  # [1, 3, T, h, w] in [-1, 1]

    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(deg.shape[2])
    for i in range(n):
        arr = (((deg[0, :, i] + 1.0) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).numpy())
        Image.fromarray(arr).save(out_dir / f"{i:08d}.png")

    return {"clip_id": cid, "status": "written", "frames": n, "seed": seed, "sec": round(time.time() - t0, 1)}


def _discover_hr_items(hr_dir: Path):
    items = []
    for path in sorted(hr_dir.iterdir(), key=lambda p: _natural_key(p.name)):
        if path.is_dir():
            frames = sorted(
                (p for p in path.iterdir()
                 if p.suffix.lower() in _IMAGE_EXTS),
                key=lambda p: _natural_key(p.name))
            if frames:
                items.append((path.name, "dir", path, len(frames)))
        elif path.suffix.lower() in _VIDEO_EXTS:
            items.append((path.stem, "video", path, None))
    return items


def _load_hr_frames(kind: str, path: Path):
    import torch
    frames = []
    if kind == "dir":
        from PIL import Image
        for p in sorted(
                (q for q in path.iterdir()
                 if q.suffix.lower() in _IMAGE_EXTS),
                key=lambda q: _natural_key(q.name)):
            arr = np.asarray(Image.open(p).convert("RGB"),
                             dtype=np.float32).transpose(2, 0, 1)
            frames.append(torch.from_numpy(arr))
    else:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {path}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(torch.from_numpy(frame).permute(2, 0, 1))
        finally:
            cap.release()
    if not frames:
        raise ValueError(f"No frames found in {path}")
    return frames


def degrade_one_hr(task) -> Dict[str, Any]:
    cid, kind, path_s, out_root_s, overwrite, n_hint = task
    import torch
    from degradation.degradation import degrade_native_x4

    path = Path(path_s)
    out_dir = Path(out_root_s) / cid

    if (not overwrite and n_hint is not None
            and _complete_pngs(out_dir, n_hint)):
        return {"clip_id": cid, "status": "skipped"}

    t0 = time.time()
    try:
        frames = _load_hr_frames(kind, path)
    except Exception as e:
        return {"clip_id": cid, "status": "failed", "error": str(e)}

    if not overwrite and _complete_pngs(out_dir, len(frames)):
        return {"clip_id": cid, "status": "skipped"}

    pix = torch.stack(frames, dim=1).unsqueeze(0).float() / 127.5 - 1.0
    seed = seed_for(cid)
    res = degrade_native_x4(pix, seed=seed, config="native_x4_standard")
    deg = res.native_lr  # [1, 3, T, h, w] in [-1, 1]

    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(deg.shape[2])
    for i in range(n):
        arr = (((deg[0, :, i] + 1.0) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).numpy())
        Image.fromarray(arr).save(out_dir / f"{i:08d}.png")

    return {"clip_id": cid, "status": "written", "frames": n, "seed": seed, "sec": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 4x degraded LR frames for ReDVideo (RealBasicVSR pipeline)")
    ap.add_argument("--root", default=".", help="Path to ReDVideo root containing manifest.jsonl and HR/")
    ap.add_argument("--hr-dir", default=None,
                    help="Directory of custom HR frame folders or video "
                         "files (ignores --root/manifest.jsonl)")
    ap.add_argument("--out-dir", required=True, help="Output directory for degraded LR/<clip_id>/%%08d.png")
    ap.add_argument("--clips", nargs="*", default=None, help="Optional subset of clip_ids")
    ap.add_argument("--workers", type=int, default=8, help="Parallel CPU workers")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing LR frames")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()

    if args.hr_dir is not None:
        items = _discover_hr_items(Path(args.hr_dir).resolve())
        if args.clips:
            wanted = set(args.clips)
            items = [it for it in items if it[0] in wanted]
        tasks = [(cid, kind, str(path), str(out_dir),
                  bool(args.overwrite), n_hint) for cid, kind, path, n_hint
                 in items]
    else:
        rows = [json.loads(l) for l in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.clips:
            wanted = set(args.clips)
            rows = [r for r in rows if r["clip_id"] in wanted]
        tasks = [(str(root), str(out_dir), r, bool(args.overwrite)) for r in rows]

    worker = degrade_one_hr if args.hr_dir is not None else degrade_one
    t0 = time.time()
    if args.workers > 1 and len(tasks) > 1:
        with mp.Pool(min(args.workers, len(tasks))) as pool:
            results = pool.map(worker, tasks, chunksize=1)
    else:
        results = [worker(t) for t in tasks]

    cnt = Counter(r["status"] for r in results)
    fails = [r for r in results if r["status"] == "failed"]
    for f in fails:
        print(f"[FAIL] {f['clip_id']}: {f.get('error')}", file=sys.stderr)
    print(f"[degrade] done {dict(cnt)} in {time.time()-t0:.1f}s -> {out_dir}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
