#!/usr/bin/env python3
"""Extract lossless 8-bit RGB PNG frames from ReDVideo FFV1 MKV videos.

Decoding lossless RGB24 FFV1 MKVs reproduces the exact PNG frames used in the
ReSPoD (AAAI 2027) paper.

Usage:
    python scripts/extract_frames.py --root . --workers 16 --verify
    python scripts/extract_frames.py --root . --splits LR --workers 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image


def load_manifest(root: Path) -> List[Dict]:
    manifest = root / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"manifest.jsonl not found under {root}")
    return [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]


def extract_one(task: Tuple[str, str, str, int, Tuple[int, int], bool, bool]) -> Tuple[str, str, bool, str]:
    ffmpeg_bin, mkv_path_s, out_dir_s, expected_frames, expected_wh, overwrite, verify = task
    mkv_path = Path(mkv_path_s)
    out_dir = Path(out_dir_s)
    cid = mkv_path.stem

    if not mkv_path.is_file():
        return cid, out_dir.parent.name, False, f"missing video: {mkv_path}"

    existing_ok = (
        not overwrite
        and out_dir.is_dir()
        and (out_dir / "00000000.png").is_file()
        and (out_dir / f"{expected_frames - 1:08d}.png").is_file()
        and sum(1 for _ in out_dir.glob("*.png")) == expected_frames
    )

    if not existing_ok:
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(mkv_path),
            "-pix_fmt",
            "rgb24",
            "-start_number",
            "0",
            str(out_dir / "%08d.png"),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            return cid, out_dir.parent.name, False, proc.stderr.strip() or f"ffmpeg exit {proc.returncode}"

    if verify:
        pngs = sorted(out_dir.glob("*.png"))
        if len(pngs) != expected_frames:
            return cid, out_dir.parent.name, False, f"frame count mismatch: got {len(pngs)}, expected {expected_frames}"
        for check_idx in (0, expected_frames - 1):
            p = out_dir / f"{check_idx:08d}.png"
            if not p.is_file():
                return cid, out_dir.parent.name, False, f"missing frame {p.name}"
            with Image.open(p) as im:
                if im.size != expected_wh:
                    return cid, out_dir.parent.name, False, f"size mismatch on {p.name}: got {im.size}, expected {expected_wh}"

    return cid, out_dir.parent.name, True, "skipped" if existing_ok else "extracted"


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract lossless RGB PNG frames from ReDVideo HR/LR MKVs")
    ap.add_argument("--root", default=".", help="Path to ReDVideo root containing manifest.jsonl, HR-Video/, LR-Video/")
    ap.add_argument("--splits", nargs="+", choices=["HR", "LR"], default=["HR", "LR"], help="Splits to extract")
    ap.add_argument("--clips", nargs="*", default=None, help="Optional subset of clip_ids (e.g., ReDVideo_0001)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel ffmpeg workers")
    ap.add_argument("--ffmpeg", default=None, help="Path to ffmpeg executable (defaults to PATH)")
    ap.add_argument("--overwrite", action="store_true", help="Re-extract even if frames already exist")
    ap.add_argument("--verify", action="store_true", help="Verify frame counts and (W, H) against manifest.jsonl")
    args = ap.parse_args()

    ffmpeg_bin = args.ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("Error: ffmpeg not found in PATH. Install ffmpeg or pass --ffmpeg /path/to/ffmpeg.", file=sys.stderr)
        return 1

    root = Path(args.root).resolve()
    rows = load_manifest(root)
    if args.clips:
        wanted = set(args.clips)
        rows = [r for r in rows if r["clip_id"] in wanted]

    tasks = []
    for split in args.splits:
        vid_root = root / f"{split}-Video"
        out_root = root / split
        wh_key = "hr_wh" if split == "HR" else "lr_wh"
        for r in rows:
            cid = r["clip_id"]
            tasks.append((
                ffmpeg_bin,
                str(vid_root / f"{cid}.mkv"),
                str(out_root / cid),
                int(r["frame_count"]),
                (int(r[wh_key][0]), int(r[wh_key][1])),
                bool(args.overwrite),
                bool(args.verify),
            ))

    t0 = time.time()
    ok_count, skip_count, fails = 0, 0, []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, (cid, split, ok, msg) in enumerate(pool.map(extract_one, tasks), 1):
            if ok:
                ok_count += 1
                if msg == "skipped":
                    skip_count += 1
            else:
                fails.append((split, cid, msg))
                print(f"[FAIL] {split}/{cid}: {msg}", file=sys.stderr)
            if i % 30 == 0 or i == len(tasks):
                print(f"[extract] {i}/{len(tasks)} done (ok={ok_count}, skipped={skip_count}, failed={len(fails)}, {time.time()-t0:.1f}s)")

    if fails:
        print(f"Extraction finished with {len(fails)} error(s).", file=sys.stderr)
        return 1
    print(f"All {ok_count} video(s) ready in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
