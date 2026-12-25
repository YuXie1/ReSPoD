#!/usr/bin/env python3
"""Standalone VSR evaluation with pyiqa (PSNR/SSIM/LPIPS/DISTS full-reference,
CLIP-IQA/MUSIQ/MANIQA/NIQE no-reference).

Scores are averaged over frames within each dataset (frame_weighted) and
additionally reported as a per-clip macro average (clip_macro).
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

FULLREF = ("psnr", "ssim", "lpips", "dists")
NOREF = ("clipiqa", "musiq", "maniqa", "niqe")
ALL_METRICS = FULLREF + NOREF
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _natural_key(path):
    name = getattr(path, "name", None)
    if name is None:
        name = str(path)
    return [int(s) if s.isdigit() else s.lower()
            for s in re.split(r"(\d+)", name)]


def _list_images(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")
    files = [p for p in directory.iterdir()
             if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=_natural_key)


def _discover_clips(sr_dir):
    """Return {clip_id: sr_frame_paths}. Supports a dataset directory of clip
    subdirectories or a single clip directory of image frames."""
    sr_dir = Path(sr_dir)
    direct = _list_images(sr_dir)
    if direct:
        return {sr_dir.name: direct}
    clips = {}
    for child in sorted(sr_dir.iterdir(), key=_natural_key):
        if not child.is_dir() or child.name.startswith("."):
            continue
        frames = _list_images(child)
        if not frames:
            raise ValueError(f"Clip directory has no images: {child}")
        clips[child.name] = frames
    if not clips:
        raise FileNotFoundError(f"No clip subdirectories with images in {sr_dir}")
    return clips


def _resolve_gt(gt_dir, clip_id, single_clip):
    gt_dir = Path(gt_dir)
    target = gt_dir if single_clip else gt_dir / clip_id
    return _list_images(target)


def _load_frame(path, device):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return (torch.from_numpy(arr).permute(2, 0, 1)
            .unsqueeze(0).to(device))


def _build_metrics(names, args, device):
    import pyiqa
    metrics = {}
    for name in names:
        if name in ("psnr", "ssim"):
            metric = pyiqa.create_metric(
                name, crop_border=args.crop_border,
                test_y_channel=args.test_y_channel,
                color_space="rgb", device=device)
        elif name == "lpips":
            metric = pyiqa.create_metric("lpips", net="alex", device=device)
        else:
            metric = pyiqa.create_metric(name, device=device)
        if hasattr(metric, "eval"):
            metric.eval()
        metrics[name] = metric
    return metrics


def evaluate(args):
    # single-clip mode: sr_dir itself contains image frames, so --gt-dir
    # points directly at the matching GT frame directory.
    single_clip = bool(_list_images(args.sr_dir))
    clips = _discover_clips(args.sr_dir)

    metric_names = list(args.metrics) if args.metrics else \
        (list(ALL_METRICS) if args.gt_dir else list(NOREF))
    unknown = [m for m in metric_names if m not in ALL_METRICS]
    if unknown:
        raise ValueError(f"Unknown metric(s): {unknown}. "
                         f"Valid: {list(ALL_METRICS)}")
    if args.gt_dir is None and any(m in FULLREF for m in metric_names):
        raise ValueError("Full-reference metrics require --gt-dir")

    import torch
    device = torch.device(args.device)
    metrics = _build_metrics(metric_names, args, device)

    clip_results = {}
    frame_weighted = {m: [0.0, 0] for m in metric_names}   # sum, count
    clip_macro = {m: [] for m in metric_names}
    n_valid = {m: 0 for m in metric_names}
    n_invalid = {m: 0 for m in metric_names}

    for clip_id in sorted(clips, key=_natural_key):
        sr_frames = clips[clip_id]
        gt_frames = None
        if args.gt_dir:
            gt_frames = _resolve_gt(args.gt_dir, clip_id, single_clip)
            if len(gt_frames) != len(sr_frames):
                raise ValueError(
                    f"Frame count mismatch for clip {clip_id}: "
                    f"sr={len(sr_frames)} gt={len(gt_frames)}")
        clip_metric_sums = {m: 0.0 for m in metric_names}
        clip_metric_counts = {m: 0 for m in metric_names}
        for idx, sr_path in enumerate(sr_frames):
            sr_tensor = _load_frame(sr_path, device)
            gt_tensor = _load_frame(gt_frames[idx], device) \
                if gt_frames is not None else None
            for name in metric_names:
                metric = metrics[name]
                try:
                    if name in FULLREF:
                        val = _metric_value(metric, sr_tensor, gt_tensor)
                    else:
                        val = _metric_value(metric, sr_tensor)
                except Exception as exc:
                    val = float("nan")
                    print(f"[warn] {clip_id} frame {idx} {name}: {exc}",
                          file=sys.stderr)
                if math.isfinite(val):
                    frame_weighted[name][0] += val
                    frame_weighted[name][1] += 1
                    clip_metric_sums[name] += val
                    clip_metric_counts[name] += 1
                    n_valid[name] += 1
                else:
                    n_invalid[name] += 1
        clip_entry = {"n_frames": len(sr_frames), "metrics": {}}
        for name in metric_names:
            if clip_metric_counts[name] > 0:
                mean = clip_metric_sums[name] / clip_metric_counts[name]
                clip_entry["metrics"][name] = mean
                clip_macro[name].append(mean)
        clip_results[clip_id] = clip_entry
        print(f"[{clip_id}] {len(sr_frames)} frames done", flush=True)

    fw = {m: (frame_weighted[m][0] / frame_weighted[m][1]
              if frame_weighted[m][1] else float("nan"))
          for m in metric_names}
    cm = {m: (sum(clip_macro[m]) / len(clip_macro[m])
              if clip_macro[m] else float("nan"))
          for m in metric_names}

    header = f"{'metric':<10} {'frame_weighted':>15} {'clip_macro':>15} " \
             f"{'valid_frames':>13} {'clips':>6}"
    print("\n" + header)
    print("-" * len(header))
    for name in metric_names:
        print(f"{name:<10} {fw[name]:>15.6f} {cm[name]:>15.6f} "
              f"{n_valid[name]:>13} {len(clip_macro[name]):>6}")
    if any(n_invalid.values()):
        bad = {k: v for k, v in n_invalid.items() if v > 0}
        print(f"[warn] excluded non-finite frames: {bad}", file=sys.stderr)

    if args.output:
        payload = {
            "sr_dir": str(Path(args.sr_dir)),
            "gt_dir": str(Path(args.gt_dir)) if args.gt_dir else None,
            "crop_border": args.crop_border,
            "test_y_channel": bool(args.test_y_channel),
            "n_clips": len(clips),
            "frame_weighted": fw,
            "clip_macro": cm,
            "n_valid_frames": n_valid,
            "n_invalid_frames": n_invalid,
            "per_clip": clip_results,
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nWrote {out_path}")
    return fw, cm


def _metric_value(metric, *tensors):
    import torch
    with torch.no_grad():
        if len(tensors) == 2:
            out = metric(tensors[0], tensors[1])
        else:
            out = metric(tensors[0])
    if isinstance(out, dict):
        out = out.get("score", next(iter(out.values())))
    val = float(out.detach().cpu()) if hasattr(out, "detach") else float(out)
    return val


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate VSR outputs with pyiqa metrics.")
    parser.add_argument("--sr-dir", required=True,
                        help="SR output directory (dataset of clip folders "
                             "or a single clip folder of frames)")
    parser.add_argument("--gt-dir", default=None,
                        help="GT directory (matching clip folders or frames "
                             "for single-clip mode); enables full-reference "
                             "metrics")
    parser.add_argument("--metrics", default=None,
                        help="Comma-separated metric subset "
                             f"(valid: {', '.join(ALL_METRICS)})")
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--test-y-channel", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=None,
                        help="Optional JSON report path")
    args = parser.parse_args()

    if args.metrics:
        args.metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
        if not args.metrics:
            parser.error("--metrics must name at least one metric")

    try:
        evaluate(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
