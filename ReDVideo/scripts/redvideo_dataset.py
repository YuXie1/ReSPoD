#!/usr/bin/env python3
"""ReDVideo dataset reader and geometry/matching utilities.

Usage:
    python scripts/redvideo_dataset.py verify --root /path/to/ReDVideo
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def read_jsonl(path: Path | str) -> Iterator[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


class ReDVideo:
    """Variable-size, variable-length 4x paired VSR benchmark reader."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        manifest_path = self.root / "manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"ReDVideo manifest not found: {manifest_path}")
        self.index: List[Dict[str, Any]] = list(read_jsonl(manifest_path))
        self.by_id: Dict[str, Dict[str, Any]] = {row["clip_id"]: row for row in self.index}

    def __len__(self) -> int:
        return len(self.index)

    def row(self, clip: str | Dict[str, Any]) -> Dict[str, Any]:
        return clip if isinstance(clip, dict) else self.by_id[clip]

    def metadata(self, clip: str | Dict[str, Any]) -> Dict[str, Any]:
        row = self.row(clip)
        return json.loads((self.root / "annotations" / row["clip_id"] / "meta.json").read_text(encoding="utf-8"))

    def annotations(self, clip: str | Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        row = self.row(clip)
        return read_jsonl(self.root / "annotations" / row["clip_id"] / "annotations.jsonl")

    def tracks(self, clip: str | Dict[str, Any]) -> List[Dict[str, Any]]:
        row = self.row(clip)
        return json.loads((self.root / "annotations" / row["clip_id"] / "tracks.json").read_text(encoding="utf-8"))

    def frames(
        self,
        clip: str | Dict[str, Any],
        load_images: bool = True,
        load_lr: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        row = self.row(clip)
        cid = row["clip_id"]
        hr_dir = self.root / "HR" / cid
        lr_dir = self.root / "LR" / cid
        for annotation in self.annotations(row):
            index = int(annotation["frame"])
            hr_path = hr_dir / f"{index:08d}.png"
            lr_path = lr_dir / f"{index:08d}.png"
            sample: Dict[str, Any] = {
                "clip_id": cid,
                "frame": index,
                "source_frame_id": annotation["source_frame_id"],
                "pts_sec": annotation["source_pts_sec"],
                "fps": row["fps"],
                "shot_id": annotation["shot_id"],
                "record": annotation,
                "hr_path": str(hr_path),
                "lr_path": str(lr_path),
            }
            if load_images:
                h = cv2.imread(str(hr_path), cv2.IMREAD_COLOR)
                if h is None:
                    raise ValueError(f"Unreadable HR frame: {hr_path}")
                sample["HR"] = cv2.cvtColor(h, cv2.COLOR_BGR2RGB)
                if load_lr:
                    l = cv2.imread(str(lr_path), cv2.IMREAD_COLOR)
                    if l is None:
                        raise ValueError(f"Unreadable LR frame: {lr_path}")
                    sample["LR"] = cv2.cvtColor(l, cv2.COLOR_BGR2RGB)
            yield sample


def targets(record: Dict[str, Any], kind: Optional[str] = None, tiny_small: bool = False) -> List[Dict[str, Any]]:
    return [
        a for a in record["annotations"]
        if (kind is None or a["kind"] == kind)
        and not a.get("ignore", False)
        and (not tiny_small or a.get("target_TS", False))
    ]


def region_crop(rgb: np.ndarray, annotation: Dict[str, Any], grid: str = "hr") -> np.ndarray:
    if annotation["kind"] == "face":
        box = annotation["xyxy_" + grid]
    else:
        quad = np.asarray(annotation["quad_" + grid], dtype=np.float64)
        box = [quad[:, 0].min(), quad[:, 1].min(), quad[:, 0].max(), quad[:, 1].max()]
    x0, y0 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
    x1, y1 = min(rgb.shape[1], math.ceil(box[2])), min(rgb.shape[0], math.ceil(box[3]))
    return rgb[y0:y1, x0:x1]


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        new = [i]
        for j, cb in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (ca != cb)))
        row = new
    return row[-1]


def polygon_iou(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    pa = cv2.convexHull(np.asarray(a, dtype=np.float32))
    pb = cv2.convexHull(np.asarray(b, dtype=np.float32))
    area_a = abs(float(cv2.contourArea(pa)))
    area_b = abs(float(cv2.contourArea(pb)))
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    inter_f = float(inter)
    if inter_f <= 0.0:
        return 0.0
    return inter_f / max(area_a + area_b - inter_f, 1e-6)


def spotting_counts(
    record: Dict[str, Any],
    predictions: Sequence[Dict[str, Any]],
    *,
    kind: str = "text",
    iou_threshold: float = 0.5,
    ignore_overlap: float = 0.5,
) -> Dict[str, Any]:
    def polygon(item: Dict[str, Any]) -> Any:
        if kind == "text":
            return item["quad_hr"]
        x0, y0, x1, y1 = item["xyxy_hr"]
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    gt = [a for a in record["annotations"] if a["kind"] == kind and not a.get("ignore", False)]
    ignored = [a for a in record["annotations"] if a["kind"] == kind and a.get("ignore", False)]
    matches: List[tuple[int, int]] = []
    if gt and predictions:
        overlap = np.asarray([[polygon_iou(polygon(g), polygon(p)) for p in predictions] for g in gt], dtype=np.float64)
        score = (overlap >= iou_threshold).astype(np.float64) * 1000.0 + overlap
        ri, ci = linear_sum_assignment(-score)
        matches = [(int(i), int(j)) for i, j in zip(ri, ci) if overlap[i, j] >= iou_threshold]
    used_gt = {i for i, _ in matches}
    used_pred = {j for _, j in matches}
    exempt = set()
    for j, p in enumerate(predictions):
        if j in used_pred:
            continue
        poly = np.asarray(polygon(p), dtype=np.float32)
        ap = max(abs(float(cv2.contourArea(poly))), 1e-6)
        hull_p = cv2.convexHull(poly)
        for g in ignored:
            gpoly = np.asarray(polygon(g), dtype=np.float32)
            inter, _ = cv2.intersectConvexConvex(hull_p, cv2.convexHull(gpoly))
            if float(inter) / ap >= ignore_overlap:
                exempt.add(j)
                break
    ts_gt = {i for i, g in enumerate(gt) if g.get("target_TS", False)}
    return {
        "TP": len(matches),
        "FP": len(predictions) - len(used_pred) - len(exempt),
        "FN": len(gt) - len(used_gt),
        "ignored_predictions": len(exempt),
        "TS_TP": len(ts_gt & used_gt),
        "TS_FN": len(ts_gt - used_gt),
        "matched_pairs": matches,
    }


def y_channel(rgb: np.ndarray) -> np.ndarray:
    return np.tensordot(
        rgb.astype(np.float32) / 255.0,
        np.asarray([65.481, 128.553, 24.966], dtype=np.float32),
        axes=([-1], [0]),
    ) + 16.0


def ssim_y(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu1, mu2 = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    m1, m2, m12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - m1
    sigma2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - m2
    sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - m12
    value = ((2.0 * m12 + c1) * (2.0 * sigma12 + c2)) / ((m1 + m2 + c1) * (sigma1 + sigma2 + c2))
    return float(value[5:-5, 5:-5].mean())


def sr_metrics(hr: np.ndarray, sr: np.ndarray, border: int = 4) -> Dict[str, float]:
    if hr.shape != sr.shape or hr.ndim != 3 or hr.shape[2] != 3:
        raise ValueError("SR must match the complete HR RGB grid")
    if border:
        hr = hr[border:-border, border:-border]
        sr = sr[border:-border, border:-border]
    y0, y1 = y_channel(hr), y_channel(sr)
    mse_y = float(np.mean((y0 - y1) ** 2))
    mse_rgb = float(np.mean((hr.astype(np.float32) - sr.astype(np.float32)) ** 2))
    return {
        "PSNR-Y": 10.0 * math.log10(255.0 ** 2 / mse_y) if mse_y else float("inf"),
        "SSIM-Y": ssim_y(y0, y1),
        "PSNR-RGB": 10.0 * math.log10(255.0 ** 2 / mse_rgb) if mse_rgb else float("inf"),
    }


def validate_annotation(a: Dict[str, Any], width: int, height: int) -> None:
    xy = np.asarray(a["quad_hr"] if a["kind"] == "text" else np.asarray(a["xyxy_hr"]).reshape(2, 2), dtype=float)
    if not np.isfinite(xy).all() or xy[:, 0].min() < 0 or xy[:, 1].min() < 0 or xy[:, 0].max() > width or xy[:, 1].max() > height:
        raise ValueError("Annotation coordinates are outside the HR grid")
    lrxy = np.asarray(a["quad_lr"] if a["kind"] == "text" else np.asarray(a["xyxy_lr"]).reshape(2, 2), dtype=float)
    if not np.allclose(xy / 4.0, lrxy, rtol=0, atol=1e-6):
        raise ValueError("Annotation transform is not spatial 4x")
    if a["kind"] == "text":
        edges = np.linalg.norm(np.roll(lrxy, -1, axis=0) - lrxy, axis=1)
        size = float(min((edges[0] + edges[2]) / 2.0, (edges[1] + edges[3]) / 2.0))
        bounds = (6, 8, 16)
        if not a.get("ignore") and not a.get("transcription"):
            raise ValueError("Empty transcription cannot be evaluation GT")
    else:
        size = float(lrxy[1, 1] - lrxy[0, 1])
        bounds = (12, 16, 32)
    key = "short_side_lr" if a["kind"] == "text" else "height_lr"
    if not math.isclose(size, float(a[key]), abs_tol=1e-5):
        raise ValueError("Stored size differs from LR geometry")
    label = "below_target" if size < bounds[0] else "tiny" if size < bounds[1] else "small" if size < bounds[2] else "normal"
    if label != a["size_bin"] or a.get("target_TS") != (bounds[0] <= size < bounds[2] and not a.get("ignore", False)):
        raise ValueError("Size bin / TS flag violates evaluation rules")


def verify_annotations(root: Path | str) -> Dict[str, Any]:
    ds = ReDVideo(root)
    total_frames = 0
    total_anns = 0
    for row in ds.index:
        w, h = int(row["hr_wh"][0]), int(row["hr_wh"][1])
        expected = 0
        for rec in ds.annotations(row):
            if int(rec["frame"]) != expected:
                raise ValueError(f"{row['clip_id']}: expected frame {expected}, got {rec['frame']}")
            for a in rec["annotations"]:
                validate_annotation(a, w, h)
                total_anns += 1
            expected += 1
        if expected != int(row["frame_count"]):
            raise ValueError(f"{row['clip_id']}: frame count mismatch ({expected} != {row['frame_count']})")
        total_frames += expected
    return {"ok": True, "clips": len(ds), "frames": total_frames, "annotations": total_anns}


def main() -> int:
    ap = argparse.ArgumentParser(description="ReDVideo dataset reader and verifier")
    ap.add_argument("command", choices=["verify"])
    ap.add_argument("--root", default=".", help="Path to ReDVideo root directory")
    args = ap.parse_args()
    print(json.dumps(verify_annotations(args.root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
