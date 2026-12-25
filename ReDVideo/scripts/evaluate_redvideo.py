#!/usr/bin/env python3
"""ReDVideo benchmark evaluation script (ReSPoD, AAAI 2027).

Implements the Table 1 evaluation protocol:
  Text (8 metrics, clip-macro averaged over 90 text + mixed clips):
    NED-All, NED-TS, Exact, Erasure (GT-crop unreadable rate: empty or 1-NED < 0.2),
    Halluc. (full-frame spotting at IoU=0.5 with in-scope s >= 6 LR px filter,
             HR-reference ignore injection, symmetric IoU >= 0.3 & text union absorption),
    TextTC  (adjacent tracked pairs with at least one non-empty prediction, 1-NED),
    BoxTC   (1 - min(1, 0.5*d_center + 0.5*d_size) on matched SR boxes along (shot_id, track_id)),
    StrokeQ (luminance gradient-magnitude cosine similarity on tight GT text crops).
  Face (8 metrics, clip-macro averaged over 90 face + mixed clips):
    ID-Sim  (ArcFace cosine similarity on matched faces at IoU=0.3),
    LM-Err  (5-pt RetinaFace landmark L2 error normalized by GT IOD, IOD >= 2 HR px),
    Det-Conf (RetinaFace detection confidence on matched faces, det_thresh=0.35),
    Face-Hall. (full-frame spotting at IoU=0.3 with in-scope h >= 12 LR px filter,
                HR-reference ignore injection & symmetric IoU >= 0.3 absorption),
    TS-Recall (TP_TS / GT_TS on valid tiny/small faces, 12 <= h < 32 LR px),
    LPIPS-F, DISTS-F (pyiqa over all valid GT face crops, each box expanded by 1.3x around its center and resized to 256x256),
    E_w (0.20*L1_Y + 0.40*(1 - SSIM_block) + 0.40*(1 - GradCos) on tight GT face crops).

Usage:
    python scripts/evaluate_redvideo.py \\
        --data-root . \\
        --sr-root /path/to/sr_outputs \\
        --output-dir ./eval_results/my_method \\
        --cache-dir ./eval_cache \\
        --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import redvideo_dataset as RV  # noqa: E402

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

TEXT_MIN_SHORT_SIDE_HR = 24.0  # s >= 6 LR px at 4x
FACE_MIN_HEIGHT_HR = 48.0      # h >= 12 LR px at 4x
OCR_IOU_THRESH = 0.5
OCR_IGNORE_OVERLAP = 0.5
OCR_CROP_PAD_RATIO = 0.10
OCR_CROP_MIN_PAD_PX = 2
FACE_IOU_THRESH = 0.3
FACE_IGNORE_OVERLAP = 0.5
FACE_DET_THRESH = 0.35
FACE_DET_SIZE = (640, 640)
FACE_ROI_EXPAND = 1.3
FACE_ROI_SIZE = 256
SYM_IGNORE_IOU = 0.3
MIN_IOD_HR = 2.0

TEXT_METRICS = [
    ("ned_all", "NED-All", "up"),
    ("ned_ts", "NED-TS", "up"),
    ("exact", "Exact", "up"),
    ("erasure", "Erasure", "down"),
    ("halluc", "Halluc.", "down"),
    ("text_tc", "TextTC", "up"),
    ("box_tc", "BoxTC", "up"),
    ("stroke_q", "StrokeQ", "up"),
]
FACE_METRICS = [
    ("id_sim", "ID-Sim", "up"),
    ("lm_err", "LM-Err", "down"),
    ("det_conf", "Det-Conf", "up"),
    ("face_hall", "Face-Hall.", "down"),
    ("ts_recall", "TS-Recall", "up"),
    ("lpips_f", "LPIPS-F", "down"),
    ("dists_f", "DISTS-F", "down"),
    ("e_w", "E_w", "down"),
]


# ---------------------------------------------------------------------------
# Pure mathematical helpers
# ---------------------------------------------------------------------------

def detect_script(text: str) -> str:
    return "cjk" if _CJK_RE.search(text or "") else "latin"


def ned_score(gt: str, pred: str, *, case_sensitive: bool = True) -> float:
    g = (gt or "").strip()
    p = (pred or "").strip()
    if not case_sensitive:
        g, p = g.lower(), p.lower()
    if not g:
        return math.nan
    return 1.0 - float(RV.edit_distance(g, p)) / float(max(len(g), len(p), 1))


def quad_to_xyxy(quad: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    arr = np.asarray(quad, dtype=np.float64)
    return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())


def text_short_side_hr(quad: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(quad, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        return 0.0
    if pts.shape[0] == 4:
        e01 = float(np.linalg.norm(pts[1] - pts[0]))
        e23 = float(np.linalg.norm(pts[3] - pts[2]))
        e12 = float(np.linalg.norm(pts[2] - pts[1]))
        e30 = float(np.linalg.norm(pts[0] - pts[3]))
        return min(0.5 * (e01 + e23), 0.5 * (e12 + e30))
    if pts.shape[0] == 3:
        return min(float(pts[:, 0].max() - pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min()))
    rect = cv2.minAreaRect(pts.astype(np.float32))
    return float(min(rect[1][0], rect[1][1]))


def face_height_hr(xyxy: Sequence[float]) -> float:
    return float(xyxy[3]) - float(xyxy[1])


def padded_crop_rgb(
    rgb: np.ndarray,
    xyxy: Sequence[float],
    *,
    pad_ratio: float = 0.0,
    min_pad_px: int = 0,
    expand_scale: Optional[float] = None,
) -> np.ndarray:
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in xyxy]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    if expand_scale is not None and expand_scale > 1.0:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        nw, nh = bw * expand_scale, bh * expand_scale
        x0, y0, x1, y1 = cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh
    elif pad_ratio > 0.0 or min_pad_px > 0:
        px = max(float(min_pad_px), bw * pad_ratio)
        py = max(float(min_pad_px), bh * pad_ratio)
        x0, y0, x1, y1 = x0 - px, y0 - py, x1 + px, y1 + py
    ix0 = max(0, min(W - 1, math.floor(x0)))
    iy0 = max(0, min(H - 1, math.floor(y0)))
    ix1 = max(ix0 + 1, min(W, math.ceil(x1)))
    iy1 = max(iy0 + 1, min(H, math.ceil(y1)))
    return rgb[iy0:iy1, ix0:ix1]


def _luminance(rgb: np.ndarray) -> np.ndarray:
    img = rgb.astype(np.float32) / 255.0
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def _block_ssim(x: np.ndarray, y: np.ndarray, block_size: int = 16) -> float:
    height, width = x.shape
    scores = []
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    for top in range(0, height, block_size):
        for left in range(0, width, block_size):
            xb = x[top:min(top + block_size, height), left:min(left + block_size, width)]
            yb = y[top:min(top + block_size, height), left:min(left + block_size, width)]
            if min(xb.shape) < 4:
                continue
            mx, my = float(xb.mean()), float(yb.mean())
            vx, vy = float(((xb - mx) ** 2).mean()), float(((yb - my) ** 2).mean())
            cov = float(((xb - mx) * (yb - my)).mean())
            num = (2.0 * mx * my + c1) * (2.0 * cov + c2)
            den = (mx * mx + my * my + c1) * (vx + vy + c2)
            scores.append(max(0.0, min(1.0, num / max(den, 1e-12))))
    return float(np.mean(scores)) if scores else math.nan


def _stroke_luminance(rgb: np.ndarray) -> np.ndarray:
    return (
        0.299 * rgb[..., 0].astype(np.float32)
        + 0.587 * rgb[..., 1].astype(np.float32)
        + 0.114 * rgb[..., 2].astype(np.float32)
    ) / 255.0


def gradient_magnitude_cosine(sr_rgb: np.ndarray, hr_rgb: np.ndarray) -> float:
    if sr_rgb.shape != hr_rgb.shape or sr_rgb.ndim != 3 or sr_rgb.shape[2] != 3 or min(sr_rgb.shape[:2]) < 3:
        return math.nan
    sr_y, hr_y = _stroke_luminance(sr_rgb), _stroke_luminance(hr_rgb)

    def _mag(img: np.ndarray) -> np.ndarray:
        gx = np.zeros_like(img)
        gy = np.zeros_like(img)
        gx[:, :-1] = img[:, 1:] - img[:, :-1]
        gy[:-1, :] = img[1:, :] - img[:-1, :]
        return np.sqrt(gx * gx + gy * gy).reshape(-1)

    ms, mh = _mag(sr_y), _mag(hr_y)
    ns, nh = float(np.linalg.norm(ms)), float(np.linalg.norm(mh))
    if ns < 1e-8 and nh < 1e-8:
        return 1.0
    if ns < 1e-8 or nh < 1e-8:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(ms, mh)) / (ns * nh))))


def paired_roi_quality(sr_rgb: np.ndarray, hr_rgb: np.ndarray) -> float:
    if sr_rgb.shape != hr_rgb.shape or sr_rgb.ndim != 3 or sr_rgb.shape[2] != 3 or min(sr_rgb.shape[:2]) < 4:
        return math.nan
    if np.array_equal(sr_rgb, hr_rgb):
        return 1.0
    sr_y, hr_y = _luminance(sr_rgb), _luminance(hr_rgb)
    pix_sim = 1.0 - float(np.mean(np.abs(sr_y - hr_y)))
    ssim_val = _block_ssim(sr_y, hr_y)
    edge_sim = gradient_magnitude_cosine(sr_rgb, hr_rgb)
    if not (math.isfinite(ssim_val) and math.isfinite(edge_sim)):
        return math.nan
    return max(0.0, min(1.0, 0.20 * pix_sim + 0.40 * ssim_val + 0.40 * edge_sim))


def box_temporal_consistency(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = [float(v) for v in box_a]
    bx0, by0, bx1, by1 = [float(v) for v in box_b]
    wa, ha = max(1e-6, ax1 - ax0), max(1e-6, ay1 - ay0)
    wb, hb = max(1e-6, bx1 - bx0), max(1e-6, by1 - by0)
    cxa, cya = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
    cxb, cyb = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    diag = max(1e-6, math.hypot(0.5 * (wa + wb), 0.5 * (ha + hb)))
    center_drift = math.hypot(cxa - cxb, cya - cyb) / diag
    size_drift = 0.5 * (abs(wa - wb) / max(wa, wb) + abs(ha - hb) / max(ha, hb))
    return float(max(0.0, 1.0 - min(1.0, 0.5 * center_drift + 0.5 * size_drift)))


def landmark_error_iod(kps_sr: np.ndarray, kps_hr: np.ndarray, min_iod_hr: float = MIN_IOD_HR) -> float:
    sr = np.asarray(kps_sr, dtype=np.float64)
    hr = np.asarray(kps_hr, dtype=np.float64)
    if sr.shape != (5, 2) or hr.shape != (5, 2) or not (np.isfinite(sr).all() and np.isfinite(hr).all()):
        return math.nan
    d_iod = float(np.linalg.norm(hr[0] - hr[1]))
    if not math.isfinite(d_iod) or d_iod < min_iod_hr:
        return math.nan
    return float(np.mean(np.linalg.norm(sr - hr, axis=1)) / d_iod)


def l2_normalize(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    return arr / norm


def _poly_of(kind: str, item: Dict[str, Any]) -> np.ndarray:
    if kind == "text":
        return np.asarray(item["quad_hr"], dtype=np.float32)
    x0, y0, x1, y1 = [float(v) for v in item["xyxy_hr"]]
    return np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def _union_absorbed(pred_poly: np.ndarray, ignored_polys: Sequence[np.ndarray], img_hw: Tuple[int, int]) -> bool:
    H, W = int(img_hw[0]), int(img_hw[1])
    xs, ys = pred_poly[:, 0], pred_poly[:, 1]
    x0, y0 = max(0, int(math.floor(float(xs.min())))), max(0, int(math.floor(float(ys.min()))))
    x1, y1 = min(W, int(math.ceil(float(xs.max())))), min(H, int(math.ceil(float(ys.max()))))
    if x1 <= x0 or y1 <= y0:
        return False
    h, w = y1 - y0, x1 - x0
    pred_mask = np.zeros((h, w), dtype=np.uint8)
    hull = cv2.convexHull(pred_poly.astype(np.float32))
    cv2.fillConvexPoly(pred_mask, (hull.reshape(-1, 2) - np.asarray([x0, y0], np.float32)).astype(np.int32), 1)
    pred_px = int(pred_mask.sum())
    if pred_px <= 0:
        return False
    ign_mask = np.zeros((h, w), dtype=np.uint8)
    for gp in ignored_polys:
        if gp[:, 0].max() < x0 or gp[:, 0].min() >= x1 or gp[:, 1].max() < y0 or gp[:, 1].min() >= y1:
            continue
        gh = cv2.convexHull(gp.astype(np.float32))
        cv2.fillConvexPoly(ign_mask, (gh.reshape(-1, 2) - np.asarray([x0, y0], np.float32)).astype(np.int32), 1)
    return (int(np.count_nonzero(pred_mask & ign_mask)) / max(pred_px, 1)) >= 0.5


def spotting_protocol_counts(
    rec: Dict[str, Any],
    sr_preds: Sequence[Dict[str, Any]],
    hr_extra_ignores: Sequence[Dict[str, Any]],
    *,
    kind: str,
    img_hw: Tuple[int, int],
    iou_threshold: float,
    ignore_overlap: float,
    sym_iou_threshold: float = SYM_IGNORE_IOU,
) -> Dict[str, Any]:
    aug = {"annotations": list(rec["annotations"]) + list(hr_extra_ignores)}
    sp = RV.spotting_counts(aug, sr_preds, kind=kind, iou_threshold=iou_threshold, ignore_overlap=ignore_overlap)
    ignored_anns = [a for a in aug["annotations"] if a["kind"] == kind and a.get("ignore", False)]
    ignored_polys = [_poly_of(kind, a) for a in ignored_anns]

    used_pred = {j for _, j in sp["matched_pairs"]}
    fp_sym = 0
    for j, p in enumerate(sr_preds):
        if j in used_pred:
            continue
        # Size-domain in-scope filter matching annotation protocol
        if kind == "text" and text_short_side_hr(p["quad_hr"]) < TEXT_MIN_SHORT_SIDE_HR:
            continue
        if kind == "face" and face_height_hr(p["xyxy_hr"]) < FACE_MIN_HEIGHT_HR:
            continue
        poly = _poly_of(kind, p)
        ap = max(abs(float(cv2.contourArea(poly))), 1e-6)
        hull_p = cv2.convexHull(poly)
        absorbed = False
        for gp in ignored_polys:
            ag = max(abs(float(cv2.contourArea(gp))), 1e-6)
            inter, _ = cv2.intersectConvexConvex(hull_p, cv2.convexHull(gp))
            inter_f = float(inter)
            if inter_f <= 0.0:
                continue
            iou = inter_f / max(ap + ag - inter_f, 1e-6)
            if (inter_f / ap) >= ignore_overlap or iou >= sym_iou_threshold:
                absorbed = True
                break
        if not absorbed and kind == "text" and _union_absorbed(poly, ignored_polys, img_hw):
            absorbed = True
        if not absorbed:
            fp_sym += 1

    return {
        "TP": int(sp["TP"]),
        "FP": int(fp_sym),
        "FN": int(sp["FN"]),
        "TS_TP": int(sp["TS_TP"]),
        "TS_FN": int(sp["TS_FN"]),
        "matched_pairs": sp["matched_pairs"],
    }


def _acc_init() -> Dict[str, Any]:
    return {"sum": 0.0, "count": 0}


def _acc_add(acc: Dict[str, Any], value: float) -> None:
    if value is not None and math.isfinite(value):
        acc["sum"] += float(value)
        acc["count"] += 1


def _acc_mean(acc: Dict[str, Any]) -> Optional[float]:
    return (acc["sum"] / acc["count"]) if acc["count"] > 0 else None


def _rate(num: int, den: int) -> Optional[float]:
    return (float(num) / float(den)) if den > 0 else None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Evaluator engines (loaded once per process)
# ---------------------------------------------------------------------------

class OCREvaluator:
    def __init__(self, device: str = "cuda", model_dir: Optional[str] = None) -> None:
        from paddlex import create_model  # type: ignore

        px_dev = "gpu:0" if device.startswith("cuda") else "cpu"

        def _load(name: str):
            kwargs: Dict[str, Any] = {"device": px_dev, "engine_config": {"run_mode": "paddle"}}
            if model_dir:
                sub = Path(model_dir) / name
                if not sub.is_dir():
                    raise FileNotFoundError(f"Missing offline PaddleOCR model directory: {sub}")
                kwargs["model_dir"] = str(sub)
            return create_model(name, **kwargs)

        self._det = _load("PP-OCRv6_medium_det")
        self._rec_cjk = _load("PP-OCRv5_server_rec")
        self._rec_latin = _load("en_PP-OCRv5_mobile_rec")

    def detect_full_frame(self, rgb: np.ndarray) -> List[Dict[str, Any]]:
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        preds: List[Dict[str, Any]] = []
        for res in self._det.predict(bgr):
            payload = getattr(res, "json", None) or (res if isinstance(res, dict) else {})
            if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
                payload = payload["res"]
            polys = payload.get("dt_polys") or []
            scores = payload.get("dt_scores") or [1.0] * len(polys)
            for poly, sc in zip(polys, scores):
                pts = np.asarray(poly, dtype=np.float32)
                if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] == 2:
                    preds.append({"quad_hr": pts.tolist(), "score": float(sc)})
        return preds

    def recognize_crops(self, crops_rgb: List[np.ndarray], scripts: List[str]) -> List[Tuple[str, float]]:
        if not crops_rgb:
            return []
        out: List[Tuple[str, float]] = [("", 0.0)] * len(crops_rgb)
        groups: Dict[str, List[Tuple[int, np.ndarray]]] = {"cjk": [], "latin": []}
        for idx, (crop, sc) in enumerate(zip(crops_rgb, scripts)):
            if crop.size == 0 or min(crop.shape[:2]) < 2:
                continue
            groups["cjk" if sc == "cjk" else "latin"].append((idx, np.ascontiguousarray(crop[..., ::-1])))
        for grp, model in (("cjk", self._rec_cjk), ("latin", self._rec_latin)):
            items = groups[grp]
            if not items:
                continue
            indices = [i for i, _ in items]
            raw = list(model.predict([im for _, im in items]))
            for i, res in zip(indices, raw):
                payload = getattr(res, "json", None) or (res if isinstance(res, dict) else {})
                if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
                    payload = payload["res"]
                txt = str(payload.get("rec_text") or "").strip()
                sc = float(payload.get("rec_score") or 0.0)
                out[i] = (txt, sc if (txt and math.isfinite(sc)) else 0.0)
        return out


class FaceEvaluator:
    def __init__(self, device: str = "cuda", model_root: Optional[str] = None) -> None:
        from insightface.app import FaceAnalysis  # type: ignore

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        kwargs: Dict[str, Any] = {"name": "buffalo_l", "providers": providers}
        if model_root:
            kwargs["root"] = str(model_root)
        self.app = FaceAnalysis(**kwargs)
        self.app.prepare(ctx_id=0 if device.startswith("cuda") else -1, det_size=FACE_DET_SIZE, det_thresh=FACE_DET_THRESH)
        self._rec_model = self.app.models.get("recognition")

    def detect_full_frame(self, rgb: np.ndarray) -> List[Dict[str, Any]]:
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        preds: List[Dict[str, Any]] = []
        for f in self.app.get(bgr):
            bbox = np.asarray(f.bbox, dtype=np.float64).reshape(4)
            kps = np.asarray(f.kps, dtype=np.float64).reshape(5, 2) if getattr(f, "kps", None) is not None else None
            emb_raw = getattr(f, "normed_embedding", None)
            if emb_raw is None:
                emb_raw = getattr(f, "embedding", None)
            preds.append({
                "xyxy_hr": bbox.tolist(),
                "score": float(getattr(f, "det_score", 0.0)),
                "kps": kps,
                "embedding": l2_normalize(emb_raw),
            })
        return preds

    def embed_guided_crop(
        self,
        rgb: np.ndarray,
        xyxy: Sequence[float],
        landmarks_hr: Optional[Sequence[Sequence[float]]] = None,
    ) -> Optional[np.ndarray]:
        if self._rec_model is None:
            return None
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        if landmarks_hr is not None:
            try:
                from insightface.utils import face_align  # type: ignore

                kps = np.asarray(landmarks_hr, dtype=np.float32).reshape(5, 2)
                aligned = face_align.norm_crop(bgr, landmark=kps, image_size=112)
                return l2_normalize(self._rec_model.get_feat(aligned))
            except Exception:
                pass
        crop = padded_crop_rgb(rgb, xyxy, expand_scale=1.2)
        if crop.size == 0 or min(crop.shape[:2]) < 8:
            return None
        crop_bgr = cv2.resize(crop[..., ::-1], (112, 112), interpolation=cv2.INTER_CUBIC)
        try:
            return l2_normalize(self._rec_model.get_feat(crop_bgr))
        except Exception:
            return None


class PerceptualEvaluator:
    def __init__(self, device: str = "cuda", torch_home: Optional[str] = None) -> None:
        if torch_home:
            os.environ["TORCH_HOME"] = str(torch_home)
        import torch
        import pyiqa  # type: ignore

        self.torch = torch
        self.device = torch.device("cuda:0" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        self.lpips = pyiqa.create_metric("lpips", device=self.device)
        self.dists = pyiqa.create_metric("dists", device=self.device)

    def score_roi_pairs(
        self,
        sr_crops: List[np.ndarray],
        hr_crops: List[np.ndarray],
        target_size: int = FACE_ROI_SIZE,
    ) -> Tuple[List[float], List[float]]:
        if not sr_crops:
            return [], []
        sr_batch, hr_batch, valid_idx = [], [], []
        for idx, (s, h) in enumerate(zip(sr_crops, hr_crops)):
            if s.size == 0 or h.size == 0 or min(s.shape[:2]) < 4 or min(h.shape[:2]) < 4:
                continue
            s_rs = cv2.resize(s, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
            h_rs = cv2.resize(h, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
            sr_batch.append(np.transpose(s_rs.astype(np.float32) / 255.0, (2, 0, 1)))
            hr_batch.append(np.transpose(h_rs.astype(np.float32) / 255.0, (2, 0, 1)))
            valid_idx.append(idx)
        lp_out = [math.nan] * len(sr_crops)
        di_out = [math.nan] * len(sr_crops)
        if not valid_idx:
            return lp_out, di_out
        with self.torch.no_grad():
            ts = self.torch.from_numpy(np.stack(sr_batch, axis=0)).to(self.device)
            th = self.torch.from_numpy(np.stack(hr_batch, axis=0)).to(self.device)
            lp = self.lpips(ts, th).reshape(-1).detach().cpu().numpy()
            di = self.dists(ts, th).reshape(-1).detach().cpu().numpy()
        for k, orig_i in enumerate(valid_idx):
            lp_out[orig_i] = float(lp[k])
            di_out[orig_i] = float(di[k])
        return lp_out, di_out


# ---------------------------------------------------------------------------
# Reusable HR reference caches (computed ONCE per clip across all methods)
# ---------------------------------------------------------------------------

def load_or_build_hr_caches(
    clip_id: str,
    dataset: RV.ReDVideo,
    ocr_engine: OCREvaluator,
    face_engine: FaceEvaluator,
    cache_dir: Path,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    hr_det_path = cache_dir / "hr_det_cache" / f"{clip_id}.json"
    gt_face_path = cache_dir / "gt_face_cache" / f"{clip_id}.npz"

    if hr_det_path.is_file() and gt_face_path.is_file():
        hr_dets = json.loads(hr_det_path.read_text(encoding="utf-8"))
        data = np.load(str(gt_face_path), allow_pickle=False)
        gt_faces: Dict[str, Dict[str, Any]] = {}
        for i, aid in enumerate(data["ann_ids"].tolist()):
            gt_faces[str(aid)] = {
                "embedding": data["embeddings"][i] if bool(data["has_embedding"][i]) else None,
                "kps": data["kps"][i] if bool(data["has_kps"][i]) else None,
            }
        return hr_dets, gt_faces

    row = dataset.row(clip_id)
    hr_dets = {}
    ann_ids: List[str] = []
    embs_list: List[np.ndarray] = []
    has_emb_list: List[bool] = []
    kps_list: List[np.ndarray] = []
    has_kps_list: List[bool] = []

    for sample in dataset.frames(row, load_images=True, load_lr=False):
        fidx = int(sample["frame"])
        rec = sample["record"]
        hr_rgb = sample["HR"]
        gt_t = RV.targets(rec, "text")
        gt_f = RV.targets(rec, "face")
        run_t = (row["focus"] in ("text", "mixed")) or bool(gt_t)
        run_f = (row["focus"] in ("face", "mixed")) or bool(gt_f)

        t_quads: List[List[List[float]]] = []
        f_boxes: List[List[float]] = []

        if run_t:
            t_preds = ocr_engine.detect_full_frame(hr_rgb)
            t_quads = [[[round(float(x), 2), round(float(y), 2)] for x, y in p["quad_hr"]] for p in t_preds]

        if run_f:
            f_preds = face_engine.detect_full_frame(hr_rgb)
            f_boxes = [[round(float(v), 2) for v in p["xyxy_hr"][:4]] for p in f_preds]
            if gt_f:
                sp = RV.spotting_counts(rec, f_preds, kind="face", iou_threshold=FACE_IOU_THRESH, ignore_overlap=FACE_IGNORE_OVERLAP)
                matched = {gi: pi for gi, pi in sp["matched_pairs"]}
                for gi, g in enumerate(gt_f):
                    aid = str(g.get("annotation_id") or f"face:{fidx}:{gi}")
                    emb, kps = None, None
                    if gi in matched:
                        p = f_preds[matched[gi]]
                        emb = p["embedding"]
                        kps = p["kps"]
                    if emb is None:
                        emb = face_engine.embed_guided_crop(hr_rgb, g["xyxy_hr"], g.get("landmarks_hr"))
                    if kps is None and g.get("landmarks_hr") is not None:
                        kps = np.asarray(g["landmarks_hr"], dtype=np.float64).reshape(5, 2)
                    ann_ids.append(aid)
                    embs_list.append(emb.astype(np.float32) if emb is not None else np.zeros((512,), dtype=np.float32))
                    has_emb_list.append(emb is not None)
                    kps_list.append(kps.astype(np.float32) if kps is not None else np.zeros((5, 2), dtype=np.float32))
                    has_kps_list.append(kps is not None)

        hr_dets[str(fidx)] = {"text_quads": t_quads, "face_xyxys": f_boxes}

    _atomic_write_text(hr_det_path, json.dumps(hr_dets, ensure_ascii=False) + "\n")
    gt_face_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = gt_face_path.with_name(f".{gt_face_path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        str(tmp_npz),
        ann_ids=np.asarray(ann_ids, dtype="<U64"),
        embeddings=np.stack(embs_list, axis=0) if embs_list else np.zeros((0, 512), dtype=np.float32),
        has_embedding=np.asarray(has_emb_list, dtype=bool),
        kps=np.stack(kps_list, axis=0) if kps_list else np.zeros((0, 5, 2), dtype=np.float32),
        has_kps=np.asarray(has_kps_list, dtype=bool),
    )
    os.replace(str(tmp_npz), str(gt_face_path))

    gt_faces = {
        aid: {
            "embedding": embs_list[i] if has_emb_list[i] else None,
            "kps": kps_list[i] if has_kps_list[i] else None,
        }
        for i, aid in enumerate(ann_ids)
    }
    return hr_dets, gt_faces


# ---------------------------------------------------------------------------
# Per-clip 16-metric scoring
# ---------------------------------------------------------------------------

def score_clip(
    clip_id: str,
    dataset: RV.ReDVideo,
    sr_root: Path,
    ocr_engine: OCREvaluator,
    face_engine: FaceEvaluator,
    perc_engine: PerceptualEvaluator,
    cache_dir: Path,
) -> Dict[str, Any]:
    t0 = time.time()
    row = dataset.row(clip_id)
    sr_dir = sr_root / clip_id
    if not sr_dir.is_dir():
        raise FileNotFoundError(f"SR clip directory missing: {sr_dir}")

    hr_dets, gt_face_ref = load_or_build_hr_caches(clip_id, dataset, ocr_engine, face_engine, cache_dir)
    img_hw = (int(row["hr_wh"][1]), int(row["hr_wh"][0]))

    accs: Dict[str, Dict[str, Any]] = defaultdict(_acc_init)
    counts: Dict[str, int] = defaultdict(int)
    prev_text_rec: Dict[Tuple[int, str], Tuple[int, str]] = {}
    prev_text_box: Dict[Tuple[int, str], Tuple[int, Tuple[float, float, float, float]]] = {}

    n_frames = 0
    for sample in dataset.frames(row, load_images=True, load_lr=False):
        fidx = int(sample["frame"])
        shot_id = int(sample["shot_id"])
        rec = sample["record"]
        hr_rgb = sample["HR"]

        sr_path = sr_dir / f"{fidx:08d}.png"
        sr_bgr = cv2.imread(str(sr_path), cv2.IMREAD_COLOR)
        if sr_bgr is None:
            raise FileNotFoundError(f"Unreadable SR frame: {sr_path}")
        sr_rgb = cv2.cvtColor(sr_bgr, cv2.COLOR_BGR2RGB)
        if sr_rgb.shape != hr_rgb.shape:
            raise ValueError(f"{clip_id} frame {fidx}: SR shape {sr_rgb.shape} != HR shape {hr_rgb.shape}")

        n_frames += 1
        gm = RV.sr_metrics(hr_rgb, sr_rgb, border=4)
        if math.isfinite(gm["PSNR-Y"]):
            _acc_add(accs["psnr_y"], gm["PSNR-Y"])
        if math.isfinite(gm["SSIM-Y"]):
            _acc_add(accs["ssim_y"], gm["SSIM-Y"])

        gt_texts = RV.targets(rec, "text")
        gt_faces = RV.targets(rec, "face")
        hf = hr_dets.get(str(fidx)) or {}

        # 1) Text block
        if (row["focus"] in ("text", "mixed")) or bool(gt_texts):
            sr_t_preds = ocr_engine.detect_full_frame(sr_rgb)
            hr_t_ign = [{"kind": "text", "ignore": True, "quad_hr": q} for q in (hf.get("text_quads") or [])]
            sp_t = spotting_protocol_counts(
                rec, sr_t_preds, hr_t_ign,
                kind="text", img_hw=img_hw,
                iou_threshold=OCR_IOU_THRESH, ignore_overlap=OCR_IGNORE_OVERLAP,
            )
            counts["text_gt"] += len(gt_texts)
            counts["text_tp"] += sp_t["TP"]
            counts["text_fp"] += sp_t["FP"]
            counts["text_fn"] += sp_t["FN"]
            matched_t = {gi: pi for gi, pi in sp_t["matched_pairs"]}

            crops_sr = [
                padded_crop_rgb(sr_rgb, quad_to_xyxy(g["quad_hr"]), pad_ratio=OCR_CROP_PAD_RATIO, min_pad_px=OCR_CROP_MIN_PAD_PX)
                for g in gt_texts
            ]
            scripts = [detect_script(str(g.get("transcription", ""))) for g in gt_texts]
            rec_preds = ocr_engine.recognize_crops(crops_sr, scripts)

            for gi, (g, (pred_txt, _)) in enumerate(zip(gt_texts, rec_preds)):
                gt_txt = str(g["transcription"]).strip()
                nv = ned_score(gt_txt, pred_txt, case_sensitive=True)
                ex = 1.0 if pred_txt.strip() == gt_txt else 0.0
                er = 1.0 if (not pred_txt.strip() or (math.isfinite(nv) and nv < 0.2)) else 0.0

                _acc_add(accs["ned_all"], nv)
                if bool(g.get("target_TS", False)):
                    _acc_add(accs["ned_ts"], nv)
                _acc_add(accs["exact"], ex)
                _acc_add(accs["erasure"], er)

                sq = gradient_magnitude_cosine(RV.region_crop(sr_rgb, g, "hr"), RV.region_crop(hr_rgb, g, "hr"))
                _acc_add(accs["stroke_q"], sq)

                tid = g.get("track_id")
                if tid is not None:
                    tkey = (shot_id, str(tid))
                    if tkey in prev_text_rec and prev_text_rec[tkey][0] == fidx - 1:
                        prev_p = prev_text_rec[tkey][1]
                        if prev_p or pred_txt:
                            tc = 1.0 - float(RV.edit_distance(prev_p, pred_txt)) / float(max(len(prev_p), len(pred_txt), 1))
                            _acc_add(accs["text_tc"], tc)
                    prev_text_rec[tkey] = (fidx, pred_txt)

                    if gi in matched_t:
                        sr_xyxy = quad_to_xyxy(sr_t_preds[matched_t[gi]]["quad_hr"])
                        if tkey in prev_text_box and prev_text_box[tkey][0] == fidx - 1:
                            _acc_add(accs["box_tc"], box_temporal_consistency(prev_text_box[tkey][1], sr_xyxy))
                        prev_text_box[tkey] = (fidx, sr_xyxy)

        # 2) Face block
        if (row["focus"] in ("face", "mixed")) or bool(gt_faces):
            sr_f_preds = face_engine.detect_full_frame(sr_rgb)
            hr_f_ign = [{"kind": "face", "ignore": True, "xyxy_hr": b} for b in (hf.get("face_xyxys") or [])]
            sp_f = spotting_protocol_counts(
                rec, sr_f_preds, hr_f_ign,
                kind="face", img_hw=img_hw,
                iou_threshold=FACE_IOU_THRESH, ignore_overlap=FACE_IGNORE_OVERLAP,
            )
            counts["face_gt"] += len(gt_faces)
            counts["face_gt_ts"] += sum(1 for g in gt_faces if g.get("target_TS", False))
            counts["face_tp"] += sp_f["TP"]
            counts["face_fp"] += sp_f["FP"]
            counts["face_fn"] += sp_f["FN"]
            counts["face_ts_tp"] += sp_f["TS_TP"]
            matched_f = {gi: pi for gi, pi in sp_f["matched_pairs"]}

            sr_rois = [padded_crop_rgb(sr_rgb, g["xyxy_hr"], expand_scale=FACE_ROI_EXPAND) for g in gt_faces]
            hr_rois = [padded_crop_rgb(hr_rgb, g["xyxy_hr"], expand_scale=FACE_ROI_EXPAND) for g in gt_faces]
            lp_vals, di_vals = perc_engine.score_roi_pairs(sr_rois, hr_rois, target_size=FACE_ROI_SIZE)

            for gi, (g, lp_v, di_v) in enumerate(zip(gt_faces, lp_vals, di_vals)):
                aid = str(g.get("annotation_id") or f"face:{fidx}:{gi}")
                ref = gt_face_ref.get(aid) or {}
                ref_emb, ref_kps = ref.get("embedding"), ref.get("kps")
                if ref_kps is None and g.get("landmarks_hr") is not None:
                    ref_kps = np.asarray(g["landmarks_hr"], dtype=np.float64)

                _acc_add(accs["lpips_f"], lp_v)
                _acc_add(accs["dists_f"], di_v)
                rq = paired_roi_quality(RV.region_crop(sr_rgb, g, "hr"), RV.region_crop(hr_rgb, g, "hr"))
                if math.isfinite(rq):
                    _acc_add(accs["e_w"], 1.0 - rq)

                if gi in matched_f:
                    p = sr_f_preds[matched_f[gi]]
                    _acc_add(accs["det_conf"], p["score"])
                    if ref_emb is not None and p["embedding"] is not None:
                        _acc_add(accs["id_sim"], float(np.dot(ref_emb, p["embedding"])))
                    if ref_kps is not None and p["kps"] is not None:
                        _acc_add(accs["lm_err"], landmark_error_iod(p["kps"], ref_kps))

    if n_frames != int(row["frame_count"]):
        raise ValueError(f"{clip_id}: scored {n_frames} frames, expected {row['frame_count']}")

    metrics = {
        "ned_all": _acc_mean(accs["ned_all"]),
        "ned_ts": _acc_mean(accs["ned_ts"]),
        "exact": _acc_mean(accs["exact"]),
        "erasure": _acc_mean(accs["erasure"]),
        "halluc": _rate(counts["text_fp"], counts["text_tp"] + counts["text_fp"]),
        "text_tc": _acc_mean(accs["text_tc"]),
        "box_tc": _acc_mean(accs["box_tc"]),
        "stroke_q": _acc_mean(accs["stroke_q"]),
        "id_sim": _acc_mean(accs["id_sim"]),
        "lm_err": _acc_mean(accs["lm_err"]),
        "det_conf": _acc_mean(accs["det_conf"]),
        "face_hall": _rate(counts["face_fp"], counts["face_tp"] + counts["face_fp"]),
        "ts_recall": _rate(counts["face_ts_tp"], counts["face_gt_ts"]),
        "lpips_f": _acc_mean(accs["lpips_f"]),
        "dists_f": _acc_mean(accs["dists_f"]),
        "e_w": _acc_mean(accs["e_w"]),
        "psnr_y": _acc_mean(accs["psnr_y"]),
        "ssim_y": _acc_mean(accs["ssim_y"]),
    }
    return {
        "clip_id": clip_id,
        "focus": row["focus"],
        "tier": row["tier"],
        "primary_size_bin": row["primary_size_bin"],
        "frame_count": n_frames,
        "metrics": metrics,
        "accumulators": dict(accs),
        "counts": dict(counts),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Aggregation (Table 1 clip-macro over 90 text / 90 face clips + micro)
# ---------------------------------------------------------------------------

def aggregate_results(clip_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    text_clips = [r for r in clip_results if r["focus"] in ("text", "mixed")]
    face_clips = [r for r in clip_results if r["focus"] in ("face", "mixed")]

    def _macro(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
        vals = [r["metrics"][key] for r in rows if r["metrics"].get(key) is not None and math.isfinite(r["metrics"][key])]
        return float(np.mean(vals)) if vals else None

    def _micro_acc(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
        s = sum(r["accumulators"].get(key, {}).get("sum", 0.0) for r in rows)
        c = sum(r["accumulators"].get(key, {}).get("count", 0) for r in rows)
        return (s / c) if c > 0 else None

    def _micro_rate(rows: List[Dict[str, Any]], num_k: str, den_keys: Sequence[str]) -> Optional[float]:
        num = sum(int(r["counts"].get(num_k, 0)) for r in rows)
        den = sum(sum(int(r["counts"].get(dk, 0)) for dk in den_keys) for r in rows)
        return (float(num) / float(den)) if den > 0 else None

    macro = {k: _macro(text_clips, k) for k, _, _ in TEXT_METRICS}
    macro.update({k: _macro(face_clips, k) for k, _, _ in FACE_METRICS})
    macro["psnr_y"] = _macro(clip_results, "psnr_y")
    macro["ssim_y"] = _macro(clip_results, "ssim_y")

    micro = {
        "ned_all": _micro_acc(text_clips, "ned_all"),
        "ned_ts": _micro_acc(text_clips, "ned_ts"),
        "exact": _micro_acc(text_clips, "exact"),
        "erasure": _micro_acc(text_clips, "erasure"),
        "halluc": _micro_rate(text_clips, "text_fp", ("text_tp", "text_fp")),
        "text_tc": _micro_acc(text_clips, "text_tc"),
        "box_tc": _micro_acc(text_clips, "box_tc"),
        "stroke_q": _micro_acc(text_clips, "stroke_q"),
        "id_sim": _micro_acc(face_clips, "id_sim"),
        "lm_err": _micro_acc(face_clips, "lm_err"),
        "det_conf": _micro_acc(face_clips, "det_conf"),
        "face_hall": _micro_rate(face_clips, "face_fp", ("face_tp", "face_fp")),
        "ts_recall": _micro_rate(face_clips, "face_ts_tp", ("face_gt_ts",)),
        "lpips_f": _micro_acc(face_clips, "lpips_f"),
        "dists_f": _micro_acc(face_clips, "dists_f"),
        "e_w": _micro_acc(face_clips, "e_w"),
        "psnr_y": _micro_acc(clip_results, "psnr_y"),
        "ssim_y": _micro_acc(clip_results, "ssim_y"),
    }
    return {
        "n_clips_total": len(clip_results),
        "n_text_clips": len(text_clips),
        "n_face_clips": len(face_clips),
        "clip_macro": macro,
        "instance_micro": micro,
    }


def write_summary_files(out_dir: Path, summary: Dict[str, Any]) -> None:
    _atomic_write_text(out_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    all_m = TEXT_METRICS + FACE_METRICS + [("psnr_y", "PSNR-Y", "up"), ("ssim_y", "SSIM-Y", "up")]
    csv_lines = ["metric,label,direction,clip_macro,instance_micro"]
    md_lines = [
        "# ReDVideo Evaluation Summary",
        "",
        f"- Clips scored: **{summary['n_clips_total']}** (Text block: **{summary['n_text_clips']}** clips; Face block: **{summary['n_face_clips']}** clips)",
        "- Primary Table 1 column: **Clip-Macro**",
        "",
        "| Metric | Dir. | Clip-Macro (Table 1) | Instance-Micro |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for key, label, d in all_m:
        vm = summary["clip_macro"].get(key)
        vi = summary["instance_micro"].get(key)
        fmt = ".2f" if key == "psnr_y" else (".4f" if key == "ssim_y" else ".3f")
        sm = f"{vm:{fmt}}" if vm is not None else "N/A"
        si = f"{vi:{fmt}}" if vi is not None else "N/A"
        arrow = "↑" if d == "up" else "↓"
        csv_lines.append(f"{key},{label},{d},{'' if vm is None else f'{vm:.6f}'},{'' if vi is None else f'{vi:.6f}'}")
        md_lines.append(f"| {label} | {arrow} | {sm} | {si} |")

    _atomic_write_text(out_dir / "summary.csv", "\n".join(csv_lines) + "\n")
    _atomic_write_text(out_dir / "summary.md", "\n".join(md_lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="ReDVideo benchmark evaluation script")
    ap.add_argument("--data-root", default=".", help="Path to ReDVideo root (manifest.jsonl, HR/, annotations/)")
    ap.add_argument("--sr-root", required=True, help="Path to restored SR frames (<sr-root>/ReDVideo_XXXX/%%08d.png)")
    ap.add_argument("--output-dir", required=True, help="Directory to write per_clip/ and summary.{json,csv,md}")
    ap.add_argument("--cache-dir", default="./eval_cache", help="Reusable cache directory for HR detections & GT face refs")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Execution device")
    ap.add_argument("--clips", nargs="*", default=None, help="Optional subset of clip_ids to evaluate")
    ap.add_argument("--shard-idx", type=int, default=0, help="Shard index for multi-GPU evaluation")
    ap.add_argument("--num-shards", type=int, default=1, help="Total shards for multi-GPU evaluation")
    ap.add_argument("--resume", action="store_true", help="Skip clips whose per_clip/<clip_id>.json already exists")
    ap.add_argument("--paddle-model-dir", default=None, help="Optional offline dir containing PaddleOCR model folders")
    ap.add_argument("--insightface-root", default=None, help="Optional offline InsightFace root containing models/buffalo_l")
    ap.add_argument("--torch-home", default=None, help="Optional TORCH_HOME directory for pyiqa weights")
    args = ap.parse_args()

    dataset = RV.ReDVideo(args.data_root)
    sr_root = Path(args.sr_root).resolve()
    out_dir = Path(args.output_dir).resolve()
    per_clip_dir = out_dir / "per_clip"
    per_clip_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve()

    clip_ids = [r["clip_id"] for r in dataset.index]
    if args.clips:
        wanted = set(args.clips)
        clip_ids = [c for c in clip_ids if c in wanted]
    shard_cids = [c for i, c in enumerate(clip_ids) if i % args.num_shards == args.shard_idx]

    print(f"[ReDVideo-Eval] Loading evaluators on {args.device} (clips={len(shard_cids)}/{len(clip_ids)})...", flush=True)
    ocr_engine = OCREvaluator(device=args.device, model_dir=args.paddle_model_dir)
    face_engine = FaceEvaluator(device=args.device, model_root=args.insightface_root)
    perc_engine = PerceptualEvaluator(device=args.device, torch_home=args.torch_home)

    for idx, cid in enumerate(shard_cids, 1):
        out_json = per_clip_dir / f"{cid}.json"
        if args.resume and out_json.is_file():
            print(f"[{idx}/{len(shard_cids)}] {cid}: skipped (cached)", flush=True)
            continue
        res = score_clip(cid, dataset, sr_root, ocr_engine, face_engine, perc_engine, cache_dir)
        _atomic_write_text(out_json, json.dumps(res, ensure_ascii=False, indent=2) + "\n")
        m = res["metrics"]
        print(
            f"[{idx}/{len(shard_cids)}] {cid} ({res['focus']}, {res['frame_count']}f, {res['elapsed_sec']}s) "
            f"NED-All={m['ned_all']} ID-Sim={m['id_sim']}",
            flush=True,
        )

    # Aggregate across all completed per-clip JSONs in out_dir
    all_done = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(per_clip_dir.glob("ReDVideo_*.json"))]
    if all_done:
        summary = aggregate_results(all_done)
        write_summary_files(out_dir, summary)
        print(f"\n[ReDVideo-Eval] Summary written to {out_dir / 'summary.md'} ({len(all_done)}/{len(clip_ids)} clips):")
        print((out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
