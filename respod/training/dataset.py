from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.utils.data

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".mpg", ".mpeg"}


def _natural_key(name: str):
    import re
    parts = []
    for s in re.split(r"(\d+)", Path(name).stem):
        if not s:
            continue
        parts.append((0, int(s)) if s.isdigit() else (1, s.lower()))
    return tuple(parts)


def _read_image_rgb_u8(file_path: Path) -> torch.Tensor:
    import cv2
    img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {file_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1)


def _read_video_frames_u8(file_path: Path) -> torch.Tensor:
    import cv2
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {file_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(torch.from_numpy(frame).permute(2, 0, 1))
    cap.release()
    if not frames:
        raise ValueError(f"No frames decoded from {file_path}")
    return torch.stack(frames, dim=0)


def _value_to_xyxy(value, scale: float = 1.0):
    """Normalize a box given as xyxy, flat 8-value quad, or 4 point pairs."""
    if value is None:
        return None
    flat = []
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (list, tuple)):
                flat.extend(float(v) for v in item)
            else:
                flat.append(float(item))
    else:
        return None
    if len(flat) == 4:
        x0, y0, x1, y1 = flat
    elif len(flat) == 8:
        xs = flat[0::2]
        ys = flat[1::2]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
    else:
        return None
    return [x0 * scale, y0 * scale, x1 * scale, y1 * scale]


def _annotation_to_xyxy(ann: dict):
    """Extract an HR-space xyxy box from a ReDVideo-style annotation."""
    for key, scale in (("xyxy_hr", 1.0), ("quad_hr", 1.0),
                       ("xyxy_lr", 4.0), ("quad_lr", 4.0)):
        box = _value_to_xyxy(ann.get(key), scale)
        if box is not None:
            return box
    return None


def _parse_record(record: dict, line_idx: int
                  ) -> Tuple[int, List[List[float]], List[List[float]]]:
    frame_idx = int(record.get("frame", line_idx))
    text_boxes: List[List[float]] = []
    face_boxes: List[List[float]] = []

    annotations = record.get("annotations")
    if isinstance(annotations, list):
        for ann in annotations:
            if not isinstance(ann, dict) or ann.get("ignore") is True:
                continue
            kind = ann.get("kind")
            box = _annotation_to_xyxy(ann)
            if box is None:
                continue
            if kind == "text":
                text_boxes.append(box)
            elif kind == "face":
                face_boxes.append(box)
    else:
        for key, target in (("text_boxes", text_boxes),
                            ("face_boxes", face_boxes)):
            for box in record.get(key) or []:
                xyxy = _value_to_xyxy(box, 1.0)
                if xyxy is not None:
                    target.append(xyxy)
    return frame_idx, text_boxes, face_boxes


class OPDVideoDataset(torch.utils.data.Dataset):
    """Clip dataset for region-wise OPD training.

    ``lr_dir`` may contain per-clip frame directories (``<clip_id>/*.png``)
    or per-clip video files (``<clip_id>.mp4`` etc.).  ``annotations_dir``
    optionally provides per-frame text/face boxes in either the ReDVideo
    layout (``<clip_id>/annotations.jsonl``) or a flat layout
    (``<clip_id>.jsonl``).  Clips without annotations train with empty
    specialist masks.
    """

    def __init__(self, lr_dir, annotations_dir=None, clip_frames: int = 17,
                 max_clips: Optional[int] = None):
        self.lr_dir = Path(lr_dir)
        self.annotations_dir = (Path(annotations_dir)
                                if annotations_dir is not None else None)
        self.clip_frames = int(clip_frames)
        if self.clip_frames < 1:
            raise ValueError("clip_frames must be >= 1")
        if not self.lr_dir.is_dir():
            raise FileNotFoundError(f"lr_dir does not exist: {self.lr_dir}")

        self._clips: List[dict] = []
        for child in sorted(self.lr_dir.iterdir(), key=lambda p: p.name):
            if child.is_dir():
                files = sorted(
                    (p for p in child.iterdir()
                     if p.suffix.lower() in _IMAGE_EXTS),
                    key=_natural_key)
                if files:
                    self._clips.append({
                        "clip_id": child.name,
                        "kind": "frames",
                        "path": child,
                        "files": files,
                    })
            elif child.suffix.lower() in _VIDEO_EXTS:
                self._clips.append({
                    "clip_id": child.stem,
                    "kind": "video",
                    "path": child,
                })
        self._clips.sort(key=lambda c: c["clip_id"])
        if max_clips is not None:
            self._clips = self._clips[: int(max_clips)]
        if not self._clips:
            raise FileNotFoundError(
                f"No clips found under {self.lr_dir}")
        self._frame_counts: Dict[str, int] = {}
        self._annotations: Dict[str, dict] = {}

    def __len__(self) -> int:
        return len(self._clips)

    def clip_ids(self) -> List[str]:
        return [c["clip_id"] for c in self._clips]

    def _clip(self, index: int) -> dict:
        return self._clips[int(index) % len(self._clips)]

    def num_frames(self, index: int) -> int:
        clip = self._clip(index)
        clip_id = clip["clip_id"]
        if clip_id not in self._frame_counts:
            if clip["kind"] == "frames":
                self._frame_counts[clip_id] = len(clip["files"])
            else:
                import cv2
                cap = cv2.VideoCapture(str(clip["path"]))
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                if count <= 0:
                    frames = _read_video_frames_u8(clip["path"])
                    count = int(frames.shape[0])
                self._frame_counts[clip_id] = count
        return self._frame_counts[clip_id]

    def _load_clip_annotations(self, clip_id: str) -> dict:
        if clip_id in self._annotations:
            return self._annotations[clip_id]
        parsed: dict = {}
        candidates = []
        if self.annotations_dir is not None:
            candidates.append(
                self.annotations_dir / clip_id / "annotations.jsonl")
            candidates.append(self.annotations_dir / f"{clip_id}.jsonl")
        for path in candidates:
            if not path.is_file():
                continue
            with open(path, "r", encoding="utf-8") as fh:
                for line_idx, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    frame_idx, text_boxes, face_boxes = _parse_record(
                        record, line_idx)
                    entry = parsed.setdefault(
                        frame_idx, {"text": [], "face": []})
                    entry["text"].extend(text_boxes)
                    entry["face"].extend(face_boxes)
            break
        self._annotations[clip_id] = parsed
        return parsed

    def window_length(self, index: int) -> int:
        return min(self.clip_frames, self.num_frames(index))

    def max_window_start(self, index: int) -> int:
        return max(0, self.num_frames(index) - self.window_length(index))

    def sample_window(self, index: int, start_frame: int) -> dict:
        clip = self._clip(index)
        clip_id = clip["clip_id"]
        total = self.num_frames(index)
        length = min(self.clip_frames, total)
        start = int(min(max(int(start_frame), 0), max(0, total - length)))
        end = start + length

        if clip["kind"] == "frames":
            files = clip["files"][start:end]
            frames = torch.stack(
                [_read_image_rgb_u8(f) for f in files], dim=0)
        else:
            all_frames = _read_video_frames_u8(clip["path"])
            frames = all_frames[start:end].contiguous()

        annotations = self._load_clip_annotations(clip_id)
        text_boxes: List[List[List[float]]] = []
        face_boxes: List[List[List[float]]] = []
        for f in range(start, end):
            entry = annotations.get(f, {"text": [], "face": []})
            text_boxes.append([list(b) for b in entry["text"]])
            face_boxes.append([list(b) for b in entry["face"]])

        return {
            "clip_id": clip_id,
            "lr_frames_u8": frames,
            "text_boxes": text_boxes,
            "face_boxes": face_boxes,
            "start_frame": int(start),
        }

    def __getitem__(self, index: int) -> dict:
        clip = self._clip(index)
        total = self.num_frames(index)
        length = min(self.clip_frames, total)
        span = max(0, total - length)
        if span <= 0:
            start = 0
        else:
            digest = hashlib.sha256(
                f"{index}:{clip['clip_id']}".encode("utf-8")).digest()
            start = int.from_bytes(digest[:8], "big") % (span + 1)
        return self.sample_window(index, start)
