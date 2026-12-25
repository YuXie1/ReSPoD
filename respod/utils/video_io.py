from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _natural_key(name: str):
    parts = []
    for s in re.split(r"(\d+)", Path(name).stem):
        if not s:
            continue
        parts.append((0, int(s)) if s.isdigit() else (1, s.lower()))
    return tuple(parts)


def load_frames(path) -> Tuple[torch.Tensor, float, Optional[List[str]]]:
    path = Path(path)
    if path.is_dir():
        files = sorted(
            (p for p in path.iterdir()
             if p.suffix.lower() in _IMAGE_EXTS), key=_natural_key)
        if not files:
            raise FileNotFoundError(f"No image frames found in {path}")
        frames = []
        for f in files:
            frames.append(_read_image_rgb(f))
        return (torch.stack(frames, dim=0), 25.0,
                [f.name for f in files])

    if not path.is_file():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    frames, fps = _read_video_frames(path)
    return frames, fps, None


def _read_image_rgb(file_path: Path) -> torch.Tensor:
    import cv2
    img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {file_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1)


def _read_video_frames(file_path: Path) -> Tuple[torch.Tensor, float]:
    import cv2
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {file_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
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
    return torch.stack(frames, dim=0), float(fps) if fps and fps > 0 else 25.0


def save_frames_png(frames_u8: torch.Tensor, out_dir,
                    frame_names: Optional[List[str]] = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    frames = frames_u8
    if frames.ndim == 4 and frames.shape[1] == 3:
        frames = frames.permute(0, 2, 3, 1).contiguous()
    elif frames.ndim == 3:
        frames = frames.unsqueeze(0)
    for i in range(frames.shape[0]):
        name = (frame_names[i] if frame_names and i < len(frame_names)
                else f"{i:08d}.png")
        if not name.lower().endswith(".png"):
            name = Path(name).stem + ".png"
        arr = frames[i].cpu().numpy().astype(np.uint8)
        Image.fromarray(arr).save(out_dir / name)
    return out_dir


def save_video_mp4(frames_u8: torch.Tensor, out_path,
                   fps: float = 25.0) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = frames_u8
    if frames.ndim == 4 and frames.shape[1] == 3:
        frames = frames.permute(0, 2, 3, 1).contiguous()
    elif frames.ndim == 3:
        frames = frames.unsqueeze(0)
    frames_np = frames.cpu().numpy().astype(np.uint8)

    if shutil.which("ffmpeg") is not None:
        height, width = frames_np.shape[1], frames_np.shape[2]
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(float(fps)),
            "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "16", "-preset", "medium", str(out_path),
        ]
        proc = subprocess.run(cmd, input=frames_np.tobytes(),
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            return out_path

    import cv2
    height, width = frames_np.shape[1], frames_np.shape[2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {out_path}")
    for i in range(frames_np.shape[0]):
        bgr = cv2.cvtColor(frames_np[i], cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()
    return out_path
