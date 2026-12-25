#!/usr/bin/env python3
"""ReSPoD standalone inference CLI: 4x video super-resolution."""

import argparse
import multiprocessing
import os
import shutil
import socket
import sys
import traceback
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

from respod import ReSPoDPipeline
from respod.utils.video_io import (load_frames, save_frames_png,
                                   save_video_mp4)

_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _is_frame_dir(path: Path) -> bool:
    return path.is_dir() and any(
        p.suffix.lower() in _IMAGE_EXTS for p in path.iterdir())


def _iter_batch_items(input_dir: Path):
    videos = sorted(p for p in input_dir.iterdir()
                    if p.suffix.lower() in _VIDEO_EXTS)
    dirs = sorted(p for p in input_dir.iterdir()
                  if p.is_dir() and _is_frame_dir(p))
    if videos and dirs:
        raise ValueError(
            f"{input_dir} mixes video files and frame directories; "
            "keep one layout per batch directory")
    items = videos or dirs
    if not items:
        raise FileNotFoundError(f"No videos or frame directories in {input_dir}")
    for item in items:
        yield (item.stem if item.is_file() else item.name), item


def _resolve_output_mode(output: str, save_frames: bool):
    if save_frames:
        return "png"
    if output.lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm",
                                ".m4v")):
        return "video"
    return "png"


def _save_result(frames_u8, output, mode, fps, frame_names=None):
    output = Path(output)
    if mode == "video":
        return save_video_mp4(frames_u8, output, fps=fps)
    return save_frames_png(frames_u8, output, frame_names=frame_names)


def _clip_output_exists(out_target: Path, mode: str) -> bool:
    if mode == "video":
        return out_target.is_file() and out_target.stat().st_size > 0
    return (out_target.is_dir() and any(
        p.suffix.lower() == ".png" for p in out_target.iterdir()))


def _claim_clip(lock_dir: Path, clip_name: str) -> Optional[Path]:
    lock_path = lock_dir / f"{clip_name}.lock"
    for attempt in range(2):
        lock_dir.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(lock_path),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            return None
        except FileNotFoundError:
            if attempt == 1:
                raise
    with os.fdopen(fd, "w") as handle:
        handle.write(f"{socket.gethostname()}:{os.getpid()}\n")
    return lock_path


def _infer_and_save(pipeline, clip_source: Path, clip_name: str,
                    out_target: Path, params: dict):
    frames_u8, probed_fps, frame_names = load_frames(clip_source)
    out_fps = params["fps"] if params["fps"] is not None else probed_fps
    result = pipeline.super_resolve(
        frames_u8,
        num_inference_steps=params["steps"],
        flow_shift=params["flow_shift"],
        seed=params["seed"],
        chunk_frames=params["chunk_frames"],
        chunk_overlap=params["overlap"],
        clip_id=clip_name,
        seed_dataset=params["seed_dataset"],
        color_fix=params["color_fix"])
    mode = _resolve_output_mode(str(out_target), params["save_frames"])
    if mode == "png" and not out_target.exists():
        out_target.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = (out_target.parent
                   / f".{out_target.name}.tmp.{os.getpid()}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            _save_result(result, tmp_dir, mode, out_fps,
                         frame_names=frame_names)
            tmp_dir.rename(out_target)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        saved = out_target
    else:
        saved = _save_result(result, out_target, mode, out_fps,
                             frame_names=frame_names)
    print(f"[{clip_name}] {tuple(frames_u8.shape)} -> "
          f"{tuple(result.shape)} saved to {saved}", flush=True)
    return mode


def _process_clip(pipeline, clip_source: Path, clip_name: str,
                  out_target: Path, params: dict) -> None:
    mode = _resolve_output_mode(str(out_target), params["save_frames"])
    if params["skip_existing"] and _clip_output_exists(out_target, mode):
        print(f"[{clip_name}] output already exists, skipping", flush=True)
        return
    lock_path = _claim_clip(params["lock_dir"], clip_name)
    if lock_path is None:
        print(f"[{clip_name}] claimed by another worker, skipping",
              flush=True)
        return
    try:
        if params["skip_existing"] and _clip_output_exists(out_target, mode):
            print(f"[{clip_name}] output appeared, skipping", flush=True)
            return
        _infer_and_save(pipeline, clip_source, clip_name, out_target,
                        params)
    finally:
        try:
            lock_path.unlink()
        except OSError:
            pass


def _mp_worker(rank: int, queue, payload: dict) -> None:
    try:
        pipeline = ReSPoDPipeline.from_pretrained(
            payload["checkpoint_dir"],
            dit_path=payload["ckpt"],
            lora_path=payload["lora"],
            prompt_embedding_path=payload["prompt_emb"],
            vae_path=payload["vae"],
            device=f"cuda:{rank}",
            cpu_offload=payload["cpu_offload"])
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    failed = False
    while True:
        item = queue.get()
        if item is None:
            break
        clip_name, clip_path = item
        try:
            _process_clip(pipeline, Path(clip_path), clip_name,
                          Path(payload["output"]) / clip_name, payload)
        except Exception:
            failed = True
            traceback.print_exc()
            print(f"[{clip_name}] FAILED", flush=True)
    if failed:
        sys.exit(1)


def _run_batch_mp(items, output_path: Path, params: dict,
                  n_workers: int) -> None:
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    for clip_name, item in items:
        queue.put((clip_name, str(item)))
    for _ in range(n_workers):
        queue.put(None)
    procs = [
        ctx.Process(target=_mp_worker, args=(rank, queue, params),
                    name=f"respod-worker-{rank}")
        for rank in range(n_workers)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    bad = [proc.exitcode for proc in procs if proc.exitcode != 0]
    if bad:
        print(f"Batch inference failed in workers: {bad}",
              file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="ReSPoD: Region-Specialized On-Policy Distillation "
                    "for Fine-Grained Video Super-Resolution")
    parser.add_argument("--input", required=True,
                        help="Input video file, frame directory, or a "
                             "directory of videos / frame directories")
    parser.add_argument("--output", required=True,
                        help="Output .mp4 path or output directory for PNG "
                             "frames")
    parser.add_argument("--checkpoint-dir", default="./checkpoints/ReSPoD",
                        help="Directory containing respod.safetensors, "
                             "prompt_embedding.safetensors and "
                             "Wan2.2_VAE.pth (default: ./checkpoints/ReSPoD)")
    parser.add_argument("--ckpt", default=None,
                        help="Explicit path to respod.safetensors")
    parser.add_argument("--lora", default=None,
                        help="Optional LoRA checkpoint to merge into the "
                             "DiT weights")
    parser.add_argument("--prompt-emb", default=None,
                        help="Explicit path to prompt_embedding.safetensors")
    parser.add_argument("--vae", default=None,
                        help="Explicit path to Wan2.2_VAE.pth")
    parser.add_argument("--steps", type=int, default=2,
                        help="Number of UniPC inference steps (default: 2)")
    parser.add_argument("--flow-shift", type=float, default=5.0,
                        help="Flow-matching timestep shift (default: 5.0)")
    parser.add_argument("--chunk-frames", type=int, default=81,
                        help="Maximum frames per temporal window "
                             "(default: 81)")
    parser.add_argument("--overlap", type=int, default=8,
                        help="Overlapping frames linearly blended between "
                             "adjacent temporal chunks (default: 8)")
    parser.add_argument("--seed", type=int, default=28,
                        help="Base random seed (default: 28)")
    parser.add_argument("--seed-dataset", default="",
                        help="Dataset name used for per-window seed "
                             "derivation (default: empty)")
    parser.add_argument("--save-frames", action="store_true",
                        help="Always save PNG frames instead of a video")
    parser.add_argument("--fps", type=float, default=None,
                        help="Output frame rate (default: input fps or 25)")
    parser.add_argument("--no-color-fix", action="store_true",
                        help="Disable per-frame AdaIN color matching")
    parser.add_argument("--cpu-offload", action="store_true",
                        help="Offload the DiT to CPU between uses to "
                             "reduce VRAM")
    parser.add_argument("--device", default="cuda",
                        help="Device for inference (default: cuda)")
    parser.add_argument("--num-gpus", type=int, default=None,
                        help="Number of GPUs for batch inference "
                             "(default: all visible CUDA GPUs)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip clips whose output already exists "
                             "(also enables multi-node shared output)")
    args = parser.parse_args()
    if args.chunk_frames <= 0:
        parser.error("--chunk-frames must be positive")
    if args.overlap < 0 or args.overlap >= args.chunk_frames:
        parser.error("--overlap must satisfy 0 <= overlap < chunk-frames")

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    params = {
        "steps": args.steps,
        "flow_shift": args.flow_shift,
        "chunk_frames": args.chunk_frames,
        "overlap": args.overlap,
        "seed": args.seed,
        "seed_dataset": args.seed_dataset,
        "color_fix": not args.no_color_fix,
        "save_frames": args.save_frames,
        "fps": args.fps,
        "skip_existing": args.skip_existing,
        "checkpoint_dir": args.checkpoint_dir,
        "ckpt": args.ckpt,
        "lora": args.lora,
        "prompt_emb": args.prompt_emb,
        "vae": args.vae,
        "cpu_offload": args.cpu_offload,
        "output": str(output_path),
    }

    is_batch = input_path.is_dir() and not _is_frame_dir(input_path) and (
        any(p.suffix.lower() in _VIDEO_EXTS for p in input_path.iterdir())
        or any(p.is_dir() for p in input_path.iterdir()))

    if not is_batch:
        pipeline = ReSPoDPipeline.from_pretrained(
            args.checkpoint_dir,
            dit_path=args.ckpt,
            lora_path=args.lora,
            prompt_embedding_path=args.prompt_emb,
            vae_path=args.vae,
            device=args.device,
            cpu_offload=args.cpu_offload,
        )
        clip_name = (input_path.stem if input_path.is_file()
                     else input_path.name)
        mode = _resolve_output_mode(str(output_path), args.save_frames)
        if args.skip_existing and _clip_output_exists(output_path, mode):
            print(f"[{clip_name}] output already exists, skipping",
                  flush=True)
            return
        _infer_and_save(pipeline, input_path, clip_name, output_path,
                        params)
        return

    items = list(_iter_batch_items(input_path))
    output_path.mkdir(parents=True, exist_ok=True)
    lock_dir = output_path / ".locks"
    params["lock_dir"] = lock_dir

    if args.device == "cuda" and torch.cuda.is_available():
        avail = torch.cuda.device_count()
        n_workers = (avail if args.num_gpus is None
                     else max(1, min(args.num_gpus, avail)))
    else:
        n_workers = 1
    n_workers = min(n_workers, len(items))

    try:
        if n_workers <= 1:
            pipeline = ReSPoDPipeline.from_pretrained(
                args.checkpoint_dir,
                dit_path=args.ckpt,
                lora_path=args.lora,
                prompt_embedding_path=args.prompt_emb,
                vae_path=args.vae,
                device=args.device,
                cpu_offload=args.cpu_offload,
            )
            for clip_name, item in items:
                _process_clip(pipeline, item, clip_name,
                              output_path / clip_name, params)
        else:
            _run_batch_mp(items, output_path, params, n_workers)
    finally:
        try:
            lock_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
