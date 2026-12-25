#!/usr/bin/env python3
"""Region-Wise Multi-Teacher On-Policy Distillation (OPD) training."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file

from respod.models.wan_dit import ReSPoDModel
from respod.models.wan_vae import Wan22VAE
from respod.schedulers.fm_unipc import FlowUniPCMultistepScheduler
from respod.training.dataset import OPDVideoDataset
from respod.training.lora import (DEFAULT_LORA_TARGET_MODULES,
                                  apply_lora_state_to_base_state_dict,
                                  export_merged_checkpoint,
                                  inject_attention_lora, is_lora_checkpoint,
                                  load_lora_weights, save_lora_checkpoint)
from respod.training.masks import build_opd_region_masks
from respod.training.opd_loss import OPDLossWeights, region_wise_opd_loss
from respod.utils.geometry import build_sr_geometry

_SEED_MOD = 2 ** 63 - 1


def _derive_seed(base_seed: int, *parts) -> int:
    payload = json.dumps([int(base_seed), *[str(p) for p in parts]],
                         ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],
                          "big") % _SEED_MOD


def _upsample_native(native_lr: torch.Tensor,
                     target_hw) -> torch.Tensor:
    b, c, t, h, w = native_lr.shape
    flat = (native_lr.permute(0, 2, 1, 3, 4)
            .reshape(b * t, c, h, w).to(torch.bfloat16).float())
    flat = F.interpolate(flat, size=target_hw, mode="bilinear",
                         align_corners=False)
    return (flat.reshape(b, t, c, *target_hw)
            .permute(0, 2, 1, 3, 4).contiguous().to(torch.bfloat16))


def _pad_video(video: torch.Tensor, geometry, native: bool = False
               ) -> torch.Tensor:
    frames = int(video.shape[2])
    if frames < geometry.padded_frames:
        video = torch.cat(
            [video, video[:, :, -1:].expand(
                -1, -1, geometry.padded_frames - frames, -1, -1)], dim=2)
    target = geometry.native_padded_hw if native else geometry.padded_hw
    b, c, t, h, w = video.shape
    if (h, w) != target:
        flat = (video.permute(0, 2, 1, 3, 4)
                .reshape(b * t, c, h, w))
        flat = F.pad(flat, (0, target[1] - w, 0, target[0] - h),
                     mode="replicate")
        video = (flat.reshape(b, t, c, *target)
                 .permute(0, 2, 1, 3, 4).contiguous())
    return video


def _build_model_from_state(state: Dict[str, torch.Tensor]
                            ) -> ReSPoDModel:
    with torch.device("meta"):
        model = ReSPoDModel()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


class _TeacherBank:
    """Frozen teacher models supporting dense and LoRA checkpoints."""

    def __init__(self, entries: Dict[str, Optional[str]], *,
                 lora_base: Optional[str], student_init: str,
                 device: torch.device, offload_to_cpu: bool):
        self.device = device
        self.offload_to_cpu = bool(offload_to_cpu)
        self._slots: Dict[str, str] = {}
        self._models: Dict[str, ReSPoDModel] = {}
        base_cache: Dict[str, dict] = {}
        resolved_paths = []
        for slot in ("ocr", "face", "general"):
            path = entries.get(slot)
            if path is None:
                continue
            resolved = os.path.abspath(os.path.expanduser(str(path)))
            if not Path(resolved).is_file():
                raise FileNotFoundError(f"Teacher {slot}: {resolved}")
            self._slots[slot] = resolved
            resolved_paths.append(resolved)

        for path in sorted(set(resolved_paths)):
            if is_lora_checkpoint(path):
                base_path = os.path.abspath(os.path.expanduser(
                    str(lora_base or student_init)))
                if base_path not in base_cache:
                    base_cache[base_path] = load_file(base_path)
                state = apply_lora_state_to_base_state_dict(
                    base_cache[base_path], path)
            else:
                state = load_file(path)
            model = _build_model_from_state(state)
            target = "cpu" if self.offload_to_cpu else device
            model.to_device(target)
            self._models[path] = model
            del state

    @property
    def active_slots(self) -> list:
        return [s for s in ("ocr", "face", "general") if s in self._slots]

    def resolved_path(self, slot: str) -> str:
        return self._slots[slot]

    def predict(self, slot: str, *, sample, condition_y, timestep,
                prompt_embedding, native_condition) -> torch.Tensor:
        model = self._models[self._slots[slot]]
        moved = False
        if self.offload_to_cpu:
            model.to_device(self.device)
            moved = True
        try:
            with torch.no_grad():
                lr_tokens = model.lr_proj.encode(native_condition)
                return model(sample=sample, condition_y=condition_y,
                             timestep=timestep,
                             prompt_embedding=prompt_embedding,
                             lr_tokens=lr_tokens)
        finally:
            if moved:
                model.to_device("cpu")

    def release(self):
        if self.device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()


def _set_nested(cfg: dict, dotted: str, value):
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _load_config(config_path: str, args: argparse.Namespace) -> dict:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")

    overrides = {
        "output_dir": args.output_dir,
        "model.student_init": args.student_init,
        "teachers.ocr": args.ocr_teacher,
        "teachers.face": args.face_teacher,
        "teachers.general": args.general_teacher,
        "model.vae": args.vae,
        "model.prompt_embedding": args.prompt_embedding,
        "data.lr_dir": args.lr_dir,
        "data.annotations_dir": args.annotations_dir,
        "data.clip_frames": args.clip_frames,
        "training.max_steps": args.max_steps,
        "training.grad_accum_steps": args.grad_accum_steps,
        "training.lr": args.lr,
        "opd.rollout_steps": args.rollout_steps,
        "opd.flow_shift": args.flow_shift,
        "opd.alpha_text": args.alpha_text,
        "opd.alpha_face": args.alpha_face,
        "opd.alpha_gen": args.alpha_gen,
        "opd.lambda_anchor": args.lambda_anchor,
        "training.save_every": args.save_every,
        "training.log_every": args.log_every,
        "seed": args.seed,
    }
    for key, value in overrides.items():
        if value is not None:
            _set_nested(cfg, key, value)
    if args.disable_region_weight:
        _set_nested(cfg, "opd.disable_region_weight", True)
    if args.no_teacher_offload:
        _set_nested(cfg, "teachers.offload_to_cpu", False)
    return cfg


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Region-Wise Multi-Teacher On-Policy Distillation "
                    "training for ReSPoD.")
    parser.add_argument("--config", default="./configs/opd.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--student-init", default=None)
    parser.add_argument("--ocr-teacher", default=None)
    parser.add_argument("--face-teacher", default=None)
    parser.add_argument("--general-teacher", default=None)
    parser.add_argument("--vae", default=None)
    parser.add_argument("--prompt-embedding", default=None)
    parser.add_argument("--lr-dir", default=None)
    parser.add_argument("--annotations-dir", default=None)
    parser.add_argument("--clip-frames", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--flow-shift", type=float, default=None)
    parser.add_argument("--alpha-text", type=float, default=None)
    parser.add_argument("--alpha-face", type=float, default=None)
    parser.add_argument("--alpha-gen", type=float, default=None)
    parser.add_argument("--lambda-anchor", type=float, default=None)
    parser.add_argument("--disable-region-weight", action="store_true")
    parser.add_argument("--no-teacher-offload", action="store_true")
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--merge-and-save", default=None)
    parser.add_argument("--export-lora", default=None,
                        help="Merge a LoRA checkpoint into a base "
                             "respod.safetensors and exit.")
    parser.add_argument("--export-base", default=None,
                        help="Base respod.safetensors for --export-lora.")
    parser.add_argument("--export-out", default=None,
                        help="Output path for --export-lora merge.")
    return parser.parse_args()


def _export_merged(args: argparse.Namespace) -> None:
    if not args.export_lora or not args.export_base or not args.export_out:
        raise ValueError(
            "--export-lora requires --export-base and --export-out")
    base_state = load_file(args.export_base)
    merged = apply_lora_state_to_base_state_dict(base_state, args.export_lora)
    Path(args.export_out).parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, args.export_out, metadata=None)
    print(f"Exported merged checkpoint: {args.export_out} "
          f"({len(merged)} tensors)")


def _load_resume(model: ReSPoDModel, resume: str,
                 optimizer=None, scheduler=None):
    path = Path(resume)
    start_step = 0
    if path.suffix == ".safetensors":
        load_lora_weights(model, path)
    elif path.suffix in (".pt", ".pth"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        lora_state = blob.get("lora", blob.get("model"))
        if lora_state is None:
            raise ValueError(f"Resume checkpoint lacks LoRA weights: {path}")
        compatible = model.load_state_dict(lora_state, strict=False)
        if compatible.unexpected_keys:
            raise ValueError(
                f"Unexpected resume keys: {compatible.unexpected_keys[:4]}")
        if optimizer is not None and "optimizer" in blob:
            optimizer.load_state_dict(blob["optimizer"])
        if scheduler is not None and "scheduler" in blob:
            scheduler.load_state_dict(blob["scheduler"])
        start_step = int(blob.get("step", 0))
    else:
        raise ValueError(f"Unsupported resume file: {path}")
    return start_step


def main() -> None:
    args = _parse_args()
    if args.export_lora:
        _export_merged(args)
        return

    cfg = _load_config(args.config, args)
    seed = int(cfg.get("seed", 42))
    output_dir = Path(cfg.get("output_dir", "./outputs/opd"))
    output_dir.mkdir(parents=True, exist_ok=True)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_ddp = world_size > 1
    if use_ddp:
        import torch.distributed as dist
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    device = (torch.device(f"cuda:{local_rank}")
              if torch.cuda.is_available() else torch.device("cpu"))

    torch.manual_seed(_derive_seed(seed, "torch", rank))
    random.seed(_derive_seed(seed, "python", rank))

    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    opd_cfg = cfg.get("opd", {})
    train_cfg = cfg.get("training", {})
    teacher_cfg = cfg.get("teachers", {})
    offload_teachers = bool(teacher_cfg.get("offload_to_cpu", True))

    student_init = model_cfg["student_init"]
    state = load_file(student_init)
    with torch.device("meta"):
        student_raw = ReSPoDModel()
    student_raw.load_state_dict(state, strict=True, assign=True)
    del state
    student_raw.to_device(device)

    lora_cfg = model_cfg.get("lora", {})
    rank_lora = int(lora_cfg.get("rank", 128))
    alpha_lora = float(lora_cfg.get("alpha", 128.0))
    dropout_lora = float(lora_cfg.get("dropout", 0.0))
    target_modules = tuple(lora_cfg.get(
        "target_modules", DEFAULT_LORA_TARGET_MODULES))
    inject_attention_lora(student_raw, rank=rank_lora, alpha=alpha_lora,
                          dropout=dropout_lora,
                          target_modules=target_modules)
    student_raw.set_gradient_checkpointing(
        bool(model_cfg.get("gradient_checkpointing", True)))

    vae = Wan22VAE(model_cfg["vae"],
                   device="cpu" if offload_teachers else device,
                   dtype=torch.bfloat16).eval().requires_grad_(False)
    prompt_state = load_file(model_cfg["prompt_embedding"])
    prompt_embedding = prompt_state["prompt_embedding"].to(
        device=device, dtype=torch.bfloat16)

    dataset = OPDVideoDataset(
        data_cfg["lr_dir"],
        annotations_dir=data_cfg.get("annotations_dir"),
        clip_frames=int(data_cfg.get("clip_frames", 17)),
    )
    if rank == 0:
        print(f"Dataset: {len(dataset)} clips, clip_frames="
              f"{dataset.clip_frames}", flush=True)

    teacher_entries = {slot: teacher_cfg.get(slot)
                       for slot in ("ocr", "face", "general")}
    teachers = _TeacherBank(
        teacher_entries,
        lora_base=teacher_cfg.get("lora_base"),
        student_init=student_init,
        device=device,
        offload_to_cpu=offload_teachers,
    )
    active_teachers = teachers.active_slots
    if not active_teachers:
        raise ValueError("At least one teacher must be configured")
    if rank == 0:
        print(f"Active teachers: {active_teachers}", flush=True)

    trainable_params = [p for p in student_raw.parameters()
                        if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=float(train_cfg.get("lr", 3e-5)),
        betas=tuple(train_cfg.get("betas", [0.9, 0.95])),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)))

    def _lr_lambda(step):
        warmup = max(1, int(train_cfg.get("warmup_steps", 1)))
        return min(1.0, (step + 1) / warmup)

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda)

    max_steps = int(train_cfg.get("max_steps", 1000))
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    log_every = max(1, int(train_cfg.get("log_every", 10)))
    save_every = int(train_cfg.get("save_every", 200))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    rollout_steps = int(opd_cfg.get("rollout_steps", 2))
    if rollout_steps < 2:
        raise ValueError(
            "opd.rollout_steps must be >= 2 for an interior student "
            "rollout state")
    flow_shift = float(opd_cfg.get("flow_shift", 5.0))

    weights = OPDLossWeights(
        alpha_text=float(opd_cfg.get("alpha_text", 1.0)),
        alpha_face=float(opd_cfg.get("alpha_face", 1.0)),
        alpha_gen=float(opd_cfg.get("alpha_gen", 1.0)),
        lambda_anchor=float(opd_cfg.get("lambda_anchor", 0.0)),
    )
    disable_region_weight = bool(opd_cfg.get("disable_region_weight", False))

    student = student_raw
    if use_ddp:
        student = torch.nn.parallel.DistributedDataParallel(
            student_raw, device_ids=[local_rank] if device.type == "cuda"
            else None)

    start_step = 0
    if args.resume:
        start_step = _load_resume(student_raw, args.resume,
                                  optimizer=optimizer,
                                  scheduler=lr_scheduler)
        if rank == 0:
            print(f"Resumed from {args.resume} at step {start_step}",
                  flush=True)

    log_path = output_dir / "train_log.jsonl"
    log_fh = open(log_path, "a", encoding="utf-8") if rank == 0 else None

    def _encode_condition(video: torch.Tensor) -> torch.Tensor:
        if offload_teachers:
            vae.to(device)
        try:
            return vae.encode(video).to(torch.bfloat16)
        finally:
            if offload_teachers:
                vae.to("cpu")
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    try:
        for step in range(start_step, max_steps):
            loss_acc = None
            teacher_acc: Dict[str, torch.Tensor] = {}
            mass_acc: Dict[str, torch.Tensor] = {}
            frac_acc = {"text": 0.0, "face": 0.0, "gen": 0.0}
            for micro in range(grad_accum):
                micro_idx = step * grad_accum + micro
                clip_seed = _derive_seed(seed, "clip", micro_idx, rank)
                clip_rng = random.Random(clip_seed)
                clip_index = clip_rng.randrange(len(dataset))

                win_seed = _derive_seed(seed, "window", micro_idx, rank)
                win_rng = random.Random(win_seed)
                max_start = dataset.max_window_start(clip_index)
                start_frame = win_rng.randrange(max_start + 1)
                item = dataset.sample_window(clip_index, start_frame)

                frames_u8 = item["lr_frames_u8"]
                window_frames = int(frames_u8.shape[0])
                h_native, w_native = int(frames_u8.shape[2]), int(
                    frames_u8.shape[3])
                geometry = build_sr_geometry((h_native, w_native),
                                             window_frames)

                masks = build_opd_region_masks(
                    text_boxes_by_frame=item["text_boxes"],
                    face_boxes_by_frame=item["face_boxes"],
                    geometry=geometry,
                    dilation_ratio=float(opd_cfg.get("dilation_ratio",
                                                     0.15)),
                    snap_to_patch=bool(opd_cfg.get("snap_to_patch",
                                                    False)),
                    device=device)

                native_lr = (frames_u8.permute(1, 0, 2, 3).contiguous()
                             .to(device="cpu", dtype=torch.float32)
                             .div_(127.5).sub_(1.0)
                             .unsqueeze(0).to(device=device))
                video = _upsample_native(native_lr, geometry.target_hw)
                video = _pad_video(video, geometry)
                native_condition = _pad_video(native_lr, geometry,
                                              native=True)
                condition_y = _encode_condition(video)

                with torch.no_grad():
                    student_lr_tokens = student_raw.lr_proj.encode(
                        native_condition)

                student_raw.eval()
                scheduler = FlowUniPCMultistepScheduler(
                    num_train_timesteps=1000, shift=1.0,
                    use_dynamic_shifting=False)
                scheduler.set_timesteps(rollout_steps, device=device,
                                        shift=flow_shift)
                noise_seed = _derive_seed(seed, "noise", micro_idx, rank)
                noise_gen = torch.Generator(device=device).manual_seed(
                    noise_seed)
                latents = torch.randn(
                    (1, vae.z_dim, *geometry.latent_grid), device=device,
                    dtype=torch.float32, generator=noise_gen)
                query_seed = _derive_seed(seed, "query", micro_idx, rank)
                q_idx = random.Random(query_seed).randrange(
                    1, rollout_steps)

                with torch.no_grad():
                    for step_i in range(q_idx):
                        t = scheduler.timesteps[step_i]
                        model_t = torch.full(
                            (1,), float(t.item()), device=device,
                            dtype=torch.float32)
                        velocity = student_raw(
                            sample=latents, condition_y=condition_y,
                            timestep=model_t,
                            prompt_embedding=prompt_embedding,
                            lr_tokens=student_lr_tokens)
                        with torch.autocast(
                                device_type=device.type,
                                dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                            latents = scheduler.step(
                                velocity, t, latents, return_dict=False,
                                generator=noise_gen)[0]
                x_query = latents.detach()
                t_query = torch.full(
                    (1,), float(scheduler.timesteps[q_idx].item()),
                    device=device, dtype=torch.float32)

                teacher_fields = {}
                predicted_by_path: Dict[str, torch.Tensor] = {}
                for slot in active_teachers:
                    teacher_path = teachers.resolved_path(slot)
                    if teacher_path in predicted_by_path:
                        teacher_fields[slot] = predicted_by_path[teacher_path]
                    else:
                        field = teachers.predict(
                            slot, sample=x_query, condition_y=condition_y,
                            timestep=t_query,
                            prompt_embedding=prompt_embedding,
                            native_condition=native_condition)
                        predicted_by_path[teacher_path] = field
                        teacher_fields[slot] = field
                if offload_teachers:
                    teachers.release()

                student_raw.train()
                is_last_micro = (micro == grad_accum - 1)
                ctx = (student.no_sync()
                       if use_ddp and not is_last_micro else nullcontext())
                with ctx:
                    student_field = student(
                        sample=x_query, condition_y=condition_y,
                        timestep=t_query,
                        prompt_embedding=prompt_embedding,
                        lr_tokens=student_lr_tokens)
                    opd_out = region_wise_opd_loss(
                        student_field=student_field,
                        teacher_fields=teacher_fields,
                        masks=masks,
                        weights=weights,
                        disable_region_weight=disable_region_weight)
                    (opd_out.loss / grad_accum).backward()

                loss_acc = (opd_out.loss.detach() if loss_acc is None
                            else loss_acc + opd_out.loss.detach())
                for name, value in opd_out.per_teacher_loss.items():
                    teacher_acc[name] = (
                        value.detach() if name not in teacher_acc
                        else teacher_acc[name] + value.detach())
                for name, value in opd_out.mask_mass.items():
                    mass_acc[name] = (
                        value.detach() if name not in mass_acc
                        else mass_acc[name] + value.detach())
                valid_mass_m = masks.valid.float().sum().clamp_min(1e-8)
                frac_acc["text"] += float(
                    (masks.text.sum() / valid_mass_m).cpu())
                frac_acc["face"] += float(
                    (masks.face.sum() / valid_mass_m).cpu())
                frac_acc["gen"] += float(
                    (masks.general.sum() / valid_mass_m).cpu())

                del (video, native_condition, condition_y,
                     student_lr_tokens, latents, teacher_fields,
                     student_field)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params, max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            completed = step + 1
            should_log = (completed == 1 or completed % log_every == 0
                          or completed == max_steps)
            if rank == 0 and should_log:
                record = {
                    "step": completed,
                    "loss": float(loss_acc.cpu()) / grad_accum,
                    "q_idx": int(q_idx),
                    "t": float(t_query[0].item()),
                    "grad_norm": float(
                        grad_norm.detach().float().cpu()),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "text_frac": frac_acc["text"] / grad_accum,
                    "face_frac": frac_acc["face"] / grad_accum,
                    "gen_frac": frac_acc["gen"] / grad_accum,
                }
                for name, value in teacher_acc.items():
                    record[f"loss_{name}"] = float(
                        value.cpu()) / grad_accum
                for name, value in mass_acc.items():
                    record[f"{name}_mass"] = float(
                        value.cpu()) / grad_accum
                if device.type == "cuda":
                    record["vram_peak_gb"] = round(
                        torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
                print(json.dumps(record), flush=True)
                if log_fh is not None:
                    log_fh.write(json.dumps(record) + "\n")
                    log_fh.flush()

            if rank == 0 and save_every > 0 and completed % save_every == 0:
                ckpt_path = output_dir / f"step_{completed:06d}.safetensors"
                save_lora_checkpoint(
                    student_raw, ckpt_path, rank=rank_lora,
                    alpha=alpha_lora, target_modules=target_modules)
                print(f"Saved LoRA checkpoint: {ckpt_path}", flush=True)

        if rank == 0:
            final_path = output_dir / "final_lora.safetensors"
            save_lora_checkpoint(
                student_raw, final_path, rank=rank_lora,
                alpha=alpha_lora, target_modules=target_modules)
            train_state = {
                "lora": {k: v.detach().cpu()
                         for k, v in student_raw.state_dict().items()
                         if ".lora_A." in k or ".lora_B." in k},
                "optimizer": optimizer.state_dict(),
                "scheduler": lr_scheduler.state_dict(),
                "step": max_steps,
            }
            torch.save(train_state, output_dir / "train_state.pt")
            print(f"Saved final LoRA checkpoint: {final_path}", flush=True)
            if args.merge_and_save:
                merged_path = Path(args.merge_and_save)
                export_merged_checkpoint(student_raw, merged_path)
                print(f"Exported merged checkpoint: {merged_path}",
                      flush=True)
            if device.type == "cuda":
                print(f"Peak VRAM: "
                      f"{torch.cuda.max_memory_allocated(device) / 2 ** 30:.2f} GiB",
                      flush=True)
    finally:
        if log_fh is not None:
            log_fh.close()
        if use_ddp:
            import torch.distributed as dist
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
