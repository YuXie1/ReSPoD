from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .models.wan_dit import ReSPoDModel
from .models.wan_vae import Wan22VAE
from .schedulers.fm_unipc import FlowUniPCMultistepScheduler
from .utils.color import adain_color_fix
from .utils.geometry import (SRGeometry, build_sr_geometry,
                             derive_window_seed, temporal_windows)

_PROACTIVE_OFFLOAD_VRAM_GIB = 115.0
_PROACTIVE_OFFLOAD_PIXELS_LO = 1_200_000
_PROACTIVE_OFFLOAD_PIXELS_HI = 1_960_000


class ReSPoDPipeline:
    """Standalone ReSPoD 4x video super-resolution pipeline."""

    def __init__(self, model: ReSPoDModel, vae: Wan22VAE,
                 prompt_embedding: torch.Tensor, device: torch.device,
                 cpu_offload: bool = False):
        self.model = model
        self.vae = vae
        self.prompt_embedding = prompt_embedding
        self._device = torch.device(device)
        self._cpu_offload = bool(cpu_offload)
        if self._device.type == "cuda":
            self._total_vram_gib = (
                torch.cuda.get_device_properties(self._device).total_memory
                / (1024 ** 3))
        else:
            self._total_vram_gib = float("inf")
        if self._cpu_offload:
            self.model.to_device("cpu")
            self.vae.to("cpu")

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: Optional[str] = None,
        *,
        dit_path: Optional[str] = None,
        lora_path: Optional[str | Path] = None,
        prompt_embedding_path: Optional[str] = None,
        vae_path: Optional[str] = None,
        device: str = "cuda",
        cpu_offload: bool = False,
    ) -> "ReSPoDPipeline":
        device = torch.device(device)
        root = Path(checkpoint_dir) if checkpoint_dir else None

        def _resolve(explicit, *names):
            if explicit:
                return Path(explicit)
            if root is None:
                return None
            for name in names:
                candidate = root / name
                if candidate.is_file():
                    return candidate
            return None

        dit_file = _resolve(dit_path, "respod.safetensors")
        prompt_file = _resolve(prompt_embedding_path,
                               "prompt_embedding.safetensors")
        vae_file = _resolve(vae_path, "Wan2.2_VAE.pth")

        missing = [name for name, path in (
            ("respod.safetensors", dit_file),
            ("prompt_embedding.safetensors", prompt_file),
            ("Wan2.2_VAE.pth", vae_file),
        ) if path is None]
        if missing:
            raise FileNotFoundError(
                "Missing checkpoint file(s): " + ", ".join(missing) +
                (f" under {root}" if root else "") +
                ". Pass --checkpoint-dir or explicit file paths.")

        with torch.device("meta"):
            model = ReSPoDModel()
        state = load_file(str(dit_file))
        if lora_path is not None:
            from .training.lora import apply_lora_state_to_base_state_dict
            state = apply_lora_state_to_base_state_dict(state, lora_path)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        model = model.to_device("cpu" if cpu_offload else device)
        model.eval().requires_grad_(False)

        prompt_state = load_file(str(prompt_file))
        if "prompt_embedding" not in prompt_state:
            raise KeyError(
                f"{prompt_file} must contain a 'prompt_embedding' tensor")
        prompt_embedding = prompt_state["prompt_embedding"].to(
            device=device, dtype=torch.bfloat16)

        vae = Wan22VAE(str(vae_file),
                       device="cpu" if cpu_offload else device,
                       dtype=torch.bfloat16).eval().requires_grad_(False)

        return cls(model, vae, prompt_embedding, device, cpu_offload)

    @property
    def device(self) -> torch.device:
        return self._device

    def _release(self):
        if self._device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    def _vae_encode(self, video: torch.Tensor) -> torch.Tensor:
        if self._cpu_offload:
            self.vae.to(self._device)
        try:
            return self.vae.encode(video)
        finally:
            if self._cpu_offload:
                self.vae.to("cpu")
                self._release()

    def _vae_decode(self, latents: torch.Tensor,
                    padded_hw: Tuple[int, int]) -> torch.Tensor:
        if self._cpu_offload:
            self.vae.to(self._device)
            try:
                return self.vae.decode(latents)
            finally:
                self.vae.to("cpu")
                self._release()
        if (self._device.type == "cuda"
                and self._total_vram_gib < _PROACTIVE_OFFLOAD_VRAM_GIB
                and _PROACTIVE_OFFLOAD_PIXELS_LO
                <= padded_hw[0] * padded_hw[1]
                <= _PROACTIVE_OFFLOAD_PIXELS_HI):
            self.model.to_device("cpu")
            self._release()
            try:
                return self.vae.decode(latents)
            finally:
                self.model.to_device(self._device)
        return self.vae.decode(latents)

    def _pad_video(self, video: torch.Tensor, geometry: SRGeometry,
                   native: bool = False) -> torch.Tensor:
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

    def _upsample_native(self, native_lr: torch.Tensor,
                         target_hw: Tuple[int, int]) -> torch.Tensor:
        b, c, t, h, w = native_lr.shape
        flat = (native_lr.permute(0, 2, 1, 3, 4)
                .reshape(b * t, c, h, w).to(torch.bfloat16).float())
        flat = F.interpolate(flat, size=target_hw, mode="bilinear",
                             align_corners=False)
        return (flat.reshape(b, t, c, *target_hw)
                .permute(0, 2, 1, 3, 4).contiguous().to(torch.bfloat16))

    def _precompute_window(self, native_lr: torch.Tensor,
                           geometry: SRGeometry) -> dict:
        device = self._device
        video = self._upsample_native(native_lr.to(device),
                                      geometry.target_hw)
        video = self._pad_video(video, geometry)
        reference = (video.float() + 1) / 2
        native_condition = self._pad_video(native_lr, geometry, native=True)
        return {
            "video": video,
            "reference": reference,
            "native_condition": native_condition.to(device),
        }

    def _generate_latents(self, geometry: SRGeometry, prepared: dict,
                          condition_y: torch.Tensor, seed: int,
                          num_inference_steps: int,
                          flow_shift: float) -> torch.Tensor:
        device = self._device
        if self._cpu_offload:
            self.model.to_device(device)
        try:
            evidence = self.model.lr_proj.encode(
                prepared["native_condition"])
            latent_gen = torch.Generator(device=device).manual_seed(seed)
            latents = torch.randn(
                (1, self.vae.z_dim, *geometry.latent_grid),
                device=device, dtype=torch.float32, generator=latent_gen)

            scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=1000, shift=1.0,
                use_dynamic_shifting=False)
            scheduler.set_timesteps(num_inference_steps, device=device,
                                    shift=flow_shift)

            for t in scheduler.timesteps:
                model_t = torch.full((1,), float(t.item()), device=device,
                                     dtype=torch.float32)
                velocity = self.model(
                    sample=latents,
                    condition_y=condition_y,
                    timestep=model_t,
                    prompt_embedding=self.prompt_embedding,
                    lr_tokens=evidence,
                )
                with torch.autocast(device_type=device.type,
                                    dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    latents = scheduler.step(
                        velocity, t, latents, return_dict=False,
                        generator=latent_gen)[0]
            return latents
        finally:
            if self._cpu_offload:
                self.model.to_device("cpu")
                self._release()

    @torch.no_grad()
    def super_resolve(
        self,
        lr_frames_u8: torch.Tensor,
        *,
        num_inference_steps: int = 2,
        flow_shift: float = 5.0,
        seed: int = 28,
        chunk_frames: int = 81,
        chunk_overlap: int = 8,
        clip_id: str = "video",
        seed_dataset: str = "",
        color_fix: bool = True,
    ) -> torch.Tensor:
        if not torch.is_tensor(lr_frames_u8):
            lr_frames_u8 = torch.as_tensor(lr_frames_u8)
        if lr_frames_u8.ndim == 3:
            lr_frames_u8 = lr_frames_u8.unsqueeze(0)
        if (lr_frames_u8.ndim == 4 and lr_frames_u8.shape[-1] == 3
                and lr_frames_u8.shape[1] != 3):
            lr_frames_u8 = lr_frames_u8.permute(0, 3, 1, 2)
        if lr_frames_u8.ndim != 4 or lr_frames_u8.shape[1] != 3:
            raise ValueError(
                "lr_frames_u8 must be [T,H,W,3] or [T,3,H,W] uint8")
        t_total, _, h_native, w_native = lr_frames_u8.shape

        video = (lr_frames_u8.permute(1, 0, 2, 3).contiguous()
                 .to(device="cpu", dtype=torch.float32)
                 .div_(127.5).sub_(1.0)
                 .unsqueeze(0).to(device=self._device))

        outputs = []
        windows = temporal_windows(
            t_total, max_frames=chunk_frames, overlap=chunk_overlap)
        use_overlap = chunk_overlap > 0 and len(windows) > 1
        acc_buf: Optional[torch.Tensor] = None
        w_buf: Optional[torch.Tensor] = None
        buf_start = 0
        prev_end = 0
        for index, (start, end) in enumerate(windows):
            window = video[:, :, start:end]
            window_frames = end - start
            geometry = build_sr_geometry((h_native, w_native), window_frames)
            seed_i = derive_window_seed(seed, seed_dataset, clip_id, index)

            try:
                prepared = self._precompute_window(window, geometry)
                condition_y = self._vae_encode(
                    prepared["video"]).to(torch.bfloat16)
                latents = self._generate_latents(
                    geometry, prepared, condition_y, seed_i,
                    num_inference_steps, flow_shift)
                decoded = self._vae_decode(latents, geometry.padded_hw)
            except torch.cuda.OutOfMemoryError:
                if self._device.type != "cuda":
                    raise
                self._cpu_offload = True
                self.model.to_device("cpu")
                self.vae.to("cpu")
                self._release()
                prepared = self._precompute_window(window, geometry)
                condition_y = self._vae_encode(
                    prepared["video"]).to(torch.bfloat16)
                latents = self._generate_latents(
                    geometry, prepared, condition_y, seed_i,
                    num_inference_steps, flow_shift)
                decoded = self._vae_decode(latents, geometry.padded_hw)

            decoded = (decoded.float().clamp(-1, 1) + 1) / 2
            decoded = decoded[0].permute(1, 0, 2, 3).contiguous()
            reference = prepared["reference"][0].permute(1, 0, 2, 3
                                                         ).contiguous()
            if color_fix:
                decoded = adain_color_fix(decoded, reference)
            target_h, target_w = geometry.target_hw
            decoded = decoded[:window_frames, :, :target_h, :target_w]
            if use_overlap:
                cur = decoded.detach().float().cpu()
                w = torch.ones(window_frames, dtype=torch.float32)
                if index > 0:
                    ov_in = min(prev_end - start, window_frames)
                    if ov_in > 0:
                        w[:ov_in] *= (
                            torch.arange(1, ov_in + 1, dtype=torch.float32)
                            / (ov_in + 1))
                if index + 1 < len(windows):
                    ov_out = min(end - windows[index + 1][0],
                                 window_frames)
                    if ov_out > 0:
                        w[window_frames - ov_out:] *= (
                            1.0 - torch.arange(1, ov_out + 1,
                                               dtype=torch.float32)
                            / (ov_out + 1))
                w4 = w.view(window_frames, 1, 1, 1)
                if acc_buf is None:
                    buf_start = start
                    acc_buf = cur * w4
                    w_buf = w4.clone()
                else:
                    new_len = end - buf_start
                    if new_len > acc_buf.shape[0]:
                        pad_t = new_len - acc_buf.shape[0]
                        acc_buf = torch.cat(
                            [acc_buf, cur.new_zeros(
                                (pad_t, *cur.shape[1:]))], dim=0)
                        w_buf = torch.cat(
                            [w_buf, w4.new_zeros((pad_t, 1, 1, 1))], dim=0)
                    off = start - buf_start
                    acc_buf[off:off + window_frames] += cur * w4
                    w_buf[off:off + window_frames] += w4
                prev_end = end
                flush_end = (windows[index + 1][0]
                             if index + 1 < len(windows) else t_total)
                flush_n = flush_end - buf_start
                if flush_n > 0:
                    blended = acc_buf[:flush_n] / w_buf[:flush_n]
                    outputs.append(
                        (blended.clamp(0, 1) * 255.0).round()
                        .to(torch.uint8))
                    if flush_n < acc_buf.shape[0]:
                        acc_buf = acc_buf[flush_n:].contiguous()
                        w_buf = w_buf[flush_n:].contiguous()
                    else:
                        acc_buf = None
                        w_buf = None
                    buf_start = flush_end
            else:
                outputs.append(
                    (decoded.clamp(0, 1) * 255.0).round().to(torch.uint8))
            del prepared, condition_y, latents, decoded, reference
            self._release()

        result = torch.cat(outputs, dim=0)
        result = result.permute(0, 2, 3, 1).contiguous()
        return result
