from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

DEFAULT_LORA_TARGET_MODULES = (
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
)


class LoRALinear(nn.Module):
    """Frozen base Linear plus a trainable low-rank residual branch."""

    def __init__(self, base: nn.Linear, *, rank: int = 128,
                 alpha: float = 128.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank) if rank > 0 else 0.0
        self.enabled: bool = True
        self.dropout = (nn.Dropout(dropout) if dropout > 0.0
                        else nn.Identity())
        self.lora_A = nn.Linear(base.in_features, self.rank, bias=False,
                                device=base.weight.device,
                                dtype=torch.float32)
        self.lora_B = nn.Linear(self.rank, base.out_features, bias=False,
                                device=base.weight.device,
                                dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.lora_A.weight.requires_grad_(True)
        self.lora_B.weight.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled or self.rank <= 0:
            return base_out
        delta = self.lora_B(self.lora_A(self.dropout(
            x.to(self.lora_A.weight.dtype))))
        return base_out + (delta * self.scale).to(base_out.dtype)

    def merged_weight(self) -> torch.Tensor:
        return (self.base.weight.detach().float()
                + (self.lora_B.weight.detach().float()
                   @ self.lora_A.weight.detach().float())
                * self.scale).to(self.base.weight.dtype)


def _matches(name: str, target_modules: Sequence[str]) -> bool:
    return any(name == t or name.endswith("." + t)
               for t in target_modules)


def inject_attention_lora(model: nn.Module, *, rank: int = 128,
                          alpha: float = 128.0, dropout: float = 0.0,
                          target_modules: Sequence[str] =
                          DEFAULT_LORA_TARGET_MODULES) -> list[str]:
    for param in model.parameters():
        param.requires_grad_(False)
    wrapped = []
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            continue
        if isinstance(module, nn.Linear) and _matches(name, target_modules):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, LoRALinear(
                module, rank=rank, alpha=alpha, dropout=dropout))
            wrapped.append(name)
    if not wrapped:
        raise ValueError(
            f"No nn.Linear modules matched target_modules={list(target_modules)}")
    return sorted(wrapped)


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.enabled = bool(enabled)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[name + ".lora_A.weight"] = (
                module.lora_A.weight.detach().cpu().contiguous())
            state[name + ".lora_B.weight"] = (
                module.lora_B.weight.detach().cpu().contiguous())
    return state


def save_lora_checkpoint(model: nn.Module, path: str | Path, *,
                         rank: int, alpha: float,
                         target_modules: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(lora_state_dict(model), str(path), metadata={
        "format": "respod_lora",
        "rank": str(rank),
        "alpha": str(alpha),
        "target_modules": ",".join(target_modules),
    })
    return path


def is_lora_checkpoint(path: str | Path) -> bool:
    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") == "respod_lora":
            return True
        for key in handle.keys():
            if key.endswith(".lora_A.weight") or key.endswith(".lora_B.weight"):
                return True
    return False


def load_lora_weights(model: nn.Module, path: str | Path) -> None:
    tensors = load_file(str(path))
    model_keys = set(model.state_dict().keys())
    missing_meta = [k for k in tensors if k not in model_keys]
    if missing_meta:
        raise ValueError(
            f"LoRA checkpoint keys do not match injected model: "
            f"{missing_meta[:4]}")
    incompatible = model.load_state_dict(tensors, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            f"Unexpected LoRA keys: {incompatible.unexpected_keys[:4]}")


def _lora_scale(path: str | Path,
                tensors: dict[str, torch.Tensor]) -> float:
    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata() or {}
    alpha = float(metadata.get("alpha", "128.0"))
    if "rank" in metadata:
        rank = int(metadata["rank"])
    else:
        rank = 0
        for key, value in tensors.items():
            if key.endswith(".lora_A.weight"):
                rank = int(value.shape[0])
                break
    return alpha / rank if rank > 0 else 0.0


def apply_lora_state_to_base_state_dict(
        base_state: dict[str, torch.Tensor],
        lora_path: str | Path) -> dict[str, torch.Tensor]:
    tensors = load_file(str(lora_path))
    scale = _lora_scale(lora_path, tensors)
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in tensors.items():
        if key.endswith(".lora_A.weight"):
            module = key[: -len(".lora_A.weight")]
            grouped.setdefault(module, {})["A"] = value.float()
        elif key.endswith(".lora_B.weight"):
            module = key[: -len(".lora_B.weight")]
            grouped.setdefault(module, {})["B"] = value.float()
        else:
            raise ValueError(f"Unexpected LoRA key: {key}")
    merged = dict(base_state)
    for module, pair in grouped.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"LoRA checkpoint missing A/B pair for {module}")
        base_key = module + ".weight"
        if base_key not in merged:
            raise ValueError(f"Base state dict lacks {base_key}")
        base_w = merged[base_key]
        delta = pair["B"] @ pair["A"]
        if tuple(delta.shape) != tuple(base_w.shape):
            raise ValueError(
                f"LoRA delta shape {tuple(delta.shape)} != base "
                f"{tuple(base_w.shape)} for {base_key}")
        merged[base_key] = (base_w.detach().float() + delta * scale
                            ).to(base_w.dtype).contiguous()
    return merged


def export_merged_checkpoint(model: nn.Module, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exported = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            exported[name + ".weight"] = module.merged_weight().cpu()
            if module.base.bias is not None:
                exported[name + ".bias"] = (
                    module.base.bias.detach().cpu().contiguous())
    for key, value in model.state_dict().items():
        if ".lora_A." in key or ".lora_B." in key or ".base." in key:
            continue
        exported[key] = value.detach().cpu().contiguous()
    save_file(exported, str(out_path), metadata=None)
    return out_path
