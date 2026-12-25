# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

__all__ = ["WanDiT", "LRProjection", "ReSPoDModel"]


def sinusoidal_embedding_1d(dim, position):
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@torch.amp.autocast('cuda', enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@torch.amp.autocast('cuda', enabled=False)
def rope_apply(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2

    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = torch.empty_like(x, dtype=torch.float32)
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        output[i].copy_(x_i)
    return output


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        return super().forward(x.float()).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()


class WanCrossAttention(WanSelfAttention):

    pass


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, num_heads, (-1, -1), qk_norm,
                                            eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        assert e.dtype == torch.float32
        device_type = x.device.type
        with torch.amp.autocast(device_type=device_type, dtype=torch.float32,
                                enabled=device_type == 'cuda'):
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            x = (
                self.head(
                    self.norm(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2)))
        return x


class WanDiT(nn.Module):
    r"""Wan2.2 diffusion transformer."""

    def __init__(self,
                 model_type='ti2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=96,
                 dim=3072,
                 ffn_dim=14336,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=48,
                 num_heads=24,
                 num_layers=30,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        super().__init__()

        assert model_type in ['t2v', 'i2v', 'ti2v', 's2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        self.blocks = nn.ModuleList([
            WanAttentionBlock(dim, ffn_dim, num_heads, window_size, qk_norm,
                              cross_attn_norm, eps) for _ in range(num_layers)
        ])

        self.head = Head(dim, out_dim, patch_size, eps)

        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        with torch.device("cpu"):
            self.freqs = torch.cat([
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6))
            ],
                                   dim=1)

        self.init_weights()

    def unpatchify(self, x, grid_sizes):
        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        nn.init.zeros_(self.head.head.weight)


class LRProjection(nn.Module):
    """FP32 native-LR evidence projection matching `lr_proj.*` keys."""

    def __init__(self, evidence_dim: int = 128, hidden_dim: int = 3072,
                 injection_blocks=(10, 20, 29), lr_patch_size=(4, 8, 8)):
        super().__init__()
        self.evidence_dim = evidence_dim
        self.hidden_dim = hidden_dim
        self.injection_blocks = tuple(injection_blocks)
        self.lr_patch_size = tuple(lr_patch_size)
        self.conv = nn.Conv3d(3, evidence_dim, lr_patch_size,
                              stride=lr_patch_size, dtype=torch.float32)
        self.blocks = nn.ModuleDict({
            str(i): nn.Linear(evidence_dim, hidden_dim, dtype=torch.float32)
            for i in self.injection_blocks
        })

    def encode(self, native_lr: torch.Tensor) -> torch.Tensor:
        padding = self.lr_patch_size[0] - 1
        if padding:
            native_lr = torch.cat(
                (native_lr[:, :, :1].expand(-1, -1, padding, -1, -1), native_lr),
                dim=2)
        with torch.autocast(device_type=native_lr.device.type, enabled=False):
            out = F.silu(self.conv(native_lr.float()))
        return out.flatten(2).transpose(1, 2)


def _sdpa_attention(q, k, v, *, k_lens=None, window_size=(-1, -1),
                    dropout_p=0.0, softmax_scale=None, q_scale=None,
                    causal=False, dtype=torch.bfloat16):
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or
            q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1):
        raise ValueError("SDPA expects batch size 1 and 4D [B, L, N, D] tensors")
    if tuple(window_size) != (-1, -1) or causal or float(dropout_p) != 0.0 or dtype != torch.bfloat16:
        raise ValueError("SDPA expects global noncausal dropout-free bf16 attention")
    if k_lens is not None and (not torch.is_tensor(k_lens) or tuple(k_lens.shape) != (1,)):
        raise ValueError("SDPA sequence lengths must be a single-element tensor")
    output_dtype = q.dtype
    if q_scale is not None:
        q = q * q_scale
    output = F.scaled_dot_product_attention(
        q.transpose(1, 2).to(dtype), k.transpose(1, 2).to(dtype), v.transpose(1, 2).to(dtype),
        is_causal=False, dropout_p=0.0, scale=softmax_scale,
    )
    return output.transpose(1, 2).contiguous().type(output_dtype)


def _fp32_module_call(module, value):
    state = {name: parameter.float() for name, parameter in module.named_parameters()}
    state.update({name: buffer.float() if buffer.is_floating_point() else buffer
                  for name, buffer in module.named_buffers()})
    with torch.autocast(device_type=value.device.type, enabled=False):
        return torch.func.functional_call(module, state, (value.float(),))


class ReSPoDModel(nn.Module):
    """ReSPoD restoration model: Wan2.2 DiT + LRProjection.

    `respod.safetensors` loads directly: `model.*` (BF16) + `lr_proj.*` (FP32).
    """

    def __init__(self, **dit_kwargs):
        super().__init__()
        self.model = WanDiT(**dit_kwargs)
        self.lr_proj = LRProjection()
        self.gradient_checkpointing: bool = False

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def to_device(self, device) -> "ReSPoDModel":
        device = torch.device(device)
        self.model.to(device=device)
        self.lr_proj.to(device=device)
        if self.model.freqs.device != device:
            self.model.freqs = self.model.freqs.to(device)
        return self

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def forward(self,
                sample: torch.Tensor,
                condition_y: torch.Tensor,
                timestep: torch.Tensor,
                prompt_embedding: torch.Tensor,
                lr_tokens: torch.Tensor) -> torch.Tensor:
        device = sample.device
        model = self.model

        if model.freqs.device != device:
            model.freqs = model.freqs.to(device)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            hidden = model.patch_embedding(
                torch.cat((sample, condition_y), dim=1))
            grid_sizes = torch.tensor([hidden.shape[2:]], dtype=torch.long,
                                      device=device)
            hidden = hidden.flatten(2).transpose(1, 2)
            seq_len = int(hidden.shape[1])

            times = timestep.reshape(1, 1).expand(1, seq_len)
            embedded_time = sinusoidal_embedding_1d(
                model.freq_dim, times.flatten()).unflatten(0, (1, seq_len)).float()
            e = _fp32_module_call(model.time_embedding, embedded_time)
            e0 = _fp32_module_call(model.time_projection, e).unflatten(
                2, (6, model.dim))

            prompt = prompt_embedding
            if prompt.ndim == 3:
                prompt = prompt[0]
            embedded_context = model.text_embedding(torch.stack((
                torch.cat((prompt, prompt.new_zeros(
                    model.text_len - prompt.shape[0], prompt.shape[1]))),
            )))

            num_heads = model.num_heads
            head_dim = model.dim // num_heads
            for idx, block in enumerate(model.blocks):
                if self.gradient_checkpointing and self.training:
                    def _fn(h, e0_, ctx_, gs_, lrt_,
                            _i=idx, _b=block, _sl=seq_len):
                        return self._forward_block(
                            _i, _b, h, e0_, ctx_, gs_, _sl, lrt_)
                    hidden = torch.utils.checkpoint.checkpoint(
                        _fn, hidden, e0, embedded_context, grid_sizes,
                        lr_tokens, use_reentrant=False)
                else:
                    hidden = self._forward_block(
                        idx, block, hidden, e0, embedded_context, grid_sizes,
                        seq_len, lr_tokens)

            out = model.head(hidden, e)
            return model.unpatchify(out, grid_sizes)[0].unsqueeze(0).float()

    def _forward_block(self, idx: int, block: WanAttentionBlock,
                       hidden: torch.Tensor, e0: torch.Tensor,
                       embedded_context: torch.Tensor,
                       grid_sizes: torch.Tensor, seq_len: int,
                       lr_tokens: torch.Tensor) -> torch.Tensor:
        device = hidden.device
        model = self.model
        num_heads = model.num_heads
        head_dim = model.dim // num_heads
        if str(idx) in self.lr_proj.blocks:
            with torch.autocast(device_type=device.type, enabled=False):
                delta = self.lr_proj.blocks[str(idx)](lr_tokens.float())
                hidden = hidden.float() + F.pad(
                    delta, (0, 0, 0, hidden.shape[1] - delta.shape[1]))

        with torch.autocast(device_type=device.type, enabled=False):
            e_chunks = (block.modulation.unsqueeze(0).float() + e0).chunk(
                6, dim=2)
            h = block.norm1(hidden).float() * (
                1 + e_chunks[1].squeeze(2)) + e_chunks[0].squeeze(2)

        attn = block.self_attn
        q = attn.norm_q(attn.q(h)).view(1, seq_len, num_heads, head_dim)
        k = attn.norm_k(attn.k(h)).view(1, seq_len, num_heads, head_dim)
        v = attn.v(h).view(1, seq_len, num_heads, head_dim)
        q = rope_apply(q, grid_sizes, model.freqs)
        k = rope_apply(k, grid_sizes, model.freqs)
        attn_out = _sdpa_attention(
            q, k, v, k_lens=torch.tensor([seq_len], device=device),
            window_size=attn.window_size).flatten(2)
        attn_out = attn.o(attn_out).float()

        with torch.autocast(device_type=device.type, enabled=False):
            hidden = hidden + attn_out * e_chunks[2].squeeze(2)

        h_ca = block.norm3(hidden)
        ca = block.cross_attn
        q = ca.norm_q(ca.q(h_ca)).view(1, -1, num_heads, head_dim)
        k = ca.norm_k(ca.k(embedded_context)).view(1, -1, num_heads, head_dim)
        v = ca.v(embedded_context).view(1, -1, num_heads, head_dim)
        ca_out = _sdpa_attention(q, k, v).flatten(2)
        hidden = hidden + ca.o(ca_out).float()

        h_ffn = block.norm2(hidden).float() * (
            1 + e_chunks[4].squeeze(2)) + e_chunks[3].squeeze(2)
        h_ffn = block.ffn(h_ffn)
        with torch.autocast(device_type=device.type, enabled=False):
            hidden = hidden + h_ffn * e_chunks[5].squeeze(2)
        return hidden
