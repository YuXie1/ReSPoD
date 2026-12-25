from __future__ import annotations

import random
import copy
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
import torch

from .degradation_utils import (
    native_blur,
    native_resize,
    native_noise,
    native_jpeg,
)
from .ffmpeg_deg_utils import deterministic_video_compression

__all__ = ["NativeDegradationResult", "degrade_native_x4", "resolve_native_degradation_config"]


_NATIVE_RNG_LOCK = threading.RLock()
_NATIVE_ORDER = ("blur", "resize", "noise", "jpeg", "video_compression",
                 "blur", "resize", "noise", "jpeg", "video_compression", "final_resize")


@dataclass(frozen=True)
class NativeDegradationResult:

    native_lr: torch.Tensor
    geometry: dict
    receipt: dict


def _native_default_config():
    blur = dict(kernel_size=[7, 9, 11, 13, 15, 17, 19, 21],
                kernel_list=["iso", "aniso", "generalized_iso", "generalized_aniso", "plateau_iso", "plateau_aniso", "sinc"],
                kernel_prob=[.405, .225, .108, .027, .108, .027, .1],
                rotate_angle=[-3.1416, 3.1416], beta_gaussian=[.5, 4], beta_plateau=[1, 2],
                sigma_x_step=.02, sigma_y_step=.02, rotate_angle_step=.31416,
                beta_gaussian_step=.05, beta_plateau_step=.1, omega_step=.0628,
                omega=None, prob=1.0)
    resize = dict(resize_opt=["bilinear", "area", "bicubic"], resize_prob=[1 / 3, 1 / 3, 1 / 3],
                  is_size_even=True, prob=1.0)
    noise = dict(noise_type=["gaussian", "poisson"], noise_prob=[.5, .5],
                 gaussian_gray_noise_prob=.4, poisson_gray_noise_prob=.4,
                 gaussian_sigma_step=.1, poisson_scale_step=.005, prob=1.0)
    jpeg = dict(quality=[30, 95], quality_step=3, prob=1.0)
    chain = [
        {"op": "blur", "params": dict(blur, sigma_x=[.2, 3], sigma_y=[.2, 3])},
        {"op": "resize", "params": dict(resize, resize_mode_prob=[.2, .7, .1], resize_scale=[.15, 1.5], resize_step=.015)},
        {"op": "noise", "params": dict(noise, gaussian_sigma=[1, 30], poisson_scale=[.05, 3])},
        {"op": "jpeg", "params": jpeg}, {"op": "video_compression", "params": {"prob": 1.0}},
        {"op": "blur", "params": dict(blur, sigma_x=[.2, 1.5], sigma_y=[.2, 1.5])},
        {"op": "resize", "params": dict(resize, resize_mode_prob=[.3, .4, .3], resize_scale=[.3, 1.2], resize_step=.03)},
        {"op": "noise", "params": dict(noise, gaussian_sigma=[1, 25], poisson_scale=[.05, 2.5])},
        {"op": "jpeg", "params": jpeg}, {"op": "video_compression", "params": {"prob": 1.0}},
        {"op": "final_resize", "params": {"resize_opt": ["bicubic"], "resize_prob": [1.0], "is_size_even": False, "prob": 1.0}},
    ]
    return copy.deepcopy({
        "profile": "native_x4_standard", "version": 1, "scale": 4,
        "chain": [copy.deepcopy(step) for step in chain],
        "video_compression": {
            "codec_candidates": ["libx264", "h264", "mpeg4"], "codec_prob": [1 / 3, 1 / 3, 1 / 3],
            "h264_alias": "libx264", "pix_fmt": "yuv420p", "fps": 25, "gop_size": 10,
            "max_b_frames": 2, "thread_count": 1, "bitexact": True, "bitrate_range": [10000, 100000],
            "bitrate_area_normalization": {"enabled": True, "reference_area": 65536, "bpppf_floor": .060},
            "x264_params": "threads=1:lookahead-threads=1:sliced-threads=0:sync-lookahead=0:rc-lookahead=0:deterministic=1:aq-mode=0:mbtree=0:psy=0",
            "frame_fixed_size": {"resize_impl": "cv2", "interpolation": "INTER_LINEAR", "cv2_num_threads": 1,
                                 "even_adjust": True, "reformat": "colorspace_only", "pict_type": "NONE"},
        },
    })


def _merge_native_config(default, override, context="native_degradation"):
    if not isinstance(override, Mapping):
        raise ValueError(f"{context} must be a mapping")
    if set(override) - set(default):
        raise ValueError(f"Unknown {context} fields: {sorted(set(override) - set(default))}")
    result = copy.deepcopy(default)
    for key, value in override.items():
        result[key] = _merge_native_config(default[key], value, context + "." + key) if isinstance(default[key], dict) else copy.deepcopy(value)
    return result


def _finite_number(value, context):
    import math

    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{context} must be a finite number")
    return float(value)


def _interval(value, context, *, minimum=None, maximum=None):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{context} must have two endpoints")
    low, high = (_finite_number(item, context) for item in value)
    if low > high or (minimum is not None and low < minimum) or (maximum is not None and high > maximum):
        raise ValueError(f"Invalid {context} interval")
    return low, high


def _probabilities(values, labels, allowed, context):
    import math

    if not isinstance(labels, (list, tuple)) or not labels or any(label not in allowed for label in labels):
        raise ValueError(f"Invalid {context} choices")
    if not isinstance(values, (list, tuple)) or len(values) != len(labels):
        raise ValueError(f"{context} probabilities and choices must align")
    numbers = [_finite_number(value, context) for value in values]
    if min(numbers) < 0 or not math.isclose(sum(numbers), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{context} probabilities must sum to one")


def resolve_native_degradation_config(config=None):
    default = _native_default_config()
    if config is None:
        cfg = default
    elif isinstance(config, str):
        if config != "native_x4_standard":
            raise ValueError("Unknown native degradation profile")
        cfg = default
    else:
        if not isinstance(config, Mapping):
            raise ValueError("Native degradation config must be a profile name or mapping")
        override = dict(config)
        cfg = _merge_native_config(default, override)
    if cfg["profile"] != "native_x4_standard" or type(cfg["version"]) is not int or cfg["version"] != 1 or type(cfg["scale"]) is not int or cfg["scale"] != 4:
        raise ValueError("Native degradation requires the version-one strict x4 profile")
    chain = cfg["chain"]
    if not isinstance(chain, (list, tuple)) or len(chain) != len(_NATIVE_ORDER):
        raise ValueError("Native degradation requires the full eleven-operator chain")
    for index, (step, expected) in enumerate(zip(chain, _NATIVE_ORDER)):
        if not isinstance(step, Mapping) or set(step) != {"op", "params"} or step["op"] != expected:
            raise ValueError("Native degradation operator order/schema changed")
        params = step["params"]
        required = default["chain"][index]["params"]
        if not isinstance(params, Mapping) or set(params) != set(required):
            raise ValueError(f"Native {expected} parameters must be fully explicit")
        if not 0 <= _finite_number(params["prob"], "operator probability") <= 1 or (expected == "final_resize" and params["prob"] != 1):
            raise ValueError("Invalid native operator probability")
        if expected == "blur":
            _probabilities(params["kernel_prob"], params["kernel_list"], default["chain"][0]["params"]["kernel_list"], "blur kernel")
            if not isinstance(params["kernel_size"], (list, tuple)) or not params["kernel_size"] or any(type(size) is not int or size < 3 or not size % 2 for size in params["kernel_size"]):
                raise ValueError("Blur kernels must have positive odd sizes")
            for key in ("sigma_x", "sigma_y", "beta_gaussian", "beta_plateau"):
                if _interval(params[key], key)[0] <= 0:
                    raise ValueError(f"{key} must be positive")
            _interval(params["rotate_angle"], "rotate angle")
            if params["omega"] is not None:
                _interval(params["omega"], "omega", minimum=1e-12, maximum=3.141592653589793)
            steps = ["sigma_x_step", "sigma_y_step", "rotate_angle_step", "beta_gaussian_step", "beta_plateau_step", "omega_step"]
        elif expected in {"resize", "final_resize"}:
            _probabilities(params["resize_prob"], params["resize_opt"], {"bilinear", "area", "bicubic"}, "resize interpolation")
            if type(params["is_size_even"]) is not bool:
                raise ValueError("Resize even-size policy must be boolean")
            if expected == "resize":
                _probabilities(params["resize_mode_prob"], ["up", "down", "keep"], {"up", "down", "keep"}, "resize mode")
                low, high = _interval(params["resize_scale"], "resize scale")
                if not 0 < low <= 1 <= high or not params["is_size_even"]:
                    raise ValueError("Native temporal resize requires positive scale containing one and even sizing")
                steps = ["resize_step"]
            else:
                if params["resize_opt"] != ["bicubic"] or params["resize_prob"] != [1.0] or params["is_size_even"]:
                    raise ValueError("Final native resize must be strict bicubic x4")
                steps = []
        elif expected == "noise":
            _probabilities(params["noise_prob"], params["noise_type"], {"gaussian", "poisson"}, "noise")
            _interval(params["gaussian_sigma"], "Gaussian pixel sigma", minimum=0)
            _interval(params["poisson_scale"], "Poisson scale", minimum=0)
            for key in ("gaussian_gray_noise_prob", "poisson_gray_noise_prob"):
                if not 0 <= _finite_number(params[key], key) <= 1:
                    raise ValueError("Gray-noise probability must be in [0,1]")
            steps = ["gaussian_sigma_step", "poisson_scale_step"]
        elif expected == "jpeg":
            _interval(params["quality"], "JPEG quality", minimum=0, maximum=100)
            steps = ["quality_step"]
        else:
            steps = []
        if any(_finite_number(params[key], key) < 0 for key in steps):
            raise ValueError("Temporal parameter steps must be nonnegative")
    vc = cfg["video_compression"]
    _probabilities(vc["codec_prob"], vc["codec_candidates"], {"libx264", "h264", "mpeg4"}, "video codec")
    for key in ("h264_alias", "pix_fmt", "fps", "gop_size", "max_b_frames", "thread_count", "bitexact", "x264_params", "frame_fixed_size"):
        if vc[key] != default["video_compression"][key]:
            raise ValueError(f"The deterministic native codec {key} contract cannot change")
    low, high = _interval(vc["bitrate_range"], "bitrate", minimum=1)
    if low != int(low) or high != int(high):
        raise ValueError("Bitrate endpoints must be integral")
    rate = vc["bitrate_area_normalization"]
    if type(rate["enabled"]) is not bool or type(rate["reference_area"]) is not int or rate["reference_area"] <= 0 or _finite_number(rate["bpppf_floor"], "bitrate floor") < 0:
        raise ValueError("Invalid area-normalized bitrate policy")
    return cfg


@torch.no_grad()
def degrade_native_x4(hq, seed, config=None):
    import av
    import cv2
    import numpy as np
    import scipy

    if not torch.is_tensor(hq) or hq.ndim != 5 or hq.shape[:2] != (1, 3) or not hq.is_floating_point() or min(hq.shape[2:]) < 1:
        raise ValueError("Native degradation requires one nonempty BCTHW RGB floating video")
    if not bool(torch.isfinite(hq).all()) or float(hq.min()) < -1 or float(hq.max()) > 1:
        raise ValueError("Native degradation requires finite HQ RGB in [-1,1]")
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("Native degradation seed must be an explicit unsigned 32-bit integer")
    _, _, frames, h, w = hq.shape
    if h % 4 or w % 4:
        raise ValueError("Native x4 HQ geometry must be divisible by four; cropping belongs upstream")
    cfg = resolve_native_degradation_config(config)
    source = ((hq.detach().float().cpu() + 1) * 127.5).clamp(0, 255)
    source = source[0].permute(1, 2, 3, 0).numpy()
    images = [np.ascontiguousarray(image) for image in source]
    operators = {"blur": native_blur, "resize": native_resize, "noise": native_noise, "jpeg": native_jpeg}
    actual = []
    with _NATIVE_RNG_LOCK:
        python_state, numpy_state, cv2_threads = random.getstate(), np.random.get_state(), cv2.getNumThreads()
        try:
            random.seed(seed)
            np.random.seed(seed)
            cv2.setNumThreads(1)
            for index, step in enumerate(cfg["chain"]):
                op, params = step["op"], step["params"]
                skipped = np.random.uniform() > params["prob"]
                detail = {}
                if not skipped:
                    if op == "video_compression":
                        images, detail = deterministic_video_compression(images, cfg["video_compression"])
                    elif op == "final_resize":
                        images, detail = native_resize(images, params, target_size=(h // 4, w // 4))
                    else:
                        images, detail = operators[op](images, params)
                actual.append({"index": index, "op": op, "skipped": bool(skipped), **detail})
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            cv2.setNumThreads(cv2_threads)
    native = np.stack([np.clip(np.round(image), 0, 255) for image in images])
    if native.shape != (frames, h // 4, w // 4, 3) or not np.isfinite(native).all():
        raise RuntimeError("Native degradation changed the frame count or strict x4 canvas")
    tensor = torch.from_numpy(native).float().permute(3, 0, 1, 2).unsqueeze(0) / 127.5 - 1
    geometry = {"scale": 4, "input_hw": [h, w], "target_hw": [h, w], "native_hw": [h // 4, w // 4],
                "num_frames": frames, "batch_size": 1, "channels": 3, "padding": [0, 0, 0, 0]}
    receipt = {"profile": cfg["profile"], "version": cfg["version"], "seed": seed,
               "effective_config": cfg, "ops": actual,
               "environment": {"numpy": np.__version__, "opencv": cv2.__version__, "scipy": scipy.__version__,
                               "pyav": av.__version__, "libav": {key: list(value) for key, value in av.library_versions.items()}}}
    return NativeDegradationResult(tensor, geometry, receipt)
