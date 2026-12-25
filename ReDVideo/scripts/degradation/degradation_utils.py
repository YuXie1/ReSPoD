import random


def _native_kernel(kind, size, parameters):
    """Bivariate Gaussian/generalized/plateau and circular low-pass mathematics
    follow the BasicSR kernel definitions (Copyright 2020 xinntao, Apache-2.0).
    """
    import numpy as np

    np.random.choice([kind], p=[1.0])
    if kind == "sinc":
        from scipy import special

        omega = np.random.uniform(parameters["omega"], parameters["omega"])
        with np.errstate(divide="ignore", invalid="ignore"):
            kernel = np.fromfunction(
                lambda x, y: omega * special.j1(
                    omega * np.sqrt((x - (size - 1) / 2) ** 2 + (y - (size - 1) / 2) ** 2)
                ) / (2 * np.pi * np.sqrt((x - (size - 1) / 2) ** 2 + (y - (size - 1) / 2) ** 2)),
                [size, size],
            )
        kernel[(size - 1) // 2, (size - 1) // 2] = omega ** 2 / (4 * np.pi)
        return kernel / np.sum(kernel)

    sx = np.random.uniform(parameters["sigma_x"], parameters["sigma_x"])
    isotropic = kind in {"iso", "generalized_iso", "plateau_iso"}
    if isotropic:
        covariance = np.array([[sx ** 2, 0], [0, sx ** 2]]).astype(np.float32)
    else:
        sy = np.random.uniform(parameters["sigma_y"], parameters["sigma_y"])
        angle = np.random.uniform(parameters["rotate_angle"], parameters["rotate_angle"])
        diagonal = np.array([[sx ** 2, 0], [0, sy ** 2]]).astype(np.float32)
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]]).astype(np.float32)
        covariance = np.matmul(rotation, np.matmul(diagonal, rotation.T))
    axis = np.arange(-size // 2 + 1.0, size // 2 + 1.0)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.hstack((xx.reshape(size * size, 1), yy.reshape(size * size, 1))).reshape(size, size, 2)
    radius = np.sum(np.matmul(grid, np.linalg.inv(covariance)) * grid, 2)
    if kind in {"iso", "aniso"}:
        kernel = np.exp(-0.5 * radius)
    else:
        bound = parameters["beta_gaussian" if kind.startswith("generalized") else "beta_plateau"]
        beta = np.random.uniform(bound, 1) if np.random.uniform() <= 0.5 else np.random.uniform(1, bound)
        power = np.power(radius, beta)
        kernel = np.exp(-0.5 * power) if kind.startswith("generalized") else np.reciprocal(power + 1)
    kernel = kernel / np.sum(kernel)
    return kernel / np.sum(kernel)


def native_blur(images, params):
    import cv2
    import numpy as np

    kind = str(np.random.choice(params["kernel_list"], p=params["kernel_prob"]))
    size = random.choice(params["kernel_size"])
    bounds = {key: params[key] for key in (
        "sigma_x", "sigma_y", "rotate_angle", "beta_gaussian", "beta_plateau"
    )}
    values = {key: np.random.uniform(*interval) for key, interval in bounds.items()}
    omega = params["omega"]
    bounds["omega"] = ([np.pi / 3.0, np.pi] if size < 13 else [np.pi / 5.0, np.pi]) if omega is None else omega
    values["omega"] = np.random.uniform(*bounds["omega"])
    kernels, trajectory = [], []
    for _ in images:
        trajectory.append({key: float(value) for key, value in values.items()})
        kernels.append(_native_kernel(kind, size, values))
        for key, interval in bounds.items():
            values[key] += np.random.uniform(-params[key + "_step"], params[key + "_step"])
        for key, interval in bounds.items():
            values[key] = np.clip(values[key], *interval)
    output = [cv2.filter2D(image, -1, kernel) for image, kernel in zip(images, kernels)]
    return output, {"kernel_type": kind, "kernel_size": size, "trajectory": trajectory}


def native_resize(images, params, *, target_size=None):
    import cv2
    import numpy as np

    modes = {"bilinear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA, "bicubic": cv2.INTER_CUBIC}
    interpolation = str(np.random.choice(params["resize_opt"], p=params["resize_prob"]))
    h, w = images[0].shape[:2]
    step = 0 if target_size is not None else params["resize_step"]
    scale = None

    def size_for(value):
        out_h, out_w = h * value, w * value
        if params["is_size_even"]:
            out_h, out_w = 2 * (out_h // 2), 2 * (out_w // 2)
        return int(out_h), int(out_w)

    if target_size is None:
        resize_mode = np.random.choice(["up", "down", "keep"], p=params["resize_mode_prob"])
        lower, upper = params["resize_scale"]
        scale = np.random.uniform(1, upper) if resize_mode == "up" else (
            np.random.uniform(lower, 1) if resize_mode == "down" else 1
        )
        target_size = size_for(scale)
    sizes, output, scales = [], [], []
    for image in images:
        if min(target_size) < 1:
            raise ValueError("Native degradation resize produced an empty canvas; enlarge the declared HQ crop")
        sizes.append(list(target_size))
        if scale is not None:
            scales.append(float(scale))
        output.append(cv2.resize(image, target_size[::-1], interpolation=modes[interpolation]))
        if step:
            scale = np.clip(scale + np.random.uniform(-step, step), *params["resize_scale"])
            target_size = size_for(scale)
    return output, {"interpolation": interpolation, "frame_hw": sizes, "scales": scales}


def native_noise(images, params):
    import cv2
    import numpy as np

    kind = str(np.random.choice(params["noise_type"], p=params["noise_prob"]))
    key = "gaussian_sigma" if kind == "gaussian" else "poisson_scale"
    level = np.random.uniform(*params[key])
    gray = bool(np.random.uniform() < params[kind + "_gray_noise_prob"])
    levels, output = [], []
    for image in images:
        levels.append(float(level))
        if kind == "gaussian":
            noise = np.float32(np.random.randn(*image.shape)) * level
            if gray:
                noise = noise[:, :, :1]
            output.append(image + noise)
        else:
            baseline = np.float32(image.copy())
            if gray:
                baseline = cv2.cvtColor(baseline[..., [2, 1, 0]], cv2.COLOR_BGR2GRAY)[..., None]
            baseline = np.clip(baseline.round(), 0, 255)
            bins = 2 ** np.ceil(np.log2(len(np.unique(baseline))))
            noise = np.random.poisson(baseline * bins).astype(np.float32) / bins - baseline
            output.append(image + noise * level)
        level = np.clip(level + np.random.uniform(-params[key + "_step"], params[key + "_step"]), *params[key])
    return output, {"noise_type": kind, "gray": gray, "levels": levels}


def native_jpeg(images, params):
    import cv2
    import numpy as np

    quality = round(np.random.uniform(*params["quality"]))
    output, qualities = [], []
    for image in images:
        qualities.append(quality)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("Native JPEG encoding failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None or decoded.shape != image.shape:
            raise RuntimeError("Native JPEG decoding returned a different canvas")
        output.append(decoded)
        quality = round(np.clip(quality + np.random.uniform(-params["quality_step"], params["quality_step"]), *params["quality"]))
    return output, {"qualities": qualities, "channels": "opencv_as_supplied"}
