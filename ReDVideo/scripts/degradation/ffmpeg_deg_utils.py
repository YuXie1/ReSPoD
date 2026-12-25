import numpy as np
import cv2
import random


def area_normalized_bitrate(base_bitrate, encoder_area, *, fps, reference_area, bpppf_floor, enabled=True):
    if min(base_bitrate, encoder_area, fps, reference_area) <= 0 or bpppf_floor < 0:
        raise ValueError("Bitrate normalization requires positive rate and geometry")
    effective = base_bitrate / (fps * reference_area)
    if not enabled or encoder_area <= reference_area:
        return int(base_bitrate), effective
    effective = max(effective, bpppf_floor)
    return max(int(base_bitrate), int(round(effective * fps * encoder_area))), effective


def deterministic_video_compression(images, config):
    import io

    try:
        import av
        from av.codec.context import Flags
        from av.video.frame import PictureType
    except ImportError as error:
        raise RuntimeError("Native video compression requires PyAV with the configured encoders") from error
    if not images or any(image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all() for image in images):
        raise ValueError("Native compression expects a nonempty list of finite HWC RGB frames")
    requested = random.choices(config["codec_candidates"], config["codec_prob"])[0]
    codec = config["h264_alias"] if requested == "h264" else requested
    low, high = config["bitrate_range"]
    base = int(np.random.randint(low, high + 1))
    h, w = images[0].shape[:2]
    if config["frame_fixed_size"]["even_adjust"]:
        h, w = h - h % 2, w - w % 2
    if h < 2 or w < 2:
        raise ValueError("Native codec requires a nonempty even encoder canvas")
    rate = config["bitrate_area_normalization"]
    bitrate, effective = area_normalized_bitrate(
        base, h * w, fps=config["fps"], reference_area=rate["reference_area"],
        bpppf_floor=rate["bpppf_floor"], enabled=rate["enabled"],
    )
    buffer = io.BytesIO()
    resized = []
    try:
        with av.open(buffer, "w", "mp4") as container:
            stream = container.add_stream(codec, rate=config["fps"])
            stream.width, stream.height = w, h
            stream.pix_fmt = config["pix_fmt"]
            stream.bit_rate = bitrate
            stream.thread_count = config["thread_count"]
            stream.gop_size = config["gop_size"]
            stream.max_b_frames = config["max_b_frames"]
            options = {"threads": str(config["thread_count"])}
            if codec in {"libx264", "h264"}:
                options["x264-params"] = config["x264_params"]
            stream.codec_context.options = options
            if config["bitexact"]:
                stream.codec_context.flags |= Flags.bitexact
            for image in images:
                image = np.ascontiguousarray(image.astype(np.uint8))
                resized.append(image.shape[:2] != (h, w))
                if resized[-1]:
                    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
                    image = np.ascontiguousarray(image)
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                frame = frame.reformat(width=w, height=h, format=config["pix_fmt"])
                frame.pict_type = PictureType.NONE
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        encoded = buffer.getvalue()
        output, picture_types = [], []
        with av.open(io.BytesIO(encoded), "r", "mp4") as container:
            if len(container.streams.video) != 1:
                raise RuntimeError("Native codec returned an invalid video-stream count")
            for frame in container.decode(video=0):
                output.append(frame.to_rgb().to_ndarray().astype(np.float32))
                picture_types.append(str(frame.pict_type).split(".")[-1])
    except Exception as error:
        raise RuntimeError(f"Native video compression with codec {codec!r} failed; no fallback was applied") from error
    if len(output) != len(images) or any(frame.shape != (h, w, 3) for frame in output):
        raise RuntimeError("Native codec changed the frame count or fixed encoder canvas")
    return output, {
        "requested_codec": requested, "codec": codec, "base_bitrate": base,
        "final_bitrate": bitrate, "effective_bpppf": effective,
        "encoder_area": h * w, "encoder_wh": [w, h], "encoded_bytes": len(encoded),
        "realized_bitrate": int(round(len(encoded) * 8 * config["fps"] / len(output))),
        "pict_types": picture_types, "resized_to_fixed_canvas": resized,
        "frames": len(output), "intermediate_lossy_codec": None,
    }
