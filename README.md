<div align="center">
  <h1>ReSPoD: Region-Specialized On-Policy Distillation for Fine-Grained Video Super-Resolution</h1>
  <p>
    Mingchen Zhong, Dong Li, Jie Huang, Xin Lu, Zihao Fan, Xueyang Fu<br>
    University of Science and Technology of China (USTC) &nbsp;·&nbsp; <i>AAAI 2027</i>
  </p>
  <p>
    <a href="https://huggingface.co/Yuxie/ReSPoD"><img alt="Models" src="https://img.shields.io/badge/Models-HuggingFace-ffd21e?style=flat&logo=huggingface&logoColor=black"></a>
    <a href="https://huggingface.co/datasets/Yuxie/ReDVideo"><img alt="ReDVideo" src="https://img.shields.io/badge/ReDVideo-Dataset-32a852?style=flat&logo=huggingface&logoColor=black"></a>
    <a href="./LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-2563eb?style=flat"></a>
  </p>
  <img src="assets/visual.jpg" alt="Qualitative comparisons on ReDVideo" width="100%">
  <br>
  <i>Qualitative comparisons on ReDVideo (top: text regions, bottom: face regions).</i>
</div>

---

## Abstract

Generative video super-resolution can synthesize realistic details, but perceptual realism does not guarantee restoration correctness, especially for text and face regions. Natural textures allow multiple plausible completions, whereas small text must remain readable and faces must preserve identity and geometry. Existing generative SR alignment mainly optimizes whole-frame fidelity or perceptual preference, and directly mixing OCR, face, and general-quality rewards is insufficient because these signals act on different regions and may favor incompatible updates. We propose **ReSPoD**, which has two parts: (1) scene-customized reward optimization for expert teachers, which builds domain experts for difficult regions such as small text and faces; and (2) region-aware multi-teacher flow-matching OPD, which queries complete teacher fields on the student's restoration states and weights their matching losses with text, face, and background masks. ReSPoD first customizes three experts: an OCR teacher coupling character-level preference, hallucination suppression, and tiny-text fallback with text-region optimization; a face teacher coupling matched face quality, hallucination control, and small-face fallback with face-region optimization; and a global restoration teacher guided by full-video fidelity and perceptual quality. It then distills these experts into one student on the student's own restoration trajectories. Unlike sample- or task-level OPD and model merging, ReSPoD evaluates multiple teacher fields on the same student-visited states and weights their matching losses within each video, avoiding both sample-level teacher selection and a single weighted reward objective. Experiments on VSR benchmarks and targeted text/face evaluations show that ReSPoD improves local semantic restoration while maintaining strong overall visual quality.

---

## Overview

<div align="center">
  <img src="assets/framework.png" alt="ReSPoD framework overview" width="95%">
</div>

Overview of ReSPoD: scene-specialized OCR, face, and general teachers trained with region-aware rewards are distilled into a single student via region-wise multi-teacher flow-matching OPD.

---

## TODO

- [x] Release inference code and pretrained weights.
- [x] Release the ReDVideo benchmark and evaluation scripts.
- [x] Release OPD training code.

---

## Installation

```bash
git clone https://github.com/YuXie1/ReSPoD.git
cd ReSPoD
conda create -n respod python=3.10 -y
conda activate respod
# Install PyTorch >= 2.1 matching your CUDA version (https://pytorch.org/get-started/locally/)
pip install -r requirements.txt
```

Requires Python 3.10 and PyTorch >= 2.1 with CUDA. Install ffmpeg for H.264 MP4 output.

## Pretrained Weights

Download the three checkpoint files into `./checkpoints/ReSPoD/`:

| File | Description |
| :--- | :--- |
| `respod.safetensors` | ReSPoD 4× VSR diffusion transformer weights. |
| `prompt_embedding.safetensors` | Precomputed empty-prompt text embedding. |
| `Wan2.2_VAE.pth` | 3D VAE weights from [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). |

```bash
pip install -U huggingface_hub
hf download Yuxie/ReSPoD --local-dir ./checkpoints/ReSPoD
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ./checkpoints/ReSPoD
```

The ReSPoD weights are also available on [Baidu Netdisk](https://pan.baidu.com/s/1jIh9tW0QquTP3NdnlMaBxw?pwd=3w9i) (code: `3w9i`).

## Inference

Single video to MP4:

```bash
python inference.py --input input.mp4 --output output.mp4
```

Single frame directory to PNG frames:

```bash
python inference.py --input frames/ --output output_frames/
```

Batch inference on a dataset directory of clip folders (e.g., `ReDVideo`, `SPMCS`, `UDM10`, `YouHQ40`, or `VideoLQ`):

```bash
# ReDVideo
python inference.py --input ./ReDVideo/LR --output ./outputs/ReDVideo --seed-dataset ReDVideo

# General VSR benchmarks (e.g., SPMCS, UDM10, YouHQ40, VideoLQ)
python inference.py --input ./datasets/UDM10/LQ --output ./outputs/UDM10 --seed-dataset UDM10
```

> If you encounter out-of-memory (OOM) issues, add `--cpu-offload` to the command. For more options and usage, please refer to [`inference.py`](./inference.py).

## Evaluation

### ReDVideo

16 text/face metrics (see [`ReDVideo/README.md`](./ReDVideo/README.md) for dataset setup):

```bash
python ReDVideo/scripts/evaluate_redvideo.py \
    --data-root ./ReDVideo \
    --sr-root ./outputs/ReDVideo \
    --output-dir ./eval_results/respod \
    --cache-dir ./eval_cache \
    --device cuda
```

### General VSR Benchmarks

`pip install pyiqa`; computes frame-averaged PSNR, SSIM, LPIPS, DISTS, CLIP-IQA, MUSIQ, MANIQA, and NIQE:

```bash
# Paired datasets (SPMCS, UDM10, YouHQ40)
python scripts/evaluate_vsr.py --sr-dir ./outputs/UDM10 --gt-dir ./datasets/UDM10/GT

# No-reference datasets (VideoLQ)
python scripts/evaluate_vsr.py --sr-dir ./outputs/VideoLQ
```

## Training

We provide the training code for Region-Wise Multi-Teacher On-Policy Distillation (OPD).

### 1. Preparation

1. Download `Wan2.2_VAE.pth` and `prompt_embedding.safetensors` into `./checkpoints/ReSPoD/` (see [Pretrained Weights](#pretrained-weights)).
2. Edit [`configs/opd.yaml`](./configs/opd.yaml) to set paths to your student initialization checkpoint (`model.student_init`), teacher checkpoints (`teachers.ocr`, `teachers.face`, `teachers.general`; full checkpoints or LoRA adapters), and dataset (`data.lr_dir`, `data.annotations_dir`).
3. Organize training LR clips (frame folders or video files) and optional per-frame bounding-box annotations (if starting from HR videos, 4× LR clips can be generated via `ReDVideo/scripts/degrade_redvideo.py --hr-dir ./datasets/train/HR --out-dir ./datasets/train/LR`):

```text
datasets/train/
├── LR/
│   ├── clip_001/               # frame folder: 00000000.png ...
│   └── clip_002.mp4            # or one video file per clip
└── annotations/
    ├── clip_001/
    │   └── annotations.jsonl   # ReDVideo layout
    └── clip_002.jsonl          # or one JSONL file per clip
```

Each JSONL line gives per-frame bounding boxes in HR pixel coordinates:

```json
{"frame": 0, "text_boxes": [[x0, y0, x1, y1]], "face_boxes": [[x0, y0, x1, y1]]}
```

Clips without annotations are supervised by the general teacher over the full frame.

### 2. Run Training

```bash
# Multi-GPU
torchrun --nproc_per_node=8 train_opd.py --config configs/opd.yaml

# Single GPU
python train_opd.py --config configs/opd.yaml
```

Hyperparameters are configured in [`configs/opd.yaml`](./configs/opd.yaml) (see `python train_opd.py --help` for CLI options). To run inference with the trained LoRA checkpoint:

```bash
python inference.py --input input.mp4 --output output.mp4 \
    --ckpt ./checkpoints/student_init.safetensors \
    --lora ./outputs/opd/final_lora.safetensors
```

## ReDVideo Benchmark

**ReDVideo** contains **150 real-world videos (28,994 frames)** across 540p, 720p, and 1080p resolutions (60 text-focused, 60 face-focused, and 30 mixed clips; balanced 75 tiny / 75 small primary LR size bins), paired with 4× LR inputs generated following the RealBasicVSR degradation pipeline, per-frame text/face annotations, and evaluation scripts.

| Component | Description | Download |
| :--- | :--- | :--- |
| **Code** | Manifest, protocol, frame extraction, LR degradation, and evaluation scripts | [`ReDVideo/`](./ReDVideo/) |
| **Annotations** (`~29 MB`) | Per-frame text/face annotations, instance tracks, and metadata (`ReDVideo_Annotations_v1.0.tar.gz`) | [GitHub Releases (`redvideo-v1.0`)](https://github.com/YuXie1/ReSPoD/releases/tag/redvideo-v1.0) |
| **Videos** (`~26 GB`) | 150 HR + 150 LR lossless RGB24 FFV1 MKV clips | [HuggingFace](https://huggingface.co/datasets/Yuxie/ReDVideo) \| [Baidu Netdisk](https://pan.baidu.com/s/1IPJTXqRqUp87POgcKaRkcA?pwd=8f9c) (code: `8f9c`) |

See [`ReDVideo/README.md`](./ReDVideo/README.md) for dataset statistics, directory layout, and evaluation instructions.

## Citation

If you find ReSPoD or ReDVideo useful in your research, please consider citing:

```bibtex
@inproceedings{zhong2027respod,
  title     = {ReSPoD: Region-Specialized On-Policy Distillation for Fine-Grained Video Super-Resolution},
  author    = {Zhong, Mingchen and Li, Dong and Huang, Jie and Lu, Xin and Fan, Zihao and Fu, Xueyang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

All code in this repository is released under the **Apache License 2.0** (see [`LICENSE`](./LICENSE)). Pretrained model weights and the ReDVideo dataset are released under **CC-BY-NC-4.0** for non-commercial research use only (see [`ReDVideo/LICENSE`](./ReDVideo/LICENSE) for dataset terms of use).

## Acknowledgements

This project is built upon [Wan2.2](https://github.com/Wan-Video/Wan2.2). We thank the authors for releasing their code and pretrained models.

## Contact

`zmcsa24010071@mail.ustc.edu.cn`, `xyfu@ustc.edu.cn`
