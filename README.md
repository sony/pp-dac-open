<h1 align="center">PP-DAC-Open</h1>

*PP-DAC* (*PianoPoet DAC*) is the 48 kHz stereo neural audio codec developed for [*PianoPoet*](https://github.com/sony/pianopoet-open).

It uses a DAC-style convolutional encoder/decoder with a 960x downsampling ratio (50 Hz frame rate) and a 64-bit binary scalar quantization bottleneck.

This repository contains the training and chunkwise full-track reconstruction code for PP-DAC.

📖 Read our [paper](https://arxiv.org/abs/2612.11981)
🤗 Download the checkpoints from our [Hugging Face page](https://huggingface.co/loubb/pianopoet)
🎹 Listen to examples on our [demo page](https://zzaudio.github.io/pianopoet-demopage/)
🎼 Main PianoPoet repository: [sony/pianopoet-open](https://github.com/sony/pianopoet-open)

## Installation

Installation requires Python 3.11 or later.

To install the package with `pip`, run:

```bash
git clone https://github.com/sony/pp-dac-open.git && cd pp-dac-open
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

To install with `uv`, run:

```bash
git clone https://github.com/sony/pp-dac-open.git && cd pp-dac-open
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

Run the commands below from the repository root.

## Prepare Your Data

Both training configurations expect a local `configs/data/manifests/train.txt`.
It is not included in the repository. The
[example manifest](configs/data/manifests/example.txt) contains fictional paths
to show the format and cannot be used directly for training. Generate your own
manifest with [scripts/collect_manifest_txt.py](scripts/collect_manifest_txt.py):

```bash
python scripts/collect_manifest_txt.py \
    --dataset-root data/train \
    --output configs/data/manifests/train.txt
```

The YAML locates manifest files relative to the repository root. Each audio path
inside a manifest is relative to its dataset root (`data.dataset_root` for
training), with one file per line. Update those settings if you use different
locations. By default, validation is split from the training manifest
(`data.val_manifests: null`). For reconstruction, repeat the command with
`--dataset-root data/test --output configs/data/manifests/test.txt`.
Generated manifests in `configs/data/manifests/` are ignored by Git.

## Training

PP-DAC training is organized into two stages:

1. **Stage 1 — Short-context pretraining** ([configs/train/pp_dac_stage1_pretrain.yaml](configs/train/pp_dac_stage1_pretrain.yaml)):
   trains from scratch with 30,716-sample crops (32 latent frames, ≈ 0.64 s at 48 kHz).
2. **Stage 2 — Long-context continuation** ([configs/train/pp_dac_stage2_long_context.yaml](configs/train/pp_dac_stage2_long_context.yaml)):
   resumes from the Stage 1 checkpoint with 61,436-sample crops (64 latent frames, ≈ 1.28 s at 48 kHz).

The codec architecture is defined in
[configs/model/codec/dac_style_full_codec_stereo_r3588_gfsq_4x16bit_v2.yaml](configs/model/codec/dac_style_full_codec_stereo_r3588_gfsq_4x16bit_v2.yaml).
Training combines stereo L/R + Mid/Side multi-scale mel reconstruction loss with
multi-period and multi-resolution adversarial and feature-matching losses, along
with generator EMA tracking.

| Setting             | Stage 1 (`pp_dac_stage1_pretrain`)                    | Stage 2 (`pp_dac_stage2_long_context`)                |
| ------------------- | ------------------------------------------------------- | ------------------------------------------------------- |
| Audio               | 48,000 Hz, stereo                                       | 48,000 Hz, stereo                                       |
| Stride / Frame rate | 960× (50 Hz)                                           | 960× (50 Hz)                                           |
| Bottleneck          | 4 × 16-bit grouped FSQ (64-bit)                        | 4 × 16-bit grouped FSQ (64-bit)                        |
| Training segment    | 30,716 samples (32 frames, ≈ 0.64 s)                   | 61,436 samples (64 frames, ≈ 1.28 s)                   |
| Validation segment  | 959,996 samples (≈ 20 s)                               | 959,996 samples (≈ 20 s)                               |
| Batch size          | 24 (train) / 1 (val)                                    | 24 (train) / 1 (val)                                    |
| Precision           | `bf16-mixed`                                          | `bf16-mixed`                                          |
| Optimizers (G & D)  | AdamW (`lr=1e-4`, `wd=1e-3`, `betas=(0.8, 0.99)`) | AdamW (`lr=1e-4`, `wd=1e-3`, `betas=(0.8, 0.99)`) |
| LR schedule         | 10k warmup + cosine decay to `1e-6`                   | 10k warmup + cosine decay to `1e-6`                   |
| Generator EMA       | Enabled (`decay=0.9999`, warmup)                      | Enabled (`decay=0.9999`, warmup)                      |

> **Note on segment lengths**: Because the codec uses strides `[3, 5, 8, 8]`,
> decoder outputs have length `960 * latent_frames - 4`. Preserve stride-aligned
> crop lengths (such as `30716`, `61436`, `959996`) when changing segment sizes.

### Run Stage 1

```bash
bash jobs/train_stage1_pretrain.sh
```

Or invoke the training script directly:

```bash
python scripts/train.py --config configs/train/pp_dac_stage1_pretrain.yaml
```

### Run Stage 2

Resume from the Stage 1 checkpoint:

```bash
bash jobs/train_stage2_long_context.sh runs/pp_dac_stage1_pretrain/checkpoints/latest.ckpt
```

Or directly:

```bash
python scripts/train.py \
    --config configs/train/pp_dac_stage2_long_context.yaml \
    --ckpt-path runs/pp_dac_stage1_pretrain/checkpoints/latest.ckpt
```

### Training Outputs

Artifacts are written under `runs/<run_name>/`:

- `resolved_config.json` — composed configuration snapshot used for reproducible inference.
- `checkpoints/` — step checkpoints and `latest.ckpt`.
- `lightning_logs/` — TensorBoard logs.

## Inference (Chunkwise Full-Track Reconstruction)

To reconstruct long audio tracks with bounded GPU memory, use
[scripts/infer_manifest_reconstruct_chunkwise.py](scripts/infer_manifest_reconstruct_chunkwise.py)
or the helper script
[jobs/inference/reconstruct_chunkwise.sh](jobs/inference/reconstruct_chunkwise.sh).
Inference loads `runs/<run_name>/resolved_config.json` alongside the checkpoint
to guarantee architecture and preprocessing parity.

```bash
bash jobs/inference/reconstruct_chunkwise.sh \
    pp_dac_stage2_long_context \
    data/test \
    configs/data/manifests/test.txt \
    outputs/pp_dac_stage2_long_context
```

- Uses `overlap-save` by default (`--device auto`, `--inference-dtype bfloat16`, `--output-format flac`).
- Set `STRATEGY=overlap-add` to switch to overlap-add chunking.
- Override GPU selection with `CUDA_VISIBLE_DEVICES=...`.

## Citation

```bibtex
@misc{bradshaw2026pianopoetunifyingpianotranscription,
      title={PianoPoet: Unifying Piano Transcription and Rendering via Autoregressive Modeling},
      author={Louis Bradshaw and Zhi Zhong and Shuyang Cui and Keisuke Toyama and Kin Wai Cheuk and Christian Simon and Seungheon Doh and Qiyu Wu and Wei-Hsiang Liao and Shusuke Takahashi and Yuki Mitsufuji},
      year={2026},
      eprint={2612.11981},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2612.11981},
}
```
