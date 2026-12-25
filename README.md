# EOMentor

**Correcting Observation and Localization Errors for Remote Sensing Visual Grounding**

Given an overhead image and a referring query, EOMentor predicts a horizontal bounding box (HBB) or the four vertices of an oriented bounding box (OBB). With Adaptive Crop, the model can optionally inspect one zoomed `crop_zoom` tile before localizing the target. The [project page](https://yuchenwu73.github.io/eomentor/) illustrates how observation and localization corrections improve grounding.

## Overview

EOMentor follows a two-stage training recipe over an image-disjoint **70% / 30%** split of the 132,196-record EarthCues training collection (74,930 distinct source images):

1. **Stage 1 — Tool-Aware SFT** on 70% $\mathcal{D}_{\mathrm{SFT}}$ (92,564 records): 1 epoch with LLM-only LoRA (`r=16, alpha=32`, frozen ViT and aligner) to teach the `crop_zoom` and HBB/OBB output interfaces (`No rationale` initialization $\theta_0$).
2. **Stage 2 — Two-Round Iterative Look2Box** on the image-disjoint 30% $\mathcal{D}_{\mathrm{L2B}}$ (39,632 records) plus unbiased clean GT replay from $\mathcal{D}_{\mathrm{SFT}}$:
   - **Diagnostic Routing**: mines greedy rollouts per round and routes trajectories into VAC, GSC, uniform on-policy Anchors, and unbiased SFT Replay with inverse-size source weighting.
   - **Decision-Separated Symmetric OPSD**: full-vocabulary Jensen–Shannon divergence (JSD) against the frozen self-teacher, supplying verified cues and reference box coordinates in text on Turn-2 box rows while keeping Turn-1 preservation rows unprivileged.
   - **VAC (View-Action Correction)**: Pure-G4 + Best-of-3 counterfactual probing across `crop-to-full`, `tile-to-tile`, `miss-rescue`, and size-gated `full-to-crop` transitions, emitting paired Turn-1 (`vac_obs`) and Turn-2 (`vac_box`) updates plus gentle `gsc_obs` preservation.
   - **GSC (Geometric Suffix Correction)**: quality-gated prefix continuation ($\Delta\mathrm{IoU} > 0.05$, $\mathrm{IoU}_{\mathrm{corr}} \ge 0.50$), decimal digit place weighting (`0.5 / 1.0 / 1.5 / 2.0`), and differentiable cyclic-invariant expected-coordinate Smooth-L1 ($\beta = 0.02$).
   - **Iterative Self-Evolution**: 2 rounds with unfrozen all-linear LoRA across LLM, ViT, and aligner (`r=64, alpha=128`, global batch size 48 on 4×A100, Round-1 `lr=3e-5 / vit_lr=1e-5`, merged to $\theta_1$ and halved in Round 2 to `1.5e-5 / 5e-6`).

## Inference

Use Linux, Python 3.12, and a single NVIDIA GPU with at least 14 GiB free. Install CUDA-enabled PyTorch 2.10.0, then install the package:

```bash
python -m pip install -e '.[model]'
python -m pip install --no-build-isolation flash-attn==2.8.3

hf auth login
hf download yuchenwu73/EOMentor --local-dir models/EOMentor

CUDA_VISIBLE_DEVICES=0 eomentor-predict --model models/EOMentor \
  --image examples/scene.jpg --type hbb --protocol adaptive \
  --query "the large impact crater in the lower half of the image"
```

Use `--protocol full` to disable Adaptive Crop and `--type obb` for oriented boxes. The JSON output returns `box_pixels` mapped back to **original-image pixels**, along with `crop_window_pixels` whenever `crop_zoom` was invoked.

```python
from eomentor.inference import ground_image, load_model

model = load_model("models/EOMentor")
result = ground_image(
    model,
    "examples/scene.jpg",
    "the large impact crater in the lower half of the image",
    protocol="adaptive",
)
print(result["box_pixels"])
```

## Training Pipeline

| Stage | Description | Entry Points |
| --- | --- | --- |
| Build EarthCues | Filter 7 public sources (including boundary-clipped OBB recovery), propose and verify visual cues, and split 70/30 by source image. | [Data guide](docs/data.md) · [EarthCues](eomentor/earthcues/) |
| Stage-1 SFT | Prepare No rationale trajectories on 70% $\mathcal{D}_{\mathrm{SFT}}$ and train LLM-only LoRA (`r=16, alpha=32`). | [SFT preparation](eomentor/sft/prepare.py) · [SFT launcher](scripts/train_sft.sh) |
| Stage-2 Look2Box | Mine $\mathcal{D}_{\mathrm{L2B}}$, build routed single-decision rows, and run 2-round Look2Box (`r=64, alpha=128`, LLM+ViT+Aligner). | [Look2Box guide](docs/look2box.md) · [Plugin](eomentor/look2box/plugin.py) · [Launcher](scripts/train_look2box.sh) |

## Evaluation

Place the benchmark records and images under `data/earthcues_assets/` as described in [docs/data.md](docs/data.md). Evaluate on all seven official test splits (62,487 records):

```bash
CUDA_VISIBLE_DEVICES=0 eomentor-evaluate --model models/EOMentor \
  --backend hf --protocol adaptive --split test --datasets all \
  --output-dir outputs/eomentor-adaptive --no-ledger
```

Use `--protocol full` for No Crop evaluation and `--stage score` to re-score saved predictions offline.

## Code Map

| Task | Key Modules |
| --- | --- |
| Ground one image | [inference.py](eomentor/inference.py) → [protocol.py](eomentor/grounding/protocol.py) → [rollout.py](eomentor/grounding/rollout.py) → [geometry.py](eomentor/grounding/geometry.py) |
| Stage-2 Look2Box | [corrections.py](eomentor/look2box/corrections.py) → [teacher.py](eomentor/look2box/teacher.py) → [losses.py](eomentor/look2box/losses.py) → [plugin.py](eomentor/look2box/plugin.py) → [runner.py](eomentor/look2box/runner.py) |
| Benchmark scoring | [cli.py](eomentor/evaluation/cli.py) → [metrics.py](eomentor/evaluation/metrics.py) → [reporting.py](eomentor/evaluation/reporting.py) |

## Tests

Run the regression test suite from the repository root:

```bash
python -m unittest discover -s tests
```
