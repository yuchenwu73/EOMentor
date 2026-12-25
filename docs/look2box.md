# Two-Round Look2Box Post-Training

Look2Box starts from the merged Stage-1 SFT checkpoint $\theta_0$ and runs **two iterative rounds** ($r \in \{1, 2\}$) over the image-disjoint 30% split $\mathcal{D}_{\mathrm{L2B}}$ (39,632 records) paired with unbiased clean GT replay uniformly sampled from $\mathcal{D}_{\mathrm{SFT}}$ (fresh seeds per round).

## Architecture & Modules

1. **Diagnostic Routing & VAC/GSC Rules** ([corrections.py](../eomentor/look2box/corrections.py)):
   - Computes target visibility $v_i$ and IoU on greedy rollouts of $\theta_{r-1}$ to route each record into `vac`, `gsc`, or `anchor`, weighted by smooth inverse-size factor $w_d = \operatorname{clip}((N_{\mathrm{med}} / N_d)^{0.45}, 0.85, 1.50)$.
   - Enforces transition-specific Pure-G4 VAC counterfactual gates (`crop_to_full`, `tile_to_tile`, `miss_rescue`, size-gated `full_to_crop` for targets with relative long edge $\le 0.12$).
   - Performs 8-way pixel-space OBB vertex alignment, first-erroneous-field detection, and decimal digit place weighting (`0.5 / 1.0 / 1.5 / 2.0`).
2. **Decision-Separated Privileged Teacher** ([teacher.py](../eomentor/look2box/teacher.py)):
   - Turn-2 localization rows (`gsc_box`, `vac_box`, `anchor_box`, replay box) append verified visual cues and final-view reference box coordinates in text to the teacher user message.
   - Turn-1 VAC rows (`vac_obs`) append verified cues, coarse full-image target region, and recommended `crop_zoom` action.
   - Turn-1 preservation rows (`anchor_obs`, `gsc_obs`, replay obs) remain unprivileged (`teacher_messages=None`) so coordinate information never leaks into Turn-1 crop gating.
3. **Per-Decision Losses & External Plugin** ([losses.py](../eomentor/look2box/losses.py), [plugin.py](../eomentor/look2box/plugin.py)):
   - Tail-sliced LM-head evaluation (`logits_to_keep = tail_len + 1`) for low VRAM overhead.
   - Per-decision weighted cross-entropy + symmetric full-vocabulary JSD (`EOMENTOR_L2B_KL_DIR=jsd`) against the frozen `disable_adapter()` self-teacher.
   - Differentiable expected-coordinate Smooth-L1 ($\beta = 0.02$) over single-digit tokens `'0'..'9'` with 4-way cyclic vertex alignment for OBBs.

## Running Two-Round Look2Box

Assemble routed single-decision rows for a round (supports `FULL`, `OPSD`, `OPSD_VAC`, and `OPSD_GSC` ablations):

```bash
python -m eomentor.look2box.dataset build-round \
  --routed outputs/look2box/r1_routed.jsonl \
  --replay outputs/look2box/r1_replay.jsonl \
  --variant FULL --round 1 \
  --output outputs/look2box/r1_train.jsonl
```

Launch **Round 1** on 4×A100 (`global_batch=48`, all-linear LoRA `r=64, alpha=128` across LLM, ViT, and aligner, `lr=3e-5`, `vit_lr=1e-5`, cosine decay, 6% warmup):

```bash
ROUND=1 MODEL=outputs/sft-run/merged \
  DATA_FILE=outputs/look2box/r1_train.jsonl \
  OUTPUT_DIR=outputs/look2box/r1_train \
  CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/train_look2box.sh --dry-run
```

Replace `--dry-run` with `--execute` to train, merge the Round-1 adapter into $\theta_1$ via `swift export --merge_lora true --device_map cpu`, re-mine $\mathcal{D}_{\mathrm{L2B}}$ with a fresh replay seed, and launch **Round 2** (`ROUND=2`, automatically halving learning rates to `1.5e-5` / `5e-6`):

```bash
ROUND=2 MODEL=outputs/look2box/r1_merged \
  DATA_FILE=outputs/look2box/r2_train.jsonl \
  OUTPUT_DIR=outputs/look2box/r2_train \
  CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/train_look2box.sh --execute
```
