# Prepare EarthCues Training Data

EarthCues aggregates image–query–box records from seven public remote sensing grounding benchmarks: **RSVG**, **DIOR-RSVG**, **OPT-RSVG**, and **XLRS-Bench** (HBB), together with **GeoChat**, **VRSBench**, and **AVVG** (OBB from refGeo).

## Input Layout

```text
data/earthcues_assets/
  images/<source>/<filename>
  annotations/<source>_train.jsonl
  annotations/<source>_test.jsonl
```

Each JSONL line specifies one referring query (`dataset`, `image_id`, `question_id`, `question`, and pixel-space `bbox` for HBB or 4-vertex `poly` for OBB).

## Filter, Propose, and Verify Visual Cues

```bash
python -m eomentor.earthcues.filter_sources
python -m eomentor.earthcues.propose \
  --api http://127.0.0.1:8027/v1 --model qwen3.8-27b --output-dir outputs/cues
python -m eomentor.earthcues.verify \
  --api http://127.0.0.1:8027/v1 --model qwen3.8-27b \
  --input-dir outputs/cues --output-dir outputs/cues
```

Representation filtering removes invalid/degenerate annotations and recovers cross-boundary OBBs by polygon clipping and minimum-area rotated-box refitting. Two-stage offline verification checks semantic discriminability and query-free point relocation (135,874 retained records across 76,637 images: 132,196 train + 3,678 validation).

## Image-Disjoint 70/30 Stage Split and Stage-1 SFT

Export verified trajectories and partition the 132,196 training records per source into image-disjoint subsets — **70% $\mathcal{D}_{\mathrm{SFT}}$** (92,564 records, 52,539 images) for Stage-1 SFT and **30% $\mathcal{D}_{\mathrm{L2B}}$** (39,632 records, 22,391 unseen images) for Stage-2 Look2Box:

```bash
python -m eomentor.earthcues.export \
  --input-dir outputs/cues --output-dir outputs/routes --out-prefix earthcues \
  --direct-ratio 0 --require-cot --zoom --look2box-release

python -m eomentor.look2box.dataset split-stages \
  --input outputs/routes/full/train.jsonl --output-dir outputs/splits --sft-ratio 0.70 --seed 42

python -m eomentor.sft.prepare --source-dir outputs/routes --output-dir outputs/sft
```

Launch Stage-1 SFT (1 epoch, batch size 16, `lr=1e-4`, LLM-only LoRA `r=16, alpha=32`, frozen ViT/aligner):

```bash
MODEL=/path/to/Qwen3.5-4B TRAIN_DATA="$PWD/outputs/sft/train.jsonl" \
  VAL_DATA="$PWD/outputs/sft/val.jsonl" OUTPUT_DIR="$PWD/outputs/sft-run" \
  bash scripts/train_sft.sh --dry-run
```

Replace `--dry-run` with `--execute` to train, merge the Stage-1 LoRA checkpoint into $\theta_0$, and proceed to [docs/look2box.md](look2box.md).
