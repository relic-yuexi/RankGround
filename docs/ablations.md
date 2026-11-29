# Ablations Guide

RankGround provides both an automated ablation suite (`rankground ablate`) and modular switches for crop partitioning, upsampling, prompt design, and full-image visual prompting.

---

## Controlled Comparison Suite (`rankground ablate`)

`rankground ablate` runs multiple `rankground infer` configurations sequentially with isolated crop, score, and grounding output paths under a new suite directory.

Preview all commands first with `--dry-run`:

```bash
rankground ablate \
  --variants baseline direct uniform no-upsample \
  --output-dir results/ablation-01 --dry-run -- \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --reranker-model /path/to/groundranker-merged \
  --vlm-model /path/to/Qwen3-VL-8B-Instruct \
  --vlm-protocol qwen --reranker-gpu 0 --vlm-gpu 0
```

Remove `--dry-run` to execute the suite. Common flags follow `--`; output paths and variant-controlled flags (including argparse-style abbreviations such as `--reranker-o`) are rejected there so variants never overwrite each other.

### Available Suite Variants (`--variants`)

| Variant | Applied flags | Purpose |
| --- | --- | --- |
| `baseline` | *(default)* | Overlap 2×2 crop selection + 2× upsampling |
| `direct` | `--stage direct` | Full-screenshot VLM baseline without crop selection |
| `uniform` | `--reranker-strategy uniform` | Non-overlapping 2×2 grid (4 crops) |
| `no-upsample` | `--no-upsample` | Ground the top-1 crop at native resolution (1×) |
| `no-guide` | `--no-guide-text` | Disable structured assistant generation prefix |
| `spatial-hint` | `--spatial-hint` | Inject crop position context into MAI-UI / UI-Venus prompts |

---

## Individual End-to-End Switches (`rankground infer`)

| Comparison | Flag |
| --- | --- |
| Full screenshot baseline | `--stage direct` |
| Pretrained vs. GroundRanker | Swap `--reranker-model` path |
| Non-overlapping tiling | `--reranker-strategy uniform` |
| Grid resolution | `--reranker-grid 3x3` (or `4x4`) |
| Native crop resolution | `--no-upsample` (or `--upsample-factor 1`) |
| Disable generation prefix | `--no-guide-text` |
| Spatial context hint | `--spatial-hint` (`mai` / `ui_venus` protocols) |
| Generic vs. GUI reranker prompt | `--reranker-template rankground/prompts/qwen3_vl_reranker.jinja` |

---

## Stage-1 Crop Partitioning (`rankground rank`)

Compare candidate generation strategies using coverage metrics (`Oracle`, `Hit@k`, `Gain@1`) before running Stage 2:

```bash
# Sliding window preset (1080p, 720p, 1080sq, 720sq, 540sq, 480sq, 360p, 360sq)
rankground rank \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --method sliding --preset 1080sq --step-ratio 0.5 \
  --output results/sliding_1080sq/coverage.json --gpu 0

# Two-level hierarchical overlap refinement
rankground rank \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --method hierarchical --grid 2x2 --top-k 3 \
  --output results/hierarchical/coverage.json --gpu 0

# Margin-triggered adaptive refinement sweep
rankground rank \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --method adaptive \
  --tau-list 0.02 0.05 0.10 --alpha-list 0.3 0.5 0.7 \
  --child-grids 2x2 3x3 \
  --output results/adaptive/coverage.json --gpu 0
```

---

## Annotated Full-Image Ablations (`rankground rank --stage annotated`)

To compare crop-only inference against highlighting or masking top-ranked regions on the full ScreenSpot-Pro screenshot (`boxes`, `boxes_clean`, or `mask`):

```bash
rankground rank \
  --stage annotated \
  --dataset sspro \
  --annotation-dir /path/to/ScreenSpot-Pro/annotations \
  --image-dir /path/to/ScreenSpot-Pro/images \
  --reranker-json results/stage1/coverage.json \
  --prepared-json results/stage1/coverage_overlap_2x2_prepared.json \
  --annot-mode boxes_clean --annot-top-k 3 \
  --vlm-model /path/to/Qwen3-VL-8B-Instruct \
  --annot-output results/annotated/boxes_clean.json \
  --gpu 0
```

> [!NOTE]
> For `--stage annotated` only, `--reranker-json` expects the rich Stage-1 coverage report (`coverage.json` containing `"details"`), rather than the raw score dictionary (`*_reranker.json`). For `--annot-mode mask`, choose `--annot-mask-mode` from `white`, `black`, `dim`, or `none`.

Prompts describe exactly the number of regions drawn. For `boxes` / `boxes_clean`, `--annot-top-k` can be at most 6 (one colour per region: red, blue, green, orange, purple, cyan). Samples without a usable reranker result (missing details or prepared crops, empty scores, or a score/crop count mismatch) get the original screenshot with a plain grounding prompt; these are counted under `run_info.annotation_fallbacks_by_reason` in the output JSON. Samples whose screenshot is missing are scored as `missing_image` (wrong) and stay in the accuracy denominator.
