"""Annotated full-image grounding ablations (ScreenSpot-Pro, Qwen prompts)."""

import itertools
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from typing import Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from tqdm import tqdm
from rankground.inference.reranker import (
    DEFAULT_SSPRO_ANNOTATION_DIR,
    DEFAULT_SSPRO_IMAGE_DIR,
)

# Box colours, in rank order: (name used in prompts, RGB used for drawing).
_ANNOT_PALETTE: List[Tuple[str, Tuple[int, int, int]]] = [
    ("red", (255, 0, 0)),
    ("blue", (0, 0, 255)),
    ("green", (0, 180, 0)),
    ("orange", (255, 140, 0)),
    ("purple", (160, 32, 240)),
    ("cyan", (0, 170, 200)),
]
MAX_ANNOT_TOP_K = len(_ANNOT_PALETTE)
_ORDINALS = ["", "second", "third", "fourth", "fifth", "sixth"]

_LOCATOR_INTRO = "You are an expert UI element locator. "

# Coordinate conventions. "boxes" asks for original-image pixels; the other
# modes ask for 0-1000 normalized coordinates (see _annot_extract_coordinates).
_PIXEL_TAIL = (
    "The image resolution is height {height} and width {width}. "
    "Provide the coordinates of the specified element as a single (x,y) point (in pixels). "
    "For elements with area, return the center point.\n\n"
    "Output the coordinate pair exactly:\n(x,y)"
)
_NORM_TAIL = (
    "Output the location of the target element as a single (x, y) point, "
    "where x and y are integers in the range 0-1000 (normalized coordinates). "
    "For elements with area, return the center point.\n\n"
    "Output the coordinate pair exactly:\n(x,y)"
)

_ANNOTATED_SYS_MASK = (
    _LOCATOR_INTRO + "You are given a GUI screenshot where "
    "only the most relevant regions are visible; all other areas have been masked. "
    "The target element is located within one of the visible regions.\n\n" + _NORM_TAIL
)


def _annot_color_names(n: int) -> List[str]:
    return [name for name, _ in _ANNOT_PALETTE[:n]]


def _annot_highlight_intro(n_regions: int) -> str:
    plural = n_regions != 1
    lines = [
        _LOCATOR_INTRO
        + f"You are given a GUI screenshot where {n_regions} candidate "
        + ("regions have" if plural else "region has")
        + " been highlighted with coloured "
        + ("rectangles:" if plural else "a rectangle:")
    ]
    for i, name in enumerate(_annot_color_names(n_regions)):
        desc = (
            "the most likely region containing the target element"
            if i == 0
            else f"the {_ORDINALS[i]} most likely region"
        )
        lines.append(f"- Region {i + 1} ({name} box): {desc}")
    target = "one of these highlighted regions" if plural else "the highlighted region"
    return (
        "\n".join(lines)
        + f"\n\nThe target element is very likely inside {target}. "
        + "Focus your search within "
        + ("these regions" if plural else "this region")
        + ".\n\n"
    )


def _annot_system_prompt(mode: str, n_regions: int, img_w: int, img_h: int) -> str:
    """System prompt for ``mode`` describing exactly ``n_regions`` regions.

    ``n_regions == 0`` (no reranker result for the sample, so the original
    screenshot is shown) yields a plain grounding prompt with no highlight
    claims, keeping the mode's coordinate convention.
    """
    pixel = mode == "boxes"
    tail = _PIXEL_TAIL.format(height=img_h, width=img_w) if pixel else _NORM_TAIL
    if n_regions == 0:
        return _LOCATOR_INTRO + "You are given a GUI screenshot.\n\n" + tail
    if mode in ("boxes", "boxes_clean"):
        return _annot_highlight_intro(n_regions) + tail
    return _ANNOTATED_SYS_MASK


def _annot_get_font(size: int):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _annot_draw_boxes(
    image_path: str, top_k_regions: List[List[int]], save_path: str
) -> str:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size
    scale = max(1, min(img_w, img_h) // 500)
    lw = 4 * scale
    font = _annot_get_font(max(16, 14 * scale))
    if len(top_k_regions) > MAX_ANNOT_TOP_K:
        raise ValueError(
            f"Cannot draw {len(top_k_regions)} regions with {MAX_ANNOT_TOP_K} colours"
        )
    for i, region in enumerate(top_k_regions):
        rgb = _ANNOT_PALETTE[i][1]
        draw.rectangle(region, outline=rgb, width=lw)
        label = f"Region {i + 1}"
        tx, ty = region[0] + lw + 2, region[1] + lw + 2
        bb = font.getbbox(label)
        draw.rectangle(
            [tx - 2, ty - 2, tx + bb[2] - bb[0] + 4, ty + bb[3] - bb[1] + 4],
            fill="white",
        )
        draw.text(
            (tx, ty),
            label,
            fill=rgb,
            font=font,
        )
    img.save(save_path, quality=95)
    return save_path


def _annot_mask_image(
    image_path: str,
    top_k_regions: List[List[int]],
    save_path: str,
    mode: str = "white",
    dim_factor: float = 0.5,
) -> str:
    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size
    if mode == "none":
        img.save(save_path, quality=95)
        return save_path
    if mode == "white":
        canvas = Image.new("RGB", (img_w, img_h), color=(255, 255, 255))
    elif mode == "black":
        canvas = Image.new("RGB", (img_w, img_h), color=(0, 0, 0))
    elif mode == "dim":
        canvas = ImageEnhance.Brightness(img).enhance(dim_factor).copy()
    else:
        canvas = Image.new("RGB", (img_w, img_h), color=(255, 255, 255))
    for bbox in top_k_regions:
        try:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        except Exception:
            continue
        x1, x2 = max(0, min(img_w, x1)), max(0, min(img_w, x2))
        y1, y2 = max(0, min(img_h, y1)), max(0, min(img_h, y2))
        if x2 > x1 and y2 > y1:
            canvas.paste(img.crop((x1, y1, x2, y2)), (x1, y1))
    canvas.save(save_path, quality=95)
    return save_path


def _annot_extract_coordinates(
    raw: str,
    img_w: Optional[int] = None,
    img_h: Optional[int] = None,
    pixel_coords: bool = False,
) -> Optional[Tuple[float, float]]:
    try:
        for pat in [
            r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)",
            r"\[(-?\d*\.?\d+),\s*(-?\d*\.?\d+)\]",
            r"(-?\d*\.?\d+),\s*(-?\d*\.?\d+)",
        ]:
            m = re.findall(pat, raw)
            if m:
                x, y = float(m[0][0]), float(m[0][1])
                if x < 0 or y < 0:
                    return None
                if pixel_coords and img_w and img_h:
                    if x > 1.0 or y > 1.0:
                        return (x / img_w, y / img_h) if x <= img_w and y <= img_h else None
                    return x, y
                if x > 1.0 or y > 1.0:
                    return (x / 1000.0, y / 1000.0) if x <= 1000 and y <= 1000 else None
                return x, y
    except Exception:
        pass
    return None


def _annot_build_user_text(mode: str, top_k_bboxes: List, instruction: str) -> str:
    if not top_k_bboxes:
        return instruction
    color_names = [c.capitalize() for c in _annot_color_names(len(top_k_bboxes))]
    if mode == "boxes":
        lines = [
            "This screenshot has candidate regions highlighted with coloured boxes "
            "where the target element is most likely located:"
        ]
        for i, bbox in enumerate(top_k_bboxes):
            lines.append(
                f"  - Region {i + 1} ({color_names[i]} box): "
                f"({bbox[0]}, {bbox[1]}) to ({bbox[2]}, {bbox[3]})"
            )
        lines.append(
            "\nPlease focus on these highlighted regions to find the target element.\n"
        )
        return "\n".join(lines) + "\n" + instruction
    if mode == "boxes_clean":
        return (
            "This screenshot has candidate regions highlighted with coloured boxes "
            f"({', '.join(c.lower() for c in color_names)}) where the target element "
            "is most likely located. "
            "Please focus on these highlighted regions to find the target element.\n\n"
            + instruction
        )
    # mask
    return (
        "The non-relevant parts of this screenshot have been masked. "
        "The target element is located within one of the visible regions.\n\n"
        + instruction
    )


def _annot_evaluate(results: List[Dict]) -> Dict:
    """Full sspro fine-grained evaluation (same helper used everywhere)."""

    def _collect(res, **kw):
        key_map = {"language": "lang"}
        out = []
        for s in res:
            if all(
                s.get(key_map.get(k, k)) == v for k, v in kw.items() if v is not None
            ):
                out.append(s)
        return out

    def _combos(res, **flags):
        fields = {
            "platform": "platform",
            "group": "group",
            "application": "application",
            "lang": "lang",
            "gt_type": "gt_type",
            "instruction_style": "instruction_style",
            "ui_type": "ui_type",
        }
        unique: Dict[str, set] = {k: set() for k in fields}
        for s in res:
            for k, f in fields.items():
                if flags.get(k):
                    unique[k].add(s.get(f if f != "lang" else "lang"))
        filtered = {k: list(v) for k, v in unique.items() if v and flags.get(k)}
        if not filtered:
            return []
        return [
            dict(zip(filtered.keys(), c, strict=True)) for c in itertools.product(*filtered.values())
        ]

    def _metrics(res):
        n = len(res)
        ok = sum(1 for r in res if r.get("correctness") == "correct")
        fmt = sum(1 for r in res if r.get("correctness") == "wrong_format")
        missing = sum(1 for r in res if r.get("correctness") == "missing_image")
        text_r = [r for r in res if r.get("ui_type") == "text"]
        icon_r = [r for r in res if r.get("ui_type") == "icon"]
        return {
            "num_correct_action": ok,
            "num_total": n,
            "wrong_format_num": fmt,
            "missing_image_num": missing,
            "action_acc": ok / n if n else 0,
            "text_acc": sum(1 for r in text_r if r.get("correctness") == "correct")
            / len(text_r)
            if text_r
            else 0,
            "icon_acc": sum(1 for r in icon_r if r.get("correctness") == "correct")
            / len(icon_r)
            if icon_r
            else 0,
        }

    def _by_combo(res, **flags):
        out = {}
        for c in _combos(res, **flags):
            filtered = _collect(res, **c)
            m = _metrics(filtered)
            if m["num_total"] == 0:
                continue
            key = " ".join(f"{k}:{v}" for k, v in c.items())
            out[key] = m
        return out

    return {
        "metrics": {
            "fine_grained": _by_combo(
                results,
                platform=True,
                application=True,
                instruction_style=True,
                gt_type=True,
            ),
            "seeclick_style": _by_combo(
                results, platform=True, instruction_style=True, gt_type=True
            ),
            "leaderboard_simple_style": _by_combo(results, group=True),
            "leaderboard_detailed_style": _by_combo(results, application=True),
            "overall": _metrics(results),
        },
        "details": results,
    }


def stage_annotated(args: argparse.Namespace) -> None:
    """Reranker-guided VLM grounding on annotated/masked full images (sspro only).

    Modes
    -----
    boxes       Draw coloured boxes + pixel coords in prompt
    boxes_clean Draw coloured boxes, no pixel coords (default)
    mask        Mask non-top-k regions (mode: white/black/dim/none)
    """
    if args.dataset != "sspro":
        print("Error: --stage annotated is only supported for --dataset sspro")
        sys.exit(1)

    reranker_json = args.reranker_json
    prepared_json = args.prepared_json
    if not reranker_json or not prepared_json:
        print("Error: --stage annotated requires --reranker-json and --prepared-json")
        sys.exit(1)

    annot_output = (
        getattr(args, "annot_output", "") or args.output or "results/annotated.json"
    )
    vlm_model = getattr(args, "vlm_model", "") or "Qwen/Qwen3-VL-8B-Instruct"
    vlm_gpu = getattr(args, "vlm_gpu", args.gpu)
    vlm_batch = getattr(args, "vlm_batch_size", 15)
    annot_mode = getattr(args, "annot_mode", "boxes_clean")
    mask_mode = getattr(args, "annot_mask_mode", "white")
    dim_factor = getattr(args, "annot_dim_factor", 0.5)
    top_k = getattr(args, "annot_top_k", 3)
    if top_k < 1:
        sys.exit("Error: --annot-top-k must be >= 1")
    if annot_mode in ("boxes", "boxes_clean") and top_k > MAX_ANNOT_TOP_K:
        sys.exit(
            f"Error: --annot-top-k {top_k} exceeds the {MAX_ANNOT_TOP_K} distinct box "
            f"colours available for --annot-mode {annot_mode} "
            f"({', '.join(_annot_color_names(MAX_ANNOT_TOP_K))})."
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = vlm_gpu
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    from vllm import LLM, EngineArgs, SamplingParams

    # 1. Load samples
    annotation_dir = args.annotation_dir or DEFAULT_SSPRO_ANNOTATION_DIR
    image_dir = args.image_dir or DEFAULT_SSPRO_IMAGE_DIR
    task = getattr(args, "task", "all")

    if task == "all":
        files = [
            f
            for f in os.listdir(annotation_dir)
            if f.endswith(".json") and f != "all_merged.json"
        ]
    else:
        files = [f"{t.strip()}.json" for t in task.split(",")]

    samples_list: List[Dict] = []
    for fname in sorted(files):
        fpath = os.path.join(annotation_dir, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        samples_list.extend(data if isinstance(data, list) else [data])
    print(f"Loaded {len(samples_list)} samples")
    sample_map = {str(s["id"]): s for s in samples_list}

    # 2. Load reranker data
    with open(reranker_json, encoding="utf-8") as f:
        rdata = json.load(f)
    if not isinstance(rdata, dict) or "details" not in rdata:
        sys.exit(
            "Error: --reranker-json for --stage annotated must be the rich coverage "
            "report containing a 'details' list (not the raw *_reranker.json score dict)."
        )
    reranker_details = {str(d["id"]): d for d in rdata["details"]}

    with open(prepared_json, encoding="utf-8") as f:
        prepared_list = json.load(f)
    prepared_map = {str(p["sample_id"]): p for p in prepared_list}

    # 3. Load VLM
    gpu_list = vlm_gpu.split(",")
    print(
        f"Loading VLM: {vlm_model}  (tp={len(gpu_list)}, mode={annot_mode}"
        + (f", mask_mode={mask_mode}" if annot_mode == "mask" else "")
        + ")"
    )
    engine_args = EngineArgs(
        model=vlm_model,
        dtype="bfloat16",
        max_model_len=32768,
        tensor_parallel_size=len(gpu_list),
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 1},
        allowed_local_media_path="/",
        max_num_seqs=1,
    )
    llm = LLM(**vars(engine_args))
    sampling_params = SamplingParams(temperature=0.0, max_tokens=32)

    # 4. Build conversations
    tmp_dir = tempfile.mkdtemp(prefix="rankground_annotated_")
    print(f"Temp image dir: {tmp_dir}")

    conversations: List = []
    ordered_ids: List[str] = []
    img_sizes: List[Tuple] = []
    top_k_map: Dict[str, List] = {}
    # Samples whose screenshot is missing are not sent to the VLM but are still
    # reported (as "missing_image", i.e. wrong) so they stay in the denominator.
    missing_image_ids: List[str] = []
    # Samples shown un-annotated with a plain prompt, keyed by reason.
    fallback_reason: Dict[str, str] = {}

    try:
        for s in tqdm(samples_list, desc="Preparing images"):
            sample_id = str(s["id"])
            instruction = s.get("instruction", "")
            image_path = os.path.join(image_dir, s.get("img_filename", ""))
            if not os.path.isfile(image_path):
                missing_image_ids.append(sample_id)
                continue

            with Image.open(image_path) as img_obj:
                img_w, img_h = img_obj.size

            detail = reranker_details.get(sample_id)
            prepared = prepared_map.get(sample_id)

            reason = None
            scores: List = []
            sub_images: List = []
            if detail is None:
                reason = "missing_reranker_detail"
            elif prepared is None:
                reason = "missing_prepared"
            else:
                scores = detail.get("reranker_all_scores") or []
                sub_images = prepared.get("sub_images") or []
                if not scores:
                    reason = "empty_scores"
                elif len(scores) != len(sub_images):
                    reason = "score_crop_count_mismatch"

            if reason is not None:
                # No usable ranking: show the original screenshot with a plain
                # grounding prompt (no highlight / masking claims).
                fallback_reason[sample_id] = reason
                annotated_path = image_path
                top_k_bboxes: List = []
            else:
                sorted_idx = sorted(
                    range(len(scores)), key=lambda i: scores[i], reverse=True
                )
                top_k_bboxes = [sub_images[idx]["bbox"] for idx in sorted_idx[:top_k]]

                if annot_mode in ("boxes", "boxes_clean"):
                    annotated_path = os.path.join(tmp_dir, f"{sample_id}_boxes.jpg")
                    _annot_draw_boxes(image_path, top_k_bboxes, annotated_path)
                else:
                    annotated_path = os.path.join(
                        tmp_dir, f"{sample_id}_mask_{mask_mode}.jpg"
                    )
                    _annot_mask_image(
                        image_path,
                        top_k_bboxes,
                        annotated_path,
                        mode=mask_mode,
                        dim_factor=dim_factor,
                    )

            top_k_map[sample_id] = top_k_bboxes
            img_sizes.append((img_w, img_h))

            sys_prompt = _annot_system_prompt(
                annot_mode, len(top_k_bboxes), img_w, img_h
            )
            user_text = _annot_build_user_text(annot_mode, top_k_bboxes, instruction)

            conversations.append(
                [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"file://{annotated_path}"},
                            },
                            {"type": "text", "text": user_text},
                        ],
                    },
                ]
            )
            ordered_ids.append(sample_id)

        # 5. VLM inference
        print(f"Running VLM on {len(conversations)} samples ...")
        outputs = []
        for i in tqdm(range(0, len(conversations), vlm_batch), desc="VLM inference"):
            batch = conversations[i : i + vlm_batch]
            try:
                outputs.extend(llm.chat(batch, sampling_params=sampling_params))
            except Exception as e:
                print(
                    f"Warning: batch {i // vlm_batch} failed ({e}), retrying one-by-one"
                )
                for j, conv in enumerate(batch):
                    try:
                        outputs.extend(
                            llm.chat([conv], sampling_params=sampling_params)
                        )
                    except Exception as e2:
                        print(f"  Sample {i + j} failed: {e2}")
                        mock = type("Output", (), {"text": ""})()
                        outputs.append(type("Result", (), {"outputs": [mock]})())
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 6. Evaluate
    if len(outputs) != len(ordered_ids):
        raise RuntimeError(
            f"VLM returned {len(outputs)} outputs for {len(ordered_ids)} prompts"
        )

    def _record(s: Dict, sample_id: str, correctness: str, **extra) -> Dict:
        gt_type = s.get("gt_type", "positive")
        rec = {
            "id": sample_id,
            "img_path": os.path.join(image_dir, s.get("img_filename", "")),
            "platform": s.get("platform"),
            "application": s.get("application"),
            "group": s.get("group"),
            "lang": "en",
            "gt_type": gt_type,
            "instruction_style": s.get("instruction_style", "instruction"),
            "ui_type": s.get("ui_type"),
            "prompt_to_evaluate": s.get("instruction", ""),
            "img_size": s.get("img_size"),
            "bbox": s.get("bbox") if gt_type == "positive" else None,
            "top_k_regions": top_k_map.get(sample_id, []),
            "annotation_fallback": fallback_reason.get(sample_id),
            "pred": None,
            "raw_response": "",
            "correctness": correctness,
        }
        rec.update(extra)
        return rec

    eval_results = []
    for sample_id, out, (img_w, img_h) in zip(
        ordered_ids, outputs, img_sizes, strict=True
    ):
        s = sample_map[sample_id]
        try:
            raw_text = (
                out.outputs[0].text
                if hasattr(out.outputs[0], "text")
                else out.outputs[0].get("text", "")
            ).strip()
        except Exception:
            raw_text = ""

        # NOTE (boxes mode): the prompt asks for original-image pixels, but
        # Qwen3-VL sees a resized image (and is often trained on 0-1000
        # normalized outputs), so its answer may not be on the original pixel
        # scale. The parser treats values > 1 as original-image pixels and
        # values <= 1 as relative coordinates; any scale mismatch shows up as
        # lower accuracy for "boxes". Kept as-is for comparability with earlier
        # results; prefer "boxes_clean" (0-1000) for new experiments.
        rel_coords = _annot_extract_coordinates(
            raw_text,
            img_w=img_w,
            img_h=img_h,
            pixel_coords=(annot_mode == "boxes"),
        )
        point_in_pixel = None
        if rel_coords is not None:
            rel_x = max(0.0, min(1.0, rel_coords[0]))
            rel_y = max(0.0, min(1.0, rel_coords[1]))
            point_in_pixel = (rel_x * img_w, rel_y * img_h)

        gt_type = s.get("gt_type", "positive")
        correctness = "wrong_format"
        if gt_type == "positive":
            bbox = s.get("bbox", [0, 0, 0, 0])
            if point_in_pixel is not None:
                px, py = point_in_pixel
                correctness = (
                    "correct"
                    if bbox[0] <= px <= bbox[2] and bbox[1] <= py <= bbox[3]
                    else "wrong"
                )
        elif gt_type == "negative":
            correctness = "wrong" if point_in_pixel is not None else "correct"

        eval_results.append(
            _record(
                s,
                sample_id,
                correctness,
                pred=list(point_in_pixel) if point_in_pixel else None,
                raw_response=raw_text,
            )
        )

    # Missing screenshots count as wrong and stay in the denominator.
    for sample_id in missing_image_ids:
        eval_results.append(_record(sample_map[sample_id], sample_id, "missing_image"))

    # 7. Report
    fallback_counts = dict(Counter(fallback_reason.values()))
    report = _annot_evaluate(eval_results)
    report["run_info"] = {
        "annot_mode": annot_mode,
        "annot_top_k": top_k,
        "num_missing_images": len(missing_image_ids),
        "num_annotation_fallbacks": len(fallback_reason),
        "annotation_fallbacks_by_reason": fallback_counts,
    }
    os.makedirs(os.path.dirname(os.path.abspath(annot_output)), exist_ok=True)
    with open(annot_output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Results saved to {annot_output}")

    overall = report["metrics"]["overall"]
    tag = annot_mode + (f"/{mask_mode}" if annot_mode == "mask" else "")
    print(f"\n=== Results (Annotated-{tag}) ===")
    print(f"Total:    {overall['num_total']}")
    print(f"Correct:  {overall['num_correct_action']}")
    print(f"Accuracy: {overall['action_acc'] * 100:.2f}%")
    print(f"Text acc: {overall['text_acc'] * 100:.2f}%")
    print(f"Icon acc: {overall['icon_acc'] * 100:.2f}%")
    if missing_image_ids:
        print(
            f"Missing images: {len(missing_image_ids)} (counted as wrong, "
            "included in Total)"
        )
    if fallback_reason:
        print(
            f"Un-annotated fallbacks (plain prompt, original image): "
            f"{len(fallback_reason)} {fallback_counts}"
        )
    print("\n--- Group breakdown ---")
    for key, m in sorted(report["metrics"]["leaderboard_simple_style"].items()):
        print(
            f"  {key}: {m['action_acc'] * 100:.2f}% ({m['num_correct_action']}/{m['num_total']})"
        )
