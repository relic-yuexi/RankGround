"""Two-stage GUI grounding and full-image baseline evaluation.

Run with ``python -m rankground infer --help``.
"""

import itertools
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm


from rankground.arguments import ArgumentParser
from rankground.inference.protocols import (  # noqa: F401
    DEFAULT_MAI_VLM_MODEL,
    DEFAULT_QWEN_VLM_MODEL,
    DEFAULT_UI_VENUS_VLM_MODEL,
    GUIDE_TEXT,
    GroundingProtocol,
    MAI_SYSTEM_PROMPT,
    MAI_SYSTEM_PROMPT_SPATIAL,
    QWEN_SYSTEM_PROMPT,
    UI_VENUS_PROMPT_TEMPLATE,
    build_mai_messages,
    build_qwen_messages,
    build_ui_venus_messages,
    extract_qwen_coordinates,
    get_protocol,
    list_protocols,
    make_spatial_hint,
    parse_mai_coordinates,
    parse_ui_venus_point,
    register_protocol,
)
from rankground.paths import PROMPT_DIR

REPO_DIR = Path.cwd()
PYTHON_BIN = sys.executable


DEFAULT_RERANKER_MODEL = "Qwen/Qwen3-VL-Reranker-2B"
DEFAULT_RERANKER_TEMPLATE = str(PROMPT_DIR / "qwen3_vl_reranker_gui_exact.jinja")

# Dataset paths — override with CLI flags (--annotation_dir, --image_dir, etc.)
DEFAULT_SS_PRO_ANNOTATION_DIR = ""  # e.g. /path/to/ScreenSpot-Pro/annotations
DEFAULT_SS_PRO_IMAGE_DIR = ""  # e.g. /path/to/ScreenSpot-Pro/images
DEFAULT_SS_PRO_RERANKER_OUTPUT = str(REPO_DIR / "results/sspro_overlap_2x2.json")

DEFAULT_SSPROV2_DATA_DIR = ""  # e.g. /path/to/ScreenSpot_v2/data
DEFAULT_SSPROV2_IMG_CACHE = str(REPO_DIR / "cache/ssprov2_imgs")
DEFAULT_SSPROV2_RERANKER_OUTPUT = str(REPO_DIR / "results/ssprov2_overlap_2x2.json")

DEFAULT_UIVISION_ANNOTATION_DIR = (
    ""  # e.g. /path/to/ui-vision/annotations/element_grounding
)
DEFAULT_UIVISION_IMAGE_DIR = ""  # e.g. /path/to/ui-vision/images
DEFAULT_UIVISION_RERANKER_OUTPUT = str(REPO_DIR / "results/uivision_overlap_2x2.json")

DEFAULT_HTMLGROUND_ANNOTATION_DIR = ""
DEFAULT_HTMLGROUND_IMAGE_DIR = ""
DEFAULT_HTMLGROUND_RERANKER_OUTPUT = str(
    REPO_DIR / "results/htmlground_overlap_2x2.json"
)

UIVISION_SUBTASKS = ["element_grounding_basic", "element_grounding_functional"]


def map_crop_to_original(
    norm_x: float, norm_y: float, crop_bbox: List[int]
) -> Tuple[float, float]:
    left, top, right, bottom = crop_bbox
    return (
        left + norm_x * (right - left),
        top + norm_y * (bottom - top),
    )


def load_sspro_samples(annotation_dir: str, task: str = "all") -> List[Dict]:
    if task == "all":
        files = [
            f
            for f in os.listdir(annotation_dir)
            if f.endswith(".json") and f != "all_merged.json"
        ]
    else:
        files = [f"{name.strip()}.json" for name in task.split(",")]

    samples: List[Dict] = []
    for filename in sorted(files):
        path = os.path.join(annotation_dir, filename)
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping")
            continue
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            samples.extend(data)
        else:
            samples.append(data)
    # Same filter as reranker.load_sspro_samples so the direct baseline and the
    # two-stage pipeline are evaluated on an identical sample set.
    samples = [
        sample
        for sample in samples
        if sample.get("gt_type", "positive") == "positive" and sample.get("bbox")
    ]
    print(f"Loaded {len(samples)} positive samples from {len(files)} files")
    return samples


def load_ssprov2_samples(data_dir: str, img_cache_dir: str) -> List[Dict]:
    import pandas as pd

    parquet_files = sorted(
        os.path.join(data_dir, filename)
        for filename in os.listdir(data_dir)
        if filename.endswith(".parquet")
    )
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")

    dataframes = [pd.read_parquet(path) for path in parquet_files]
    dataframe = pd.concat(dataframes, ignore_index=True)
    print(f"Loaded {len(dataframe)} rows from {len(parquet_files)} parquet file(s)")

    os.makedirs(img_cache_dir, exist_ok=True)
    samples: List[Dict] = []
    for index, row in tqdm(
        dataframe.iterrows(), total=len(dataframe), desc="Extracting images"
    ):
        filename = str(row["file_name"])
        img_path = os.path.join(img_cache_dir, filename)
        need_extract = not os.path.exists(img_path)

        if not need_extract:
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception:
                need_extract = True

        if need_extract:
            img = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB")
            img.save(img_path, quality=95)
            width, height = img.size

        bbox = row["bbox"]
        bbox_abs = [
            float(bbox[0]) * width,
            float(bbox[1]) * height,
            float(bbox[2]) * width,
            float(bbox[3]) * height,
        ]
        samples.append(
            {
                "id": f"sspv2_{index}",
                "img_path": img_path,
                "img_size": [width, height],
                "instruction": str(row["instruction"]),
                "bbox": bbox_abs,
                "ui_type": str(row["data_type"]),
                "platform": str(row["data_source"]),
                "gt_type": "positive",
            }
        )
    return samples


def load_htmlground_samples(annotation_dir: str) -> List[Dict]:
    merged_path = os.path.join(annotation_dir, "all_merged.json")
    with open(merged_path, encoding="utf-8") as handle:
        data = json.load(handle)
    samples = data if isinstance(data, list) else [data]
    for sample in samples:
        sample["gt_type"] = "positive"
    print(f"Loaded {len(samples)} samples from {merged_path}")
    return samples


def load_uivision_samples(
    annotation_dir: str, image_dir: str, subtask: str = "all"
) -> List[Dict]:
    names = (
        UIVISION_SUBTASKS
        if subtask == "all"
        else [name.strip() for name in subtask.split(",")]
    )
    samples: List[Dict] = []
    for name in names:
        path = os.path.join(annotation_dir, f"{name}.json")
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping")
            continue
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        for index, sample in enumerate(data):
            sample["subtask"] = name
            sample["id"] = sample.get("id") or f"{name}_{index}"
            sample["img_filename"] = sample.get("img_filename") or sample.get(
                "image_path", ""
            )
            sample["img_size"] = sample.get("img_size") or sample.get(
                "image_size", [1, 1]
            )
            sample["instruction"] = sample.get("instruction") or sample.get(
                "prompt_to_evaluate", ""
            )
            sample["ui_type"] = sample.get("ui_type") or sample.get(
                "element_type", "icon"
            )
            sample["img_path"] = os.path.join(image_dir, sample["img_filename"])
            sample["gt_type"] = "positive"
        samples.extend(data)
    print(f"Loaded {len(samples)} samples")
    return samples


def get_samples(args) -> List[Dict]:
    if args.dataset == "sspro":
        return load_sspro_samples(args.annotation_dir, args.task)
    if args.dataset == "ssprov2":
        return load_ssprov2_samples(args.data_dir, args.img_cache_dir)
    if args.dataset == "htmlground":
        return load_htmlground_samples(args.annotation_dir)
    return load_uivision_samples(args.annotation_dir, args.image_dir, args.subtask)


def get_full_image_path(sample: Dict, args) -> str:
    if args.dataset in {"sspro", "htmlground"}:
        return os.path.join(args.image_dir, sample.get("img_filename", ""))
    return sample.get("img_path", "")


def collect_results_to_eval(
    results: List[Dict],
    platform: Optional[str] = None,
    group: Optional[str] = None,
    application: Optional[str] = None,
    language: Optional[str] = None,
    gt_type: Optional[str] = None,
    instruction_style: Optional[str] = None,
    ui_type: Optional[str] = None,
) -> List[Dict]:
    filtered = []
    for sample in results:
        if (
            (platform is None or sample.get("platform") == platform)
            and (group is None or sample.get("group") == group)
            and (application is None or sample.get("application") == application)
            and (language is None or sample.get("lang") == language)
            and (gt_type is None or sample.get("gt_type") == gt_type)
            and (
                instruction_style is None
                or sample.get("instruction_style") == instruction_style
            )
            and (ui_type is None or sample.get("ui_type") == ui_type)
        ):
            filtered.append(sample)
    return filtered


def make_combinations(
    results: List[Dict],
    platform: bool = False,
    group: bool = False,
    application: bool = False,
    language: bool = False,
    gt_type: bool = False,
    instruction_style: bool = False,
    ui_type: bool = False,
) -> List[Dict[str, str]]:
    unique_values: Dict[str, set] = {
        "platform": set(),
        "group": set(),
        "application": set(),
        "language": set(),
        "gt_type": set(),
        "instruction_style": set(),
        "ui_type": set(),
    }
    for sample in results:
        if platform:
            unique_values["platform"].add(sample.get("platform"))
        if group:
            unique_values["group"].add(sample.get("group"))
        if application:
            unique_values["application"].add(sample.get("application"))
        if language:
            unique_values["language"].add(sample.get("lang"))
        if gt_type:
            unique_values["gt_type"].add(sample.get("gt_type"))
        if instruction_style:
            unique_values["instruction_style"].add(sample.get("instruction_style"))
        if ui_type:
            unique_values["ui_type"].add(sample.get("ui_type"))
    filtered_values = {
        key: list(value) for key, value in unique_values.items() if value
    }
    if not filtered_values:
        return []
    return [
        dict(zip(filtered_values.keys(), combo))
        for combo in itertools.product(*filtered_values.values())
    ]


def calc_metric_for_result_list(results: List[Dict]) -> Dict[str, Any]:
    count = len(results)
    correct = sum(1 for result in results if result.get("correctness") == "correct")
    wrong_format = sum(
        1 for result in results if result.get("correctness") == "wrong_format"
    )
    text_results = collect_results_to_eval(results, ui_type="text")
    icon_results = collect_results_to_eval(results, ui_type="icon")
    text_correct = sum(
        1 for result in text_results if result.get("correctness") == "correct"
    )
    icon_correct = sum(
        1 for result in icon_results if result.get("correctness") == "correct"
    )
    return {
        "num_correct_action": correct,
        "num_total": count,
        "wrong_format_num": wrong_format,
        "action_acc": correct / count if count else 0.0,
        "text_acc": text_correct / len(text_results) if text_results else 0.0,
        "icon_acc": icon_correct / len(icon_results) if icon_results else 0.0,
    }


def evaluate_sspro(results: List[Dict]) -> Dict[str, Any]:
    report: Dict[str, Any] = {"details": [], "metrics": {}}

    fine_grained = {}
    for combo in make_combinations(
        results, platform=True, application=True, instruction_style=True, gt_type=True
    ):
        filtered = collect_results_to_eval(
            results,
            platform=combo.get("platform"),
            application=combo.get("application"),
            instruction_style=combo.get("instruction_style"),
            gt_type=combo.get("gt_type"),
        )
        metrics = calc_metric_for_result_list(filtered)
        if metrics["num_total"] == 0:
            continue
        key = (
            f"plat:{combo.get('platform')} app:{combo.get('application')} "
            f"inst_style:{combo.get('instruction_style')} gt_type:{combo.get('gt_type')}"
        )
        fine_grained[key] = metrics

    seeclick_style = {}
    for combo in make_combinations(
        results, platform=True, instruction_style=True, gt_type=True
    ):
        filtered = collect_results_to_eval(
            results,
            platform=combo.get("platform"),
            instruction_style=combo.get("instruction_style"),
            gt_type=combo.get("gt_type"),
        )
        metrics = calc_metric_for_result_list(filtered)
        if metrics["num_total"] == 0:
            continue
        key = (
            f"plat:{combo.get('platform')} "
            f"inst_style:{combo.get('instruction_style')} gt_type:{combo.get('gt_type')}"
        )
        seeclick_style[key] = metrics

    leaderboard_simple = {}
    for combo in make_combinations(results, group=True):
        filtered = collect_results_to_eval(results, group=combo.get("group"))
        metrics = calc_metric_for_result_list(filtered)
        if metrics["num_total"] == 0:
            continue
        leaderboard_simple[f"group:{combo.get('group')}"] = metrics

    leaderboard_detailed = {}
    for combo in make_combinations(results, application=True):
        filtered = collect_results_to_eval(
            results, application=combo.get("application")
        )
        metrics = calc_metric_for_result_list(filtered)
        if metrics["num_total"] == 0:
            continue
        leaderboard_detailed[f"app:{combo.get('application')}"] = metrics

    report["metrics"]["fine_grained"] = fine_grained
    report["metrics"]["seeclick_style"] = seeclick_style
    report["metrics"]["leaderboard_simple_style"] = leaderboard_simple
    report["metrics"]["leaderboard_detailed_style"] = leaderboard_detailed
    report["metrics"]["overall"] = calc_metric_for_result_list(results)
    report["details"] = results
    return report


def calc_basic_metrics(results: List[Dict]) -> Dict[str, Any]:
    count = len(results)
    correct = sum(1 for result in results if result.get("correctness") == "correct")
    wrong_format = sum(
        1 for result in results if result.get("correctness") == "wrong_format"
    )
    text_results = [result for result in results if result.get("ui_type") == "text"]
    icon_results = [result for result in results if result.get("ui_type") == "icon"]
    return {
        "num_total": count,
        "num_correct": correct,
        "wrong_format_num": wrong_format,
        "action_acc": correct / count if count else 0.0,
        "text_acc": (
            sum(1 for result in text_results if result.get("correctness") == "correct")
            / len(text_results)
            if text_results
            else 0.0
        ),
        "icon_acc": (
            sum(1 for result in icon_results if result.get("correctness") == "correct")
            / len(icon_results)
            if icon_results
            else 0.0
        ),
    }


def evaluate_ssprov2(results: List[Dict]) -> Dict[str, Any]:
    platforms = sorted(set(result.get("platform", "unknown") for result in results))
    return {
        "overall": calc_basic_metrics(results),
        "platform": {
            platform: calc_basic_metrics(
                [result for result in results if result.get("platform") == platform]
            )
            for platform in platforms
        },
        "details": results,
    }


def evaluate_uivision(results: List[Dict]) -> Dict[str, Any]:
    subtasks = sorted(
        set(result.get("subtask", "") for result in results if result.get("subtask"))
    )
    return {
        "overall": calc_basic_metrics(results),
        "subtask": {
            subtask: calc_basic_metrics(
                [result for result in results if result.get("subtask") == subtask]
            )
            for subtask in subtasks
        },
        "details": results,
    }


def evaluate_results(dataset: str, results: List[Dict]) -> Dict[str, Any]:
    if dataset in {"sspro", "htmlground"}:
        return evaluate_sspro(results)
    if dataset == "ssprov2":
        return evaluate_ssprov2(results)
    return evaluate_uivision(results)


def resolve_dataset_defaults(args) -> None:
    if args.dataset == "sspro":
        if not args.annotation_dir:
            args.annotation_dir = DEFAULT_SS_PRO_ANNOTATION_DIR
        if not args.image_dir:
            args.image_dir = DEFAULT_SS_PRO_IMAGE_DIR
        if not args.reranker_output:
            args.reranker_output = DEFAULT_SS_PRO_RERANKER_OUTPUT
    elif args.dataset == "ssprov2":
        if not args.data_dir:
            args.data_dir = DEFAULT_SSPROV2_DATA_DIR
        if not args.reranker_output:
            args.reranker_output = DEFAULT_SSPROV2_RERANKER_OUTPUT
        if not args.img_cache_dir:
            args.img_cache_dir = args.reranker_output.removesuffix(".json") + "_imgs"
    elif args.dataset == "htmlground":
        if not args.annotation_dir:
            args.annotation_dir = DEFAULT_HTMLGROUND_ANNOTATION_DIR
        if not args.image_dir:
            args.image_dir = DEFAULT_HTMLGROUND_IMAGE_DIR
        if not args.reranker_output:
            args.reranker_output = DEFAULT_HTMLGROUND_RERANKER_OUTPUT
    else:
        if not args.annotation_dir:
            args.annotation_dir = DEFAULT_UIVISION_ANNOTATION_DIR
        if not args.image_dir:
            args.image_dir = DEFAULT_UIVISION_IMAGE_DIR
        if not args.reranker_output:
            args.reranker_output = DEFAULT_UIVISION_RERANKER_OUTPUT


def resolve_vlm_defaults(args) -> None:
    proto = get_protocol(args.vlm_protocol)
    if not args.vlm_model:
        if proto.default_model:
            args.vlm_model = proto.default_model
        elif getattr(args, "stage", "all") != "reranker":
            raise ValueError(
                f"--vlm-model is required for protocol {args.vlm_protocol!r}"
            )


def default_vlm_output_path(args) -> str:
    proto = get_protocol(args.vlm_protocol)
    protocol_tag = proto.tag or proto.name
    if args.stage == "direct":
        parts = [args.dataset, protocol_tag, "direct_full"]
    else:
        parts = [args.dataset, protocol_tag, "rankground", "top1"]
        if (args.reranker_strategy, args.reranker_grid) != ("overlap", "2x2"):
            parts.append(f"{args.reranker_strategy}_{args.reranker_grid}")
        if args.upsample_factor != 1:
            parts.append(f"{args.upsample_factor}x")
        if getattr(args, "spatial_hint", False) and proto.supports_spatial_hint:
            parts.append("spatial")
    if proto.supports_guide_text and not args.use_guide_text:
        parts.append("noguide")
    return str(REPO_DIR / "results" / ("_".join(parts) + ".json"))


def sspro_reranker_paths(output_json: str, strategy: str, grid: str) -> Tuple[str, str]:
    strategy_name = f"{strategy}_{grid}"
    output_base = f"{output_json.removesuffix('.json')}_{strategy_name}"
    return f"{output_base}_reranker.json", f"{output_base}_prepared.json"


def resolve_reranker_paths(args) -> Tuple[str, str]:
    """Stage 1 cache paths; each explicit path wins independently.

    The strategy/grid tag is applied for every dataset (mirrors
    ``reranker.resolve_output_paths``) so a changed crop configuration never
    reuses another configuration's cache.
    """
    derived_reranker, derived_prepared = sspro_reranker_paths(
        args.reranker_output, args.reranker_strategy, args.reranker_grid
    )
    return (
        args.reranker_json or derived_reranker,
        args.prepared_json or derived_prepared,
    )


def configure_vlm_devices(vlm_gpu: str) -> int:
    """Set CUDA_VISIBLE_DEVICES (unless already set) and return the TP size.

    The tensor-parallel size is capped by the devices that are actually
    visible, so an externally pinned single GPU works with the default
    ``--vlm_gpu 0,1``.
    """
    requested = [d.strip() for d in vlm_gpu.split(",") if d.strip()]
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(requested)
    visible = [
        d.strip() for d in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if d.strip()
    ]
    tensor_parallel = max(1, min(len(requested) or 1, len(visible) or 1))
    if len(visible) < len(requested):
        print(
            f"Note: CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r} "
            f"exposes {len(visible)} device(s); using tensor_parallel="
            f"{tensor_parallel} instead of {len(requested)} (--vlm_gpu {vlm_gpu})"
        )
    return tensor_parallel


def ensure_parent_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)


def safe_divide(numerator: float, denominator: float) -> Optional[float]:
    if denominator <= 0:
        return None
    return numerator / denominator


def timing_sidecar_path(json_path: str) -> str:
    if json_path.endswith(".json"):
        return json_path[:-5] + "_timing.json"
    return json_path + ".timing.json"


def load_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str, payload: Dict[str, Any]) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_prepared_sample_count(prepared_json: str) -> Optional[int]:
    if not os.path.exists(prepared_json):
        return None
    with open(prepared_json, encoding="utf-8") as handle:
        prepared = json.load(handle)
    if isinstance(prepared, list):
        return len(prepared)
    return None


def run_command(command: List[str]) -> None:
    print("$ " + shlex.join(command))
    subprocess.run(command, check=True)


def maybe_run_reranker_stage(
    args, reranker_json: str, prepared_json: str
) -> Dict[str, Any]:
    timing_path = timing_sidecar_path(reranker_json)

    if (
        not args.force_reranker
        and os.path.exists(reranker_json)
        and os.path.exists(prepared_json)
    ):
        print(f"Reusing reranker outputs:\n  {reranker_json}\n  {prepared_json}")
        timing = load_json_if_exists(timing_path) or {}
        timing.update(
            {
                "stage": "reranker",
                "reused": True,
                "reranker_json": reranker_json,
                "prepared_json": prepared_json,
                "num_samples": timing.get(
                    "num_samples", load_prepared_sample_count(prepared_json)
                ),
            }
        )
        return timing

    ensure_parent_dir(args.reranker_output)

    command = [
        PYTHON_BIN,
        "-m",
        "rankground",
        "rank",
        "--dataset",
        args.dataset,
        "--output",
        args.reranker_output,
        "--method",
        args.reranker_strategy,
        "--grid",
        args.reranker_grid,
        "--reranker-json",
        reranker_json,
        "--prepared-json",
        prepared_json,
        "--gpu",
        str(args.reranker_gpu),
        "--num-workers",
        str(args.num_workers),
        "--reranker-model",
        args.reranker_model,
        "--template",
        args.reranker_template,
        "--batch-size",
        str(args.reranker_batch_size),
    ]
    if args.dataset == "sspro":
        command += [
            "--annotation-dir",
            args.annotation_dir,
            "--image-dir",
            args.image_dir,
            "--task",
            args.task,
        ]
    elif args.dataset == "ssprov2":
        command += ["--data-dir", args.data_dir]
        if args.img_cache_dir:
            command += ["--img-cache-dir", args.img_cache_dir]
    elif args.dataset == "htmlground":
        command += [
            "--annotation-dir",
            args.annotation_dir,
            "--image-dir",
            args.image_dir,
        ]
    else:  # uivision
        command += [
            "--annotation-dir",
            args.annotation_dir,
            "--image-dir",
            args.image_dir,
            "--subtask",
            args.subtask,
        ]

    if args.force_reranker:
        command.append("--force-prepare")

    start_time = time.perf_counter()
    run_command(command)
    wall_time_sec = time.perf_counter() - start_time

    num_samples = load_prepared_sample_count(prepared_json)
    timing = {
        "stage": "reranker",
        "reused": False,
        "wall_time_sec": wall_time_sec,
        "num_samples": num_samples,
        "samples_per_sec": safe_divide(num_samples or 0, wall_time_sec),
        "reranker_json": reranker_json,
        "prepared_json": prepared_json,
        "reranker_model": args.reranker_model,
        "reranker_template": args.reranker_template,
        "dataset": args.dataset,
        "gpu": args.reranker_gpu,
    }
    save_json(timing_path, timing)
    print(
        "\n=== Reranker Timing ===\n"
        f"Wall={wall_time_sec:.2f}s"
        + (
            f"  Samples={num_samples}  Throughput={timing['samples_per_sec']:.2f} samples/s"
            if num_samples is not None and timing["samples_per_sec"] is not None
            else ""
        )
    )
    print(f"Timing saved → {timing_path}")
    return timing


def protocol_max_tokens(protocol: str) -> int:
    return get_protocol(protocol).max_tokens


def prepare_vlm_input(
    args,
    processor,
    process_vision_info=None,
    sample: Optional[Dict] = None,
    crop_path: str = "",
    crop_width: int = 0,
    crop_height: int = 0,
    crop_bbox: Optional[List[int]] = None,
) -> Dict[str, Any]:
    sample = sample or {}
    instruction = sample.get("instruction", "")

    spatial_hint = ""
    if getattr(args, "spatial_hint", False) and crop_bbox is not None:
        img_size = sample.get("img_size", [1920, 1080])
        spatial_hint = make_spatial_hint(crop_bbox, img_size)

    proto = get_protocol(args.vlm_protocol)
    return proto.prepare_vlm_input(
        processor=processor,
        image_path=crop_path,
        instruction=instruction,
        image_width=crop_width,
        image_height=crop_height,
        spatial_hint=spatial_hint,
        use_guide_text=getattr(args, "use_guide_text", True),
        process_vision_info=process_vision_info,
    )


def select_top1_crop(
    reranker_result: Dict[str, Any], prepared_entry: Dict[str, Any]
) -> Tuple[List[int], str]:
    sub_images = prepared_entry["sub_images"]
    scores = (
        reranker_result.get("scores")
        or reranker_result.get("reranker_all_scores")
        or []
    )
    if scores and len(scores) != len(sub_images):
        raise ValueError(f"{len(scores)} scores for {len(sub_images)} crops")
    if reranker_result.get("top1_idx") is not None:
        top1_idx = int(reranker_result["top1_idx"])
    elif scores:
        top1_idx = int(max(range(len(scores)), key=lambda index: scores[index]))
    else:
        raise ValueError("No reranker scores/top1_idx found")
    if not 0 <= top1_idx < len(sub_images):
        raise ValueError(
            f"top1_idx {top1_idx} out of range for {len(sub_images)} crops"
        )

    top1_sub = sub_images[top1_idx]
    return top1_sub["bbox"], top1_sub["path"]


def parse_protocol_output(
    args, raw_text: str
) -> Tuple[Optional[Tuple[float, float]], bool, str]:
    proto = get_protocol(args.vlm_protocol)
    return proto.parse_output(
        raw_text, use_guide_text=getattr(args, "use_guide_text", True)
    )


def evaluate_single_prediction(
    dataset: str,
    sample: Dict,
    point_in_pixel: Optional[Tuple[float, float]],
    is_infeasible: bool,
) -> str:
    gt_type = sample.get("gt_type", "positive")

    if dataset in {"sspro", "htmlground"}:
        if gt_type == "negative":
            return "wrong" if point_in_pixel is not None else "correct"

        bbox = sample.get("bbox", [0, 0, 0, 0])
        if point_in_pixel is None:
            return "wrong_format"
        pred_x, pred_y = point_in_pixel
        if bbox[0] <= pred_x <= bbox[2] and bbox[1] <= pred_y <= bbox[3]:
            return "correct"
        return "wrong"

    bbox = sample.get("bbox", [0, 0, 0, 0])
    if point_in_pixel is None or is_infeasible:
        return "wrong_format"
    pred_x, pred_y = point_in_pixel
    if bbox[0] <= pred_x <= bbox[2] and bbox[1] <= pred_y <= bbox[3]:
        return "correct"
    return "wrong"


def build_result_record(
    dataset: str,
    sample: Dict,
    crop_bbox: List[int],
    point_in_pixel: Optional[Tuple[float, float]],
    raw_response: str,
    correctness: str,
) -> Dict[str, Any]:
    if dataset in {"sspro", "htmlground"}:
        gt_type = sample.get("gt_type", "positive")
        img_dir = sample.get("_image_dir", "")
        img_filename = sample.get("img_filename", "")
        img_path = (
            os.path.join(img_dir, img_filename)
            if img_dir and img_filename
            else sample.get("img_path", img_filename)
        )
        return {
            "id": sample["id"],
            "img_path": img_path,
            "platform": sample.get("platform"),
            "application": sample.get("application"),
            "group": sample.get("group"),
            "lang": sample.get("lang", "en"),
            "gt_type": gt_type,
            "instruction_style": sample.get("instruction_style", "instruction"),
            "ui_type": sample.get("ui_type"),
            "prompt_to_evaluate": sample.get("instruction", ""),
            "img_size": sample.get("img_size"),
            "bbox": sample.get("bbox") if gt_type == "positive" else None,
            "crop_bbox": crop_bbox,
            "pred": list(point_in_pixel) if point_in_pixel else None,
            "raw_response": raw_response,
            "correctness": correctness,
        }

    if dataset == "ssprov2":
        return {
            "id": sample["id"],
            "platform": sample.get("platform"),
            "ui_type": sample.get("ui_type"),
            "instruction": sample.get("instruction", ""),
            "bbox": sample.get("bbox", [0, 0, 0, 0]),
            "crop_bbox": crop_bbox,
            "pred": list(point_in_pixel) if point_in_pixel else None,
            "raw_response": raw_response,
            "correctness": correctness,
        }

    return {
        "id": sample["id"],
        "subtask": sample.get("subtask"),
        "ui_type": sample.get("ui_type"),
        "instruction": sample.get("instruction", ""),
        "bbox": sample.get("bbox", [0, 0, 0, 0]),
        "crop_bbox": crop_bbox,
        "pred": list(point_in_pixel) if point_in_pixel else None,
        "raw_response": raw_response,
        "correctness": correctness,
    }


def run_direct_vlm_stage(args) -> Dict[str, Any]:
    """Direct full-image VLM inference (no reranker, no cropping).

    Used to measure per-sample latency for the timing baseline.
    The full image is passed directly to the VLM; coordinates are treated as
    relative to the full image (no crop-to-original remapping needed).
    """
    from transformers import AutoProcessor
    from vllm import EngineArgs, LLM, SamplingParams

    proto = get_protocol(args.vlm_protocol)
    stage_start_time = time.perf_counter()

    sample_load_start = time.perf_counter()
    samples = get_samples(args)
    sample_load_sec = time.perf_counter() - sample_load_start
    if args.dataset in {"sspro", "htmlground"}:
        for sample in samples:
            sample["_image_dir"] = args.image_dir

    tensor_parallel = configure_vlm_devices(args.vlm_gpu)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    model_load_start = time.perf_counter()
    print(f"Loading VLM: {args.vlm_model}  (tp={tensor_parallel}, protocol={proto.name})")
    llm = LLM(
        **vars(
            EngineArgs(
                model=args.vlm_model,
                dtype="bfloat16",
                max_model_len=32768,
                tensor_parallel_size=tensor_parallel,
                gpu_memory_utilization=0.90,
                trust_remote_code=True,
                limit_mm_per_prompt={"image": 1},
                allowed_local_media_path="/",
                max_num_seqs=1,
                **proto.engine_kwargs(args.max_pixels),
            )
        )
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=proto.max_tokens,
    )

    print(f"Loading processor: {args.vlm_model}")
    processor = AutoProcessor.from_pretrained(
        args.vlm_model,
        trust_remote_code=True,
    )
    model_load_sec = time.perf_counter() - model_load_start

    tmp_dir = tempfile.mkdtemp(prefix=f"direct_{args.dataset}_{args.vlm_protocol}_")
    try:
        batch_inputs: List[Dict[str, Any]] = []
        ordered_ids: List[str] = []
        full_image_sizes: List[Tuple[int, int]] = []  # (width, height) per sample
        skipped = 0

        prepare_start = time.perf_counter()
        for sample in tqdm(samples, desc="Preparing VLM inputs (direct)"):
            sample_id = str(sample["id"])
            image_path = get_full_image_path(sample, args)
            if not os.path.exists(image_path):
                print(f"Warning: {image_path} not found, skipping {sample_id}")
                skipped += 1
                continue

            try:
                with Image.open(image_path) as img:
                    img_width, img_height = img.size
            except Exception as error:
                print(f"Warning: cannot open {image_path} for {sample_id}: {error}")
                skipped += 1
                continue

            # Save a symlink-free copy to tmp_dir so vLLM can read it consistently
            img_save_path = os.path.join(tmp_dir, f"{sample_id}_full.jpg")
            if not os.path.exists(img_save_path):
                try:
                    with Image.open(image_path) as img:
                        img.convert("RGB").save(img_save_path, quality=95)
                except Exception as error:
                    print(f"Warning: cannot save {image_path} for {sample_id}: {error}")
                    skipped += 1
                    continue

            batch_inputs.append(
                prepare_vlm_input(
                    args=args,
                    processor=processor,
                    sample=sample,
                    crop_path=img_save_path,
                    crop_width=img_width,
                    crop_height=img_height,
                )
            )
            ordered_ids.append(sample_id)
            full_image_sizes.append((img_width, img_height))
        prepare_sec = time.perf_counter() - prepare_start

        if skipped:
            print(f"Skipped {skipped} samples")
        print(f"Prepared {len(batch_inputs)} samples")

        sample_map = {str(sample["id"]): sample for sample in samples}

        outputs = []
        inference_start = time.perf_counter()
        for start in tqdm(
            range(0, len(batch_inputs), args.vlm_batch_size), desc="VLM inference (direct)"
        ):
            batch = batch_inputs[start : start + args.vlm_batch_size]
            try:
                outputs.extend(
                    llm.generate(batch, sampling_params=sampling_params, use_tqdm=False)
                )
            except Exception as error:
                print(
                    f"Batch {start // args.vlm_batch_size} failed: {error}, retrying one by one"
                )
                for offset, item in enumerate(batch):
                    try:
                        outputs.extend(
                            llm.generate(
                                [item], sampling_params=sampling_params, use_tqdm=False
                            )
                        )
                    except Exception as inner_error:
                        print(f"  Sample {start + offset} failed: {inner_error}")
                        empty = type("Output", (), {"text": ""})()
                        outputs.append(type("Result", (), {"outputs": [empty]})())
        inference_sec = time.perf_counter() - inference_start
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    eval_results = []
    postprocess_start = time.perf_counter()
    for sample_id, output, (img_width, img_height) in zip(
        ordered_ids, outputs, full_image_sizes
    ):
        sample = sample_map[sample_id]
        try:
            raw_text = output.outputs[0].text.strip()
        except Exception:
            raw_text = ""

        parsed_coords, is_infeasible, normalized_response = parse_protocol_output(
            args, raw_text
        )

        # Coords from the VLM are in [0,1] relative to full image; convert to pixels
        point_in_pixel = None
        if parsed_coords is not None:
            point_in_pixel = (
                parsed_coords[0] * img_width,
                parsed_coords[1] * img_height,
            )

        correctness = evaluate_single_prediction(
            dataset=args.dataset,
            sample=sample,
            point_in_pixel=point_in_pixel,
            is_infeasible=is_infeasible,
        )

        full_bbox = [0, 0, img_width, img_height]
        eval_results.append(
            build_result_record(
                dataset=args.dataset,
                sample=sample,
                crop_bbox=full_bbox,
                point_in_pixel=point_in_pixel,
                raw_response=normalized_response,
                correctness=correctness,
            )
        )
    postprocess_sec = time.perf_counter() - postprocess_start

    report = evaluate_results(args.dataset, eval_results)
    vlm_wall_time_sec = time.perf_counter() - stage_start_time
    prepared_samples = len(batch_inputs)
    num_batches = (
        (prepared_samples + args.vlm_batch_size - 1) // args.vlm_batch_size
        if prepared_samples
        else 0
    )
    report["runtime"] = {
        "reranker": None,
        "vlm": {
            "stage": "direct",
            "dataset": args.dataset,
            "protocol": args.vlm_protocol,
            "vlm_model": args.vlm_model,
            "gpu": args.vlm_gpu,
            "loaded_samples": len(samples),
            "prepared_samples": prepared_samples,
            "skipped_samples": skipped,
            "num_batches": num_batches,
            "upsample_factor": 1,
            "wall_time_sec": vlm_wall_time_sec,
            "samples_per_sec": safe_divide(prepared_samples, vlm_wall_time_sec),
            "inference_time_sec": inference_sec,
            "inference_samples_per_sec": safe_divide(prepared_samples, inference_sec),
            "sample_load_sec": sample_load_sec,
            "reranker_load_sec": 0.0,
            "model_load_sec": model_load_sec,
            "prepare_inputs_sec": prepare_sec,
            "postprocess_eval_sec": postprocess_sec,
        },
    }
    ensure_parent_dir(args.output)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"\nSaved → {args.output}")
    return report


def run_vlm_stage(
    args,
    reranker_json: str,
    prepared_json: str,
    reranker_timing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from transformers import AutoProcessor
    from vllm import EngineArgs, LLM, SamplingParams

    proto = get_protocol(args.vlm_protocol)
    stage_start_time = time.perf_counter()

    sample_load_start = time.perf_counter()
    samples = get_samples(args)
    sample_load_sec = time.perf_counter() - sample_load_start
    if args.dataset in {"sspro", "htmlground"}:
        for sample in samples:
            sample["_image_dir"] = args.image_dir
    sample_map = {str(sample["id"]): sample for sample in samples}

    reranker_load_start = time.perf_counter()
    print(f"Loading reranker results: {reranker_json}")
    with open(reranker_json, encoding="utf-8") as handle:
        reranker_results = json.load(handle)

    print(f"Loading prepared crops: {prepared_json}")
    with open(prepared_json, encoding="utf-8") as handle:
        prepared_list = json.load(handle)
    prepared_map = {str(entry["sample_id"]): entry for entry in prepared_list}
    reranker_load_sec = time.perf_counter() - reranker_load_start

    tensor_parallel = configure_vlm_devices(args.vlm_gpu)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    model_load_start = time.perf_counter()
    print(f"Loading VLM: {args.vlm_model}  (tp={tensor_parallel}, protocol={proto.name})")
    llm = LLM(
        **vars(
            EngineArgs(
                model=args.vlm_model,
                dtype="bfloat16",
                max_model_len=32768,
                tensor_parallel_size=tensor_parallel,
                gpu_memory_utilization=0.90,
                trust_remote_code=True,
                limit_mm_per_prompt={"image": 1},
                allowed_local_media_path="/",
                max_num_seqs=1,
                **proto.engine_kwargs(args.max_pixels),
            )
        )
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=proto.max_tokens,
    )

    print(f"Loading processor: {args.vlm_model}")
    processor = AutoProcessor.from_pretrained(
        args.vlm_model,
        trust_remote_code=True,
    )
    model_load_sec = time.perf_counter() - model_load_start

    tmp_dir = tempfile.mkdtemp(prefix=f"rankground_{args.dataset}_{args.vlm_protocol}_")
    try:
        batch_inputs: List[Dict[str, Any]] = []
        ordered_ids: List[str] = []
        crop_bboxes: List[List[int]] = []
        skipped = 0

        prepare_start = time.perf_counter()
        for sample in tqdm(samples, desc="Preparing VLM inputs"):
            sample_id = str(sample["id"])
            reranker_result = reranker_results.get(sample_id)
            prepared_entry = prepared_map.get(sample_id)

            if reranker_result is None or prepared_entry is None:
                skipped += 1
                continue

            try:
                crop_bbox, crop_path = select_top1_crop(reranker_result, prepared_entry)
            except Exception as error:
                print(f"Warning: failed to select crop for {sample_id}: {error}")
                skipped += 1
                continue

            if os.path.exists(crop_path):
                with Image.open(crop_path) as src:
                    crop_image = src.convert("RGB")
            else:
                image_path = get_full_image_path(sample, args)
                if not os.path.exists(image_path):
                    print(f"Warning: {image_path} not found, skipping {sample_id}")
                    skipped += 1
                    continue
                with Image.open(image_path) as src:
                    crop_image = src.convert("RGB").crop(tuple(crop_bbox))

            if args.upsample_factor != 1:
                resized_image = crop_image.resize(
                    (
                        int(crop_image.width * args.upsample_factor),
                        int(crop_image.height * args.upsample_factor),
                    ),
                    Image.LANCZOS,
                )
                crop_image.close()
            else:
                resized_image = crop_image

            crop_save_path = os.path.join(
                tmp_dir, f"{sample_id}_top1_x{args.upsample_factor}.jpg"
            )
            resized_image.save(crop_save_path, quality=95)
            crop_width, crop_height = resized_image.size
            resized_image.close()

            batch_inputs.append(
                prepare_vlm_input(
                    args=args,
                    processor=processor,
                    sample=sample,
                    crop_path=crop_save_path,
                    crop_width=crop_width,
                    crop_height=crop_height,
                    crop_bbox=crop_bbox,
                )
            )
            ordered_ids.append(sample_id)
            crop_bboxes.append(crop_bbox)
        prepare_sec = time.perf_counter() - prepare_start

        if skipped:
            print(f"Skipped {skipped} samples")
        print(f"Prepared {len(batch_inputs)} samples")

        outputs = []
        inference_start = time.perf_counter()
        for start in tqdm(
            range(0, len(batch_inputs), args.vlm_batch_size), desc="VLM inference"
        ):
            batch = batch_inputs[start : start + args.vlm_batch_size]
            try:
                outputs.extend(
                    llm.generate(batch, sampling_params=sampling_params, use_tqdm=False)
                )
            except Exception as error:
                print(
                    f"Batch {start // args.vlm_batch_size} failed: {error}, retrying one by one"
                )
                for offset, item in enumerate(batch):
                    try:
                        outputs.extend(
                            llm.generate(
                                [item], sampling_params=sampling_params, use_tqdm=False
                            )
                        )
                    except Exception as inner_error:
                        print(f"  Sample {start + offset} failed: {inner_error}")
                        empty = type("Output", (), {"text": ""})()
                        outputs.append(type("Result", (), {"outputs": [empty]})())
        inference_sec = time.perf_counter() - inference_start
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    eval_results = []
    postprocess_start = time.perf_counter()
    for sample_id, output, crop_bbox in zip(ordered_ids, outputs, crop_bboxes):
        sample = sample_map[sample_id]
        try:
            raw_text = output.outputs[0].text.strip()
        except Exception:
            raw_text = ""

        parsed_coords, is_infeasible, normalized_response = parse_protocol_output(
            args, raw_text
        )
        point_in_pixel = None
        if parsed_coords is not None:
            point_in_pixel = map_crop_to_original(
                parsed_coords[0], parsed_coords[1], crop_bbox
            )

        correctness = evaluate_single_prediction(
            dataset=args.dataset,
            sample=sample,
            point_in_pixel=point_in_pixel,
            is_infeasible=is_infeasible,
        )
        eval_results.append(
            build_result_record(
                dataset=args.dataset,
                sample=sample,
                crop_bbox=crop_bbox,
                point_in_pixel=point_in_pixel,
                raw_response=normalized_response,
                correctness=correctness,
            )
        )
    postprocess_sec = time.perf_counter() - postprocess_start

    report = evaluate_results(args.dataset, eval_results)
    vlm_wall_time_sec = time.perf_counter() - stage_start_time
    prepared_samples = len(batch_inputs)
    num_batches = (
        (prepared_samples + args.vlm_batch_size - 1) // args.vlm_batch_size
        if prepared_samples
        else 0
    )
    report["runtime"] = {
        "reranker": reranker_timing,
        "vlm": {
            "stage": "vlm",
            "dataset": args.dataset,
            "protocol": args.vlm_protocol,
            "vlm_model": args.vlm_model,
            "gpu": args.vlm_gpu,
            "loaded_samples": len(samples),
            "prepared_samples": prepared_samples,
            "skipped_samples": skipped,
            "num_batches": num_batches,
            "upsample_factor": args.upsample_factor,
            "wall_time_sec": vlm_wall_time_sec,
            "samples_per_sec": safe_divide(prepared_samples, vlm_wall_time_sec),
            "inference_time_sec": inference_sec,
            "inference_samples_per_sec": safe_divide(prepared_samples, inference_sec),
            "sample_load_sec": sample_load_sec,
            "reranker_load_sec": reranker_load_sec,
            "model_load_sec": model_load_sec,
            "prepare_inputs_sec": prepare_sec,
            "postprocess_eval_sec": postprocess_sec,
        },
    }
    ensure_parent_dir(args.output)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"\nSaved → {args.output}")
    return report


def print_summary(dataset: str, report: Dict[str, Any]) -> None:
    if dataset in {"sspro", "htmlground"}:
        overall = report["metrics"]["overall"]
        title = "ScreenSpot-Pro" if dataset == "sspro" else dataset
        print(
            f"\n=== {title} ===\n"
            f"Total={overall['num_total']}  Correct={overall['num_correct_action']}  "
            f"WrongFormat={overall['wrong_format_num']}\n"
            f"Acc={overall['action_acc'] * 100:.2f}%  "
            f"Text={overall['text_acc'] * 100:.2f}%  "
            f"Icon={overall['icon_acc'] * 100:.2f}%"
        )
    else:
        overall = report["overall"]
        print(
            f"\n=== {dataset} ===\n"
            f"Total={overall['num_total']}  Correct={overall['num_correct']}  "
            f"WrongFormat={overall['wrong_format_num']}\n"
            f"Acc={overall['action_acc'] * 100:.2f}%  "
            f"Text={overall['text_acc'] * 100:.2f}%  "
            f"Icon={overall['icon_acc'] * 100:.2f}%"
        )

    runtime = report.get("runtime", {})
    reranker_timing = runtime.get("reranker")
    if reranker_timing:
        wall_time = reranker_timing.get("wall_time_sec")
        throughput = reranker_timing.get("samples_per_sec")
        reused = reranker_timing.get("reused", False)
        print(
            "Reranker: "
            + ("reused existing outputs" if reused and wall_time is None else "")
            + (f"wall={wall_time:.2f}s" if wall_time is not None else "")
            + (
                f"  throughput={throughput:.2f} samples/s"
                if throughput is not None
                else ""
            )
        )

    vlm_timing = runtime.get("vlm")
    if vlm_timing:
        sps = vlm_timing.get("samples_per_sec")
        inf_sps = vlm_timing.get("inference_samples_per_sec")
        print(
            f"VLM: wall={vlm_timing['wall_time_sec']:.2f}s"
            + (f"  throughput={sps:.2f} samples/s" if sps is not None else "")
            + f"  inference={vlm_timing['inference_time_sec']:.2f}s"
            + (
                f"  inference_throughput={inf_sps:.2f} samples/s"
                if inf_sps is not None
                else ""
            )
        )
    invocation_timing = runtime.get("invocation")
    if invocation_timing:
        inv_sps = invocation_timing.get("samples_per_sec")
        print(
            f"Invocation: wall={invocation_timing['wall_time_sec']:.2f}s"
            + (f"  throughput={inv_sps:.2f} samples/s" if inv_sps is not None else "")
        )


def validate_dataset_args(args) -> None:
    if args.dataset == "ssprov2":
        if not args.data_dir or not os.path.isdir(args.data_dir):
            sys.exit(
                "Error: --data-dir must point to an existing directory for "
                f"--dataset ssprov2 (got {args.data_dir!r})."
            )
        return
    if not args.annotation_dir or not os.path.isdir(args.annotation_dir):
        sys.exit(
            "Error: --annotation-dir must point to an existing directory for "
            f"--dataset {args.dataset} (got {args.annotation_dir!r})."
        )
    if not args.image_dir or not os.path.isdir(args.image_dir):
        sys.exit(
            "Error: --image-dir must point to an existing directory for "
            f"--dataset {args.dataset} (got {args.image_dir!r})."
        )


def parse_args():
    parser = ArgumentParser(
        prog="rankground infer",
        description="Two-stage RankGround inference and full-image VLM baseline.",
    )

    pipeline_group = parser.add_argument_group("Pipeline")
    pipeline_group.add_argument(
        "--stage",
        choices=["all", "reranker", "vlm", "direct"],
        default="all",
        help="Execution stage: all (two-stage), reranker (Stage 1 only), "
        "vlm (Stage 2 from saved crops/scores), or direct (full-image baseline)",
    )

    dataset_group = parser.add_argument_group("Dataset")
    dataset_group.add_argument(
        "--dataset",
        choices=["sspro", "ssprov2", "uivision", "htmlground"],
        default="sspro",
        help="Target evaluation benchmark (default: sspro)",
    )
    dataset_group.add_argument(
        "--annotation_dir",
        default="",
        help="Directory containing benchmark JSON annotations (sspro, uivision, htmlground)",
    )
    dataset_group.add_argument(
        "--image_dir",
        default="",
        help="Directory containing benchmark screenshots (sspro, uivision, htmlground)",
    )
    dataset_group.add_argument(
        "--data_dir",
        default="",
        help="Directory containing ScreenSpot-v2 parquet files (ssprov2)",
    )
    dataset_group.add_argument(
        "--img_cache_dir",
        default="",
        help="Cache directory for extracted ScreenSpot-v2 images (optional)",
    )
    dataset_group.add_argument(
        "--task",
        default="all",
        help="Comma-separated ScreenSpot-Pro task filter, or 'all'",
    )
    dataset_group.add_argument(
        "--subtask",
        default="all",
        help="Comma-separated UI-Vision subtask filter, or 'all'",
    )

    reranker_group = parser.add_argument_group("Reranker (Stage 1)")
    reranker_group.add_argument(
        "--reranker_model",
        default=DEFAULT_RERANKER_MODEL,
        help="Reranker checkpoint path or Hugging Face ID",
    )
    reranker_group.add_argument(
        "--reranker_template",
        default=DEFAULT_RERANKER_TEMPLATE,
        help="Path to the reranker Jinja chat template",
    )
    reranker_group.add_argument(
        "--reranker_strategy",
        choices=["overlap", "uniform"],
        default="overlap",
        help="Grid tiling strategy for Stage 1 candidate crops (default: overlap)",
    )
    reranker_group.add_argument(
        "--reranker_grid",
        default="2x2",
        help="Grid dimensions ROWSxCOLS for candidate crops (default: 2x2)",
    )
    reranker_group.add_argument(
        "--reranker_gpu",
        default="0",
        help="CUDA device ID for the reranker subprocess (default: 0)",
    )
    reranker_group.add_argument(
        "--reranker_batch_size",
        type=int,
        default=16,
        help="Batch size for reranker crop scoring (default: 16)",
    )
    reranker_group.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Multiprocessing workers for image splitting (0 = auto)",
    )
    reranker_group.add_argument(
        "--force_reranker",
        action="store_true",
        help="Re-run Stage 1 even if reranker and prepared JSON files already exist",
    )

    vlm_group = parser.add_argument_group("Grounding VLM (Stage 2)")
    vlm_group.add_argument(
        "--vlm_protocol",
        default="qwen",
        help=(
            f"Prompt and coordinate-parsing protocol matching the grounding VLM "
            f"(built-in: {', '.join(list_protocols())}; or 'module.path:ProtocolClass'; "
            f"default: qwen)"
        ),
    )
    vlm_group.add_argument(
        "--vlm_model",
        default="",
        help="Grounding VLM checkpoint path or Hugging Face ID (defaults from --vlm-protocol)",
    )
    vlm_group.add_argument(
        "--vlm_gpu",
        default="0,1",
        help="Comma-separated CUDA device IDs for vLLM tensor parallelism (default: 0,1)",
    )
    vlm_group.add_argument(
        "--vlm_batch_size",
        type=int,
        default=15,
        help="Batch size for VLM generation requests (default: 15)",
    )
    vlm_group.add_argument(
        "--max_pixels",
        type=int,
        default=2116800,
        help="Maximum image pixel budget passed to the VLM processor (default: 2116800)",
    )
    vlm_group.add_argument(
        "--upsample_factor",
        type=int,
        default=2,
        help="Scale factor applied to the winning crop before grounding (default: 2)",
    )
    vlm_group.add_argument(
        "--no_upsample",
        dest="upsample_factor",
        action="store_const",
        const=1,
        help="Disable crop upsampling (equivalent to --upsample-factor 1)",
    )
    vlm_group.add_argument(
        "--use_guide_text",
        action="store_true",
        default=True,
        help="Prefix assistant generation with a structured coordinate guide (default: on)",
    )
    vlm_group.add_argument(
        "--no_guide_text",
        dest="use_guide_text",
        action="store_false",
        help="Disable assistant generation guide prefix",
    )
    vlm_group.add_argument(
        "--spatial_hint",
        action="store_true",
        default=False,
        help="Inject crop spatial-context hint into MAI-UI / UI-Venus prompts",
    )

    output_group = parser.add_argument_group("Output")
    output_group.add_argument(
        "--output",
        default="",
        help="Destination JSON path for grounding evaluation results",
    )
    output_group.add_argument(
        "--reranker_output",
        default="",
        help="Destination JSON path for the Stage 1 coverage report",
    )
    output_group.add_argument(
        "--reranker_json",
        default="",
        help="Existing or target Stage 1 raw score dictionary JSON",
    )
    output_group.add_argument(
        "--prepared_json",
        default="",
        help="Existing or target Stage 1 crop metadata JSON",
    )

    args = parser.parse_args()
    try:
        get_protocol(args.vlm_protocol)
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        parser.error(f"invalid --vlm-protocol: {exc}")
    return args


def main():
    invocation_start_time = time.perf_counter()
    args = parse_args()
    resolve_dataset_defaults(args)
    validate_dataset_args(args)
    resolve_vlm_defaults(args)
    if not args.output:
        args.output = default_vlm_output_path(args)

    if args.stage == "direct":
        report = run_direct_vlm_stage(args)
        overall_timing_sec = time.perf_counter() - invocation_start_time
        processed_samples = (
            report.get("runtime", {}).get("vlm", {}).get("prepared_samples", 0)
        )
        report.setdefault("runtime", {})["invocation"] = {
            "stage": "direct",
            "wall_time_sec": overall_timing_sec,
            "samples_per_sec": safe_divide(processed_samples, overall_timing_sec),
        }
        save_json(args.output, report)
        print_summary(args.dataset, report)
        return

    reranker_json, prepared_json = resolve_reranker_paths(args)
    reranker_timing = None

    if args.stage in {"all", "reranker"}:
        reranker_timing = maybe_run_reranker_stage(args, reranker_json, prepared_json)

    if args.stage in {"all", "vlm"}:
        if reranker_timing is None:
            reranker_timing = load_json_if_exists(timing_sidecar_path(reranker_json))
        report = run_vlm_stage(
            args, reranker_json, prepared_json, reranker_timing=reranker_timing
        )
        overall_timing_sec = time.perf_counter() - invocation_start_time
        processed_samples = (
            report.get("runtime", {}).get("vlm", {}).get("prepared_samples", 0)
        )
        report.setdefault("runtime", {})["invocation"] = {
            "stage": args.stage,
            "wall_time_sec": overall_timing_sec,
            "samples_per_sec": safe_divide(processed_samples, overall_timing_sec),
        }
        save_json(args.output, report)
        print_summary(args.dataset, report)


if __name__ == "__main__":
    main()
