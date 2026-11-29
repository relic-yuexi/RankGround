"""Training records, datasets, and batch collators."""

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
from PIL import Image
from torch.utils.data import Dataset

SYSTEM_MSG = (
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)
INSTRUCT_STR = (
    "Given a GUI operation instruction, determine whether the provided image "
    "region contains the target UI element described in the instruction."
)
# Suffix appended after add_generation_prompt to position the yes/no logit
THINK_SUFFIX = "<think>\n\n</think>\n\n"

# Image loading failures are counted per process (each DataLoader worker keeps
# its own counter). The first few failures and then every Nth one are reported
# on stderr so a broken dataset never trains silently on grey placeholders.
_IMAGE_LOAD_FAILURES = {"count": 0}
_LOG_FIRST_FAILURES = 5
_LOG_EVERY_FAILURES = 1000


def image_load_failure_count() -> int:
    """Number of image loads that fell back to a placeholder in this process."""
    return _IMAGE_LOAD_FAILURES["count"]


def load_image_or_placeholder(path: str) -> Image.Image:
    """Open ``path`` as RGB; on failure warn and return a 64x64 grey placeholder."""
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception as exc:
        _IMAGE_LOAD_FAILURES["count"] += 1
        n = _IMAGE_LOAD_FAILURES["count"]
        if n <= _LOG_FIRST_FAILURES or n % _LOG_EVERY_FAILURES == 0:
            print(
                f"[rankground.data] WARNING: failed to load image {path!r} ({exc}); "
                f"using a grey placeholder (failures so far in pid {os.getpid()}: {n})",
                file=sys.stderr,
                flush=True,
            )
        return Image.new("RGB", (64, 64), color=128)


def load_jsonl(path: str) -> List[Dict]:
    """Load JSONL; resolve relative image paths relative to the file's dir."""
    base_dir = Path(path).parent
    entries: List[Dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "label" not in d:
                continue
            # Accept both "image_path" and "image" (htmlground_icon format)
            img = d.get("image_path") or d.get("image", "")
            if img and not os.path.isabs(img):
                img = str(base_dir / img)
            d["image_path"] = img
            entries.append(d)
    return entries


def load_pairwise_jsonl(path: str) -> List[Dict]:
    """Load pairwise or listwise JSONL and resolve relative image paths."""
    base_dir = Path(path).parent
    entries: List[Dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            # "image_path" is the shared image of icon-mode pairwise records
            for key in ("pos_image_path", "neg_image_path", "image_path"):
                if key in d and d[key] and not os.path.isabs(d[key]):
                    d[key] = str(base_dir / d[key])
            if isinstance(d.get("neg_image_paths"), list):
                d["neg_image_paths"] = [
                    str(base_dir / p) if p and not os.path.isabs(p) else p
                    for p in d["neg_image_paths"]
                ]
            entries.append(d)
    return entries


def weighted_mix(
    file_list: List[str],
    weights: Optional[List[float]],
    seed: int,
    loader: Any = load_jsonl,
    files_flag: str = "--train-files",
    weights_flag: str = "--train-weights",
) -> List[Dict]:
    """Load and mix multiple JSONL files with optional per-file sampling weights.

    weight > 1 → upsample (repeat + random remainder)
    0 < weight < 1 → downsample (random subset, at least 1 sample)
    weight = 1 → keep all  (default)
    weight = 0 → drop the file entirely
    Negative or non-finite weights are rejected. ``files_flag`` / ``weights_flag``
    name the CLI flags in error messages.
    """
    if weights is None:
        weights = [1.0] * len(file_list)
    if len(weights) != len(file_list):
        raise ValueError(
            f"{weights_flag} must have the same length as {files_flag} "
            f"(got {len(weights)} weights for {len(file_list)} files)"
        )
    for path, w in zip(file_list, weights, strict=True):
        if not math.isfinite(w) or w < 0:
            raise ValueError(
                f"{weights_flag} values must be finite and >= 0 (got {w} for {path})"
            )

    rng = random.Random(seed)
    all_entries: List[Dict] = []

    for path, w in zip(file_list, weights, strict=True):
        if w == 0:
            continue
        entries = loader(path)
        if not entries:
            continue
        if w == 1.0:
            all_entries.extend(entries)
        elif w < 1.0:
            k = max(1, int(len(entries) * w))
            all_entries.extend(rng.sample(entries, min(k, len(entries))))
        else:
            # upsample: repeat + sample remainder
            repeats = int(w)
            remainder = w - repeats
            for _ in range(repeats):
                all_entries.extend(entries)
            if remainder > 0:
                k = max(1, int(len(entries) * remainder))
                all_entries.extend(rng.sample(entries, min(k, len(entries))))

    rng.shuffle(all_entries)
    return all_entries


class PointwiseDataset(Dataset):
    def __init__(self, entries: List[Dict]) -> None:
        self.entries = entries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        e = self.entries[idx]
        pil_image = load_image_or_placeholder(e["image_path"])
        return {
            "instruction": e.get("instruction", ""),
            "image": pil_image,
            "label": int(e["label"]),
            "image_path": e["image_path"],
        }


class PairwiseDataset(Dataset):
    """Each sample is a (pos_image, neg_image, instruction) triple.

    Supports two modes:
    - Crop-based: same instruction, different images (pos_image_path, neg_image_path)
    - Icon-based: same image, different instructions (image_path plus
      pos_instruction / neg_instruction); ``image_path`` is used for whichever
      side lacks its own ``pos_image_path`` / ``neg_image_path``.
    """

    def __init__(self, entries: List[Dict]) -> None:
        for i, e in enumerate(entries):
            for side in ("pos", "neg"):
                if not (e.get(f"{side}_image_path") or e.get("image_path")):
                    raise ValueError(
                        f"pairwise record {i}: needs '{side}_image_path' or a shared "
                        f"'image_path' (icon mode); keys present: {sorted(e)}"
                    )
        self.entries = entries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        e = self.entries[idx]
        pos_img = load_image_or_placeholder(e.get("pos_image_path") or e["image_path"])
        neg_img = load_image_or_placeholder(e.get("neg_image_path") or e["image_path"])

        # Icon mode: different instructions per image
        pos_ins = e.get("pos_instruction") or e.get("instruction", "")
        neg_ins = e.get("neg_instruction") or e.get("instruction", "")

        return {
            "pos_instruction": pos_ins,
            "neg_instruction": neg_ins,
            "pos_image": pos_img,
            "neg_image": neg_img,
        }


class PointwiseCollator:
    """Tokenize a batch of (instruction, image, label) triples online.

    Builds the exact prompt format used by qwen3_vl_reranker_gui_exact.jinja,
    then appends THINK_SUFFIX so the last token position is where yes/no
    logits are read.
    """

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts: List[str] = []
        images: List[Image.Image] = []
        labels: List[int] = []

        for item in batch:
            messages = [
                {"role": "system", "content": SYSTEM_MSG},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"<Instruct>: {INSTRUCT_STR}"
                                f"<Query>:{item['instruction']}\n"
                                f"<Document>:"
                            ),
                        },
                        {"type": "image", "image": item["image"]},
                    ],
                },
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            text += THINK_SUFFIX
            texts.append(text)
            images.append(item["image"])
            labels.append(item["label"])

        # Qwen3VLProcessor accepts a list of PIL images directly
        inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        inputs["labels"] = torch.tensor(labels, dtype=torch.long)
        inputs["image_paths"] = [item["image_path"] for item in batch]
        inputs["instructions"] = [item["instruction"] for item in batch]
        return inputs


class PairwiseCollator:
    """Collate pairwise data: interleave pos/neg into a single batch.

    Returns a batch of 2*B items where even indices are positives and
    odd indices are negatives. This lets us reuse get_binary_logits.
    """

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def _build_text(self, instruction: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_MSG},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"<Instruct>: {INSTRUCT_STR}"
                            f"<Query>:{instruction}\n"
                            f"<Document>:"
                        ),
                    },
                    {"type": "image"},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return text + THINK_SUFFIX

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts: List[str] = []
        images: List[Image.Image] = []

        for item in batch:
            # pos
            texts.append(self._build_text(item["pos_instruction"]))
            images.append(item["pos_image"])
            # neg
            texts.append(self._build_text(item["neg_instruction"]))
            images.append(item["neg_image"])

        inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        inputs["_pair_batch_size"] = len(batch)
        inputs["instructions"] = [item["pos_instruction"] for item in batch]
        return inputs


class ListwiseDataset(Dataset):
    """Each sample is a group: 1 pos + N neg images for the same instruction.

    ``neg_instructions`` is optional; when present it must be a list with one
    instruction per entry of ``neg_image_paths``. When absent, the shared
    ``instruction`` is used for every negative.
    """

    def __init__(self, entries: List[Dict]) -> None:
        for i, e in enumerate(entries):
            negs = e.get("neg_image_paths")
            where = f"listwise record {i} (pos_image_path={e.get('pos_image_path')!r})"
            if not e.get("pos_image_path"):
                raise ValueError(f"{where}: missing 'pos_image_path'")
            if not isinstance(negs, list) or not negs:
                raise ValueError(f"{where}: 'neg_image_paths' must be a non-empty list")
            neg_ins = e.get("neg_instructions")
            if neg_ins and (not isinstance(neg_ins, list) or len(neg_ins) != len(negs)):
                n_ins = len(neg_ins) if isinstance(neg_ins, list) else type(neg_ins).__name__
                raise ValueError(
                    f"{where}: 'neg_instructions' has {n_ins} entries but "
                    f"'neg_image_paths' has {len(negs)}; they must match one-to-one"
                )
        self.entries = entries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        e = self.entries[idx]

        pos_img = load_image_or_placeholder(e["pos_image_path"])
        neg_imgs = [load_image_or_placeholder(p) for p in e["neg_image_paths"]]

        # Instructions: shared or per-image
        pos_ins = e.get("pos_instruction") or e.get("instruction", "")
        neg_ins_list = e.get("neg_instructions")
        if not neg_ins_list:
            neg_ins_list = [e.get("instruction", "")] * len(neg_imgs)

        return {
            "pos_image": pos_img,
            "neg_images": neg_imgs,
            "pos_instruction": pos_ins,
            "neg_instructions": neg_ins_list,
            "n_neg": len(neg_imgs),
        }


class ListwiseCollator:
    """Collate listwise groups into a flat batch.

    Each group has 1 pos + N_i neg. We flatten all images into one batch
    and record group boundaries for the listwise loss.
    """

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def _build_text(self, instruction: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_MSG},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"<Instruct>: {INSTRUCT_STR}"
                            f"<Query>:{instruction}\n"
                            f"<Document>:"
                        ),
                    },
                    {"type": "image"},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return text + THINK_SUFFIX

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts: List[str] = []
        images: List[Image.Image] = []
        group_sizes: List[int] = []  # [1+N1, 1+N2, ...]

        for item in batch:
            # pos first, then negs
            texts.append(self._build_text(item["pos_instruction"]))
            images.append(item["pos_image"])
            for neg_img, neg_ins in zip(
                item["neg_images"], item["neg_instructions"], strict=True
            ):
                texts.append(self._build_text(neg_ins))
                images.append(neg_img)
            group_sizes.append(1 + item["n_neg"])

        inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        inputs["_group_sizes"] = group_sizes
        inputs["_n_groups"] = len(batch)
        return inputs
