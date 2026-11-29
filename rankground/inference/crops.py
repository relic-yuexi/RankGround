"""Crops utilities, independent of model runtimes."""

import os
from functools import partial
from multiprocessing import Pool, cpu_count
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image
from tqdm import tqdm


def split_grid(
    img: Image.Image,
    tmp_dir: str,
    prefix: str,
    base_rows: int,
    base_cols: int,
    strategy: str = "overlap",  # "overlap" | "uniform"
    offset_x: int = 0,
    offset_y: int = 0,
) -> List[Dict[str, Any]]:
    """Split *img* with a base_rows × base_cols grid.

    overlap : 50% step → (2*N - 1)^2 crops  (2×2 → 9 crops)
    uniform : full step → N^2 crops (no overlap)
    """
    if base_rows <= 0 or base_cols <= 0:
        raise ValueError(f"grid must be positive, got {base_rows}x{base_cols}")
    w, h = img.size
    win_w = w / base_cols
    win_h = h / base_rows
    if strategy == "overlap":
        step_w, step_h = win_w / 2, win_h / 2
        n_rows, n_cols = 2 * base_rows - 1, 2 * base_cols - 1
    else:
        step_w, step_h = win_w, win_h
        n_rows, n_cols = base_rows, base_cols

    # Window positions are derived from the index (not by accumulating a float
    # step), so rounding error can never drop the last row/column.
    sub_images: List[Dict[str, Any]] = []
    for row_idx in range(n_rows):
        top = row_idx * step_h
        bottom = h if row_idx == n_rows - 1 else min(top + win_h, h)
        for col_idx in range(n_cols):
            left = col_idx * step_w
            right = w if col_idx == n_cols - 1 else min(left + win_w, w)
            crop = img.crop((int(left), int(top), int(right), int(bottom)))
            fpath = os.path.join(tmp_dir, f"{prefix}_r{row_idx}c{col_idx}.jpg")
            crop.save(fpath, quality=95)
            sub_images.append(
                {
                    "path": fpath,
                    "bbox": [
                        offset_x + int(left),
                        offset_y + int(top),
                        offset_x + int(right),
                        offset_y + int(bottom),
                    ],
                    "idx": len(sub_images),
                }
            )
    return sub_images


def _grid_worker(
    sample: Dict,
    tmp_dir: str,
    base_rows: int,
    base_cols: int,
    strategy: str,
) -> Optional[Dict]:
    img_path = sample.get("img_path", "")
    if not os.path.exists(img_path):
        print(f"[split] Missing: {img_path}")
        return None
    sid = str(sample["id"])
    try:
        with Image.open(img_path) as src:
            img = src.convert("RGB")
        try:
            subs = split_grid(img, tmp_dir, sid, base_rows, base_cols, strategy)
        finally:
            img.close()
    except Exception as exc:
        print(f"[split] Error {sid}: {exc}")
        return None
    return {
        "sample_id": sid,
        "img_path": img_path,
        "sub_images": subs,
        "instruction": sample.get("instruction", ""),
    }


def build_prepared_grid(
    samples: List[Dict],
    tmp_dir: str,
    base_rows: int,
    base_cols: int,
    strategy: str,
    num_workers: int = 0,
) -> List[Dict]:
    if num_workers <= 0:
        num_workers = min(cpu_count(), 16)
    fn = partial(
        _grid_worker,
        tmp_dir=tmp_dir,
        base_rows=base_rows,
        base_cols=base_cols,
        strategy=strategy,
    )
    prepared: List[Dict] = []
    with Pool(processes=num_workers) as pool:
        for r in tqdm(
            pool.imap(fn, samples, chunksize=8),
            total=len(samples),
            desc="Splitting images",
        ):
            if r is not None:
                prepared.append(r)
    return prepared


# ---------------------------------------------------------------------------
# Image splitting — sliding window
# ---------------------------------------------------------------------------


def split_sliding(
    img_path: str,
    tmp_dir: str,
    sample_id: str,
    win_w: int,
    win_h: int,
    step_w: int,
    step_h: int,
    edge_mode: str = "include",  # "include" | "skip"
) -> List[Dict[str, Any]]:
    """Fixed pixel-size sliding window split with deduplication."""
    if step_w <= 0 or step_h <= 0:
        raise ValueError(f"step must be positive, got {step_w}x{step_h}")
    if win_w <= 0 or win_h <= 0:
        raise ValueError(f"window must be positive, got {win_w}x{win_h}")
    with Image.open(img_path) as src:
        img = src.convert("RGB")
    img_w, img_h = img.size
    eff_win_w = min(win_w, img_w)
    eff_win_h = min(win_h, img_h)

    sub_images: List[Dict[str, Any]] = []
    seen: set = set()
    row_idx = 0
    top = 0
    while top < img_h:
        bottom = top + eff_win_h
        if bottom > img_h:
            if edge_mode == "include":
                bottom = img_h
                top = img_h - eff_win_h
            else:
                break
        col_idx = 0
        left = 0
        while left < img_w:
            right = left + eff_win_w
            if right > img_w:
                if edge_mode == "include":
                    right = img_w
                    left = img_w - eff_win_w
                else:
                    break
            key = (left, top, right, bottom)
            if key not in seen:
                seen.add(key)
                crop = img.crop((left, top, right, bottom))
                fpath = os.path.join(tmp_dir, f"{sample_id}_r{row_idx}c{col_idx}.jpg")
                crop.save(fpath, quality=95)
                sub_images.append(
                    {
                        "path": fpath,
                        "bbox": [left, top, right, bottom],
                        "idx": len(sub_images),
                    }
                )
            if right == img_w:
                break
            left += step_w
            col_idx += 1
        if bottom == img_h:
            break
        top += step_h
        row_idx += 1
    img.close()
    return sub_images


def _sliding_worker(
    sample: Dict,
    tmp_dir: str,
    win_w: int,
    win_h: int,
    step_w: int,
    step_h: int,
    edge_mode: str,
) -> Optional[Dict]:
    img_path = sample.get("img_path", "")
    if not os.path.exists(img_path):
        return None
    sid = str(sample["id"])
    try:
        subs = split_sliding(
            img_path, tmp_dir, sid, win_w, win_h, step_w, step_h, edge_mode
        )
    except Exception as exc:
        print(f"[sliding] Error {sid}: {exc}")
        return None
    return {
        "sample_id": sid,
        "img_path": img_path,
        "sub_images": subs,
        "instruction": sample.get("instruction", ""),
    }


def build_prepared_sliding(
    samples: List[Dict],
    tmp_dir: str,
    win_w: int,
    win_h: int,
    step_w: int,
    step_h: int,
    edge_mode: str,
    num_workers: int = 0,
) -> List[Dict]:
    if num_workers <= 0:
        num_workers = min(cpu_count(), 16)
    fn = partial(
        _sliding_worker,
        tmp_dir=tmp_dir,
        win_w=win_w,
        win_h=win_h,
        step_w=step_w,
        step_h=step_h,
        edge_mode=edge_mode,
    )
    prepared: List[Dict] = []
    with Pool(processes=num_workers) as pool:
        for r in tqdm(
            pool.imap(fn, samples, chunksize=8),
            total=len(samples),
            desc="Sliding split",
        ):
            if r is not None:
                prepared.append(r)
    return prepared


# ---------------------------------------------------------------------------
# Helpers for reusing prepared crops
# ---------------------------------------------------------------------------


def missing_crop_paths(prepared: List[Dict]) -> List[str]:
    """Return crop paths referenced by *prepared* that no longer exist on disk."""
    return [
        sub.get("path", "")
        for entry in prepared
        for sub in entry.get("sub_images", [])
        if not sub.get("path") or not os.path.exists(sub["path"])
    ]


def open_crop(sub: Dict[str, Any], img_path: str) -> Image.Image:
    """Load a prepared crop as RGB.

    Falls back to re-cropping *img_path* at ``sub["bbox"]`` (original-image
    coordinates) when the crop file is gone, e.g. a cleaned-up temp directory.
    """
    path = sub.get("path", "")
    if path and os.path.exists(path):
        with Image.open(path) as src:
            return src.convert("RGB")
    with Image.open(img_path) as src:
        return src.convert("RGB").crop(tuple(int(v) for v in sub["bbox"]))


def parse_size(value: str, flag: str = "size") -> Tuple[int, int]:
    """Parse ``WxH`` into two positive integers (raises ValueError)."""
    try:
        w_s, h_s = value.lower().split("x")
        w, h = int(w_s), int(h_s)
    except ValueError as exc:
        raise ValueError(f"{flag} must look like WxH, got {value!r}") from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"{flag} must be positive, got {value!r}")
    return w, h
