"""Coverage utilities, independent of model runtimes."""

from math import comb as _comb
from typing import Any, Dict, List, Optional


def covers(gt_bbox, crop_bbox) -> bool:
    gx1, gy1, gx2, gy2 = gt_bbox
    cx1, cy1, cx2, cy2 = crop_bbox
    return cx1 <= gx1 and cy1 <= gy1 and cx2 >= gx2 and cy2 >= gy2


def rand_hit_prob(n: int, m: int, k: int) -> Optional[float]:
    if m <= 0:
        return 0.0
    if k > n:
        return None
    denom = float(_comb(n, k))
    if denom == 0:
        return None
    numer = float(_comb(n - m, k)) if n - m >= k else 0.0
    return 1.0 - numer / denom


def compute_coverage_metrics(
    prepared: List[Dict],
    scores_dict: Dict[str, Any],
    samples_map: Dict[str, Dict],
    label: str = "",
) -> Dict[str, Any]:
    topk_hit = {k: 0 for k in range(1, 6)}
    topk_valid = {k: 0 for k in range(1, 6)}
    theory_sum = {k: 0.0 for k in range(1, 6)}
    theory_cnt = {k: 0 for k in range(1, 6)}
    oracle_hit = 0
    n_total = 0
    n_crops_list: List[int] = []

    for entry in prepared:
        sid = entry["sample_id"]
        if sid not in scores_dict or sid not in samples_map:
            continue
        sample = samples_map[sid]
        gt_bbox = sample.get("bbox")
        if not gt_bbox:
            continue
        sc = scores_dict[sid]["scores"]
        subs = entry["sub_images"]
        n = len(subs)
        if not sc or n == 0:
            continue
        if len(sc) != n:
            print(f"Warning: {sid}: {len(sc)} scores for {n} crops; skipping sample")
            continue

        order = sorted(range(n), key=lambda i: sc[i], reverse=True)
        cover_set = {i for i, s in enumerate(subs) if covers(gt_bbox, s["bbox"])}
        m = len(cover_set)

        n_total += 1
        n_crops_list.append(n)
        if m > 0:
            oracle_hit += 1

        hit_so_far = False
        for rank, idx in enumerate(order, 1):
            if idx in cover_set:
                hit_so_far = True
            if 1 <= rank <= 5:
                topk_valid[rank] += 1
                if hit_so_far:
                    topk_hit[rank] += 1
                t = rand_hit_prob(n, m, rank)
                if t is not None:
                    theory_sum[rank] += t
                    theory_cnt[rank] += 1

    topk_summary: Dict[str, Any] = {}
    for k in range(1, 6):
        v = topk_valid[k]
        t = theory_cnt[k]
        topk_summary[f"top{k}"] = {
            "hit_rate": topk_hit[k] / v if v else None,
            "theory_rate": theory_sum[k] / t if t else None,
            "hit_count": topk_hit[k],
            "valid_count": v,
        }

    result: Dict[str, Any] = {
        "label": label,
        "n_samples": n_total,
        "oracle_rate": oracle_hit / n_total if n_total else 0,
        "mean_crops": sum(n_crops_list) / len(n_crops_list) if n_crops_list else 0,
        "topk_coverage": topk_summary,
    }

    tag = f"  [{label}]" if label else ""
    print(
        f"\nSamples={n_total}  Oracle={result['oracle_rate'] * 100:.1f}%"
        f"  MeanCrops={result['mean_crops']:.1f}{tag}"
    )
    print(f"  {'k':<5} {'Hit%':<12} {'Rand%':<12} {'Gain(pp)':<10}")
    print("  " + "-" * 42)
    for k in [1, 2, 3, 5]:
        v = topk_summary[f"top{k}"]
        hr = v["hit_rate"]
        tr = v["theory_rate"]
        hr_s = f"{hr * 100:.2f}%" if hr is not None else "N/A"
        tr_s = f"{tr * 100:.2f}%" if tr is not None else "N/A"
        gain = f"{(hr - tr) * 100:+.2f}" if hr is not None and tr is not None else "N/A"
        print(f"  @{k:<4} {hr_s:<12} {tr_s:<12} {gain}")

    return result


# ---------------------------------------------------------------------------
# Rich output builder  (per-sample details + grouped metrics)
# ---------------------------------------------------------------------------


def _agg_metrics(subset: List[Dict]) -> Optional[Dict]:
    """Aggregate coverage metrics for a list of per-sample detail records."""
    n = len(subset)
    if n == 0:
        return None
    oracle = sum(1 for d in subset if d["oracle"])
    mean_crops = sum(d["n_crops"] for d in subset) / n
    result: Dict[str, Any] = {
        "n_total": n,
        "oracle_rate": oracle / n,
        "mean_crops": mean_crops,
    }
    for k in [1, 2, 3, 5]:
        covered = [d for d in subset if d.get(f"top{k}_covered") is not None]
        v = len(covered)
        hit = sum(1 for d in covered if d[f"top{k}_covered"])
        theory = sum(
            rand_hit_prob(d["n_crops"], d["n_covering"], k) or 0 for d in covered
        )
        result[f"top{k}"] = {
            "hit_count": hit,
            "valid_count": v,
            "hit_rate": hit / v if v else None,
            "theory_rate": theory / v if v else None,
        }
    return result


def build_rich_output(
    prepared: List[Dict],
    scores_dict: Dict[str, Any],
    samples_map: Dict[str, Dict],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a rich result dict with per-sample details and grouped metrics.

    config should contain at least: dataset, method, reranker_model, template.
    Optionally: grid, preset, window_size, step_size, edge_mode.
    """
    details: List[Dict] = []

    for entry in prepared:
        sid = entry["sample_id"]
        if sid not in scores_dict or sid not in samples_map:
            continue
        sample = samples_map[sid]
        gt_bbox = sample.get("bbox")
        if not gt_bbox:
            continue
        sc = scores_dict[sid]["scores"]
        subs = entry["sub_images"]
        n = len(subs)
        if not sc or n == 0:
            continue
        if len(sc) != n:
            print(f"Warning: {sid}: {len(sc)} scores for {n} crops; skipping sample")
            continue

        order = sorted(range(n), key=lambda i: sc[i], reverse=True)
        cover_set = {i for i, s in enumerate(subs) if covers(gt_bbox, s["bbox"])}
        m = len(cover_set)

        top1_idx = order[0]
        sorted_sc = sorted(sc, reverse=True)
        max_score = sorted_sc[0]
        avg_score = sum(sc) / n
        score_gap = sorted_sc[0] - sorted_sc[1] if n > 1 else 0.0

        # Per-k coverage booleans
        hit_so_far = False
        first_covered_k: Optional[int] = None
        topk_bools: Dict[int, Optional[bool]] = {}
        for rank, idx in enumerate(order, 1):
            if idx in cover_set:
                hit_so_far = True
                if first_covered_k is None:
                    first_covered_k = rank
            topk_bools[rank] = hit_so_far

        detail: Dict[str, Any] = {
            "id": sid,
            "img_path": sample.get("img_path", ""),
            "ui_type": sample.get("ui_type", ""),
            "instruction": sample.get("instruction", ""),
            "bbox": gt_bbox,
            "img_size": sample.get("img_size"),
            "n_crops": n,
            "n_covering": m,
            "oracle": m > 0,
            "first_covered_k": first_covered_k,
            "reranker_top1_idx": top1_idx,
            "reranker_top1_bbox": subs[top1_idx]["bbox"],
            "reranker_top1_path": subs[top1_idx].get("path", ""),
            "reranker_max_score": max_score,
            "reranker_avg_score": avg_score,
            "reranker_score_gap": score_gap,
        }

        # Dataset-specific metadata fields
        for fld in (
            "platform",
            "application",
            "group",
            "subtask",
            "instruction_style",
            "lang",
            "gt_type",
        ):
            if fld in sample:
                detail[fld] = sample[fld]

        # Top-k coverage booleans (up to min(10, n))
        for k in [1, 2, 3, 5, 10]:
            detail[f"top{k}_covered"] = topk_bools.get(k) if k <= n else None

        # Raw scores & bboxes (kept for downstream VLM reuse)
        detail["reranker_all_scores"] = list(sc)
        detail["all_bboxes"] = [s["bbox"] for s in subs]

        details.append(detail)

    # ── Aggregate metrics ─────────────────────────────────────────────────
    metrics: Dict[str, Any] = {"overall": _agg_metrics(details)}

    for group_key, field in [
        ("by_ui_type", "ui_type"),
        ("by_platform", "platform"),
        ("by_application", "application"),
        ("by_group", "group"),
        ("by_subtask", "subtask"),
    ]:
        values = {d[field] for d in details if d.get(field)}
        if values:
            metrics[group_key] = {
                v: _agg_metrics([d for d in details if d.get(field) == v])
                for v in sorted(values)
            }

    return {"config": config, "metrics": metrics, "details": details}


def _print_rich_summary(rich: Dict[str, Any]) -> None:
    """Print a concise summary of the rich output."""
    ov = rich["metrics"]["overall"]
    if ov is None:
        print("No evaluable samples; coverage metrics are unavailable.")
        return
    cfg = rich["config"]
    tag = f"{cfg.get('dataset', '')}  {cfg.get('method', '')}_{cfg.get('grid') or cfg.get('preset', '')}"
    print(
        f"\nSamples={ov['n_total']}  Oracle={ov['oracle_rate'] * 100:.1f}%"
        f"  MeanCrops={ov['mean_crops']:.1f}  [{tag}]"
    )
    print(f"  {'k':<5} {'Hit%':<12} {'Rand%':<12} {'Gain(pp)':<10}")
    print("  " + "-" * 42)
    for k in [1, 2, 3, 5]:
        v = ov[f"top{k}"]
        hr = v["hit_rate"]
        tr = v["theory_rate"]
        hr_s = f"{hr * 100:.2f}%" if hr is not None else "N/A"
        tr_s = f"{tr * 100:.2f}%" if tr is not None else "N/A"
        gain = f"{(hr - tr) * 100:+.2f}" if hr is not None and tr is not None else "N/A"
        print(f"  @{k:<4} {hr_s:<12} {tr_s:<12} {gain}")

    # Platform / app / ui_type breakdowns
    for gkey, label in [
        ("by_platform", "Platform"),
        ("by_application", "Application"),
        ("by_subtask", "Subtask"),
        ("by_ui_type", "UI type"),
    ]:
        grp = rich["metrics"].get(gkey)
        if not grp:
            continue
        print(f"\n  {label} (HR@1):")
        for name, m in sorted(grp.items()):
            if m is None:
                continue
            t1 = m.get("top1", {})
            hr1 = t1.get("hit_rate")
            print(
                f"    {name:<30} HR@1={hr1 * 100:.2f}%  (n={m['n_total']})"
                if hr1 is not None
                else f"    {name:<30} n={m['n_total']}"
            )
