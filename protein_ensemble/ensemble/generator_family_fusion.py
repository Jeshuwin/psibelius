from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, unique_join, write_csv
from protein_ensemble.ensemble.basin_occupancy import (
    BASINS,
    js_divergence,
    load_model as load_raw_occupancy_model,
    normalized_probabilities,
    rank_map,
)
from protein_ensemble.ensemble.generator_family_training import (
    DEFAULT_OUT_DIR as DEFAULT_FAMILY_TRAINING_DIR,
    FamilyOccupancyModel,
)


DEFAULT_OUT_DIR = Path("data/peg_generator_family_fusion")
DEFAULT_FAMILY_MODEL = DEFAULT_FAMILY_TRAINING_DIR / "generator_family_occupancy_model.json"
DEFAULT_FAMILY_EXAMPLES = DEFAULT_FAMILY_TRAINING_DIR / "generator_family_training_examples.csv"
DEFAULT_RAW_OCCUPANCY_MODEL = Path("data/peg_training_pipeline/models/curriculum_basin_occupancy_model.json")
GRID_TEMPERATURES = (0.8, 1.0, 1.3, 1.7, 2.2, 3.0)
GRID_FAMILY_WEIGHTS = (0.0, 0.05, 0.10, 0.18, 0.25, 0.35, 0.50)
GRID_UNIFORM_SHRINKAGE = (0.0, 0.02, 0.05, 0.10)


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_family_model(path: Path = DEFAULT_FAMILY_MODEL) -> FamilyOccupancyModel:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return FamilyOccupancyModel(
        feature_names=list(payload["feature_names"]),
        weights=[float(value) for value in payload["weights"]],
        means=[float(value) for value in payload["means"]],
        scales=[float(value) for value in payload["scales"]],
        residual_std=float(payload.get("residual_std", 0.1)),
        training_rows=int(payload.get("training_rows", 0)),
        training_groups=int(payload.get("training_groups", 0)),
        ridge_lambda=float(payload.get("ridge_lambda", 0.0)),
        temperature=float(payload.get("temperature", 0.25)),
        family_ids=list(payload.get("family_ids", [])),
        subfamily_ids=list(payload.get("subfamily_ids", [])),
    )


def model_distribution(rows: list[dict[str, object]], model, feature_names: list[str], temperature: float) -> dict[str, float]:
    scores = {
        str(row.get("basin_id", "")): model.predict_score([row_float(row.get(name)) for name in feature_names])
        for row in rows
    }
    return normalized_probabilities(scores, temperature)


def target_distribution(rows: list[dict[str, object]]) -> dict[str, float]:
    values = {str(row.get("basin_id", "")): max(0.0, row_float(row.get("target_occupancy"))) for row in rows}
    total = sum(values.values())
    if total <= 0:
        return {basin: 1.0 / len(BASINS) for basin in BASINS}
    return {basin: values.get(basin, 0.0) / total for basin in BASINS}


def top_basin(probs: dict[str, float]) -> str:
    return max(probs.items(), key=lambda item: item[1])[0]


def classify_context_group(rows: list[dict[str, object]]) -> str:
    row = rows[0] if rows else {}
    text = " ".join(
        str(row.get(key, ""))
        for key in (
            "protein",
            "chunk_id",
            "group_key",
            "context_preset",
            "context_imprint",
            "benchmark_bucket",
            "switchability_classification",
            "switchability_label",
            "training_explanation_features",
        )
    ).lower()
    if any(token in text for token in ("xcl1", "rfah", "2n0a", "5k5g", "2oug", "fold_switch", "switch")):
        return "fold_switcher_or_switching"
    if "antibody" in text or "antigen" in text or "1hzh" in text or "1igt" in text:
        return "antibody"
    if any(token in text for token in ("apo", "holo", "102l", "104l", "ligand_context")):
        return "apo_holo_or_ligand"
    if any(token in text for token in ("thermophile", "halophile", "acidophile", "deep_sea", "lysosomal", "endosomal")):
        return "extreme_or_compartment"
    if "stable_or_control" in text or "monomorphic" in text:
        return "monomorphic_or_control"
    if "hard" in text or boolish(row.get("heldout_benchmark_flag")):
        return "hard_benchmark"
    return "general"


def context_id_for_group(rows: list[dict[str, object]]) -> str:
    row = rows[0] if rows else {}
    return str(row.get("context_preset") or row.get("context_imprint") or row.get("context") or "unknown")


def group_examples(rows: list[dict[str, object]], *, heldout: bool | None = None) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if heldout is not None and boolish(row.get("heldout_benchmark_flag")) != heldout:
            continue
        grouped[str(row.get("group_key", ""))].append(row)
    examples: list[dict[str, object]] = []
    for group_key, group in grouped.items():
        if len(group) < 2:
            continue
        examples.append(
            {
                "group_key": group_key,
                "rows": group,
                "target": target_distribution(group),
                "context_category": classify_context_group(group),
                "context_id": context_id_for_group(group),
                "protein": group[0].get("protein", ""),
                "chunk_id": group[0].get("chunk_id", ""),
            }
        )
    return examples


def sharpen_or_soften(probs: dict[str, float], temperature: float, shrinkage: float) -> dict[str, float]:
    values = np.asarray([max(1e-12, probs.get(basin, 0.0)) for basin in BASINS], dtype=np.float64)
    values = np.power(values, 1.0 / max(temperature, 1e-6))
    values = values / max(values.sum(), 1e-12)
    uniform = np.ones_like(values) / len(values)
    values = (1.0 - shrinkage) * values + shrinkage * uniform
    values = values / max(values.sum(), 1e-12)
    return {basin: float(value) for basin, value in zip(BASINS, values)}


def fuse_distributions(raw: dict[str, float], family: dict[str, float], *, family_weight: float, temperature: float, shrinkage: float) -> tuple[dict[str, float], dict[str, float]]:
    calibrated_family = sharpen_or_soften(family, temperature, shrinkage)
    fused = {
        basin: (1.0 - family_weight) * raw.get(basin, 0.0) + family_weight * calibrated_family.get(basin, 0.0)
        for basin in BASINS
    }
    total = sum(fused.values())
    if total <= 0:
        fused = {basin: 1.0 / len(BASINS) for basin in BASINS}
    else:
        fused = {basin: value / total for basin, value in fused.items()}
    return fused, calibrated_family


def distribution_metrics(target: dict[str, float], predicted: dict[str, float]) -> dict[str, float]:
    for basin in BASINS:
        target.setdefault(basin, 0.0)
        predicted.setdefault(basin, 0.0)
    target_top = top_basin(target)
    predicted_top = top_basin(predicted)
    predicted_ranked = [basin for basin, _ in sorted(predicted.items(), key=lambda item: item[1], reverse=True)]
    target_rank = rank_map(target)
    predicted_rank = rank_map(predicted)
    return {
        "js_divergence": js_divergence(target, predicted),
        "brier_score": sum((predicted[basin] - target[basin]) ** 2 for basin in BASINS) / len(BASINS),
        "top_basin_hit": float(target_top == predicted_top),
        "top2_hit": float(target_top in predicted_ranked[:2]),
        "top3_hit": float(target_top in predicted_ranked[:3]),
        "rank_displacement": sum(abs(target_rank[basin] - predicted_rank[basin]) for basin in BASINS) / len(BASINS),
        "basin_swap": float(target_top != predicted_top),
    }


def summarize_metric_dicts(metric_rows: list[dict[str, float]]) -> dict[str, float]:
    if not metric_rows:
        return {
            "eval_group_count": 0,
            "top_basin_agreement": 0.0,
            "top2_basin_agreement": 0.0,
            "top3_basin_agreement": 0.0,
            "basin_swap_rate": 0.0,
            "mean_rank_displacement": 0.0,
            "mean_js_divergence": 0.0,
            "mean_brier_score": 0.0,
        }
    return {
        "eval_group_count": len(metric_rows),
        "top_basin_agreement": float(np.mean([row["top_basin_hit"] for row in metric_rows])),
        "top2_basin_agreement": float(np.mean([row["top2_hit"] for row in metric_rows])),
        "top3_basin_agreement": float(np.mean([row["top3_hit"] for row in metric_rows])),
        "basin_swap_rate": float(np.mean([row["basin_swap"] for row in metric_rows])),
        "mean_rank_displacement": float(np.mean([row["rank_displacement"] for row in metric_rows])),
        "mean_js_divergence": float(np.mean([row["js_divergence"] for row in metric_rows])),
        "mean_brier_score": float(np.mean([row["brier_score"] for row in metric_rows])),
    }


def attach_base_predictions(examples: list[dict[str, object]], raw_model, family_model: FamilyOccupancyModel) -> None:
    for example in examples:
        rows: list[dict[str, object]] = example["rows"]  # type: ignore[assignment]
        example["raw_probs"] = model_distribution(rows, raw_model, raw_model.feature_names, raw_model.temperature)
        example["family_probs"] = model_distribution(rows, family_model, family_model.feature_names, family_model.temperature)


def evaluate_method(examples: list[dict[str, object]], method: str, params_by_category: dict[str, dict[str, float]] | None = None) -> tuple[dict[str, float], list[dict[str, object]]]:
    metric_rows: list[dict[str, float]] = []
    detail_rows: list[dict[str, object]] = []
    params_by_category = params_by_category or {}
    for example in examples:
        target: dict[str, float] = dict(example["target"])  # type: ignore[arg-type]
        raw: dict[str, float] = dict(example["raw_probs"])  # type: ignore[arg-type]
        family: dict[str, float] = dict(example["family_probs"])  # type: ignore[arg-type]
        category = str(example["context_category"])
        if method == "raw":
            predicted = raw
            calibrated_family = family
            adjustment = "raw occupancy model"
        elif method == "family":
            predicted = family
            calibrated_family = family
            adjustment = "uncalibrated generator-family model"
        else:
            params = params_by_category.get(category, params_by_category.get("global", {}))
            predicted, calibrated_family = fuse_distributions(
                raw,
                family,
                family_weight=row_float(params.get("family_weight")),
                temperature=row_float(params.get("temperature"), default=1.0),
                shrinkage=row_float(params.get("uniform_shrinkage")),
            )
            adjustment = (
                f"family_weight={row_float(params.get('family_weight')):.2f}; "
                f"temperature={row_float(params.get('temperature'), default=1.0):.2f}; "
                f"shrinkage={row_float(params.get('uniform_shrinkage')):.2f}"
            )
        metrics = distribution_metrics(target, predicted)
        metric_rows.append(metrics)
        detail = {
            "group_key": example["group_key"],
            "protein": example.get("protein", ""),
            "chunk_id": example.get("chunk_id", ""),
            "context_id": example.get("context_id", ""),
            "context_category": category,
            "method": method,
            "target_top_basin": top_basin(target),
            "predicted_top_basin": top_basin(predicted),
            "top_basin_hit": bool(metrics["top_basin_hit"]),
            "js_divergence": metrics["js_divergence"],
            "brier_score": metrics["brier_score"],
            "rank_displacement": metrics["rank_displacement"],
            "calibration_adjustment": adjustment,
        }
        for basin in BASINS:
            detail[f"target_{basin}"] = target[basin]
            detail[f"raw_{basin}"] = raw[basin]
            detail[f"family_prior_{basin}"] = family[basin]
            detail[f"calibrated_family_{basin}"] = calibrated_family[basin]
            detail[f"final_{basin}"] = predicted[basin]
        detail_rows.append(detail)
    return summarize_metric_dicts(metric_rows), detail_rows


def objective(metrics: dict[str, float], raw_metrics: dict[str, float]) -> float:
    top_gain = metrics["top_basin_agreement"] - raw_metrics["top_basin_agreement"]
    top2_gain = metrics["top2_basin_agreement"] - raw_metrics["top2_basin_agreement"]
    csi_like = raw_metrics["mean_rank_displacement"] - metrics["mean_rank_displacement"]
    brier_penalty = max(0.0, metrics["mean_brier_score"] - raw_metrics["mean_brier_score"])
    js_penalty = max(0.0, metrics["mean_js_divergence"] - raw_metrics["mean_js_divergence"])
    return 1.8 * top_gain + 0.4 * top2_gain + 0.5 * csi_like - 18.0 * brier_penalty - 3.0 * js_penalty


def fit_params_for_examples(examples: list[dict[str, object]], *, category: str) -> dict[str, float]:
    raw_metrics, _ = evaluate_method(examples, "raw")
    best = {
        "category": category,
        "family_weight": 0.0,
        "temperature": 1.0,
        "uniform_shrinkage": 0.0,
        "train_group_count": len(examples),
        "train_objective": 0.0,
        "calibration_guard_passed": True,
    }
    best_score = 0.0
    for weight in GRID_FAMILY_WEIGHTS:
        for temperature in GRID_TEMPERATURES:
            for shrinkage in GRID_UNIFORM_SHRINKAGE:
                params = {"global": {"family_weight": weight, "temperature": temperature, "uniform_shrinkage": shrinkage}}
                metrics, _ = evaluate_method(examples, "fusion", params)
                calibration_ok = (
                    metrics["mean_brier_score"] <= raw_metrics["mean_brier_score"] + 0.00075
                    and metrics["mean_js_divergence"] <= raw_metrics["mean_js_divergence"] + 0.003
                )
                score = objective(metrics, raw_metrics)
                if calibration_ok and score > best_score:
                    best_score = score
                    best = {
                        "category": category,
                        "family_weight": weight,
                        "temperature": temperature,
                        "uniform_shrinkage": shrinkage,
                        "train_group_count": len(examples),
                        "train_objective": score,
                        "calibration_guard_passed": True,
                        "train_top_basin_agreement": metrics["top_basin_agreement"],
                        "train_mean_js_divergence": metrics["mean_js_divergence"],
                        "train_mean_brier_score": metrics["mean_brier_score"],
                    }
    return best


def fit_calibration_params(train_examples: list[dict[str, object]], *, min_category_groups: int = 30) -> dict[str, dict[str, float]]:
    params: dict[str, dict[str, float]] = {"global": fit_params_for_examples(train_examples, category="global")}
    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for example in train_examples:
        by_category[str(example["context_category"])].append(example)
    for category, examples in sorted(by_category.items()):
        if len(examples) < min_category_groups:
            params[category] = {**params["global"], "category": category, "fallback_to_global": True}
            continue
        candidate = fit_params_for_examples(examples, category=category)
        if row_float(candidate.get("family_weight")) <= 0:
            params[category] = {**params["global"], "category": category, "fallback_to_global": True}
        else:
            params[category] = candidate
    return params


def diagnostics_by_dimension(examples: list[dict[str, object]], detail_rows_by_method: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for method, detail_rows in detail_rows_by_method.items():
        for dimension in ("context_id", "context_category"):
            grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
            for row in detail_rows:
                grouped[str(row.get(dimension, ""))].append(row)
            for value, values in sorted(grouped.items()):
                rows.append(
                    {
                        "method": method,
                        "dimension": dimension,
                        "value": value,
                        "group_count": len(values),
                        "mean_js_divergence": float(np.mean([row_float(row.get("js_divergence")) for row in values])),
                        "mean_brier_score": float(np.mean([row_float(row.get("brier_score")) for row in values])),
                        "top_basin_agreement": float(np.mean([1.0 if boolish(row.get("top_basin_hit")) else 0.0 for row in values])),
                    }
                )
        rank_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in detail_rows:
            target_probs = {basin: row_float(row.get(f"target_{basin}")) for basin in BASINS}
            target_rank = rank_map(target_probs)
            target_top = str(row.get("target_top_basin", ""))
            rank_groups[str(target_rank.get(target_top, 0))].append(row)
        for rank, values in sorted(rank_groups.items()):
            rows.append(
                {
                    "method": method,
                    "dimension": "target_basin_rank",
                    "value": rank,
                    "group_count": len(values),
                    "mean_js_divergence": float(np.mean([row_float(row.get("js_divergence")) for row in values])),
                    "mean_brier_score": float(np.mean([row_float(row.get("brier_score")) for row in values])),
                    "top_basin_agreement": float(np.mean([1.0 if boolish(row.get("top_basin_hit")) else 0.0 for row in values])),
                }
            )
    return rows


def context_sensitivity_metrics(detail_rows: list[dict[str, object]]) -> dict[str, float]:
    by_case: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in detail_rows:
        key = str(row.get("chunk_id") or row.get("protein") or row.get("group_key", "")).split("|")[0]
        by_case[key].append(row)
    errors: list[float] = []
    swap_hits = 0
    swap_total = 0
    for rows in by_case.values():
        if len(rows) < 2:
            continue
        ordered = sorted(rows, key=lambda row: str(row.get("context_id", "")))
        reference = ordered[0]
        for row in ordered[1:]:
            target_shift = 0.5 * sum(abs(row_float(row.get(f"target_{basin}")) - row_float(reference.get(f"target_{basin}"))) for basin in BASINS)
            predicted_shift = 0.5 * sum(abs(row_float(row.get(f"final_{basin}")) - row_float(reference.get(f"final_{basin}"))) for basin in BASINS)
            errors.append(abs(predicted_shift - target_shift))
            target_swap = row.get("target_top_basin") != reference.get("target_top_basin")
            predicted_swap = row.get("predicted_top_basin") != reference.get("predicted_top_basin")
            swap_hits += int(target_swap == predicted_swap)
            swap_total += 1
    return {
        "context_sensitivity_pairs": float(swap_total),
        "mean_csi_absolute_error": float(np.mean(errors)) if errors else 0.0,
        "basin_swap_prediction_agreement": swap_hits / max(1, swap_total),
    }


def compare_methods(raw: dict[str, float], family: dict[str, float], fusion: dict[str, float]) -> list[dict[str, object]]:
    metrics = [
        ("top_basin_agreement", "higher"),
        ("top2_basin_agreement", "higher"),
        ("top3_basin_agreement", "higher"),
        ("mean_js_divergence", "lower"),
        ("mean_brier_score", "lower"),
        ("basin_swap_rate", "lower"),
        ("mean_rank_displacement", "lower"),
        ("mean_csi_absolute_error", "lower"),
        ("basin_swap_prediction_agreement", "higher"),
    ]
    rows: list[dict[str, object]] = []
    for metric, direction in metrics:
        raw_value = row_float(raw.get(metric))
        family_value = row_float(family.get(metric))
        fusion_value = row_float(fusion.get(metric))
        improves_raw = fusion_value > raw_value if direction == "higher" else fusion_value < raw_value
        improves_family = fusion_value > family_value if direction == "higher" else fusion_value < family_value
        rows.append(
            {
                "metric": metric,
                "preferred_direction": direction,
                "raw_occupancy_model": raw_value,
                "generator_family_model": family_value,
                "calibrated_fusion_model": fusion_value,
                "fusion_minus_raw": fusion_value - raw_value,
                "fusion_minus_family": fusion_value - family_value,
                "fusion_improves_raw": improves_raw,
                "fusion_improves_family": improves_family,
            }
        )
    return rows


def safe_frontdoor_policy(metrics: dict[str, float], raw_metrics: dict[str, float]) -> dict[str, object]:
    calibration_good = (
        metrics["mean_brier_score"] <= raw_metrics["mean_brier_score"] + 0.0005
        and metrics["mean_js_divergence"] <= raw_metrics["mean_js_divergence"] + 0.002
    )
    ranking_good = metrics["top_basin_agreement"] >= raw_metrics["top_basin_agreement"]
    if calibration_good and ranking_good:
        default_action = "eligible_for_optional_family_aware_fusion_not_default"
    else:
        default_action = "keep_current_occupancy_default"
    return {
        "default_action": default_action,
        "frontdoor_default_update": "not_applied",
        "use_family_fusion_when": "calibration guard passes for context category and benchmark class",
        "fallback_to_raw_when": "category calibration is missing, JS/Brier guard fails, or context is novel",
        "novel_context_policy": "widen top-k candidate basins and keep raw occupancy probabilities as anchor",
        "hard_benchmark_policy": "prefer conservative raw-weighted fusion unless calibration improves on held-out class",
        "calibration_good": calibration_good,
        "ranking_good": ranking_good,
    }


def build_report(
    *,
    raw_metrics: dict[str, float],
    family_metrics: dict[str, float],
    fusion_metrics: dict[str, float],
    comparison_rows: list[dict[str, object]],
    params: dict[str, dict[str, float]],
    policy: dict[str, object],
) -> str:
    overconfident = [
        category
        for category, row in params.items()
        if row_float(row.get("temperature"), default=1.0) > 1.0 or row_float(row.get("uniform_shrinkage")) > 0
    ]
    lines = [
        "# Generator-Family Fusion Calibration Report",
        "",
        "## Summary",
        "",
        f"- Front-door policy: `{policy['default_action']}`",
        f"- Raw top-basin agreement: `{raw_metrics['top_basin_agreement']:.3f}`",
        f"- Family top-basin agreement: `{family_metrics['top_basin_agreement']:.3f}`",
        f"- Fusion top-basin agreement: `{fusion_metrics['top_basin_agreement']:.3f}`",
        f"- Raw JS/Brier: `{raw_metrics['mean_js_divergence']:.4f}` / `{raw_metrics['mean_brier_score']:.4f}`",
        f"- Family JS/Brier: `{family_metrics['mean_js_divergence']:.4f}` / `{family_metrics['mean_brier_score']:.4f}`",
        f"- Fusion JS/Brier: `{fusion_metrics['mean_js_divergence']:.4f}` / `{fusion_metrics['mean_brier_score']:.4f}`",
        "",
        "## Method Comparison",
        "",
        "| Metric | Raw | Family | Fusion | Fusion Improves Raw |",
        "|---|---:|---:|---:|---|",
    ]
    for row in comparison_rows:
        lines.append(
            f"| {row['metric']} | {row['raw_occupancy_model']:.4f} | {row['generator_family_model']:.4f} | {row['calibrated_fusion_model']:.4f} | {row['fusion_improves_raw']} |"
        )
    lines.extend(["", "## Calibration Diagnostics", ""])
    if overconfident:
        lines.append("- Overconfident/softened categories: " + unique_join(overconfident))
    else:
        lines.append("- No context category required family-prior softening beyond the global policy.")
    lines.extend(
        [
            "- Contexts where family ranking helps but calibration hurts are retained as interpretability priors, not defaults.",
            "- The fusion layer is conservative: it falls back to raw occupancy when calibration guards fail.",
            "",
            "## Decision Rule",
            "",
            f"- `{policy['use_family_fusion_when']}`",
            f"- `{policy['fallback_to_raw_when']}`",
            f"- Novel context: `{policy['novel_context_policy']}`",
            f"- Hard benchmark: `{policy['hard_benchmark_policy']}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_generator_family_fusion(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    family_examples_path: Path = DEFAULT_FAMILY_EXAMPLES,
    raw_model_path: Path = DEFAULT_RAW_OCCUPANCY_MODEL,
    family_model_path: Path = DEFAULT_FAMILY_MODEL,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(family_examples_path)
    raw_model = load_raw_occupancy_model(raw_model_path)
    family_model = load_family_model(family_model_path)
    train_examples = group_examples(rows, heldout=False)
    heldout_examples = group_examples(rows, heldout=True)
    attach_base_predictions(train_examples, raw_model, family_model)
    attach_base_predictions(heldout_examples, raw_model, family_model)
    params = fit_calibration_params(train_examples)
    raw_metrics, raw_details = evaluate_method(heldout_examples, "raw")
    family_metrics, family_details = evaluate_method(heldout_examples, "family")
    fusion_metrics, fusion_details = evaluate_method(heldout_examples, "fusion", params)
    raw_metrics.update(context_sensitivity_metrics(raw_details))
    family_metrics.update(context_sensitivity_metrics(family_details))
    fusion_metrics.update(context_sensitivity_metrics(fusion_details))
    diagnostics = diagnostics_by_dimension(
        heldout_examples,
        {"raw": raw_details, "family": family_details, "fusion": fusion_details},
    )
    comparison = compare_methods(raw_metrics, family_metrics, fusion_metrics)
    policy = safe_frontdoor_policy(fusion_metrics, raw_metrics)
    model_payload = {
        "model_type": "generator_family_calibrated_fusion_v1",
        "raw_model_path": str(raw_model_path),
        "family_model_path": str(family_model_path),
        "category_parameters": params,
        "decision_policy": policy,
        "basins": list(BASINS),
    }
    write_csv(out_dir / "calibration_diagnostics.csv", diagnostics)
    write_csv(out_dir / "context_specific_calibration.csv", list(params.values()))
    write_csv(out_dir / "calibrated_fusion_benchmark.csv", fusion_details)
    write_csv(out_dir / "raw_family_fusion_comparison.csv", comparison)
    write_csv(out_dir / "family_fusion_interpretability.csv", fusion_details)
    (out_dir / "calibrated_generator_family_fusion_model.json").write_text(json.dumps(model_payload, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "fusion_decision_policy.json").write_text(json.dumps(policy, indent=2, sort_keys=True), encoding="utf-8")
    report = build_report(
        raw_metrics=raw_metrics,
        family_metrics=family_metrics,
        fusion_metrics=fusion_metrics,
        comparison_rows=comparison,
        params=params,
        policy=policy,
    )
    (out_dir / "calibration_diagnostics_report.md").write_text(report, encoding="utf-8")
    metadata = {
        "training_group_count": len(train_examples),
        "heldout_group_count": len(heldout_examples),
        "raw_metrics": raw_metrics,
        "family_metrics": family_metrics,
        "fusion_metrics": fusion_metrics,
        "frontdoor_policy": policy["default_action"],
        "fusion_model_path": str(out_dir / "calibrated_generator_family_fusion_model.json"),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate and fuse PEG generator-family and occupancy models.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--family-examples", type=Path, default=DEFAULT_FAMILY_EXAMPLES)
    parser.add_argument("--raw-model", type=Path, default=DEFAULT_RAW_OCCUPANCY_MODEL)
    parser.add_argument("--family-model", type=Path, default=DEFAULT_FAMILY_MODEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = run_generator_family_fusion(
        out_dir=args.out_dir,
        family_examples_path=args.family_examples,
        raw_model_path=args.raw_model,
        family_model_path=args.family_model,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
