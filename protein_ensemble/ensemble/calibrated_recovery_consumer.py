from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS
from protein_ensemble.ensemble.generator_family_shift_fusion import distribution_metrics, entropy, l1_shift, normalize, top_basin


DEFAULT_OUT_DIR = Path("data/peg_calibrated_recovery_consumer")
DEFAULT_HANDOFF = Path("data/peg_recovery_fusion_handoff/recovery_fusion_handoff.csv")
DEFAULT_SHIFT_FUSION_OUTPUTS = Path("data/peg_generator_family_shift_fusion/generator_family_shift_fusion_outputs.csv")
DEFAULT_ROUTING_DECISIONS = Path("data/peg_fusion_routing/fusion_routing_decisions.csv")

RECOVERY_WEIGHT_GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10)
ROUTING_WEIGHT_GRID = (0.0, 0.05, 0.10, 0.20, 0.30)
CALIBRATION_BRIER_TOLERANCE = 0.00025
CALIBRATION_JS_TOLERANCE = 0.0010

FIXED_MODE_PREFIXES = {
    "raw_calibrated_occupancy": "raw",
    "generator_family_fusion": "current_fusion",
    "shift_prior_fusion": "shift_prior_fusion",
    "full_fusion": "full_fusion",
}


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def distribution_from_row(row: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS})


def handoff_distribution(row: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS})


def routed_distribution(row: dict[str, object], fallback: dict[str, float]) -> dict[str, float]:
    if not row:
        return dict(fallback)
    values = {basin: row_float(row.get(f"final_{basin}")) for basin in BASINS}
    if sum(max(0.0, value) for value in values.values()) <= 0:
        return dict(fallback)
    return normalize(values)


def final_rank_order(probs: dict[str, float]) -> str:
    return ">".join(basin for basin, _ in sorted(probs.items(), key=lambda item: item[1], reverse=True))


def top_gap(probs: dict[str, float]) -> float:
    values = sorted(probs.values(), reverse=True)
    if len(values) < 2:
        return 0.0
    return values[0] - values[1]


def blend_three(
    base: dict[str, float],
    recovery_support: dict[str, float],
    routed: dict[str, float],
    *,
    recovery_weight: float,
    routing_weight: float,
) -> dict[str, float]:
    recovery_weight = min(1.0, max(0.0, recovery_weight))
    routing_weight = min(1.0 - recovery_weight, max(0.0, routing_weight))
    base_weight = max(0.0, 1.0 - recovery_weight - routing_weight)
    return normalize(
        {
            basin: base_weight * base.get(basin, 0.0)
            + recovery_weight * recovery_support.get(basin, 0.0)
            + routing_weight * routed.get(basin, 0.0)
            for basin in BASINS
        }
    )


def load_by_key(path: Path) -> dict[str, dict[str, str]]:
    return {row.get("group_key", ""): row for row in read_csv(path)}


def split_name(group_key: str) -> str:
    return "heldout" if stable_hash(group_key) % 5 == 0 else "train"


def build_training_examples(
    *,
    handoff_rows: list[dict[str, str]],
    shift_rows_by_key: dict[str, dict[str, str]],
    routing_rows_by_key: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    for handoff in handoff_rows:
        key = handoff.get("group_key", "")
        shift = shift_rows_by_key.get(key, {})
        if not shift:
            continue
        full = distribution_from_row(shift, "full_fusion")
        routed = routed_distribution(routing_rows_by_key.get(key, {}), full)
        recovery_support = handoff_distribution(handoff, "candidate_support")
        target = distribution_from_row(shift, "target")
        raw = distribution_from_row(shift, "raw")
        example = {
            "group_key": key,
            "split": split_name(key),
            "protein": shift.get("protein", ""),
            "chunk_id": shift.get("chunk_id", ""),
            "context_id": shift.get("context_id", ""),
            "context_category": shift.get("context_category", ""),
            "recovery_action": handoff.get("recovery_action", ""),
            "recovery_policy_reason": handoff.get("recovery_policy_reason", ""),
            "transition_confidence": row_float(handoff.get("transition_confidence")),
            "target_transition_rank": row_float(handoff.get("target_transition_rank"), default=999.0),
            "transition_top1_hit": boolish(handoff.get("transition_top1_hit")),
            "transition_top5_hit": boolish(handoff.get("transition_top5_hit")),
            "transition_miss": boolish(handoff.get("transition_miss")),
            "candidate_set_widened": boolish(handoff.get("candidate_set_widened")),
            "same_sequence_misread": bool(str(handoff.get("misread_cause", "")).strip()),
            "unseen_context_family_holdout": boolish(handoff.get("unseen_context_family_holdout")),
            "unseen_sequence_family_holdout": boolish(handoff.get("unseen_sequence_family_holdout")),
            "original_candidate_set": handoff.get("original_candidate_set", ""),
            "recovered_candidate_set": handoff.get("recovered_candidate_set", ""),
            "context_shift_prior": row_float(shift.get("context_shift_prior")),
            "shift_confidence": row_float(shift.get("shift_confidence")),
            "shift_uncertainty": row_float(shift.get("shift_uncertainty"), default=1.0),
            "recommended_fusion_action": shift.get("recommended_fusion_action", ""),
            "top_context_driver": shift.get("top_context_driver", ""),
            "active_family": shift.get("active_family", ""),
            "promoted_family": shift.get("promoted_family", ""),
            "suppressed_family": shift.get("suppressed_family", ""),
            "target_top_basin": top_basin(target),
            "full_top_basin": top_basin(full),
            "routed_top_basin": top_basin(routed),
            "recovery_support_top_basin": top_basin(recovery_support),
            "support_full_l1": l1_shift(recovery_support, full),
            "routed_full_l1": l1_shift(routed, full),
            "support_top_gap": top_gap(recovery_support),
            "full_top_gap": top_gap(full),
            "raw_entropy": entropy(raw),
            "full_entropy": entropy(full),
            "support_entropy": entropy(recovery_support),
        }
        for basin in BASINS:
            example[f"target_{basin}"] = target[basin]
            example[f"raw_{basin}"] = raw[basin]
            example[f"family_fusion_{basin}"] = distribution_from_row(shift, "current_fusion")[basin]
            example[f"shift_prior_fusion_{basin}"] = distribution_from_row(shift, "shift_prior_fusion")[basin]
            example[f"full_fusion_{basin}"] = full[basin]
            example[f"routed_fusion_{basin}"] = routed[basin]
            example[f"recovery_guided_handoff_{basin}"] = handoff_distribution(handoff, "final")[basin]
            example[f"recovery_support_{basin}"] = recovery_support[basin]
        examples.append(example)
    return examples


def example_distribution(example: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(example.get(f"{prefix}_{basin}")) for basin in BASINS})


def consumer_distribution(example: dict[str, object], params_by_action: dict[str, dict[str, float]]) -> dict[str, float]:
    action = str(example.get("recovery_action", ""))
    params = params_by_action.get(action, params_by_action.get("default", {"recovery_weight": 0.0, "routing_weight": 0.0}))
    base = example_distribution(example, "full_fusion")
    routed = example_distribution(example, "routed_fusion")
    support = example_distribution(example, "recovery_support")
    return blend_three(
        base,
        support,
        routed,
        recovery_weight=row_float(params.get("recovery_weight")),
        routing_weight=row_float(params.get("routing_weight")),
    )


def mode_distribution(example: dict[str, object], mode: str, params_by_action: dict[str, dict[str, float]] | None = None) -> dict[str, float]:
    if mode == "raw_calibrated_occupancy":
        return example_distribution(example, "raw")
    if mode == "generator_family_fusion":
        return example_distribution(example, "family_fusion")
    if mode in {"shift_prior_fusion", "full_fusion", "routed_fusion", "recovery_guided_handoff"}:
        return example_distribution(example, mode)
    if mode == "calibrated_consumer":
        return consumer_distribution(example, params_by_action or {})
    raise ValueError(f"Unknown mode: {mode}")


def summarize_metrics(metric_rows: list[dict[str, float]]) -> dict[str, float]:
    if not metric_rows:
        return {
            "eval_group_count": 0,
            "top_basin_agreement": 0.0,
            "top2_basin_agreement": 0.0,
            "top3_basin_agreement": 0.0,
            "mean_js_divergence": 0.0,
            "mean_brier_score": 0.0,
            "basin_swap_rate": 0.0,
            "mean_rank_displacement": 0.0,
        }
    return {
        "eval_group_count": len(metric_rows),
        "top_basin_agreement": float(np.mean([row["top_basin_hit"] for row in metric_rows])),
        "top2_basin_agreement": float(np.mean([row["top2_hit"] for row in metric_rows])),
        "top3_basin_agreement": float(np.mean([row["top3_hit"] for row in metric_rows])),
        "mean_js_divergence": float(np.mean([row["js_divergence"] for row in metric_rows])),
        "mean_brier_score": float(np.mean([row["brier_score"] for row in metric_rows])),
        "basin_swap_rate": float(np.mean([row["basin_swap_rate"] for row in metric_rows])),
        "mean_rank_displacement": float(np.mean([row["rank_displacement"] for row in metric_rows])),
    }


def evaluate_examples(examples: list[dict[str, object]], mode: str, params_by_action: dict[str, dict[str, float]] | None = None) -> dict[str, float]:
    metric_rows: list[dict[str, float]] = []
    csi_values: list[float] = []
    remaining_misreads: list[float] = []
    fixed_misreads: list[float] = []
    transition_top1: list[float] = []
    transition_top5: list[float] = []
    transition_misses: list[float] = []
    for example in examples:
        target = example_distribution(example, "target")
        raw = example_distribution(example, "raw")
        predicted = mode_distribution(example, mode, params_by_action)
        metrics = distribution_metrics(target, predicted)
        metric_rows.append(metrics)
        csi_values.append(l1_shift(predicted, raw))
        same_sequence_misread = boolish(example.get("same_sequence_misread"))
        remaining_misreads.append(float(same_sequence_misread and top_basin(predicted) != top_basin(target)))
        fixed_misreads.append(float(same_sequence_misread and top_basin(predicted) == top_basin(target)))
        transition_top1.append(float(boolish(example.get("transition_top1_hit"))))
        transition_top5.append(float(boolish(example.get("transition_top5_hit"))))
        transition_misses.append(float(boolish(example.get("transition_miss"))))
    summary = summarize_metrics(metric_rows)
    summary.update(
        {
            "context_sensitivity_index": float(np.mean(csi_values)) if csi_values else 0.0,
            "transition_top1_accuracy": float(np.mean(transition_top1)) if transition_top1 else 0.0,
            "transition_top5_recall": float(np.mean(transition_top5)) if transition_top5 else 0.0,
            "transition_miss_rate": float(np.mean(transition_misses)) if transition_misses else 0.0,
            "same_sequence_misread_remaining_rate": float(np.mean(remaining_misreads)) if remaining_misreads else 0.0,
            "same_sequence_misread_fix_rate": float(np.mean(fixed_misreads)) if fixed_misreads else 0.0,
        }
    )
    return summary


def objective(metrics: dict[str, float], baseline: dict[str, float]) -> float:
    return (
        metrics["top_basin_agreement"]
        + 0.05 * metrics["top2_basin_agreement"]
        - 10.0 * max(0.0, metrics["mean_brier_score"] - baseline["mean_brier_score"])
        - 1.0 * max(0.0, metrics["mean_js_divergence"] - baseline["mean_js_divergence"])
        - 0.10 * max(0.0, metrics["same_sequence_misread_remaining_rate"] - baseline["same_sequence_misread_remaining_rate"])
    )


def fit_action_params(examples: list[dict[str, object]], action: str) -> dict[str, float]:
    baseline = evaluate_examples(examples, "full_fusion")
    best_params = {
        "recovery_action": action,
        "recovery_weight": 0.0,
        "routing_weight": 0.0,
        "train_group_count": len(examples),
        "train_objective": objective(baseline, baseline),
        "calibration_guard_passed": True,
        "train_top_basin_agreement": baseline["top_basin_agreement"],
        "train_mean_js_divergence": baseline["mean_js_divergence"],
        "train_mean_brier_score": baseline["mean_brier_score"],
    }
    best_score = objective(baseline, baseline)
    for recovery_weight in RECOVERY_WEIGHT_GRID:
        for routing_weight in ROUTING_WEIGHT_GRID:
            if recovery_weight + routing_weight > 0.35:
                continue
            params = {
                action: {
                    "recovery_weight": recovery_weight,
                    "routing_weight": routing_weight,
                }
            }
            metrics = evaluate_examples(examples, "calibrated_consumer", params)
            calibration_ok = (
                metrics["mean_brier_score"] <= baseline["mean_brier_score"] + CALIBRATION_BRIER_TOLERANCE
                and metrics["mean_js_divergence"] <= baseline["mean_js_divergence"] + CALIBRATION_JS_TOLERANCE
            )
            if not calibration_ok:
                continue
            score = objective(metrics, baseline)
            if score > best_score:
                best_score = score
                best_params = {
                    "recovery_action": action,
                    "recovery_weight": recovery_weight,
                    "routing_weight": routing_weight,
                    "train_group_count": len(examples),
                    "train_objective": score,
                    "calibration_guard_passed": True,
                    "train_top_basin_agreement": metrics["top_basin_agreement"],
                    "train_mean_js_divergence": metrics["mean_js_divergence"],
                    "train_mean_brier_score": metrics["mean_brier_score"],
                }
    return best_params


def fit_consumer(examples: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    train_examples = [row for row in examples if row.get("split") == "train"] or examples
    by_action: dict[str, list[dict[str, object]]] = defaultdict(list)
    for example in train_examples:
        by_action[str(example.get("recovery_action", ""))].append(example)
    params: dict[str, dict[str, float]] = {}
    for action, action_examples in sorted(by_action.items()):
        params[action] = fit_action_params(action_examples, action)
    params["default"] = {"recovery_weight": 0.0, "routing_weight": 0.0, "train_group_count": 0}
    return params


def consumer_decision(example: dict[str, object], params_by_action: dict[str, dict[str, float]]) -> tuple[str, str, bool]:
    action = str(example.get("recovery_action", ""))
    params = params_by_action.get(action, params_by_action["default"])
    recovery_weight = row_float(params.get("recovery_weight"))
    routing_weight = row_float(params.get("routing_weight"))
    if boolish(example.get("transition_miss")):
        return "remain_conservative", "transition recovery missed the target candidate", False
    if recovery_weight > 0 and action == "use_transition_recovery":
        return "trust_recovery_support", "high-confidence recovery support passed calibration guard", False
    if routing_weight > 0 and action == "widen_candidate_set":
        return "widen_candidate_basins", "recovery found a candidate but ambiguity favors routed widening", True
    if action == "conservative_mode":
        return "remain_conservative", "candidate set is incomplete or unrecovered", False
    return "ignore_recovery_support", "recovery support did not improve the calibrated training objective", False


def confidence_and_uncertainty(example: dict[str, object], final: dict[str, float], params_by_action: dict[str, dict[str, float]]) -> tuple[float, float]:
    action = str(example.get("recovery_action", ""))
    params = params_by_action.get(action, params_by_action["default"])
    used_weight = row_float(params.get("recovery_weight")) + row_float(params.get("routing_weight"))
    confidence = min(1.0, max(0.0, (1.0 - entropy(final)) * 0.65 + row_float(example.get("transition_confidence")) * 0.25 + used_weight))
    uncertainty = min(1.0, max(0.0, entropy(final) * 0.55 + row_float(example.get("shift_uncertainty")) * 0.25 + (1.0 - row_float(example.get("transition_confidence"))) * 0.20))
    return confidence, uncertainty


def build_output_rows(examples: list[dict[str, object]], params_by_action: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for example in examples:
        final = consumer_distribution(example, params_by_action)
        target = example_distribution(example, "target")
        full = example_distribution(example, "full_fusion")
        metrics = distribution_metrics(target, final)
        decision, reason, widened = consumer_decision(example, params_by_action)
        confidence, uncertainty = confidence_and_uncertainty(example, final, params_by_action)
        action = str(example.get("recovery_action", ""))
        params = params_by_action.get(action, params_by_action["default"])
        family_pref = example.get("promoted_family") if decision in {"trust_recovery_support", "widen_candidate_basins"} else example.get("active_family")
        row = {
            "group_key": example.get("group_key", ""),
            "split": example.get("split", ""),
            "protein": example.get("protein", ""),
            "chunk_id": example.get("chunk_id", ""),
            "context_id": example.get("context_id", ""),
            "context_category": example.get("context_category", ""),
            "consumer_decision": decision,
            "consumer_reason": reason,
            "recovery_support_used": decision == "trust_recovery_support",
            "candidate_set_widened": widened,
            "recovery_action": action,
            "transition_confidence": example.get("transition_confidence", ""),
            "target_transition_rank": example.get("target_transition_rank", ""),
            "transition_top5_hit": example.get("transition_top5_hit", ""),
            "transition_miss": example.get("transition_miss", ""),
            "same_sequence_misread": example.get("same_sequence_misread", ""),
            "final_generator_family_preference": family_pref or "",
            "active_family": example.get("active_family", ""),
            "promoted_family": example.get("promoted_family", ""),
            "suppressed_family": example.get("suppressed_family", ""),
            "top_context_driver": example.get("top_context_driver", ""),
            "recovery_weight": row_float(params.get("recovery_weight")),
            "routing_weight": row_float(params.get("routing_weight")),
            "confidence": confidence,
            "uncertainty": uncertainty,
            "target_top_basin": top_basin(target),
            "full_fusion_top_basin": top_basin(full),
            "final_top_basin": top_basin(final),
            "final_ensemble_rank_order": final_rank_order(final),
            "top_basin_hit": bool(metrics["top_basin_hit"]),
            "js_divergence": metrics["js_divergence"],
            "brier_score": metrics["brier_score"],
            "rank_displacement": metrics["rank_displacement"],
            "calibration_impact_js_vs_full": metrics["js_divergence"] - distribution_metrics(target, full)["js_divergence"],
            "calibration_impact_brier_vs_full": metrics["brier_score"] - distribution_metrics(target, full)["brier_score"],
            "recovered_candidate_set": example.get("recovered_candidate_set", ""),
            "original_candidate_set": example.get("original_candidate_set", ""),
        }
        for basin in BASINS:
            row[f"final_{basin}"] = final[basin]
            row[f"target_{basin}"] = target[basin]
            row[f"full_fusion_{basin}"] = full[basin]
            row[f"recovery_support_{basin}"] = row_float(example.get(f"recovery_support_{basin}"))
        rows.append(row)
    return rows


def benchmark_suites(examples: list[dict[str, object]]) -> list[tuple[str, list[dict[str, object]]]]:
    return [
        ("all", examples),
        ("train", [row for row in examples if row.get("split") == "train"]),
        ("heldout", [row for row in examples if row.get("split") == "heldout"]),
        ("hard_benchmark", [row for row in examples if row.get("context_category") == "hard_benchmark"]),
        ("fold_switchers", [row for row in examples if row.get("context_category") == "fold_switcher_or_switching" or "XCL" in str(row.get("protein")) or "2N0A" in str(row.get("protein"))]),
        ("apo_holo_pairs", [row for row in examples if row.get("context_category") == "apo_holo_or_ligand"]),
        ("unseen_sequence_family", [row for row in examples if boolish(row.get("unseen_sequence_family_holdout"))]),
        ("unseen_context_family", [row for row in examples if boolish(row.get("unseen_context_family_holdout"))]),
    ]


def build_benchmark_rows(examples: list[dict[str, object]], params_by_action: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    modes = (
        "raw_calibrated_occupancy",
        "generator_family_fusion",
        "shift_prior_fusion",
        "routed_fusion",
        "recovery_guided_handoff",
        "full_fusion",
        "calibrated_consumer",
    )
    rows: list[dict[str, object]] = []
    for suite, suite_examples in benchmark_suites(examples):
        if not suite_examples:
            continue
        for mode in modes:
            metrics = evaluate_examples(suite_examples, mode, params_by_action)
            rows.append({"benchmark_suite": suite, "model": mode, **metrics})
    return rows


def build_comparison_rows(examples: list[dict[str, object]], params_by_action: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    modes = (
        "raw_calibrated_occupancy",
        "generator_family_fusion",
        "shift_prior_fusion",
        "routed_fusion",
        "recovery_guided_handoff",
        "full_fusion",
        "calibrated_consumer",
    )
    for example in examples:
        target = example_distribution(example, "target")
        raw = example_distribution(example, "raw")
        for mode in modes:
            predicted = mode_distribution(example, mode, params_by_action)
            metrics = distribution_metrics(target, predicted)
            rows.append(
                {
                    "group_key": example.get("group_key", ""),
                    "split": example.get("split", ""),
                    "protein": example.get("protein", ""),
                    "chunk_id": example.get("chunk_id", ""),
                    "context_id": example.get("context_id", ""),
                    "context_category": example.get("context_category", ""),
                    "model": mode,
                    "top_basin_agreement": metrics["top_basin_hit"],
                    "top2_basin_agreement": metrics["top2_hit"],
                    "top3_basin_agreement": metrics["top3_hit"],
                    "js_divergence": metrics["js_divergence"],
                    "brier_score": metrics["brier_score"],
                    "basin_swap": metrics["basin_swap_rate"],
                    "rank_displacement": metrics["rank_displacement"],
                    "context_sensitivity_index": l1_shift(predicted, raw),
                    "transition_top1_hit": example.get("transition_top1_hit", ""),
                    "transition_top5_hit": example.get("transition_top5_hit", ""),
                    "transition_miss": example.get("transition_miss", ""),
                    "same_sequence_misread_remaining": boolish(example.get("same_sequence_misread")) and top_basin(predicted) != top_basin(target),
                    "same_sequence_misread_fixed": boolish(example.get("same_sequence_misread")) and top_basin(predicted) == top_basin(target),
                }
            )
    return rows


def build_policy(params_by_action: dict[str, dict[str, float]], benchmark: list[dict[str, object]]) -> dict[str, object]:
    consumer_all = next((row for row in benchmark if row.get("benchmark_suite") == "all" and row.get("model") == "calibrated_consumer"), {})
    full_all = next((row for row in benchmark if row.get("benchmark_suite") == "all" and row.get("model") == "full_fusion"), {})
    routed_all = next((row for row in benchmark if row.get("benchmark_suite") == "all" and row.get("model") == "routed_fusion"), {})
    calibration_preserved = (
        row_float(consumer_all.get("mean_brier_score")) <= row_float(full_all.get("mean_brier_score")) + CALIBRATION_BRIER_TOLERANCE
        and row_float(consumer_all.get("mean_js_divergence")) <= row_float(full_all.get("mean_js_divergence")) + CALIBRATION_JS_TOLERANCE
    )
    consumer_beats_or_matches = (
        row_float(consumer_all.get("top_basin_agreement")) >= row_float(full_all.get("top_basin_agreement"))
        and row_float(consumer_all.get("mean_brier_score")) <= row_float(full_all.get("mean_brier_score")) + 1e-9
    )
    consumer_beats_routed = (
        row_float(consumer_all.get("top_basin_agreement")) >= row_float(routed_all.get("top_basin_agreement"))
        and row_float(consumer_all.get("mean_brier_score")) <= row_float(routed_all.get("mean_brier_score")) + 1e-9
    )
    if calibration_preserved and consumer_beats_routed:
        recommendation = "promote_recovery_to_optional_consumer_input"
    elif calibration_preserved and consumer_beats_or_matches:
        recommendation = "keep_consumer_shadow_but_enable_for_calibrated_context_classes"
    else:
        recommendation = "keep_recovery_shadow_only"
    return {
        "frontdoor_default_update": "not_applied",
        "recommendation": recommendation,
        "calibration_preserved": calibration_preserved,
        "consumer_beats_or_matches_full_fusion": consumer_beats_or_matches,
        "consumer_beats_or_matches_routed_fusion": consumer_beats_routed,
        "action_parameters": params_by_action,
        "consumer_actions": {
            "trust_recovery_support": "use only when high-confidence recovery support has a learned nonzero recovery weight",
            "ignore_recovery_support": "use when recovery did not improve the calibrated objective",
            "widen_candidate_basins": "use when the recovery candidate is present but ambiguous and routed widening is calibrated",
            "remain_conservative": "use when recovery missed the target candidate or the set is incomplete",
            "defer_to_raw_calibrated_occupancy": "use as a future policy fallback for novel contexts with failed calibration guards",
        },
        "calibration_guards": {
            "brier_tolerance_vs_full_fusion": CALIBRATION_BRIER_TOLERANCE,
            "js_tolerance_vs_full_fusion": CALIBRATION_JS_TOLERANCE,
        },
    }


def write_report(
    path: Path,
    outputs: list[dict[str, object]],
    benchmark: list[dict[str, object]],
    policy: dict[str, object],
) -> None:
    lines = [
        "# Calibrated Recovery Consumer Report",
        "",
        "This internal consumer uses recovery-guided transition support as a calibrated feature. The PEG front door remains unchanged.",
        "",
        "## Recommendation",
        "",
        f"- `{policy.get('recommendation')}`",
        "",
        "## Benchmark",
        "",
    ]
    for suite in ("all", "heldout", "fold_switchers", "apo_holo_pairs", "hard_benchmark", "unseen_sequence_family", "unseen_context_family"):
        consumer = next((row for row in benchmark if row.get("benchmark_suite") == suite and row.get("model") == "calibrated_consumer"), {})
        full = next((row for row in benchmark if row.get("benchmark_suite") == suite and row.get("model") == "full_fusion"), {})
        routed = next((row for row in benchmark if row.get("benchmark_suite") == suite and row.get("model") == "routed_fusion"), {})
        if not consumer:
            continue
        lines.append(
            "- `{suite}`: consumer top-1/JS/Brier `{top:.3f}` / `{js:.4f}` / `{brier:.4f}`; full `{ftop:.3f}` / `{fjs:.4f}` / `{fbrier:.4f}`; routed `{rtop:.3f}` / `{rjs:.4f}` / `{rbrier:.4f}`.".format(
                suite=suite,
                top=row_float(consumer.get("top_basin_agreement")),
                js=row_float(consumer.get("mean_js_divergence")),
                brier=row_float(consumer.get("mean_brier_score")),
                ftop=row_float(full.get("top_basin_agreement")),
                fjs=row_float(full.get("mean_js_divergence")),
                fbrier=row_float(full.get("mean_brier_score")),
                rtop=row_float(routed.get("top_basin_agreement")),
                rjs=row_float(routed.get("mean_js_divergence")),
                rbrier=row_float(routed.get("mean_brier_score")),
            )
        )
    lines.extend(["", "## Consumer Decisions", ""])
    for decision, count in Counter(str(row.get("consumer_decision")) for row in outputs).most_common():
        lines.append(f"- `{decision}`: `{count}`")
    lines.extend(["", "## Example Predictions", ""])
    for row in sorted(outputs, key=lambda item: (-row_float(item.get("transition_confidence")), str(item.get("protein"))))[:35]:
        lines.append(
            "- `{protein}` / `{context}`: `{decision}`; final `{rank}`; recovery weight `{rw:.3f}`, routing weight `{tw:.3f}`, JS impact `{js:.5f}`, Brier impact `{brier:.5f}`.".format(
                protein=row.get("protein", ""),
                context=row.get("context_id", ""),
                decision=row.get("consumer_decision", ""),
                rank=row.get("final_ensemble_rank_order", ""),
                rw=row_float(row.get("recovery_weight")),
                tw=row_float(row.get("routing_weight")),
                js=row_float(row.get("calibration_impact_js_vs_full")),
                brier=row_float(row.get("calibration_impact_brier_vs_full")),
            )
        )
    lines.extend(
        [
            "",
            "## Policy Boundary",
            "",
            "- The consumer can use recovery support only through learned action-specific weights.",
            "- It remains anchored to `full_fusion` unless recovery or routed support passes calibration guards.",
            "- The front door remains sequence plus context in, ranked ensemble out.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_calibrated_recovery_consumer(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    handoff_path: Path = DEFAULT_HANDOFF,
    shift_fusion_outputs_path: Path = DEFAULT_SHIFT_FUSION_OUTPUTS,
    routing_decisions_path: Path = DEFAULT_ROUTING_DECISIONS,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    handoff_rows = read_csv(handoff_path)
    shift_by_key = load_by_key(shift_fusion_outputs_path)
    routing_by_key = load_by_key(routing_decisions_path)
    examples = build_training_examples(handoff_rows=handoff_rows, shift_rows_by_key=shift_by_key, routing_rows_by_key=routing_by_key)
    params_by_action = fit_consumer(examples)
    outputs = build_output_rows(examples, params_by_action)
    benchmark = build_benchmark_rows(examples, params_by_action)
    comparison = build_comparison_rows(examples, params_by_action)
    policy = build_policy(params_by_action, benchmark)
    model_payload = {
        "model_type": "calibrated_recovery_consumer_v1",
        "action_parameters": params_by_action,
        "basins": list(BASINS),
        "calibration_guards": policy["calibration_guards"],
        "frontdoor_default_update": "not_applied",
        "training_examples": len(examples),
        "train_examples": len([row for row in examples if row.get("split") == "train"]),
        "heldout_examples": len([row for row in examples if row.get("split") == "heldout"]),
    }
    write_csv(out_dir / "calibrated_recovery_consumer_training_examples.csv", examples)
    write_csv(out_dir / "calibrated_recovery_consumer_outputs.csv", outputs)
    write_csv(out_dir / "recovery_consumer_comparison.csv", comparison)
    write_csv(out_dir / "calibrated_recovery_consumer_benchmark.csv", benchmark)
    (out_dir / "calibrated_recovery_consumer_model.json").write_text(json.dumps(model_payload, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "recovery_consumer_policy.json").write_text(json.dumps(policy, indent=2, sort_keys=True), encoding="utf-8")
    write_report(out_dir / "calibrated_consumer_report.md", outputs, benchmark, policy)
    all_consumer = next((row for row in benchmark if row.get("benchmark_suite") == "all" and row.get("model") == "calibrated_consumer"), {})
    metadata = {
        "training_examples": len(examples),
        "consumer_outputs": len(outputs),
        "benchmark_rows": len(benchmark),
        "comparison_rows": len(comparison),
        "recommendation": policy.get("recommendation"),
        "consumer_top_basin_agreement": row_float(all_consumer.get("top_basin_agreement")),
        "consumer_js_divergence": row_float(all_consumer.get("mean_js_divergence")),
        "consumer_brier_score": row_float(all_consumer.get("mean_brier_score")),
        "frontdoor_default_update": "not_applied",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a calibrated consumer for PEG recovery-guided handoff support.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument("--shift-fusion-outputs", type=Path, default=DEFAULT_SHIFT_FUSION_OUTPUTS)
    parser.add_argument("--routing-decisions", type=Path, default=DEFAULT_ROUTING_DECISIONS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_calibrated_recovery_consumer(
        out_dir=args.out_dir,
        handoff_path=args.handoff,
        shift_fusion_outputs_path=args.shift_fusion_outputs,
        routing_decisions_path=args.routing_decisions,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
