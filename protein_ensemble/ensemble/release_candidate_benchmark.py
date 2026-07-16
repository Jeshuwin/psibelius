from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS
from protein_ensemble.ensemble.generator_family_shift_fusion import distribution_metrics, entropy, l1_shift, normalize, top_basin


DEFAULT_OUT_DIR = Path("data/peg_release_candidate_benchmark")
DEFAULT_SHIFT_FUSION_OUTPUTS = Path("data/peg_generator_family_shift_fusion/generator_family_shift_fusion_outputs.csv")
DEFAULT_ROUTING_DECISIONS = Path("data/peg_fusion_routing/fusion_routing_decisions.csv")
DEFAULT_ROUTING_STRESS_SUITE = Path("data/peg_fusion_routing_stress/routing_stress_suite.csv")
DEFAULT_CONSUMER_OUTPUTS = Path("data/peg_calibrated_recovery_consumer/calibrated_recovery_consumer_outputs.csv")

CORE_PATHS = (
    "raw_calibrated_occupancy",
    "full_fusion",
    "routed_fusion",
    "calibrated_recovery_consumer",
)
SUPPORTING_PATHS = (
    "generator_family_fusion",
    "shift_prior_fusion",
    "recovery_guided_handoff",
)
EVAL_PATHS = CORE_PATHS + SUPPORTING_PATHS

SNAPSHOT_COMPONENTS = (
    ("code", "raw calibrated occupancy", "protein_ensemble/ensemble/basin_occupancy.py"),
    ("code", "generator-family fusion", "protein_ensemble/ensemble/generator_family_fusion.py"),
    ("code", "shift-prior fusion", "protein_ensemble/ensemble/generator_family_shift_fusion.py"),
    ("code", "routing policy", "protein_ensemble/ensemble/fusion_routing.py"),
    ("code", "same-sequence transition recovery", "protein_ensemble/ensemble/same_sequence_transition_recovery.py"),
    ("code", "recovery-guided handoff", "protein_ensemble/ensemble/recovery_fusion_handoff.py"),
    ("code", "calibrated recovery consumer", "protein_ensemble/ensemble/calibrated_recovery_consumer.py"),
    ("artifact", "raw occupancy model", "data/peg_training_pipeline/models/curriculum_basin_occupancy_model.json"),
    ("artifact", "generator-family fusion model", "data/peg_generator_family_fusion/calibrated_generator_family_fusion_model.json"),
    ("artifact", "shift-prior fusion model", "data/peg_generator_family_shift_fusion/generator_family_shift_fusion_model.json"),
    ("artifact", "shift-prior fusion policy", "data/peg_generator_family_shift_fusion/fusion_decision_policy.json"),
    ("artifact", "routing policy", "data/peg_fusion_routing/fusion_routing_policy.json"),
    ("artifact", "transition recovery policy", "data/peg_same_sequence_transition_recovery/transition_recovery_policy.json"),
    ("artifact", "recovery handoff policy", "data/peg_recovery_fusion_handoff/recovery_fusion_policy.json"),
    ("artifact", "calibrated recovery consumer model", "data/peg_calibrated_recovery_consumer/calibrated_recovery_consumer_model.json"),
    ("artifact", "calibrated recovery consumer policy", "data/peg_calibrated_recovery_consumer/recovery_consumer_policy.json"),
)


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def distribution_from_row(row: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS})


def final_distribution(row: dict[str, object]) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"final_{basin}")) for basin in BASINS})


def support_distribution(row: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS})


def final_rank_order(probs: dict[str, float]) -> str:
    return ">".join(basin for basin, _ in sorted(probs.items(), key=lambda item: item[1], reverse=True))


def top_gap(probs: dict[str, float]) -> float:
    values = sorted(probs.values(), reverse=True)
    if len(values) < 2:
        return 0.0
    return values[0] - values[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_row(component_type: str, component: str, path_text: str) -> dict[str, object]:
    path = Path(path_text)
    row: dict[str, object] = {
        "component_type": component_type,
        "component": component,
        "path": str(path),
        "exists": path.exists(),
    }
    if path.exists() and path.is_file():
        stat = path.stat()
        row.update(
            {
                "bytes": stat.st_size,
                "modified_time_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "sha256": sha256_file(path),
            }
        )
    else:
        row.update({"bytes": 0, "modified_time_utc": "", "sha256": ""})
    return row


def build_snapshot(out_dir: Path, input_paths: dict[str, Path]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows = [snapshot_row(component_type, component, path) for component_type, component, path in SNAPSHOT_COMPONENTS]
    for name, path in input_paths.items():
        rows.append(snapshot_row("input", name, str(path)))
    complete = all(bool(row["exists"]) for row in rows if row["component_type"] != "artifact" or "raw occupancy model" not in str(row["component"]))
    snapshot = {
        "snapshot_type": "peg_release_candidate_frozen_stack_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "frontdoor_default_update": "not_applied",
        "model_retraining_or_retuning": "not_performed",
        "component_count": len(rows),
        "all_required_inputs_present": complete,
        "evaluated_paths": list(CORE_PATHS),
        "supporting_paths_recorded": list(SUPPORTING_PATHS),
        "snapshot_manifest": str(out_dir / "release_candidate_manifest.csv"),
    }
    return rows, snapshot


def load_by_key(path: Path) -> dict[str, dict[str, str]]:
    return {row.get("group_key", ""): row for row in read_csv(path)}


def path_distribution(
    path_name: str,
    shift_row: dict[str, object],
    routing_row: dict[str, object],
    consumer_row: dict[str, object],
) -> dict[str, float]:
    if path_name == "raw_calibrated_occupancy":
        return distribution_from_row(shift_row, "raw")
    if path_name == "generator_family_fusion":
        return distribution_from_row(shift_row, "current_fusion")
    if path_name == "shift_prior_fusion":
        return distribution_from_row(shift_row, "shift_prior_fusion")
    if path_name == "full_fusion":
        return distribution_from_row(shift_row, "full_fusion")
    if path_name == "routed_fusion":
        return final_distribution(routing_row) if routing_row else distribution_from_row(shift_row, "full_fusion")
    if path_name == "recovery_guided_handoff":
        return distribution_from_row(consumer_row, "recovery_guided_handoff") if consumer_row else distribution_from_row(shift_row, "full_fusion")
    if path_name == "calibrated_recovery_consumer":
        return final_distribution(consumer_row) if consumer_row else distribution_from_row(shift_row, "full_fusion")
    raise ValueError(f"Unknown release-candidate path: {path_name}")


def infer_generator_holdout(stress_row: dict[str, object]) -> bool:
    family = str(stress_row.get("generator_family_id", ""))
    return bool(family) and stable_hash(family) % 7 == 0


def suite_memberships(stress_row: dict[str, object], consumer_row: dict[str, object]) -> list[str]:
    suites = ["all"]
    unseen_context = boolish(stress_row.get("unseen_context_family_holdout"))
    unseen_sequence = boolish(stress_row.get("unseen_sequence_family_holdout"))
    generator_holdout = infer_generator_holdout(stress_row)
    combined = boolish(stress_row.get("combined_hard_holdout")) or (unseen_context and unseen_sequence)
    category = str(stress_row.get("context_category", consumer_row.get("context_category", "")))
    context_family = str(stress_row.get("context_family", ""))
    if unseen_context or category == "extreme_or_compartment":
        suites.append("unseen_context_family")
    if unseen_sequence:
        suites.append("unseen_sequence_family")
    if unseen_context or unseen_sequence or combined or category in {"hard_benchmark", "extreme_or_compartment"}:
        suites.append("strict_external")
    if combined:
        suites.append("combined_hard_holdout")
    if generator_holdout:
        suites.append("unseen_generator_family")
    if (unseen_sequence or generator_holdout or boolish(consumer_row.get("transition_miss"))) and str(consumer_row.get("recovered_candidate_set", "")):
        suites.append("unseen_same_sequence_transition_family")
    if category == "fold_switcher_or_switching":
        suites.append("unseen_fold_switcher_style")
    if category == "apo_holo_or_ligand":
        suites.append("unseen_apo_holo_pairs")
    if category in {"antibody", "extreme_or_compartment"} or any(token in context_family for token in ("metal", "interface", "antibody", "ecological")):
        suites.append("unseen_ecological_antibody_metal_interface")
    return sorted(set(suites))


def build_external_suite_rows(
    shift_rows: list[dict[str, str]],
    stress_by_key: dict[str, dict[str, str]],
    consumer_by_key: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for shift in shift_rows:
        key = shift.get("group_key", "")
        stress = stress_by_key.get(key, {})
        consumer = consumer_by_key.get(key, {})
        suites = suite_memberships(stress, consumer)
        if suites == ["all"]:
            continue
        rows.append(
            {
                "group_key": key,
                "protein": shift.get("protein", ""),
                "chunk_id": shift.get("chunk_id", ""),
                "context_id": shift.get("context_id", ""),
                "context_category": shift.get("context_category", ""),
                "benchmark_suites": ";".join(suites),
                "context_family": stress.get("context_family", ""),
                "context_family_id": stress.get("context_family_id", ""),
                "sequence_family": stress.get("sequence_family", ""),
                "sequence_family_id": stress.get("sequence_family_id", ""),
                "generator_family_id": stress.get("generator_family_id", ""),
                "unseen_context_family_holdout": boolish(stress.get("unseen_context_family_holdout")),
                "unseen_sequence_family_holdout": boolish(stress.get("unseen_sequence_family_holdout")),
                "unseen_generator_family_holdout": infer_generator_holdout(stress),
                "combined_hard_holdout": boolish(stress.get("combined_hard_holdout")),
                "holdout_reason": stress.get("holdout_reason", ""),
                "chosen_internal_path": "calibrated_recovery_consumer",
                "chosen_path_reason": consumer.get("consumer_reason", stress.get("routing_reason", "")),
                "consumer_decision": consumer.get("consumer_decision", ""),
                "recovery_action": consumer.get("recovery_action", ""),
                "transition_miss": boolish(consumer.get("transition_miss")),
                "same_sequence_misread": boolish(consumer.get("same_sequence_misread")),
                "context_shift_prior": shift.get("context_shift_prior", ""),
                "shift_confidence": shift.get("shift_confidence", ""),
                "shift_uncertainty": shift.get("shift_uncertainty", ""),
                "top_context_driver": shift.get("top_context_driver", ""),
                "final_ensemble_rank_order": consumer.get("final_ensemble_rank_order", ""),
            }
        )
    return rows


def selected_keys_for_suite(external_rows: list[dict[str, object]], suite: str) -> set[str]:
    if suite == "all":
        return {str(row.get("group_key", "")) for row in external_rows}
    return {
        str(row.get("group_key", ""))
        for row in external_rows
        if suite in str(row.get("benchmark_suites", "")).split(";")
    }


def evaluate_path_rows(
    shift_rows: list[dict[str, str]],
    routing_by_key: dict[str, dict[str, str]],
    consumer_by_key: dict[str, dict[str, str]],
    selected_keys: set[str],
    path_name: str,
) -> dict[str, float]:
    metric_rows: list[dict[str, float]] = []
    csi_values: list[float] = []
    transition_miss: list[float] = []
    misread_remaining: list[float] = []
    calibration_deltas: list[float] = []
    for shift in shift_rows:
        key = shift.get("group_key", "")
        if key not in selected_keys:
            continue
        routing = routing_by_key.get(key, {})
        consumer = consumer_by_key.get(key, {})
        target = distribution_from_row(shift, "target")
        raw = distribution_from_row(shift, "raw")
        full = distribution_from_row(shift, "full_fusion")
        predicted = path_distribution(path_name, shift, routing, consumer)
        metrics = distribution_metrics(target, predicted)
        full_metrics = distribution_metrics(target, full)
        metric_rows.append(metrics)
        csi_values.append(l1_shift(predicted, raw))
        transition_miss.append(float(boolish(consumer.get("transition_miss"))))
        misread_remaining.append(float(boolish(consumer.get("same_sequence_misread")) and top_basin(predicted) != top_basin(target)))
        calibration_deltas.append(metrics["brier_score"] - full_metrics["brier_score"])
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
            "context_sensitivity_index": 0.0,
            "same_sequence_transition_miss_rate": 0.0,
            "same_sequence_misread_remaining_rate": 0.0,
            "mean_brier_delta_vs_full_fusion": 0.0,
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
        "context_sensitivity_index": float(np.mean(csi_values)),
        "same_sequence_transition_miss_rate": float(np.mean(transition_miss)),
        "same_sequence_misread_remaining_rate": float(np.mean(misread_remaining)),
        "mean_brier_delta_vs_full_fusion": float(np.mean(calibration_deltas)),
    }


def build_path_comparison(
    shift_rows: list[dict[str, str]],
    routing_by_key: dict[str, dict[str, str]],
    consumer_by_key: dict[str, dict[str, str]],
    external_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    suites = (
        "all",
        "strict_external",
        "unseen_context_family",
        "unseen_sequence_family",
        "unseen_same_sequence_transition_family",
        "unseen_generator_family",
        "unseen_fold_switcher_style",
        "unseen_apo_holo_pairs",
        "unseen_ecological_antibody_metal_interface",
        "combined_hard_holdout",
    )
    rows: list[dict[str, object]] = []
    standard_baselines: dict[str, dict[str, float]] = {}
    all_keys = selected_keys_for_suite(external_rows, "all")
    strict_keys = selected_keys_for_suite(external_rows, "strict_external")
    standard_keys = all_keys - strict_keys
    if not standard_keys:
        standard_keys = all_keys
    for path_name in EVAL_PATHS:
        standard_baselines[path_name] = evaluate_path_rows(shift_rows, routing_by_key, consumer_by_key, standard_keys, path_name)
    for suite in suites:
        keys = selected_keys_for_suite(external_rows, suite)
        for path_name in EVAL_PATHS:
            metrics = evaluate_path_rows(shift_rows, routing_by_key, consumer_by_key, keys, path_name)
            standard = standard_baselines[path_name]
            js_delta = metrics["mean_js_divergence"] - standard["mean_js_divergence"]
            brier_delta = metrics["mean_brier_score"] - standard["mean_brier_score"]
            rows.append(
                {
                    "benchmark_suite": suite,
                    "path": path_name,
                    **metrics,
                    "js_delta_vs_standard_external": js_delta,
                    "brier_delta_vs_standard_external": brier_delta,
                    "calibration_stability": "stable" if js_delta <= 0.003 and brier_delta <= 0.001 else "drift",
                }
            )
    return rows


def classify_failure(
    *,
    path_name: str,
    target: dict[str, float],
    raw: dict[str, float],
    full: dict[str, float],
    predicted: dict[str, float],
    consumer: dict[str, object],
    routing: dict[str, object],
    stress: dict[str, object],
) -> tuple[str, str]:
    target_top = top_basin(target)
    predicted_top = top_basin(predicted)
    if predicted_top == target_top:
        if distribution_metrics(target, predicted)["brier_score"] > distribution_metrics(target, full)["brier_score"] + 0.001:
            return "calibration_drift", "top basin is correct but probability calibration drifted versus full fusion"
        return "not_failure", "top basin matches target"
    if boolish(consumer.get("transition_miss")):
        return "candidate_recovery_failure", "transition recovery missed the target candidate"
    if boolish(consumer.get("same_sequence_misread")):
        return "same_sequence_transition_misread", "same-sequence transition was previously flagged and remains misread"
    if path_name == "routed_fusion" and str(routing.get("chosen_fusion_mode")) != "full_fusion" and top_basin(full) == target_top:
        return "wrong_fusion_mode", "router selected a mode while full fusion had the target basin"
    if path_name == "calibrated_recovery_consumer" and str(consumer.get("consumer_decision")) == "widen_candidate_basins":
        return "widened_too_much", "consumer widened candidates but top basin still missed"
    if path_name == "calibrated_recovery_consumer" and str(consumer.get("consumer_decision")) in {"ignore_recovery_support", "remain_conservative"}:
        support = support_distribution(consumer, "recovery_support")
        if top_basin(support) == target_top:
            return "recovery_support_ignored_incorrectly", "recovery support pointed to the target basin but was not trusted"
    if boolish(stress.get("unseen_context_family_holdout")) and row_float(stress.get("context_novelty")) > 0.4:
        return "insufficient_context_novelty_handling", "unseen context-family row missed the target basin"
    if top_gap(predicted) > 0.12 and entropy(predicted) < 0.75:
        return "overconfident_prediction", "wrong top basin with a large top-basin gap"
    return "same_sequence_transition_misread", "no evaluated path recovered the target basin cleanly"


def build_failure_rows(
    shift_rows: list[dict[str, str]],
    routing_by_key: dict[str, dict[str, str]],
    stress_by_key: dict[str, dict[str, str]],
    consumer_by_key: dict[str, dict[str, str]],
    external_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    external_by_key = {str(row.get("group_key", "")): row for row in external_rows}
    rows: list[dict[str, object]] = []
    for shift in shift_rows:
        key = shift.get("group_key", "")
        external = external_by_key.get(key)
        if not external:
            continue
        routing = routing_by_key.get(key, {})
        stress = stress_by_key.get(key, {})
        consumer = consumer_by_key.get(key, {})
        target = distribution_from_row(shift, "target")
        raw = distribution_from_row(shift, "raw")
        full = distribution_from_row(shift, "full_fusion")
        for path_name in CORE_PATHS:
            predicted = path_distribution(path_name, shift, routing, consumer)
            mode, explanation = classify_failure(
                path_name=path_name,
                target=target,
                raw=raw,
                full=full,
                predicted=predicted,
                consumer=consumer,
                routing=routing,
                stress=stress,
            )
            if mode == "not_failure":
                continue
            metrics = distribution_metrics(target, predicted)
            rows.append(
                {
                    "group_key": key,
                    "protein": shift.get("protein", ""),
                    "chunk_id": shift.get("chunk_id", ""),
                    "context_id": shift.get("context_id", ""),
                    "context_category": shift.get("context_category", ""),
                    "benchmark_suites": external.get("benchmark_suites", ""),
                    "path": path_name,
                    "failure_mode": mode,
                    "failure_explanation": explanation,
                    "target_top_basin": top_basin(target),
                    "predicted_top_basin": top_basin(predicted),
                    "raw_top_basin": top_basin(raw),
                    "full_top_basin": top_basin(full),
                    "js_divergence": metrics["js_divergence"],
                    "brier_score": metrics["brier_score"],
                    "top_gap": top_gap(predicted),
                    "entropy": entropy(predicted),
                    "consumer_decision": consumer.get("consumer_decision", ""),
                    "chosen_routing_mode": routing.get("chosen_fusion_mode", ""),
                    "transition_miss": boolish(consumer.get("transition_miss")),
                    "same_sequence_misread": boolish(consumer.get("same_sequence_misread")),
                    "holdout_reason": external.get("holdout_reason", ""),
                }
            )
    return rows


def build_failure_summary(failures: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in failures:
        for suite in str(row.get("benchmark_suites", "")).split(";"):
            if suite:
                grouped[(suite, str(row.get("failure_mode", "")))].append(row)
    return [
        {
            "benchmark_suite": suite,
            "failure_mode": failure_mode,
            "failure_count": len(rows),
            "paths_affected": ";".join(sorted({str(row.get("path", "")) for row in rows})),
            "example_proteins": ";".join(sorted({str(row.get("protein", "")) for row in rows})[:8]),
        }
        for (suite, failure_mode), rows in sorted(grouped.items())
    ]


def benchmark_row(rows: list[dict[str, object]], suite: str, path_name: str) -> dict[str, object]:
    return next((row for row in rows if row.get("benchmark_suite") == suite and row.get("path") == path_name), {})


def best_path_for_suite(rows: list[dict[str, object]], suite: str) -> str:
    candidates = [row for row in rows if row.get("benchmark_suite") == suite and row.get("path") in CORE_PATHS and row_float(row.get("eval_group_count")) > 0]
    if not candidates:
        return ""
    return str(
        max(
            candidates,
            key=lambda row: (
                row_float(row.get("top_basin_agreement")),
                -row_float(row.get("mean_brier_score")),
                -row_float(row.get("mean_js_divergence")),
            ),
        ).get("path", "")
    )


def build_decision_payload(comparison_rows: list[dict[str, object]], failures: list[dict[str, object]]) -> dict[str, object]:
    strict_best = best_path_for_suite(comparison_rows, "strict_external")
    context_best = best_path_for_suite(comparison_rows, "unseen_context_family")
    sequence_best = best_path_for_suite(comparison_rows, "unseen_sequence_family")
    combined_best = best_path_for_suite(comparison_rows, "combined_hard_holdout")
    consumer_strict = benchmark_row(comparison_rows, "strict_external", "calibrated_recovery_consumer")
    full_strict = benchmark_row(comparison_rows, "strict_external", "full_fusion")
    consumer_context = benchmark_row(comparison_rows, "unseen_context_family", "calibrated_recovery_consumer")
    consumer_sequence = benchmark_row(comparison_rows, "unseen_sequence_family", "calibrated_recovery_consumer")
    calibration_ok = (
        row_float(consumer_strict.get("mean_brier_score")) <= row_float(full_strict.get("mean_brier_score")) + 0.0003
        and row_float(consumer_strict.get("mean_js_divergence")) <= row_float(full_strict.get("mean_js_divergence")) + 0.001
    )
    consumer_robust = (
        strict_best == "calibrated_recovery_consumer"
        and context_best == "calibrated_recovery_consumer"
        and sequence_best == "calibrated_recovery_consumer"
        and calibration_ok
    )
    if consumer_robust and combined_best == "calibrated_recovery_consumer" and row_float(consumer_strict.get("top_basin_agreement")) >= 0.65:
        recommendation = "promote_calibrated_recovery_consumer_to_default_internal_path"
        release_status = "stable_release_candidate"
    elif consumer_robust:
        recommendation = "promote_calibrated_recovery_consumer_to_optional_internal_path"
        release_status = "strong_research_prototype"
    else:
        recommendation = "keep_current_internal_paths_optional_and_retrain_or_recalibrate_later"
        release_status = "research_prototype"
    return {
        "frontdoor_default_update": "not_applied",
        "stack_frozen": True,
        "recommendation": recommendation,
        "release_status": release_status,
        "best_paths": {
            "strict_external": strict_best,
            "unseen_context_family": context_best,
            "unseen_sequence_family": sequence_best,
            "combined_hard_holdout": combined_best,
            "unseen_fold_switcher_style": best_path_for_suite(comparison_rows, "unseen_fold_switcher_style"),
            "unseen_apo_holo_pairs": best_path_for_suite(comparison_rows, "unseen_apo_holo_pairs"),
        },
        "calibrated_consumer_external": {
            "strict_top1": row_float(consumer_strict.get("top_basin_agreement")),
            "strict_js": row_float(consumer_strict.get("mean_js_divergence")),
            "strict_brier": row_float(consumer_strict.get("mean_brier_score")),
            "unseen_context_top1": row_float(consumer_context.get("top_basin_agreement")),
            "unseen_sequence_top1": row_float(consumer_sequence.get("top_basin_agreement")),
        },
        "failure_counts": dict(Counter(str(row.get("failure_mode")) for row in failures)),
        "decision_basis": "Frozen release-candidate benchmark only. No retraining, retuning, or front-door changes were performed.",
    }


def build_interpretability_rows(
    external_rows: list[dict[str, object]],
    shift_by_key: dict[str, dict[str, str]],
    routing_by_key: dict[str, dict[str, str]],
    consumer_by_key: dict[str, dict[str, str]],
    comparison_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for external in external_rows:
        key = str(external.get("group_key", ""))
        shift = shift_by_key.get(key, {})
        routing = routing_by_key.get(key, {})
        consumer = consumer_by_key.get(key, {})
        final = final_distribution(consumer) if consumer else distribution_from_row(shift, "full_fusion")
        for suite in str(external.get("benchmark_suites", "")).split(";"):
            if not suite or suite == "all":
                continue
            best_path = best_path_for_suite(comparison_rows, suite)
            rows.append(
                {
                    "benchmark_suite": suite,
                    "group_key": key,
                    "protein": external.get("protein", ""),
                    "context_class": external.get("context_family", ""),
                    "sequence_family": external.get("sequence_family", ""),
                    "chosen_internal_path": external.get("chosen_internal_path", ""),
                    "why_chosen": external.get("chosen_path_reason", ""),
                    "best_path_in_benchmark": best_path,
                    "consumer_decision": consumer.get("consumer_decision", ""),
                    "routing_mode": routing.get("chosen_fusion_mode", ""),
                    "widen_or_conservative_behavior": consumer.get("consumer_decision", routing.get("chosen_fusion_mode", "")),
                    "final_occupancy_vector": ";".join(f"{basin}:{final[basin]:.4f}" for basin in BASINS),
                    "final_ensemble_rank_order": final_rank_order(final),
                    "target_top_basin": top_basin(distribution_from_row(shift, "target")),
                    "final_top_basin": top_basin(final),
                    "top_context_driver": shift.get("top_context_driver", ""),
                    "holdout_reason": external.get("holdout_reason", ""),
                }
            )
    return rows


def write_family_reports(out_dir: Path, interpretability_rows: list[dict[str, object]], comparison_rows: list[dict[str, object]], failures: list[dict[str, object]]) -> None:
    reports_dir = out_dir / "family_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in interpretability_rows:
        grouped[str(row.get("benchmark_suite", ""))].append(row)
    for suite, rows in grouped.items():
        consumer = benchmark_row(comparison_rows, suite, "calibrated_recovery_consumer")
        full = benchmark_row(comparison_rows, suite, "full_fusion")
        suite_failures = [row for row in failures if suite in str(row.get("benchmark_suites", "")).split(";")]
        lines = [
            f"# {suite} Release-Candidate Report",
            "",
            f"- Cases: `{len(rows)}`",
            f"- Consumer top-1 / JS / Brier: `{row_float(consumer.get('top_basin_agreement')):.3f}` / `{row_float(consumer.get('mean_js_divergence')):.4f}` / `{row_float(consumer.get('mean_brier_score')):.4f}`",
            f"- Full fusion top-1 / JS / Brier: `{row_float(full.get('top_basin_agreement')):.3f}` / `{row_float(full.get('mean_js_divergence')):.4f}` / `{row_float(full.get('mean_brier_score')):.4f}`",
            f"- Best benchmark path: `{best_path_for_suite(comparison_rows, suite)}`",
            "",
            "## Failure Modes",
            "",
        ]
        for failure, count in Counter(str(row.get("failure_mode")) for row in suite_failures).most_common():
            lines.append(f"- `{failure}`: `{count}`")
        lines.extend(["", "## Example Cases", ""])
        for row in rows[:25]:
            lines.append(
                "- `{protein}` / `{context}`: path `{path}`, decision `{decision}`, rank `{rank}`, target `{target}`, final `{final}`.".format(
                    protein=row.get("protein", ""),
                    context=row.get("context_class", ""),
                    path=row.get("chosen_internal_path", ""),
                    decision=row.get("consumer_decision", ""),
                    rank=row.get("final_ensemble_rank_order", ""),
                    target=row.get("target_top_basin", ""),
                    final=row.get("final_top_basin", ""),
                )
            )
        (reports_dir / f"{suite}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_decision_report(path: Path, decision: dict[str, object], comparison_rows: list[dict[str, object]], failures: list[dict[str, object]]) -> None:
    lines = [
        "# PEG Release-Candidate Decision Report",
        "",
        "This pass freezes the current PEG stack and evaluates existing internal paths on stricter external holdout slices. No retraining, retuning, dataset expansion, or front-door change was performed.",
        "",
        "## Recommendation",
        "",
        f"- `{decision.get('recommendation')}`",
        f"- Release status: `{decision.get('release_status')}`",
        "",
        "## Best Paths By Benchmark Class",
        "",
    ]
    for suite, path_name in dict(decision.get("best_paths", {})).items():
        row = benchmark_row(comparison_rows, suite, str(path_name))
        lines.append(
            f"- `{suite}`: `{path_name}` with top-1 `{row_float(row.get('top_basin_agreement')):.3f}`, JS `{row_float(row.get('mean_js_divergence')):.4f}`, Brier `{row_float(row.get('mean_brier_score')):.4f}`."
        )
    lines.extend(["", "## Core Path Comparison", ""])
    for suite in ("strict_external", "unseen_context_family", "unseen_sequence_family", "combined_hard_holdout"):
        lines.append(f"### {suite}")
        for path_name in CORE_PATHS:
            row = benchmark_row(comparison_rows, suite, path_name)
            if not row or row_float(row.get("eval_group_count")) <= 0:
                continue
            lines.append(
                f"- `{path_name}`: n `{int(row_float(row.get('eval_group_count')))}`, top-1 `{row_float(row.get('top_basin_agreement')):.3f}`, JS `{row_float(row.get('mean_js_divergence')):.4f}`, Brier `{row_float(row.get('mean_brier_score')):.4f}`, stability `{row.get('calibration_stability')}`."
            )
    lines.extend(["", "## Failure Modes", ""])
    for failure, count in Counter(str(row.get("failure_mode")) for row in failures).most_common():
        lines.append(f"- `{failure}`: `{count}`")
    lines.extend(
        [
            "",
            "## Decision Boundary",
            "",
            "- Promote to default only if one path wins strict external, unseen-context, unseen-sequence, and combined-hard slices while preserving JS/Brier.",
            "- This pass supports optional/internal use when calibration improves but hard external robustness is not yet strong enough for a stable release.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(path: Path, decision: dict[str, object], comparison_rows: list[dict[str, object]], failure_summary: list[dict[str, object]]) -> None:
    lines = [
        "# PEG Release-Candidate Summary",
        "",
        f"- Recommendation: `{decision.get('recommendation')}`",
        f"- Release status: `{decision.get('release_status')}`",
        "- Stack status: frozen; no retraining or retuning.",
        "",
        "## Robustness Snapshot",
        "",
    ]
    for suite in ("strict_external", "unseen_context_family", "unseen_sequence_family", "unseen_fold_switcher_style", "unseen_apo_holo_pairs"):
        best = best_path_for_suite(comparison_rows, suite)
        row = benchmark_row(comparison_rows, suite, best)
        if not best:
            continue
        lines.append(
            f"- `{suite}` best path `{best}`: top-1 `{row_float(row.get('top_basin_agreement')):.3f}`, JS `{row_float(row.get('mean_js_divergence')):.4f}`, Brier `{row_float(row.get('mean_brier_score')):.4f}`."
        )
    lines.extend(["", "## Main Failure Modes", ""])
    for row in sorted(failure_summary, key=lambda item: -row_float(item.get("failure_count")))[:12]:
        lines.append(f"- `{row.get('benchmark_suite')}` / `{row.get('failure_mode')}`: `{row.get('failure_count')}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_release_candidate_benchmark(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    shift_fusion_outputs_path: Path = DEFAULT_SHIFT_FUSION_OUTPUTS,
    routing_decisions_path: Path = DEFAULT_ROUTING_DECISIONS,
    routing_stress_suite_path: Path = DEFAULT_ROUTING_STRESS_SUITE,
    consumer_outputs_path: Path = DEFAULT_CONSUMER_OUTPUTS,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    input_paths = {
        "shift_fusion_outputs": shift_fusion_outputs_path,
        "routing_decisions": routing_decisions_path,
        "routing_stress_suite": routing_stress_suite_path,
        "calibrated_consumer_outputs": consumer_outputs_path,
    }
    manifest_rows, snapshot = build_snapshot(out_dir, input_paths)
    shift_rows = read_csv(shift_fusion_outputs_path)
    shift_by_key = {row.get("group_key", ""): row for row in shift_rows}
    routing_by_key = load_by_key(routing_decisions_path)
    stress_by_key = load_by_key(routing_stress_suite_path)
    consumer_by_key = load_by_key(consumer_outputs_path)
    external_rows = build_external_suite_rows(shift_rows, stress_by_key, consumer_by_key)
    comparison_rows = build_path_comparison(shift_rows, routing_by_key, consumer_by_key, external_rows)
    failures = build_failure_rows(shift_rows, routing_by_key, stress_by_key, consumer_by_key, external_rows)
    failure_summary = build_failure_summary(failures)
    decision = build_decision_payload(comparison_rows, failures)
    interpretability_rows = build_interpretability_rows(external_rows, shift_by_key, routing_by_key, consumer_by_key, comparison_rows)
    write_csv(out_dir / "release_candidate_manifest.csv", manifest_rows)
    (out_dir / "release_candidate_snapshot.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding="utf-8")
    write_csv(out_dir / "release_candidate_external_suite.csv", external_rows)
    write_csv(out_dir / "release_candidate_path_comparison.csv", comparison_rows)
    write_csv(out_dir / "release_candidate_failures.csv", failures)
    write_csv(out_dir / "release_candidate_failure_summary.csv", failure_summary)
    write_csv(out_dir / "release_candidate_interpretability.csv", interpretability_rows)
    (out_dir / "release_candidate_decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True), encoding="utf-8")
    write_family_reports(out_dir, interpretability_rows, comparison_rows, failures)
    write_decision_report(out_dir / "release_candidate_decision_report.md", decision, comparison_rows, failures)
    write_summary(out_dir / "release_candidate_summary.md", decision, comparison_rows, failure_summary)
    strict_consumer = benchmark_row(comparison_rows, "strict_external", "calibrated_recovery_consumer")
    metadata = {
        "snapshot_components": len(manifest_rows),
        "external_suite_rows": len(external_rows),
        "path_comparison_rows": len(comparison_rows),
        "failure_rows": len(failures),
        "recommendation": decision.get("recommendation"),
        "release_status": decision.get("release_status"),
        "strict_external_consumer_top1": row_float(strict_consumer.get("top_basin_agreement")),
        "strict_external_consumer_js": row_float(strict_consumer.get("mean_js_divergence")),
        "strict_external_consumer_brier": row_float(strict_consumer.get("mean_brier_score")),
        "frontdoor_default_update": "not_applied",
        "model_retraining_or_retuning": "not_performed",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PEG frozen release-candidate benchmark pass.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shift-fusion-outputs", type=Path, default=DEFAULT_SHIFT_FUSION_OUTPUTS)
    parser.add_argument("--routing-decisions", type=Path, default=DEFAULT_ROUTING_DECISIONS)
    parser.add_argument("--routing-stress-suite", type=Path, default=DEFAULT_ROUTING_STRESS_SUITE)
    parser.add_argument("--consumer-outputs", type=Path, default=DEFAULT_CONSUMER_OUTPUTS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_release_candidate_benchmark(
        out_dir=args.out_dir,
        shift_fusion_outputs_path=args.shift_fusion_outputs,
        routing_decisions_path=args.routing_decisions,
        routing_stress_suite_path=args.routing_stress_suite,
        consumer_outputs_path=args.consumer_outputs,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
