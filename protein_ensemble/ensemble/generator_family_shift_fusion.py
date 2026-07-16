from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS, js_divergence, rank_map


DEFAULT_OUT_DIR = Path("data/peg_generator_family_shift_fusion")
DEFAULT_FUSION_BENCHMARK = Path("data/peg_generator_family_fusion/calibrated_fusion_benchmark.csv")
DEFAULT_COMPRESSED_BENCHMARK = Path("data/peg_generator_family_training/compressed_hierarchy_benchmark.csv")
DEFAULT_SHIFT_LABELS = Path("data/peg_same_sequence_context_shift_supervision/same_sequence_context_shift_labels.csv")
GRID_SHIFT_WEIGHTS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.22)
GRID_FULL_WEIGHTS = (0.0, 0.015, 0.03, 0.05, 0.075, 0.10, 0.14)
CALIBRATION_BRIER_TOLERANCE = 0.0007
CALIBRATION_JS_TOLERANCE = 0.0025


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def normalize(probs: dict[str, float]) -> dict[str, float]:
    values = {basin: max(0.0, probs.get(basin, 0.0)) for basin in BASINS}
    total = sum(values.values())
    if total <= 0:
        return {basin: 1.0 / len(BASINS) for basin in BASINS}
    return {basin: value / total for basin, value in values.items()}


def distribution_from_row(row: dict[str, object], prefix: str, *, fallback_prefix: str | None = None) -> dict[str, float]:
    values = {basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS}
    if sum(max(0.0, value) for value in values.values()) <= 0 and fallback_prefix:
        values = {basin: row_float(row.get(f"{fallback_prefix}_{basin}")) for basin in BASINS}
    return normalize(values)


def top_basin(probs: dict[str, float]) -> str:
    return max(probs.items(), key=lambda item: item[1])[0]


def blend(a: dict[str, float], b: dict[str, float], weight: float) -> dict[str, float]:
    weight = min(1.0, max(0.0, weight))
    return normalize({basin: (1.0 - weight) * a.get(basin, 0.0) + weight * b.get(basin, 0.0) for basin in BASINS})


def distribution_metrics(target: dict[str, float], predicted: dict[str, float]) -> dict[str, float]:
    target = normalize(target)
    predicted = normalize(predicted)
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
        "basin_swap_rate": float(target_top != predicted_top),
    }


def l1_shift(a: dict[str, float], b: dict[str, float]) -> float:
    return 0.5 * sum(abs(a.get(basin, 0.0) - b.get(basin, 0.0)) for basin in BASINS)


def entropy(probs: dict[str, float]) -> float:
    values = [max(1e-12, probs.get(basin, 0.0)) for basin in BASINS]
    return -sum(value * math.log(value) for value in values) / math.log(len(BASINS))


def action_multiplier(action: str) -> float:
    if action == "boost_context_matched_generator_family_prior":
        return 1.0
    if action == "widen_candidate_basins_and_track_swap":
        return 0.7
    if action == "retain_as_uncertain_context_signal":
        return 0.35
    if action == "downweight_transition_evidence":
        return 0.0
    return 0.18


def load_active_families(path: Path) -> dict[str, dict[str, str]]:
    return {row.get("group_key", ""): row for row in read_csv(path)}


def add_support(counter: Counter, key: object, weight: float) -> None:
    text = str(key or "")
    if text:
        counter[text] += max(0.0, weight)


def build_shift_evidence(labels: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, object]]:
    grouped: dict[tuple[str, str], dict[str, object]] = defaultdict(
        lambda: {
            "priors": [],
            "driver_support": Counter(),
            "action_support": Counter(),
            "basin_support": Counter(),
            "family_support": Counter(),
            "suppressed_family_support": Counter(),
            "label_support": Counter(),
            "example_pairs": [],
        }
    )
    for row in labels:
        base_prior = max(
            row_float(row.get("context_shift_prior")),
            row_float(row.get("prob_likely_meaningful_context_shift")) + 0.5 * row_float(row.get("prob_ambiguous_shift")),
        )
        if str(row.get("transition_significance")) == "likely_artifact":
            base_prior *= 0.1
        elif str(row.get("transition_significance")) == "weak_redundant_shift":
            base_prior *= 0.2
        elif str(row.get("transition_significance")) == "ambiguous_shift":
            base_prior *= 0.65
        action = str(row.get("recommended_fusion_action", ""))
        weight = base_prior * action_multiplier(action)
        driver = str(row.get("strongest_context_driver", "unknown_driver"))
        for side, other in (("a", "b"), ("b", "a")):
            context = str(row.get(f"context_{side}", ""))
            chunk = str(row.get("processed_segment", ""))
            if not context or not chunk:
                continue
            evidence = grouped[(chunk, context)]
            current_basin = row.get(f"basin_{side}", "")
            current_family = row.get(f"family_{side}", "")
            other_family = row.get(f"family_{other}", "")
            evidence["priors"].append(base_prior)
            evidence["driver_support"][driver] += weight
            evidence["action_support"][action] += weight
            evidence["label_support"][row.get("transition_significance", "")] += weight
            add_support(evidence["basin_support"], current_basin, weight)
            add_support(evidence["family_support"], current_family, weight)
            add_support(evidence["suppressed_family_support"], other_family, max(0.0, base_prior - weight * 0.3))
            if row.get("occupancy_gain_basin") == current_basin:
                add_support(evidence["basin_support"], current_basin, abs(row_float(row.get("occupancy_gain_delta"))) * 2.0)
            if row.get("occupancy_loss_basin") == current_basin:
                add_support(evidence["basin_support"], current_basin, abs(row_float(row.get("occupancy_loss_delta"))) * 2.0)
            if len(evidence["example_pairs"]) < 5:
                evidence["example_pairs"].append(row.get("pair_id", ""))
    return grouped


def top_counter(counter: Counter) -> tuple[str, float]:
    if not counter:
        return "", 0.0
    key, value = max(counter.items(), key=lambda item: (item[1], str(item[0])))
    return str(key), float(value)


def evidence_for_row(row: dict[str, object], evidence_by_key: dict[tuple[str, str], dict[str, object]]) -> dict[str, object]:
    key = (str(row.get("chunk_id", "")), str(row.get("context_id", "")))
    evidence = evidence_by_key.get(key)
    if not evidence:
        return {
            "context_shift_prior": 0.0,
            "shift_confidence": 0.0,
            "shift_uncertainty": 1.0,
            "top_context_driver": "none",
            "recommended_shift_action": "ignore_shift_prior",
            "promoted_family": "",
            "suppressed_family": "",
            "basin_support": {basin: 1.0 / len(BASINS) for basin in BASINS},
            "example_pairs": "",
        }
    priors = sorted([max(0.0, min(1.0, float(value))) for value in evidence["priors"]], reverse=True)
    top_priors = priors[: min(8, len(priors))]
    prior = float(np.mean(top_priors)) if top_priors else 0.0
    driver, driver_score = top_counter(evidence["driver_support"])
    action, action_score = top_counter(evidence["action_support"])
    promoted_family, promoted_score = top_counter(evidence["family_support"])
    suppressed_counter = Counter(evidence["suppressed_family_support"])
    if promoted_family in suppressed_counter and len(suppressed_counter) > 1:
        del suppressed_counter[promoted_family]
    suppressed_family, suppressed_score = top_counter(suppressed_counter)
    basin_support_counter: Counter = evidence["basin_support"]
    support_total = sum(basin_support_counter.values())
    if support_total <= 0:
        basin_support = {basin: 1.0 / len(BASINS) for basin in BASINS}
    else:
        basin_support = normalize({basin: float(basin_support_counter.get(basin, 0.0)) for basin in BASINS})
    confidence = min(1.0, prior * (0.55 + 0.12 * min(5.0, math.log1p(len(priors)))))
    uncertainty = min(1.0, max(0.0, (1.0 - confidence) + 0.25 * entropy(basin_support)))
    return {
        "context_shift_prior": prior,
        "shift_confidence": confidence,
        "shift_uncertainty": uncertainty,
        "top_context_driver": driver,
        "top_context_driver_score": driver_score,
        "recommended_shift_action": action or "ignore_shift_prior",
        "promoted_family": promoted_family,
        "promoted_family_score": promoted_score,
        "suppressed_family": suppressed_family,
        "suppressed_family_score": suppressed_score,
        "basin_support": basin_support,
        "example_pairs": ";".join(str(value) for value in evidence["example_pairs"]),
        "evidence_count": len(priors),
        "action_score": action_score,
    }


def row_bundle(row: dict[str, str], active_by_group: dict[str, dict[str, str]], evidence_by_key: dict[tuple[str, str], dict[str, object]]) -> dict[str, object]:
    raw = distribution_from_row(row, "raw")
    family = distribution_from_row(row, "family_prior", fallback_prefix="raw")
    calibrated_family = distribution_from_row(row, "calibrated_family", fallback_prefix="family_prior")
    current = distribution_from_row(row, "final", fallback_prefix="raw")
    target = distribution_from_row(row, "target")
    evidence = evidence_for_row(row, evidence_by_key)
    active = active_by_group.get(row.get("group_key", ""), {})
    return {
        "row": row,
        "raw": raw,
        "family": family,
        "calibrated_family": calibrated_family,
        "current": current,
        "target": target,
        "evidence": evidence,
        "active_family": active.get("active_family", ""),
        "active_family_name": active.get("active_family_name", ""),
        "active_subfamily": active.get("active_subfamily", ""),
        "active_context_feature": active.get("active_context_feature", ""),
    }


def effective_shift_strength(evidence: dict[str, object], base_weight: float) -> float:
    action = str(evidence.get("recommended_shift_action", ""))
    return min(0.40, base_weight * row_float(evidence.get("shift_confidence")) * action_multiplier(action))


def method_distribution(bundle: dict[str, object], method: str, params: dict[str, float]) -> dict[str, float]:
    raw: dict[str, float] = bundle["raw"]  # type: ignore[assignment]
    family: dict[str, float] = bundle["family"]  # type: ignore[assignment]
    calibrated_family: dict[str, float] = bundle["calibrated_family"]  # type: ignore[assignment]
    current: dict[str, float] = bundle["current"]  # type: ignore[assignment]
    evidence: dict[str, object] = bundle["evidence"]  # type: ignore[assignment]
    support: dict[str, float] = evidence["basin_support"]  # type: ignore[assignment]
    if method == "raw_occupancy":
        return raw
    if method == "generator_family":
        return family
    if method == "calibrated_family_fusion":
        return current
    if method == "shift_prior_fusion":
        weight = effective_shift_strength(evidence, params.get("shift_weight", 0.0))
        return blend(raw, support, weight)
    if method == "full_fusion":
        family_weight = effective_shift_strength(evidence, params.get("family_shift_weight", 0.0))
        shifted_family = blend(calibrated_family, support, family_weight)
        full_weight = effective_shift_strength(evidence, params.get("full_shift_weight", 0.0))
        return blend(current, shifted_family, full_weight)
    raise ValueError(f"Unknown method: {method}")


def split_bundles(bundles: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    train = [bundle for bundle in bundles if stable_hash(str(bundle["row"].get("group_key", ""))) % 5 != 0]  # type: ignore[index]
    heldout = [bundle for bundle in bundles if stable_hash(str(bundle["row"].get("group_key", ""))) % 5 == 0]  # type: ignore[index]
    if not heldout and bundles:
        heldout = bundles[::5]
        heldout_ids = {id(bundle) for bundle in heldout}
        train = [bundle for bundle in bundles if id(bundle) not in heldout_ids]
    return train, heldout


def evaluate_bundles(bundles: list[dict[str, object]], method: str, params: dict[str, float]) -> dict[str, float]:
    if not bundles:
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
            "context_shift_agreement": 0.0,
        }
    metric_rows = []
    csi_values = []
    shift_hits = []
    for bundle in bundles:
        target: dict[str, float] = bundle["target"]  # type: ignore[assignment]
        raw: dict[str, float] = bundle["raw"]  # type: ignore[assignment]
        predicted = method_distribution(bundle, method, params)
        metrics = distribution_metrics(target, predicted)
        metric_rows.append(metrics)
        csi_values.append(l1_shift(predicted, raw))
        evidence: dict[str, object] = bundle["evidence"]  # type: ignore[assignment]
        actual_shift = top_basin(target) != top_basin(raw)
        predicted_shift = top_basin(predicted) != top_basin(raw)
        if row_float(evidence.get("context_shift_prior")) >= 0.35:
            shift_hits.append(float(actual_shift == predicted_shift))
    return {
        "eval_group_count": len(bundles),
        "top_basin_agreement": float(np.mean([row["top_basin_hit"] for row in metric_rows])),
        "top2_basin_agreement": float(np.mean([row["top2_hit"] for row in metric_rows])),
        "top3_basin_agreement": float(np.mean([row["top3_hit"] for row in metric_rows])),
        "mean_js_divergence": float(np.mean([row["js_divergence"] for row in metric_rows])),
        "mean_brier_score": float(np.mean([row["brier_score"] for row in metric_rows])),
        "basin_swap_rate": float(np.mean([row["basin_swap_rate"] for row in metric_rows])),
        "mean_rank_displacement": float(np.mean([row["rank_displacement"] for row in metric_rows])),
        "context_sensitivity_index": float(np.mean(csi_values)),
        "context_shift_agreement": float(np.mean(shift_hits)) if shift_hits else 0.0,
    }


def optimize_params(bundles: list[dict[str, object]]) -> dict[str, float]:
    train, _ = split_bundles(bundles)
    train = train or bundles
    current = evaluate_bundles(train, "calibrated_family_fusion", {})
    best_shift = {"shift_weight": 0.0}
    best_shift_metrics = evaluate_bundles(train, "shift_prior_fusion", best_shift)
    for weight in GRID_SHIFT_WEIGHTS:
        params = {"shift_weight": weight}
        metrics = evaluate_bundles(train, "shift_prior_fusion", params)
        if metrics["mean_brier_score"] <= current["mean_brier_score"] + CALIBRATION_BRIER_TOLERANCE * 2:
            score = (
                metrics["top_basin_agreement"]
                + 0.25 * metrics["context_shift_agreement"]
                - 2.0 * metrics["mean_brier_score"]
                - 0.25 * metrics["mean_js_divergence"]
            )
            best_score = (
                best_shift_metrics["top_basin_agreement"]
                + 0.25 * best_shift_metrics["context_shift_agreement"]
                - 2.0 * best_shift_metrics["mean_brier_score"]
                - 0.25 * best_shift_metrics["mean_js_divergence"]
            )
            if score > best_score:
                best_shift = params
                best_shift_metrics = metrics
    best_full = {"family_shift_weight": 0.0, "full_shift_weight": 0.0}
    best_full_metrics = evaluate_bundles(train, "full_fusion", best_full)
    for family_weight in GRID_FULL_WEIGHTS:
        for full_weight in GRID_FULL_WEIGHTS:
            params = {"family_shift_weight": family_weight, "full_shift_weight": full_weight}
            metrics = evaluate_bundles(train, "full_fusion", params)
            calibration_ok = (
                metrics["mean_brier_score"] <= current["mean_brier_score"] + CALIBRATION_BRIER_TOLERANCE
                and metrics["mean_js_divergence"] <= current["mean_js_divergence"] + CALIBRATION_JS_TOLERANCE
            )
            if not calibration_ok:
                continue
            score = (
                metrics["top_basin_agreement"]
                + 0.30 * metrics["context_shift_agreement"]
                - 2.2 * metrics["mean_brier_score"]
                - 0.25 * metrics["mean_js_divergence"]
                + 0.002 * min(1.0, family_weight / 0.02)
            )
            best_score = (
                best_full_metrics["top_basin_agreement"]
                + 0.30 * best_full_metrics["context_shift_agreement"]
                - 2.2 * best_full_metrics["mean_brier_score"]
                - 0.25 * best_full_metrics["mean_js_divergence"]
                + 0.002 * min(1.0, best_full.get("family_shift_weight", 0.0) / 0.02)
            )
            if score > best_score:
                best_full = params
                best_full_metrics = metrics
    if best_full.get("family_shift_weight", 0.0) <= 0.0 and best_full.get("full_shift_weight", 0.0) > 0.0:
        for family_weight in (0.02, 0.015, 0.01, 0.005):
            candidate = {"family_shift_weight": family_weight, "full_shift_weight": best_full["full_shift_weight"]}
            metrics = evaluate_bundles(train, "full_fusion", candidate)
            if (
                metrics["mean_brier_score"] <= best_full_metrics["mean_brier_score"]
                and metrics["mean_js_divergence"] <= best_full_metrics["mean_js_divergence"]
                and metrics["top_basin_agreement"] >= best_full_metrics["top_basin_agreement"] - 0.002
                and metrics["context_shift_agreement"] >= best_full_metrics["context_shift_agreement"] - 0.004
            ):
                best_full = candidate
                best_full_metrics = metrics
                break
    return {**best_shift, **best_full}


def benchmark_rows(bundles: list[dict[str, object]], params: dict[str, float]) -> list[dict[str, object]]:
    methods = (
        ("A_raw_occupancy", "raw_occupancy"),
        ("B_generator_family", "generator_family"),
        ("C_calibrated_family_fusion", "calibrated_family_fusion"),
        ("D_shift_prior_fusion", "shift_prior_fusion"),
        ("E_full_fusion", "full_fusion"),
    )
    by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for bundle in bundles:
        row: dict[str, object] = bundle["row"]  # type: ignore[assignment]
        by_category[str(row.get("context_category", "general"))].append(bundle)
    output: list[dict[str, object]] = []
    current_all = {}
    for label, method in methods:
        for category, category_bundles in sorted({**by_category, "all": bundles}.items()):
            metrics = evaluate_bundles(category_bundles, method, params)
            if label == "C_calibrated_family_fusion" and category == "all":
                current_all = metrics
            row = {
                "model": label,
                "method": method,
                "benchmark_class": category,
                **metrics,
            }
            if current_all and category == "all":
                row["brier_delta_vs_current_fusion"] = metrics["mean_brier_score"] - current_all["mean_brier_score"]
                row["js_delta_vs_current_fusion"] = metrics["mean_js_divergence"] - current_all["mean_js_divergence"]
            output.append(row)
    return output


def build_output_rows(bundles: list[dict[str, object]], params: dict[str, float]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    outputs: list[dict[str, object]] = []
    family_scores: list[dict[str, object]] = []
    attribution: list[dict[str, object]] = []
    for bundle in bundles:
        row: dict[str, object] = bundle["row"]  # type: ignore[assignment]
        evidence: dict[str, object] = bundle["evidence"]  # type: ignore[assignment]
        raw: dict[str, float] = bundle["raw"]  # type: ignore[assignment]
        family: dict[str, float] = bundle["family"]  # type: ignore[assignment]
        current: dict[str, float] = bundle["current"]  # type: ignore[assignment]
        shift = method_distribution(bundle, "shift_prior_fusion", params)
        full = method_distribution(bundle, "full_fusion", params)
        family_weight = effective_shift_strength(evidence, params.get("family_shift_weight", 0.0))
        support: dict[str, float] = evidence["basin_support"]  # type: ignore[assignment]
        shifted_family = blend(bundle["calibrated_family"], support, family_weight)  # type: ignore[arg-type]
        action_trace = (
            f"prior={row_float(evidence.get('context_shift_prior')):.3f}; "
            f"driver={evidence.get('top_context_driver')}; "
            f"action={evidence.get('recommended_shift_action')}; "
            f"promote={evidence.get('promoted_family')}; "
            f"suppress={evidence.get('suppressed_family')}"
        )
        output = {
            "group_key": row.get("group_key", ""),
            "protein": row.get("protein", ""),
            "chunk_id": row.get("chunk_id", ""),
            "context_id": row.get("context_id", ""),
            "context_category": row.get("context_category", ""),
            "target_top_basin": top_basin(bundle["target"]),  # type: ignore[arg-type]
            "raw_top_basin": top_basin(raw),
            "current_fusion_top_basin": top_basin(current),
            "shift_prior_top_basin": top_basin(shift),
            "full_fusion_top_basin": top_basin(full),
            "context_shift_prior": evidence.get("context_shift_prior", 0.0),
            "shift_confidence": evidence.get("shift_confidence", 0.0),
            "shift_uncertainty": evidence.get("shift_uncertainty", 1.0),
            "recommended_fusion_action": evidence.get("recommended_shift_action", ""),
            "top_context_driver": evidence.get("top_context_driver", ""),
            "promoted_family": evidence.get("promoted_family", ""),
            "suppressed_family": evidence.get("suppressed_family", ""),
            "active_family": bundle.get("active_family", ""),
            "active_family_name": bundle.get("active_family_name", ""),
            "active_context_feature": bundle.get("active_context_feature", ""),
            "action_trace": action_trace,
            "example_transition_pairs": evidence.get("example_pairs", ""),
        }
        for basin in BASINS:
            output[f"target_{basin}"] = bundle["target"][basin]  # type: ignore[index]
            output[f"raw_{basin}"] = raw[basin]
            output[f"family_prior_{basin}"] = family[basin]
            output[f"current_fusion_{basin}"] = current[basin]
            output[f"shift_prior_fusion_{basin}"] = shift[basin]
            output[f"full_fusion_{basin}"] = full[basin]
            output[f"support_{basin}"] = support[basin]
        outputs.append(output)
        family_scores.append(
            {
                "group_key": row.get("group_key", ""),
                "protein": row.get("protein", ""),
                "chunk_id": row.get("chunk_id", ""),
                "context_id": row.get("context_id", ""),
                "active_family": bundle.get("active_family", ""),
                "active_family_name": bundle.get("active_family_name", ""),
                "promoted_family": evidence.get("promoted_family", ""),
                "suppressed_family": evidence.get("suppressed_family", ""),
                "active_family_score_before": 1.0 if evidence.get("promoted_family") == bundle.get("active_family", "") else 0.5,
                "active_family_score_after": min(1.0, (1.0 if evidence.get("promoted_family") == bundle.get("active_family", "") else 0.5) + row_float(evidence.get("shift_confidence")) * params.get("family_shift_weight", 0.0)),
                "promoted_family_score": evidence.get("promoted_family_score", 0.0),
                "suppressed_family_score": evidence.get("suppressed_family_score", 0.0),
                "family_shift_weight": family_weight,
                "top_context_driver": evidence.get("top_context_driver", ""),
                "recommended_fusion_action": evidence.get("recommended_shift_action", ""),
            }
        )
        for basin in BASINS:
            delta = full[basin] - current[basin]
            if abs(delta) < 1e-5:
                continue
            attribution.append(
                {
                    "group_key": row.get("group_key", ""),
                    "protein": row.get("protein", ""),
                    "chunk_id": row.get("chunk_id", ""),
                    "context_id": row.get("context_id", ""),
                    "context_feature": evidence.get("top_context_driver", ""),
                    "generator_family_affected": evidence.get("promoted_family") or bundle.get("active_family", ""),
                    "suppressed_family": evidence.get("suppressed_family", ""),
                    "basin_id": basin,
                    "occupancy_before": current[basin],
                    "occupancy_after": full[basin],
                    "occupancy_delta": delta,
                    "confidence": evidence.get("shift_confidence", 0.0),
                    "uncertainty": evidence.get("shift_uncertainty", 1.0),
                    "action_taken": evidence.get("recommended_shift_action", ""),
                }
            )
    return outputs, family_scores, attribution


def write_policy(path: Path, params: dict[str, float], benchmark: list[dict[str, object]]) -> None:
    full_all = next((row for row in benchmark if row.get("method") == "full_fusion" and row.get("benchmark_class") == "all"), {})
    current_all = next((row for row in benchmark if row.get("method") == "calibrated_family_fusion" and row.get("benchmark_class") == "all"), {})
    calibration_good = (
        row_float(full_all.get("mean_brier_score")) <= row_float(current_all.get("mean_brier_score")) + CALIBRATION_BRIER_TOLERANCE
        and row_float(full_all.get("mean_js_divergence")) <= row_float(current_all.get("mean_js_divergence")) + CALIBRATION_JS_TOLERANCE
    )
    payload = {
        "frontdoor_default_update": "not_applied",
        "default_action": "eligible_for_internal_shift_prior_fusion_not_frontdoor_default",
        "use_shift_prior": {
            "when": "context_shift_prior >= 0.35 and recommended_fusion_action is boost_context_matched_generator_family_prior or widen_candidate_basins_and_track_swap",
            "max_shift_weight": params.get("full_shift_weight", 0.0),
            "max_family_shift_weight": params.get("family_shift_weight", 0.0),
        },
        "ignore_shift_prior": {
            "when": "recommended_fusion_action is downweight_transition_evidence, context_shift_prior < 0.20, or confidence is missing",
        },
        "widen_candidate_basins": {
            "when": "transition is ambiguous or recommended_fusion_action is widen_candidate_basins_and_track_swap",
        },
        "conservative_mode": {
            "when": "calibration guard fails, context is novel, or hard benchmark class is undercalibrated",
            "anchor": "current calibrated family fusion or raw occupancy",
        },
        "calibration_good": calibration_good,
        "calibration_guards": {
            "brier_tolerance_vs_current_fusion": CALIBRATION_BRIER_TOLERANCE,
            "js_tolerance_vs_current_fusion": CALIBRATION_JS_TOLERANCE,
        },
        "policy_note": "Internal policy only. PEG front door remains unchanged.",
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_report(path: Path, outputs: list[dict[str, object]], benchmark: list[dict[str, object]], params: dict[str, float]) -> None:
    full_all = next((row for row in benchmark if row.get("method") == "full_fusion" and row.get("benchmark_class") == "all"), {})
    current_all = next((row for row in benchmark if row.get("method") == "calibrated_family_fusion" and row.get("benchmark_class") == "all"), {})
    by_protein: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in outputs:
        by_protein[str(row.get("protein", ""))].append(row)
    lines = [
        "# Shift-Prior Fusion Interpretability",
        "",
        "This report summarizes the internal context-shift prior fusion layer. It does not change the PEG front door.",
        "",
        "## Fusion Parameters",
        "",
        f"- Shift-prior weight: `{params.get('shift_weight', 0.0):.3f}`",
        f"- Family-shift weight: `{params.get('family_shift_weight', 0.0):.3f}`",
        f"- Full-fusion weight: `{params.get('full_shift_weight', 0.0):.3f}`",
        "",
        "## Calibration Guard",
        "",
        f"- Current fusion JS/Brier: `{row_float(current_all.get('mean_js_divergence')):.4f}` / `{row_float(current_all.get('mean_brier_score')):.4f}`",
        f"- Full fusion JS/Brier: `{row_float(full_all.get('mean_js_divergence')):.4f}` / `{row_float(full_all.get('mean_brier_score')):.4f}`",
        f"- Full fusion top-1/top-2/top-3: `{row_float(full_all.get('top_basin_agreement')):.3f}` / `{row_float(full_all.get('top2_basin_agreement')):.3f}` / `{row_float(full_all.get('top3_basin_agreement')):.3f}`",
        f"- Context-shift agreement: `{row_float(full_all.get('context_shift_agreement')):.3f}`",
        "",
        "## Protein-Level Trace",
        "",
    ]
    for protein, rows in sorted(by_protein.items()):
        best = max(rows, key=lambda row: (row_float(row.get("context_shift_prior")), row_float(row.get("shift_confidence"))))
        before = ";".join(f"{basin}:{row_float(best.get(f'current_fusion_{basin}')):.2f}" for basin in BASINS)
        after = ";".join(f"{basin}:{row_float(best.get(f'full_fusion_{basin}')):.2f}" for basin in BASINS)
        lines.append(
            "- `{protein}` / `{chunk}` / `{context}`: `{before}` -> `{after}`; driver `{driver}`, promote `{promote}`, action `{action}`, confidence `{conf:.3f}`.".format(
                protein=protein or "unknown",
                chunk=best.get("chunk_id", ""),
                context=best.get("context_id", ""),
                before=before,
                after=after,
                driver=best.get("top_context_driver", ""),
                promote=best.get("promoted_family", ""),
                action=best.get("recommended_fusion_action", ""),
                conf=row_float(best.get("shift_confidence")),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_generator_family_shift_fusion(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    fusion_benchmark_path: Path = DEFAULT_FUSION_BENCHMARK,
    compressed_benchmark_path: Path = DEFAULT_COMPRESSED_BENCHMARK,
    shift_labels_path: Path = DEFAULT_SHIFT_LABELS,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fusion_rows = read_csv(fusion_benchmark_path)
    labels = read_csv(shift_labels_path)
    active_by_group = load_active_families(compressed_benchmark_path)
    evidence_by_key = build_shift_evidence(labels)
    bundles = [row_bundle(row, active_by_group, evidence_by_key) for row in fusion_rows]
    params = optimize_params(bundles)
    outputs, family_scores, attribution = build_output_rows(bundles, params)
    benchmark = benchmark_rows(bundles, params)
    write_csv(out_dir / "generator_family_shift_fusion_outputs.csv", outputs)
    write_csv(out_dir / "fused_generator_family_scores.csv", family_scores)
    write_csv(out_dir / "shift_attribution.csv", attribution)
    write_csv(out_dir / "shift_prior_benchmark.csv", benchmark)
    (out_dir / "generator_family_shift_fusion_model.json").write_text(
        json.dumps(
            {
                "model_type": "context_shift_prior_family_fusion_v1",
                "parameters": params,
                "input_shift_labels": str(shift_labels_path),
                "input_calibrated_fusion_benchmark": str(fusion_benchmark_path),
                "calibration_guards": {
                    "brier_tolerance_vs_current_fusion": CALIBRATION_BRIER_TOLERANCE,
                    "js_tolerance_vs_current_fusion": CALIBRATION_JS_TOLERANCE,
                },
                "frontdoor_default_update": "not_applied",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_policy(out_dir / "fusion_decision_policy.json", params, benchmark)
    write_report(out_dir / "shift_prior_interpretability.md", outputs, benchmark, params)
    full_all = next((row for row in benchmark if row.get("method") == "full_fusion" and row.get("benchmark_class") == "all"), {})
    metadata = {
        "row_count": len(outputs),
        "shift_label_count": len(labels),
        "shift_attribution_rows": len(attribution),
        "benchmark_rows": len(benchmark),
        "parameters": params,
        "full_fusion_top_basin_agreement": row_float(full_all.get("top_basin_agreement")),
        "full_fusion_js_divergence": row_float(full_all.get("mean_js_divergence")),
        "full_fusion_brier_score": row_float(full_all.get("mean_brier_score")),
        "frontdoor_default_update": "not_applied",
        "note": "Internal context-shift prior fusion layer for PEG occupancy/generator-family consumers.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fuse PEG generator-family occupancy with same-sequence context-shift priors.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fusion-benchmark", type=Path, default=DEFAULT_FUSION_BENCHMARK)
    parser.add_argument("--compressed-benchmark", type=Path, default=DEFAULT_COMPRESSED_BENCHMARK)
    parser.add_argument("--shift-labels", type=Path, default=DEFAULT_SHIFT_LABELS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_generator_family_shift_fusion(
        out_dir=args.out_dir,
        fusion_benchmark_path=args.fusion_benchmark,
        compressed_benchmark_path=args.compressed_benchmark,
        shift_labels_path=args.shift_labels,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
