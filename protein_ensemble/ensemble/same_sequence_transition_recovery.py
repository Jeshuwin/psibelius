from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS
from protein_ensemble.ensemble.generator_family_shift_fusion import (
    distribution_metrics,
    l1_shift,
    normalize,
    top_basin,
)


DEFAULT_OUT_DIR = Path("data/peg_same_sequence_transition_recovery")
DEFAULT_SHIFT_LABELS = Path("data/peg_same_sequence_context_shift_supervision/same_sequence_context_shift_labels.csv")
DEFAULT_SHIFT_FUSION_OUTPUTS = Path("data/peg_generator_family_shift_fusion/generator_family_shift_fusion_outputs.csv")
DEFAULT_ROUTING_DECISIONS = Path("data/peg_fusion_routing/fusion_routing_decisions.csv")
DEFAULT_ROUTING_STRESS = Path("data/peg_fusion_routing_stress/routing_stress_suite.csv")
DEFAULT_ROUTING_FAILURES = Path("data/peg_fusion_routing_stress/routing_failure_analysis.csv")
TOP_K = 5


def normalize_distribution(row: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS})


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def context_family_id(context: object, category: object, driver: object) -> str:
    text = " ".join(str(value or "").lower() for value in (context, category, driver))
    if "antigen" in text or "antibody" in text:
        return "antibody_like_context"
    if "ligand" in text or "apo_holo" in text:
        return "apo_holo_or_ligand_pattern"
    if any(token in text for token in ("thermophile", "halophile", "acidophile", "deep_sea", "lysosomal", "endosomal")):
        return "ecological_or_compartment_context"
    if "metal" in text or "zinc" in text:
        return "metal_support_context"
    if "interface" in text or "inter_chain" in text or "assembly" in text:
        return "interface_or_assembly_context"
    if "redox" in text or "disulfide" in text or "oxidation" in text:
        return "redox_or_disulfide_context"
    if "ph" in text or "acid" in text:
        return "ph_like_context"
    return "stable_or_general_context"


def transition_label_weight(label: object) -> float:
    text = str(label or "")
    if text == "likely_meaningful_context_shift":
        return 1.0
    if text == "ambiguous_shift":
        return 0.55
    if text == "weak_redundant_shift":
        return 0.18
    return 0.04


def directed_candidate(row: dict[str, str], side: str) -> dict[str, object]:
    other = "b" if side == "a" else "a"
    source_context = row.get(f"context_{side}", "")
    target_context = row.get(f"context_{other}", "")
    candidate_id = f"tr_{row.get('pair_id', '')}_{side}_to_{other}"
    context_family = context_family_id(source_context, row.get(f"context_category_{side}", ""), row.get("strongest_context_driver", ""))
    return {
        "candidate_id": candidate_id,
        "pair_id": row.get("pair_id", ""),
        "processed_segment": row.get("processed_segment", ""),
        "protein": row.get("protein", ""),
        "uniprot_id": row.get("uniprot_id", ""),
        "source_context": source_context,
        "target_context": target_context,
        "source_context_category": row.get(f"context_category_{side}", ""),
        "target_context_category": row.get(f"context_category_{other}", ""),
        "context_family": context_family,
        "source_shard": row.get(f"shard_{side}", ""),
        "target_shard": row.get(f"shard_{other}", ""),
        "source_family": row.get(f"family_{side}", ""),
        "target_family": row.get(f"family_{other}", ""),
        "source_subfamily": row.get(f"subfamily_{side}", ""),
        "target_subfamily": row.get(f"subfamily_{other}", ""),
        "source_basin": row.get(f"basin_{side}", ""),
        "target_basin": row.get(f"basin_{other}", ""),
        "transition_significance": row.get("transition_significance", ""),
        "transition_significance_score": row.get("transition_significance_score", ""),
        "context_shift_prior": row.get("context_shift_prior", ""),
        "recommended_fusion_action": row.get("recommended_fusion_action", ""),
        "strongest_context_driver": row.get("strongest_context_driver", ""),
        "occupancy_shift": row.get("occupancy_shift", ""),
        "geometry_shift_score": row.get("geometry_shift_score", ""),
        "context_delta_score": row.get("context_delta_score", ""),
        "generator_family_shift": row.get("generator_family_shift", ""),
        "basin_shift": row.get("basin_shift", ""),
        "shard_delta": row.get("shard_delta", ""),
        "candidate_source": "same_sequence_transition_label",
    }


def build_candidate_indexes(labels: list[dict[str, str]]) -> dict[str, object]:
    exact: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    by_segment: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_context_family: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    by_target_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in labels:
        for side in ("a", "b"):
            candidate = directed_candidate(row, side)
            segment = str(candidate.get("processed_segment", ""))
            context = str(candidate.get("source_context", ""))
            family = str(candidate.get("context_family", ""))
            target_family = str(candidate.get("target_family", ""))
            exact[(segment, context)].append(candidate)
            by_segment[segment].append(candidate)
            by_context_family[(segment, family)].append(candidate)
            if target_family:
                by_target_family[target_family].append(candidate)
    return {
        "exact": exact,
        "by_segment": by_segment,
        "by_context_family": by_context_family,
        "by_target_family": by_target_family,
    }


def candidate_basin_support(row: dict[str, str], basin: str) -> float:
    full = normalize_distribution(row, "full_fusion")
    shift = normalize_distribution(row, "shift_prior_fusion")
    current = normalize_distribution(row, "current_fusion")
    support = normalize({basin_id: row_float(row.get(f"support_{basin_id}")) for basin_id in BASINS})
    return 0.34 * full.get(basin, 0.0) + 0.24 * shift.get(basin, 0.0) + 0.22 * current.get(basin, 0.0) + 0.20 * support.get(basin, 0.0)


def family_match(candidate: dict[str, object], row: dict[str, str]) -> float:
    target_family = str(candidate.get("target_family", ""))
    source_family = str(candidate.get("source_family", ""))
    active_family = str(row.get("active_family", ""))
    promoted_family = str(row.get("promoted_family", ""))
    suppressed_family = str(row.get("suppressed_family", ""))
    if target_family and target_family == promoted_family:
        return 1.0
    if target_family and target_family == active_family:
        return 0.75
    if source_family and source_family == suppressed_family:
        return 0.45
    if target_family and promoted_family and target_family.split("_")[:1] == promoted_family.split("_")[:1]:
        return 0.20
    return 0.0


def score_candidate(candidate: dict[str, object], row: dict[str, str], retrieval_scope: str) -> tuple[float, str]:
    context = str(row.get("context_id", ""))
    category = str(row.get("context_category", ""))
    driver = str(row.get("top_context_driver", ""))
    query_family = context_family_id(context, category, driver)
    exact_context = float(candidate.get("source_context") == context)
    context_family_match = float(candidate.get("context_family") == query_family)
    driver_match = float(candidate.get("strongest_context_driver") == driver and driver not in {"", "none"})
    basin = str(candidate.get("target_basin", ""))
    basin_support = candidate_basin_support(row, basin)
    label_score = transition_label_weight(candidate.get("transition_significance"))
    candidate_prior = max(row_float(candidate.get("context_shift_prior")), row_float(candidate.get("transition_significance_score")))
    action = str(candidate.get("recommended_fusion_action", ""))
    action_score = 0.08 if action == "boost_context_matched_generator_family_prior" else 0.05 if action == "widen_candidate_basins_and_track_swap" else 0.02
    score = (
        0.20 * exact_context
        + 0.08 * context_family_match
        + 0.08 * driver_match
        + 0.18 * basin_support
        + 0.14 * family_match(candidate, row)
        + 0.14 * label_score
        + 0.10 * candidate_prior
        + 0.04 * min(1.0, row_float(candidate.get("occupancy_shift")) * 5.0)
        + 0.02 * min(1.0, row_float(candidate.get("geometry_shift_score")))
        + action_score
    )
    if retrieval_scope == "exact_context":
        score += 0.04
    elif retrieval_scope == "same_context_family":
        score += 0.02
    elif retrieval_scope == "same_segment":
        score -= 0.03
    elif retrieval_scope == "family_neighbor":
        score -= 0.05
    reason = (
        f"scope={retrieval_scope}; exact_context={exact_context:.0f}; "
        f"context_family_match={context_family_match:.0f}; driver_match={driver_match:.0f}; "
        f"basin_support={basin_support:.3f}; family_match={family_match(candidate, row):.2f}; "
        f"label={candidate.get('transition_significance')}"
    )
    return max(0.0, score), reason


def fallback_candidate(row: dict[str, str], source: str) -> dict[str, object]:
    full = normalize_distribution(row, "full_fusion")
    basin = top_basin(full)
    family = row.get("promoted_family") or row.get("active_family", "")
    return {
        "candidate_id": f"fallback_{stable_hash(row.get('group_key', '')) % 10**12:012d}_{source}",
        "pair_id": "",
        "processed_segment": row.get("chunk_id", ""),
        "protein": row.get("protein", ""),
        "uniprot_id": "",
        "source_context": row.get("context_id", ""),
        "target_context": "conservative_fallback_search",
        "source_context_category": row.get("context_category", ""),
        "target_context_category": row.get("context_category", ""),
        "context_family": context_family_id(row.get("context_id", ""), row.get("context_category", ""), row.get("top_context_driver", "")),
        "source_shard": "",
        "target_shard": row.get("active_family", ""),
        "source_family": row.get("active_family", ""),
        "target_family": family,
        "source_subfamily": "",
        "target_subfamily": "",
        "source_basin": row.get("current_fusion_top_basin", ""),
        "target_basin": basin,
        "transition_significance": "ambiguous_shift",
        "transition_significance_score": 0.25,
        "context_shift_prior": row.get("context_shift_prior", ""),
        "recommended_fusion_action": "conservative_fallback_search",
        "strongest_context_driver": row.get("top_context_driver", ""),
        "occupancy_shift": 0.0,
        "geometry_shift_score": 0.0,
        "context_delta_score": 0.0,
        "generator_family_shift": False,
        "basin_shift": row.get("current_fusion_top_basin") != basin,
        "shard_delta": 0.0,
        "candidate_source": source,
    }


def diversify_candidate_order(candidates: list[dict[str, object]], *, diversity_window: int = TOP_K) -> list[dict[str, object]]:
    if len(candidates) <= 2:
        return candidates
    ordered = [candidates[0]]
    used_ids = {str(candidates[0].get("candidate_id", ""))}
    used_basins = {str(candidates[0].get("target_basin", ""))}
    basin_best: dict[str, dict[str, object]] = {}
    for candidate in candidates[1:]:
        basin = str(candidate.get("target_basin", ""))
        if basin not in basin_best:
            basin_best[basin] = candidate
    for basin, candidate in sorted(basin_best.items(), key=lambda item: (-row_float(item[1].get("recovery_score")), item[0])):
        if len(ordered) >= diversity_window:
            break
        cid = str(candidate.get("candidate_id", ""))
        if basin not in used_basins and cid not in used_ids:
            ordered.append(candidate)
            used_ids.add(cid)
            used_basins.add(basin)
    for candidate in candidates[1:]:
        if len(ordered) >= len(candidates):
            break
        cid = str(candidate.get("candidate_id", ""))
        if cid not in used_ids:
            ordered.append(candidate)
            used_ids.add(cid)
    return ordered


def retrieve_candidates(row: dict[str, str], indexes: dict[str, object], *, max_candidates: int = 60) -> tuple[list[dict[str, object]], list[str], bool]:
    segment = str(row.get("chunk_id", ""))
    context = str(row.get("context_id", ""))
    context_family = context_family_id(context, row.get("context_category", ""), row.get("top_context_driver", ""))
    exact = indexes["exact"]  # type: ignore[assignment]
    by_segment = indexes["by_segment"]  # type: ignore[assignment]
    by_context_family = indexes["by_context_family"]  # type: ignore[assignment]
    by_target_family = indexes["by_target_family"]  # type: ignore[assignment]
    scoped: list[tuple[str, dict[str, object]]] = []
    for candidate in exact.get((segment, context), []):
        scoped.append(("exact_context", candidate))
    expand = len(scoped) < 5 or row_float(row.get("shift_uncertainty")) >= 0.60 or row_float(row.get("context_shift_prior")) < 0.35
    if expand:
        for candidate in by_context_family.get((segment, context_family), []):
            scoped.append(("same_context_family", candidate))
        for candidate in by_segment.get(segment, []):
            scoped.append(("same_segment", candidate))
        for family in (row.get("promoted_family", ""), row.get("active_family", "")):
            for candidate in by_target_family.get(family, [])[:80]:
                if candidate.get("processed_segment") == segment:
                    scoped.append(("family_neighbor", candidate))
    seen: set[str] = set()
    scored: list[dict[str, object]] = []
    reasons: list[str] = []
    for scope, candidate in scoped:
        cid = str(candidate.get("candidate_id", ""))
        if cid in seen:
            continue
        seen.add(cid)
        score, reason = score_candidate(candidate, row, scope)
        scored.append({**candidate, "retrieval_scope": scope, "recovery_score": score, "recovery_reason": reason})
    if not scored:
        fallback = fallback_candidate(row, "missing_shard_candidate_fallback")
        score, reason = score_candidate(fallback, row, "fallback")
        scored.append({**fallback, "retrieval_scope": "fallback", "recovery_score": score, "recovery_reason": reason})
        expand = True
    scored.sort(key=lambda item: (-row_float(item.get("recovery_score")), str(item.get("candidate_id"))))
    scored = diversify_candidate_order(scored)
    top_score = row_float(scored[0].get("recovery_score")) if scored else 0.0
    second = row_float(scored[1].get("recovery_score")) if len(scored) > 1 else 0.0
    if top_score < 0.48 or top_score - second < 0.04:
        expand = True
        reasons.append("uncertain_or_low_margin_candidate_set")
        fallback = fallback_candidate(row, "conservative_fallback_search")
        score, reason = score_candidate(fallback, row, "fallback")
        if str(fallback.get("candidate_id")) not in seen:
            scored.append({**fallback, "retrieval_scope": "fallback", "recovery_score": score, "recovery_reason": reason})
            scored.sort(key=lambda item: (-row_float(item.get("recovery_score")), str(item.get("candidate_id"))))
            scored = diversify_candidate_order(scored)
    if len(scored) < 5:
        reasons.append("candidate_set_small")
    if expand:
        reasons.append("expanded_to_same_sequence_neighbors")
    return scored[:max_candidates], reasons, expand


def candidate_support_distribution(candidates: list[dict[str, object]], k: int = TOP_K) -> dict[str, float]:
    support = {basin: 0.0 for basin in BASINS}
    for rank, candidate in enumerate(candidates[:k], start=1):
        basin = str(candidate.get("target_basin", ""))
        if basin in support:
            support[basin] += row_float(candidate.get("recovery_score")) / rank
    return normalize(support)


def recovered_distribution(row: dict[str, str], candidates: list[dict[str, object]]) -> dict[str, float]:
    full = normalize_distribution(row, "full_fusion")
    # Candidate recovery is an upstream selector. Until calibrated against a
    # downstream fusion model, it should not overwrite occupancy probabilities.
    return full


def build_recovery_rows(
    fusion_rows: list[dict[str, str]],
    labels: list[dict[str, str]],
    routing_by_key: dict[str, dict[str, str]],
    stress_by_key: dict[str, dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    indexes = build_candidate_indexes(labels)
    summary_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    for row in fusion_rows:
        key = str(row.get("group_key", ""))
        candidates, expansion_reasons, widened = retrieve_candidates(row, indexes)
        target = normalize_distribution(row, "target")
        full = normalize_distribution(row, "full_fusion")
        recovered = recovered_distribution(row, candidates)
        target_top = top_basin(target)
        top_candidates = candidates[:TOP_K]
        target_ranks = [index + 1 for index, candidate in enumerate(candidates) if candidate.get("target_basin") == target_top]
        top1_hit = bool(candidates and candidates[0].get("target_basin") == target_top)
        topk_hit = any(candidate.get("target_basin") == target_top for candidate in top_candidates)
        transition_rank_order = ">".join(str(candidate.get("target_basin", "")) for candidate in top_candidates)
        routing = routing_by_key.get(key, {})
        stress = stress_by_key.get(key, {})
        confidence = row_float(candidates[0].get("recovery_score")) if candidates else 0.0
        full_metrics = distribution_metrics(target, full)
        recovered_metrics = distribution_metrics(target, recovered)
        summary = {
            "group_key": key,
            "protein": row.get("protein", ""),
            "chunk_id": row.get("chunk_id", ""),
            "context_id": row.get("context_id", ""),
            "context_category": row.get("context_category", ""),
            "target_top_basin": target_top,
            "full_fusion_top_basin": top_basin(full),
            "recovered_top_basin": top_basin(recovered),
            "transition_top1_hit": top1_hit,
            "transition_top5_hit": topk_hit,
            "target_transition_rank": target_ranks[0] if target_ranks else "",
            "transition_miss": not topk_hit,
            "candidate_count": len(candidates),
            "candidate_set_widened": widened,
            "candidate_expansion_reasons": ";".join(expansion_reasons),
            "top_candidate_id": candidates[0].get("candidate_id", "") if candidates else "",
            "top_candidate_transition": f"{candidates[0].get('source_basin', '')}->{candidates[0].get('target_basin', '')}" if candidates else "",
            "top_candidate_family_transition": f"{candidates[0].get('source_family', '')}->{candidates[0].get('target_family', '')}" if candidates else "",
            "top_candidate_shard_transition": f"{candidates[0].get('source_shard', '')}->{candidates[0].get('target_shard', '')}" if candidates else "",
            "transition_confidence": confidence,
            "transition_label": candidates[0].get("transition_significance", "") if candidates else "",
            "recovery_rank_order": transition_rank_order,
            "chosen_transition_reason": candidates[0].get("recovery_reason", "") if candidates else "",
            "routing_used": routing.get("chosen_fusion_mode", ""),
            "holdout_reason": stress.get("holdout_reason", ""),
            "unseen_context_family_holdout": stress.get("unseen_context_family_holdout", ""),
            "unseen_sequence_family_holdout": stress.get("unseen_sequence_family_holdout", ""),
            "full_js_divergence": full_metrics["js_divergence"],
            "full_brier_score": full_metrics["brier_score"],
            "recovered_js_divergence": recovered_metrics["js_divergence"],
            "recovered_brier_score": recovered_metrics["brier_score"],
            "full_top_basin_hit": bool(full_metrics["top_basin_hit"]),
            "recovered_top_basin_hit": bool(recovered_metrics["top_basin_hit"]),
            "downstream_csi": l1_shift(recovered, normalize_distribution(row, "raw")),
        }
        for basin in BASINS:
            summary[f"recovered_{basin}"] = recovered[basin]
            summary[f"candidate_support_{basin}"] = candidate_support_distribution(candidates)[basin]
        summary_rows.append(summary)
        for rank, candidate in enumerate(candidates[:15], start=1):
            candidate_rows.append(
                {
                    "group_key": key,
                    "rank": rank,
                    "is_target_basin": candidate.get("target_basin") == target_top,
                    **candidate,
                }
            )
    return summary_rows, candidate_rows


def classify_misread_cause(recovery: dict[str, object], failure: dict[str, str]) -> tuple[str, str]:
    if row_float(recovery.get("candidate_count")) <= 1 and row_float(recovery.get("transition_confidence")) < 0.35:
        return "missing_shard_candidate", "candidate set was empty or fallback dominated"
    if str(recovery.get("transition_miss")).lower() == "true" or recovery.get("transition_miss") is True:
        return "basin_mismatch", "target basin absent from recovered top-k candidates"
    rank = row_float(recovery.get("target_transition_rank"), default=0.0)
    if rank > 1:
        return "bad_retrieval_order", "target transition was recovered but not ranked first"
    if "none" in str(recovery.get("chosen_transition_reason", "")).lower():
        return "context_misparse", "context driver or family information was missing"
    top_transition = str(recovery.get("top_candidate_family_transition", ""))
    if "->" in top_transition:
        left, right = top_transition.split("->", 1)
        if right and right not in str(failure.get("chosen_fusion_mode", "")) and row_float(recovery.get("transition_confidence")) < 0.55:
            return "generator_family_mismatch", "candidate family signal was weak or inconsistent"
    if row_float(failure.get("shift_uncertainty")) < 0.35 and failure.get("chosen_fusion_mode") == "full_fusion":
        return "overconfident_fusion", "fusion confidence was high despite a missed transition"
    if row_float(failure.get("context_shift_prior")) < 0.35:
        return "context_shift_ignored", "context shift prior was too low to force recovery"
    if row_float(recovery.get("transition_confidence")) < 0.50 and ";" in str(recovery.get("candidate_expansion_reasons")):
        return "same_sequence_ambiguity", "many nearby same-sequence candidates had similar support"
    return "basin_mismatch", "top recovered transition still points to the wrong basin"


def build_error_analysis(recovery_rows: list[dict[str, object]], failures: list[dict[str, str]]) -> list[dict[str, object]]:
    recovery_by_key = {str(row.get("group_key", "")): row for row in recovery_rows}
    rows: list[dict[str, object]] = []
    for failure in failures:
        if failure.get("failure_mode") != "same_sequence_transition_misread":
            continue
        recovery = recovery_by_key.get(failure.get("group_key", ""), {})
        cause, explanation = classify_misread_cause(recovery, failure)
        rows.append(
            {
                "group_key": failure.get("group_key", ""),
                "protein": failure.get("protein", ""),
                "chunk_id": failure.get("chunk_id", ""),
                "context_id": failure.get("context_id", ""),
                "context_category": failure.get("context_category", ""),
                "misread_cause": cause,
                "misread_explanation": explanation,
                "original_failure_mode": failure.get("failure_mode", ""),
                "target_top_basin": failure.get("target_top_basin", ""),
                "routed_top_basin": failure.get("routed_top_basin", ""),
                "recovered_top_candidate": recovery.get("top_candidate_transition", ""),
                "recovery_rank_order": recovery.get("recovery_rank_order", ""),
                "target_transition_rank": recovery.get("target_transition_rank", ""),
                "candidate_set_widened": recovery.get("candidate_set_widened", ""),
                "transition_confidence": recovery.get("transition_confidence", ""),
                "holdout_reason": failure.get("holdout_reason", ""),
            }
        )
    return rows


def benchmark_subset(rows: list[dict[str, object]], predicate) -> dict[str, float]:
    subset = [row for row in rows if predicate(row)]
    if not subset:
        return {
            "eval_group_count": 0,
            "transition_top1_accuracy": 0.0,
            "transition_top5_recall": 0.0,
            "transition_miss_rate": 0.0,
            "downstream_basin_agreement": 0.0,
            "downstream_js_divergence": 0.0,
            "downstream_brier_score": 0.0,
            "downstream_csi": 0.0,
            "full_fusion_basin_agreement": 0.0,
            "full_fusion_js_divergence": 0.0,
            "full_fusion_brier_score": 0.0,
        }
    return {
        "eval_group_count": len(subset),
        "transition_top1_accuracy": float(np.mean([float(boolish(row.get("transition_top1_hit"))) for row in subset])),
        "transition_top5_recall": float(np.mean([float(boolish(row.get("transition_top5_hit"))) for row in subset])),
        "transition_miss_rate": float(np.mean([float(boolish(row.get("transition_miss"))) for row in subset])),
        "downstream_basin_agreement": float(np.mean([float(boolish(row.get("recovered_top_basin_hit"))) for row in subset])),
        "downstream_js_divergence": float(np.mean([row_float(row.get("recovered_js_divergence")) for row in subset])),
        "downstream_brier_score": float(np.mean([row_float(row.get("recovered_brier_score")) for row in subset])),
        "downstream_csi": float(np.mean([row_float(row.get("downstream_csi")) for row in subset])),
        "full_fusion_basin_agreement": float(np.mean([float(boolish(row.get("full_top_basin_hit"))) for row in subset])),
        "full_fusion_js_divergence": float(np.mean([row_float(row.get("full_js_divergence")) for row in subset])),
        "full_fusion_brier_score": float(np.mean([row_float(row.get("full_brier_score")) for row in subset])),
    }


def build_recovery_benchmark(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    suites = [
        ("all", lambda row: True),
        ("same_sequence_explorer", lambda row: row_float(row.get("candidate_count")) > 0),
        ("fold_switchers", lambda row: str(row.get("context_category")) == "fold_switcher_or_switching" or "2N0A" in str(row.get("protein")) or "XCL" in str(row.get("protein"))),
        ("apo_holo_pairs", lambda row: str(row.get("context_category")) == "apo_holo_or_ligand"),
        ("hard_benchmark", lambda row: str(row.get("context_category")) == "hard_benchmark"),
        ("unseen_context_family", lambda row: boolish(row.get("unseen_context_family_holdout"))),
        ("unseen_sequence_family", lambda row: boolish(row.get("unseen_sequence_family_holdout"))),
    ]
    return [{"benchmark_suite": name, **benchmark_subset(rows, predicate)} for name, predicate in suites]


def build_recovery_policy(benchmark: list[dict[str, object]], errors: list[dict[str, object]]) -> dict[str, object]:
    all_row = next((row for row in benchmark if row.get("benchmark_suite") == "all"), {})
    unseen_seq = next((row for row in benchmark if row.get("benchmark_suite") == "unseen_sequence_family"), {})
    error_counts = Counter(str(row.get("misread_cause")) for row in errors)
    routing_classes = {
        "eligible_for_routing": ["unseen_sequence_family", "fold_switchers", "apo_holo_pairs"],
        "conservative_widening": ["hard_benchmark", "unseen_context_family"],
        "skip_routing": ["stable_or_general_context_with_low_shift_prior"],
        "transition_recovery_first": ["fold_switcher_or_switching", "apo_holo_or_ligand", "high_context_shift_prior", "same_sequence_transition_misread"],
    }
    if row_float(all_row.get("transition_top5_recall")) >= 0.80 and row_float(unseen_seq.get("transition_top5_recall")) >= 0.80:
        recommendation = "use_transition_recovery_as_optional_upstream_candidate_selector"
    else:
        recommendation = "keep_transition_recovery_shadow_until_topk_recall_improves"
    return {
        "frontdoor_default_update": "not_applied",
        "recommendation": recommendation,
        "routing_context_classes": routing_classes,
        "error_counts": dict(error_counts),
        "integration_contract": {
            "generator_family_shift_fusion": "consume top recovered family/basin candidates as optional support priors",
            "shift_prior_fusion": "use transition_confidence and recovery_rank_order before applying shift prior",
            "occupancy_model": "use recovered candidate basin support as an auxiliary feature, not a replacement probability",
            "routing_policy": "route through transition recovery first for eligible context classes",
        },
    }


def write_report(
    path: Path,
    recovery_rows: list[dict[str, object]],
    candidate_rows: list[dict[str, object]],
    errors: list[dict[str, object]],
    benchmark: list[dict[str, object]],
    policy: dict[str, object],
) -> None:
    lines = [
        "# Same-Sequence Transition Recovery Report",
        "",
        "This layer ranks same-sequence shard, generator-family, and basin transition candidates before fusion. It is an upstream candidate selector; the PEG front door remains unchanged.",
        "",
        "## Recommendation",
        "",
        f"- `{policy.get('recommendation')}`",
        "",
        "## Recovery Benchmark",
        "",
    ]
    for row in benchmark:
        lines.append(
            "- `{suite}`: top-1 `{top1:.3f}`, top-5 recall `{top5:.3f}`, miss `{miss:.3f}`, downstream top-1 `{down:.3f}`, JS/Brier `{js:.4f}` / `{brier:.4f}`.".format(
                suite=row.get("benchmark_suite", ""),
                top1=row_float(row.get("transition_top1_accuracy")),
                top5=row_float(row.get("transition_top5_recall")),
                miss=row_float(row.get("transition_miss_rate")),
                down=row_float(row.get("downstream_basin_agreement")),
                js=row_float(row.get("downstream_js_divergence")),
                brier=row_float(row.get("downstream_brier_score")),
            )
        )
    lines.extend(["", "## Misread Error Types", ""])
    for cause, count in Counter(str(row.get("misread_cause")) for row in errors).most_common():
        lines.append(f"- `{cause}`: `{count}`")
    lines.extend(["", "## Example Recovered Transitions", ""])
    for row in sorted(recovery_rows, key=lambda item: (-row_float(item.get("transition_confidence")), str(item.get("protein"))))[:35]:
        lines.append(
            "- `{protein}` / `{context}`: `{transition}` ranked `{rank}`; target `{target}`, widened `{widened}`, routing `{routing}`, reason `{reason}`.".format(
                protein=row.get("protein", ""),
                context=row.get("context_id", ""),
                transition=row.get("top_candidate_transition", ""),
                rank=row.get("recovery_rank_order", ""),
                target=row.get("target_top_basin", ""),
                widened=row.get("candidate_set_widened", ""),
                routing=row.get("routing_used", ""),
                reason=row.get("chosen_transition_reason", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Integration Notes",
            "",
            "- Feed `candidate_support_*` and `transition_confidence` into generator-family shift fusion as optional upstream support.",
            "- Use `candidate_set_widened` to decide whether routing should keep alternate basins open.",
            "- Use `transition_misread_error_analysis.csv` to prioritize better retrieval and context parsing.",
            "- Do not replace calibrated occupancy probabilities with recovered candidates directly.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_transition_recovery(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    shift_labels_path: Path = DEFAULT_SHIFT_LABELS,
    shift_fusion_outputs_path: Path = DEFAULT_SHIFT_FUSION_OUTPUTS,
    routing_decisions_path: Path = DEFAULT_ROUTING_DECISIONS,
    routing_stress_path: Path = DEFAULT_ROUTING_STRESS,
    routing_failures_path: Path = DEFAULT_ROUTING_FAILURES,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = read_csv(shift_labels_path)
    fusion_rows = read_csv(shift_fusion_outputs_path)
    routing = read_csv(routing_decisions_path)
    stress = read_csv(routing_stress_path)
    failures = read_csv(routing_failures_path)
    routing_by_key = {row.get("group_key", ""): row for row in routing}
    stress_by_key = {row.get("group_key", ""): row for row in stress}
    recovery_rows, candidate_rows = build_recovery_rows(fusion_rows, labels, routing_by_key, stress_by_key)
    errors = build_error_analysis(recovery_rows, failures)
    benchmark = build_recovery_benchmark(recovery_rows)
    policy = build_recovery_policy(benchmark, errors)
    write_csv(out_dir / "transition_recovery_outputs.csv", recovery_rows)
    write_csv(out_dir / "transition_recovery_candidates.csv", candidate_rows)
    write_csv(out_dir / "transition_misread_error_analysis.csv", errors)
    write_csv(out_dir / "transition_recovery_benchmark.csv", benchmark)
    (out_dir / "transition_recovery_policy.json").write_text(json.dumps(policy, indent=2, sort_keys=True), encoding="utf-8")
    write_report(out_dir / "transition_recovery_report.md", recovery_rows, candidate_rows, errors, benchmark, policy)
    all_row = next((row for row in benchmark if row.get("benchmark_suite") == "all"), {})
    metadata = {
        "recovery_row_count": len(recovery_rows),
        "candidate_row_count": len(candidate_rows),
        "misread_error_rows": len(errors),
        "transition_top1_accuracy": row_float(all_row.get("transition_top1_accuracy")),
        "transition_top5_recall": row_float(all_row.get("transition_top5_recall")),
        "transition_miss_rate": row_float(all_row.get("transition_miss_rate")),
        "recommendation": policy.get("recommendation"),
        "frontdoor_default_update": "not_applied",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG same-sequence transition recovery candidates.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shift-labels", type=Path, default=DEFAULT_SHIFT_LABELS)
    parser.add_argument("--shift-fusion-outputs", type=Path, default=DEFAULT_SHIFT_FUSION_OUTPUTS)
    parser.add_argument("--routing-decisions", type=Path, default=DEFAULT_ROUTING_DECISIONS)
    parser.add_argument("--routing-stress", type=Path, default=DEFAULT_ROUTING_STRESS)
    parser.add_argument("--routing-failures", type=Path, default=DEFAULT_ROUTING_FAILURES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_transition_recovery(
        out_dir=args.out_dir,
        shift_labels_path=args.shift_labels,
        shift_fusion_outputs_path=args.shift_fusion_outputs,
        routing_decisions_path=args.routing_decisions,
        routing_stress_path=args.routing_stress,
        routing_failures_path=args.routing_failures,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
