from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS
from protein_ensemble.ensemble.fusion_routing import ROUTING_MODES, final_rank_order, top_gap
from protein_ensemble.ensemble.generator_family_shift_fusion import (
    distribution_metrics,
    l1_shift,
    normalize,
    top_basin,
)


DEFAULT_OUT_DIR = Path("data/peg_fusion_routing_stress")
DEFAULT_SHIFT_FUSION_OUTPUTS = Path("data/peg_generator_family_shift_fusion/generator_family_shift_fusion_outputs.csv")
DEFAULT_ROUTING_DECISIONS = Path("data/peg_fusion_routing/fusion_routing_decisions.csv")
DEFAULT_ROUTING_FEATURES = Path("data/peg_fusion_routing/fusion_routing_features.csv")

FIXED_MODE_PREFIXES = {
    "raw_calibrated_occupancy": "raw",
    "family_fusion": "current_fusion",
    "shift_prior_fusion": "shift_prior_fusion",
    "full_fusion": "full_fusion",
}
EVAL_MODE_NAMES = tuple(FIXED_MODE_PREFIXES) + ("routed_fusion",)


def distribution_from_row(row: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS})


def routed_distribution(decision: dict[str, object]) -> dict[str, float]:
    return normalize({basin: row_float(decision.get(f"final_{basin}")) for basin in BASINS})


def joined_key(row: dict[str, object]) -> str:
    return str(row.get("group_key", ""))


def classify_context_family(row: dict[str, object], decision: dict[str, object]) -> tuple[str, str]:
    category = str(row.get("context_category", "general"))
    context_id = str(row.get("context_id", "unknown"))
    driver = str(row.get("top_context_driver", decision.get("key_context_feature", "none")))
    active_feature = str(row.get("active_context_feature", ""))
    if category == "antibody" or "antigen" in context_id:
        broad = "antibody_like_context"
    elif category == "apo_holo_or_ligand" or "ligand" in driver:
        broad = "apo_holo_or_ligand_pattern"
    elif category == "extreme_or_compartment" or any(token in context_id for token in ("thermophile", "halophile", "acidophile", "deep_sea", "lysosomal", "endosomal")):
        broad = "ecological_or_compartment_context"
    elif "metal" in driver or "metal" in active_feature:
        broad = "metal_support_context"
    elif "interface" in driver or "inter_chain" in driver or "assembly" in driver:
        broad = "interface_or_assembly_context"
    elif "redox" in driver or "oxidation" in driver or "disulfide" in driver:
        broad = "redox_or_disulfide_context"
    elif "pH" in driver or "acid" in context_id:
        broad = "ph_like_context"
    else:
        broad = "stable_or_general_context"
    detailed = f"{broad}|{category}|{context_id}|{driver}|{active_feature}"
    return broad, detailed


def classify_sequence_family(row: dict[str, object]) -> tuple[str, str]:
    protein = str(row.get("protein", "unknown"))
    chunk = str(row.get("chunk_id", "unknown"))
    active_family = str(row.get("active_family", "unknown_family"))
    promoted_family = str(row.get("promoted_family", ""))
    chunk_root = chunk.split("_", 1)[0]
    broad = f"{protein}|{chunk_root}"
    detailed = f"{protein}|{chunk}|active={active_family}|promoted={promoted_family}"
    return broad, detailed


def holdout_flag(value: str, modulus: int = 5) -> bool:
    return stable_hash(value) % modulus == 0


def stress_membership(row: dict[str, object], decision: dict[str, object], features: dict[str, object]) -> dict[str, object]:
    context_family, context_detail = classify_context_family(row, decision)
    sequence_family, sequence_detail = classify_sequence_family(row)
    generator_family = str(row.get("active_family", ""))
    context_holdout = holdout_flag(context_detail, 5)
    sequence_holdout = holdout_flag(sequence_detail, 5) or holdout_flag(generator_family, 7)
    hard_class = str(row.get("context_category", "")) in {"hard_benchmark", "extreme_or_compartment"}
    combined = (context_holdout and sequence_holdout) or (hard_class and (context_holdout or sequence_holdout))
    return {
        "context_family": context_family,
        "context_family_id": context_detail,
        "sequence_family": sequence_family,
        "sequence_family_id": sequence_detail,
        "generator_family_id": generator_family,
        "unseen_context_family_holdout": context_holdout,
        "unseen_sequence_family_holdout": sequence_holdout,
        "combined_hard_holdout": combined,
        "standard_heldout": not context_holdout and not sequence_holdout,
        "holdout_reason": ";".join(
            reason
            for reason, enabled in (
                ("context_family", context_holdout),
                ("sequence_or_generator_family", sequence_holdout),
                ("hard_context_class", hard_class),
            )
            if enabled
        )
        or "standard",
        "context_novelty": row_float(features.get("context_novelty")),
        "sequence_novelty": row_float(features.get("sequence_novelty")),
    }


def build_stress_suite_rows(
    fusion_rows: list[dict[str, str]],
    decisions_by_key: dict[str, dict[str, str]],
    features_by_key: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in fusion_rows:
        key = joined_key(row)
        decision = decisions_by_key.get(key, {})
        features = features_by_key.get(key, {})
        membership = stress_membership(row, decision, features)
        rows.append(
            {
                "group_key": key,
                "protein": row.get("protein", ""),
                "chunk_id": row.get("chunk_id", ""),
                "context_id": row.get("context_id", ""),
                "context_category": row.get("context_category", ""),
                "chosen_fusion_mode": decision.get("chosen_fusion_mode", ""),
                "routing_reason": decision.get("routing_reason", ""),
                "uncertainty_level": decision.get("uncertainty_level", ""),
                "key_context_feature": decision.get("key_context_feature", ""),
                "basins_widened": decision.get("basins_widened", ""),
                "final_ensemble_rank_order": decision.get("final_ensemble_rank_order", ""),
                "context_shift_prior": row.get("context_shift_prior", ""),
                "shift_confidence": row.get("shift_confidence", ""),
                "shift_uncertainty": row.get("shift_uncertainty", ""),
                "recommended_fusion_action": row.get("recommended_fusion_action", ""),
                "active_family": row.get("active_family", ""),
                "promoted_family": row.get("promoted_family", ""),
                "suppressed_family": row.get("suppressed_family", ""),
                **membership,
            }
        )
    return rows


def suites_for_row(stress_row: dict[str, object]) -> list[str]:
    suites = ["all"]
    if str(stress_row.get("standard_heldout")).lower() == "true" or stress_row.get("standard_heldout") is True:
        suites.append("standard_heldout")
    if str(stress_row.get("unseen_context_family_holdout")).lower() == "true" or stress_row.get("unseen_context_family_holdout") is True:
        suites.append("unseen_context_family")
    if str(stress_row.get("unseen_sequence_family_holdout")).lower() == "true" or stress_row.get("unseen_sequence_family_holdout") is True:
        suites.append("unseen_sequence_family")
    if str(stress_row.get("combined_hard_holdout")).lower() == "true" or stress_row.get("combined_hard_holdout") is True:
        suites.append("combined_hard_holdout")
    return suites


def method_distribution(row: dict[str, object], decision: dict[str, object], mode: str) -> dict[str, float]:
    if mode == "routed_fusion":
        return routed_distribution(decision)
    prefix = FIXED_MODE_PREFIXES[mode]
    return distribution_from_row(row, prefix)


def evaluate_subset(
    fusion_rows: list[dict[str, str]],
    decisions_by_key: dict[str, dict[str, str]],
    selected_keys: set[str],
    mode: str,
) -> dict[str, float]:
    metric_rows: list[dict[str, float]] = []
    csi_values: list[float] = []
    shift_hits: list[float] = []
    for row in fusion_rows:
        key = joined_key(row)
        if key not in selected_keys:
            continue
        decision = decisions_by_key.get(key, {})
        target = distribution_from_row(row, "target")
        raw = distribution_from_row(row, "raw")
        predicted = method_distribution(row, decision, mode)
        metric_rows.append(distribution_metrics(target, predicted))
        csi_values.append(l1_shift(predicted, raw))
        actual_shift = top_basin(target) != top_basin(raw)
        predicted_shift = top_basin(predicted) != top_basin(raw)
        if row_float(row.get("context_shift_prior")) >= 0.35:
            shift_hits.append(float(actual_shift == predicted_shift))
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
            "context_shift_agreement": 0.0,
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
        "context_shift_agreement": float(np.mean(shift_hits)) if shift_hits else 0.0,
    }


def build_stress_benchmark(
    fusion_rows: list[dict[str, str]],
    decisions_by_key: dict[str, dict[str, str]],
    stress_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    suite_keys: dict[str, set[str]] = defaultdict(set)
    for row in stress_rows:
        for suite in suites_for_row(row):
            suite_keys[suite].add(str(row.get("group_key", "")))
    output: list[dict[str, object]] = []
    for suite in ("all", "standard_heldout", "unseen_context_family", "unseen_sequence_family", "combined_hard_holdout"):
        keys = suite_keys.get(suite, set())
        for mode in EVAL_MODE_NAMES:
            output.append({"benchmark_suite": suite, "model": mode, **evaluate_subset(fusion_rows, decisions_by_key, keys, mode)})
    return output


def classify_failure(row: dict[str, str], decision: dict[str, str]) -> tuple[str, str]:
    target = distribution_from_row(row, "target")
    raw = distribution_from_row(row, "raw")
    family = distribution_from_row(row, "current_fusion")
    shift = distribution_from_row(row, "shift_prior_fusion")
    full = distribution_from_row(row, "full_fusion")
    routed = routed_distribution(decision)
    mode = str(decision.get("chosen_fusion_mode", ""))
    target_top = top_basin(target)
    routed_top = top_basin(routed)
    full_top = top_basin(full)
    raw_top = top_basin(raw)
    alternative_correct = [
        name
        for name, probs in (
            ("raw_calibrated_occupancy", raw),
            ("family_fusion", family),
            ("shift_prior_fusion", shift),
            ("full_fusion", full),
        )
        if top_basin(probs) == target_top
    ]
    routed_metrics = distribution_metrics(target, routed)
    full_metrics = distribution_metrics(target, full)
    if routed_top == target_top and routed_metrics["brier_score"] <= full_metrics["brier_score"] + 0.0005:
        return "not_failure", "routed top basin matches target or calibration is not worse"
    uncertainty = row_float(decision.get("shift_uncertainty"))
    gap = top_gap(routed)
    if routed_top != target_top and gap > 0.12 and uncertainty < 0.4:
        return "overconfident", "wrong top basin with high routed margin and low uncertainty"
    if mode in {"family_fusion", "raw_calibrated_occupancy", "conservative_mode"} and full_top == target_top and routed_top != target_top:
        return "too_conservative", "router avoided full fusion even though full fusion had the target top basin"
    if mode == "widen_candidate_basins" and routed_top != target_top:
        return "widened_too_much", "basin widening did not preserve the correct top basin"
    if row_float(decision.get("context_novelty")) > 0.5 and mode == "full_fusion" and routed_top != target_top:
        return "context_novelty_not_detected", "novel context routed to full fusion and missed top basin"
    if row_float(row.get("context_shift_prior")) >= 0.7 and routed_top != target_top and raw_top == target_top:
        return "same_sequence_transition_misread", "high same-sequence shift prior moved away from the raw correct basin"
    if routed_metrics["brier_score"] > full_metrics["brier_score"] + 0.0007:
        return "calibration_drift", "routed Brier worse than full fusion beyond tolerance"
    if routed_top != target_top:
        if alternative_correct:
            return "wrong_fusion_mode_chosen", f"alternative mode(s) matched target top basin: {';'.join(alternative_correct)}"
        return "same_sequence_transition_misread", "all available routed/fusion modes missed the target top basin"
    return "calibration_drift", "top basin is correct but routed calibration underperforms"


def build_failure_rows(
    fusion_rows: list[dict[str, str]],
    decisions_by_key: dict[str, dict[str, str]],
    stress_by_key: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []
    for row in fusion_rows:
        key = joined_key(row)
        decision = decisions_by_key.get(key, {})
        failure, explanation = classify_failure(row, decision)
        if failure == "not_failure":
            continue
        target = distribution_from_row(row, "target")
        routed = routed_distribution(decision)
        full = distribution_from_row(row, "full_fusion")
        raw = distribution_from_row(row, "raw")
        stress = stress_by_key.get(key, {})
        failures.append(
            {
                "group_key": key,
                "protein": row.get("protein", ""),
                "chunk_id": row.get("chunk_id", ""),
                "context_id": row.get("context_id", ""),
                "context_category": row.get("context_category", ""),
                "chosen_fusion_mode": decision.get("chosen_fusion_mode", ""),
                "failure_mode": failure,
                "failure_explanation": explanation,
                "target_top_basin": top_basin(target),
                "routed_top_basin": top_basin(routed),
                "full_fusion_top_basin": top_basin(full),
                "raw_top_basin": top_basin(raw),
                "routed_brier": distribution_metrics(target, routed)["brier_score"],
                "full_brier": distribution_metrics(target, full)["brier_score"],
                "context_shift_prior": row.get("context_shift_prior", ""),
                "shift_confidence": row.get("shift_confidence", ""),
                "shift_uncertainty": row.get("shift_uncertainty", ""),
                "holdout_reason": stress.get("holdout_reason", ""),
                "context_family": stress.get("context_family", ""),
                "sequence_family": stress.get("sequence_family", ""),
                "final_rank_order": decision.get("final_ensemble_rank_order", final_rank_order(routed)),
            }
        )
    return failures


def row_for(benchmark: list[dict[str, object]], suite: str, model: str) -> dict[str, object]:
    return next((row for row in benchmark if row.get("benchmark_suite") == suite and row.get("model") == model), {})


def build_policy_gate(benchmark: list[dict[str, object]], failures: list[dict[str, object]]) -> dict[str, object]:
    suites = ("all", "standard_heldout", "unseen_context_family", "unseen_sequence_family", "combined_hard_holdout")
    suite_policies: list[dict[str, object]] = []
    class_disabled: list[str] = []
    class_optional: list[str] = []
    for suite in suites:
        routed = row_for(benchmark, suite, "routed_fusion")
        full = row_for(benchmark, suite, "full_fusion")
        family = row_for(benchmark, suite, "family_fusion")
        count = int(row_float(routed.get("eval_group_count")))
        if count == 0:
            status = "insufficient_data"
            reason = "no rows in stress suite"
        else:
            routed_top = row_float(routed.get("top_basin_agreement"))
            full_top = row_float(full.get("top_basin_agreement"))
            routed_brier = row_float(routed.get("mean_brier_score"))
            full_brier = row_float(full.get("mean_brier_score"))
            routed_js = row_float(routed.get("mean_js_divergence"))
            full_js = row_float(full.get("mean_js_divergence"))
            if routed_top >= full_top + 0.005 and routed_brier <= full_brier + 0.0003 and routed_js <= full_js + 0.0008:
                status = "eligible_for_optional_path"
                reason = "routed fusion improves top-1 while preserving calibration"
                class_optional.append(suite)
            elif routed_top >= full_top - 0.002 and routed_brier <= full_brier + 0.0004 and routed_js <= full_js + 0.0008:
                status = "shadow_only_monitor"
                reason = "routed fusion preserves calibration but is not clearly better"
            else:
                status = "disable_for_suite"
                reason = "routed fusion underperforms calibration or top-basin guard"
                class_disabled.append(suite)
        suite_policies.append(
            {
                "benchmark_suite": suite,
                "policy_status": status,
                "reason": reason,
                "eval_group_count": count,
                "routed_top1": row_float(routed.get("top_basin_agreement")),
                "full_top1": row_float(full.get("top_basin_agreement")),
                "family_top1": row_float(family.get("top_basin_agreement")),
                "routed_brier": row_float(routed.get("mean_brier_score")),
                "full_brier": row_float(full.get("mean_brier_score")),
                "routed_js": row_float(routed.get("mean_js_divergence")),
                "full_js": row_float(full.get("mean_js_divergence")),
            }
        )
    failure_counts = Counter(str(row.get("failure_mode")) for row in failures)
    if class_disabled:
        recommendation = "keep_routing_shadow_only_with_disabled_stress_classes"
    elif "all" in class_optional and "unseen_context_family" in class_optional and "unseen_sequence_family" in class_optional:
        recommendation = "promote_routing_to_default_internal_path"
    elif class_optional:
        recommendation = "keep_routing_optional_for_specific_context_classes"
    else:
        recommendation = "keep_routing_shadow_only"
    return {
        "frontdoor_default_update": "not_applied",
        "recommendation": recommendation,
        "suite_policies": suite_policies,
        "disabled_suites": class_disabled,
        "optional_suites": class_optional,
        "failure_counts": dict(failure_counts),
        "conservative_gate": "Do not promote unless routed fusion beats full fusion on all and unseen context/sequence suites while preserving JS/Brier guards.",
    }


def write_report(
    path: Path,
    benchmark: list[dict[str, object]],
    gate: dict[str, object],
    failures: list[dict[str, object]],
    stress_rows: list[dict[str, object]],
) -> None:
    lines = [
        "# Fusion Routing Stress Report",
        "",
        "This stress suite holds out context families and sequence/generator-family proxies to test whether routing is robust beyond the current ordinary benchmark. The PEG front door remains unchanged.",
        "",
        "## Recommendation",
        "",
        f"- `{gate.get('recommendation')}`",
        f"- Gate: {gate.get('conservative_gate')}",
        "",
        "## Stress Benchmark",
        "",
    ]
    for suite in ("all", "standard_heldout", "unseen_context_family", "unseen_sequence_family", "combined_hard_holdout"):
        routed = row_for(benchmark, suite, "routed_fusion")
        full = row_for(benchmark, suite, "full_fusion")
        lines.append(
            "- `{suite}`: routed top-1/JS/Brier `{top:.3f}` / `{js:.4f}` / `{brier:.4f}`; full fusion `{ftop:.3f}` / `{fjs:.4f}` / `{fbrier:.4f}`.".format(
                suite=suite,
                top=row_float(routed.get("top_basin_agreement")),
                js=row_float(routed.get("mean_js_divergence")),
                brier=row_float(routed.get("mean_brier_score")),
                ftop=row_float(full.get("top_basin_agreement")),
                fjs=row_float(full.get("mean_js_divergence")),
                fbrier=row_float(full.get("mean_brier_score")),
            )
        )
    lines.extend(["", "## Policy Gate", ""])
    for policy in gate.get("suite_policies", []):
        lines.append(f"- `{policy['benchmark_suite']}`: `{policy['policy_status']}` because {policy['reason']}.")
    lines.extend(["", "## Failure Modes", ""])
    for mode, count in Counter(str(row.get("failure_mode")) for row in failures).most_common():
        lines.append(f"- `{mode}`: `{count}`")
    lines.extend(["", "## Example Held-Out Decisions", ""])
    for row in stress_rows[:40]:
        if not (row.get("unseen_context_family_holdout") or row.get("unseen_sequence_family_holdout") or row.get("combined_hard_holdout")):
            continue
        lines.append(
            "- `{protein}` / `{context}` / `{suite}`: mode `{mode}`, reason `{reason}`, uncertainty `{unc}`, driver `{driver}`, rank `{rank}`.".format(
                protein=row.get("protein", ""),
                context=row.get("context_id", ""),
                suite=row.get("holdout_reason", ""),
                mode=row.get("chosen_fusion_mode", ""),
                reason=row.get("routing_reason", ""),
                unc=row.get("uncertainty_level", ""),
                driver=row.get("key_context_feature", ""),
                rank=row.get("final_ensemble_rank_order", ""),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_routing_stress_test(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    shift_fusion_outputs_path: Path = DEFAULT_SHIFT_FUSION_OUTPUTS,
    routing_decisions_path: Path = DEFAULT_ROUTING_DECISIONS,
    routing_features_path: Path = DEFAULT_ROUTING_FEATURES,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fusion_rows = read_csv(shift_fusion_outputs_path)
    decisions = read_csv(routing_decisions_path)
    features = read_csv(routing_features_path)
    decisions_by_key = {joined_key(row): row for row in decisions}
    features_by_key = {joined_key(row): row for row in features}
    stress_rows = build_stress_suite_rows(fusion_rows, decisions_by_key, features_by_key)
    stress_by_key = {str(row.get("group_key", "")): row for row in stress_rows}
    benchmark = build_stress_benchmark(fusion_rows, decisions_by_key, stress_rows)
    failures = build_failure_rows(fusion_rows, decisions_by_key, stress_by_key)
    gate = build_policy_gate(benchmark, failures)
    gate_rows = list(gate.get("suite_policies", []))
    write_csv(out_dir / "routing_stress_suite.csv", stress_rows)
    write_csv(out_dir / "routing_stress_benchmark.csv", benchmark)
    write_csv(out_dir / "routing_failure_analysis.csv", failures)
    write_csv(out_dir / "routing_policy_gate.csv", gate_rows)
    (out_dir / "routing_default_policy_gate.json").write_text(json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8")
    write_report(out_dir / "routing_stress_report.md", benchmark, gate, failures, stress_rows)
    metadata = {
        "stress_row_count": len(stress_rows),
        "benchmark_rows": len(benchmark),
        "failure_rows": len(failures),
        "recommendation": gate.get("recommendation"),
        "frontdoor_default_update": "not_applied",
        "suite_counts": {
            suite: sum(suite in suites_for_row(row) for row in stress_rows)
            for suite in ("standard_heldout", "unseen_context_family", "unseen_sequence_family", "combined_hard_holdout")
        },
        "failure_counts": dict(Counter(str(row.get("failure_mode")) for row in failures)),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG fusion routing stress tests and default-policy gate.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shift-fusion-outputs", type=Path, default=DEFAULT_SHIFT_FUSION_OUTPUTS)
    parser.add_argument("--routing-decisions", type=Path, default=DEFAULT_ROUTING_DECISIONS)
    parser.add_argument("--routing-features", type=Path, default=DEFAULT_ROUTING_FEATURES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_routing_stress_test(
        out_dir=args.out_dir,
        shift_fusion_outputs_path=args.shift_fusion_outputs,
        routing_decisions_path=args.routing_decisions,
        routing_features_path=args.routing_features,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
