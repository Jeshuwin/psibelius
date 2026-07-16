from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS
from protein_ensemble.ensemble.generator_family_shift_fusion import distribution_metrics, l1_shift, normalize, top_basin


DEFAULT_OUT_DIR = Path("data/peg_recovery_fusion_handoff")
DEFAULT_RECOVERY_OUTPUTS = Path("data/peg_same_sequence_transition_recovery/transition_recovery_outputs.csv")
DEFAULT_RECOVERY_CANDIDATES = Path("data/peg_same_sequence_transition_recovery/transition_recovery_candidates.csv")
DEFAULT_RECOVERY_ERRORS = Path("data/peg_same_sequence_transition_recovery/transition_misread_error_analysis.csv")
DEFAULT_SHIFT_FUSION_OUTPUTS = Path("data/peg_generator_family_shift_fusion/generator_family_shift_fusion_outputs.csv")
DEFAULT_ROUTING_DECISIONS = Path("data/peg_fusion_routing/fusion_routing_decisions.csv")

FIXED_MODES = {
    "raw_calibrated_occupancy": "raw",
    "family_fusion": "current_fusion",
    "shift_prior_fusion": "shift_prior_fusion",
    "full_fusion": "full_fusion",
}


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def distribution_from_row(row: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS})


def routed_distribution(row: dict[str, object]) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"final_{basin}")) for basin in BASINS})


def support_distribution(row: dict[str, object]) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"candidate_support_{basin}")) for basin in BASINS})


def top_gap(probs: dict[str, float]) -> float:
    values = sorted(probs.values(), reverse=True)
    if len(values) < 2:
        return 0.0
    return values[0] - values[1]


def final_rank_order(probs: dict[str, float]) -> str:
    return ">".join(basin for basin, _ in sorted(probs.items(), key=lambda item: item[1], reverse=True))


def recovery_action(row: dict[str, object]) -> tuple[str, str, bool]:
    confidence = row_float(row.get("transition_confidence"))
    top5 = boolish(row.get("transition_top5_hit"))
    widened = boolish(row.get("candidate_set_widened"))
    miss = boolish(row.get("transition_miss"))
    rank = row_float(row.get("target_transition_rank"), default=999.0)
    candidate_count = row_float(row.get("candidate_count"))
    if candidate_count <= 0 or miss:
        return "conservative_mode", "missing or unrecovered transition candidate", True
    if confidence < 0.35:
        return "ignore_transition_recovery", "transition recovery confidence is low", False
    if widened or rank > 1:
        return "widen_candidate_set", "target transition is present but not a clear top candidate", True
    if top5 and confidence >= 0.55:
        return "use_transition_recovery", "high-confidence recovered transition support", False
    return "ignore_transition_recovery", "recovery is available but not strong enough to affect candidate set", False


def recovery_guided_distribution(fusion_row: dict[str, object], routing_row: dict[str, object], recovery_row: dict[str, object]) -> dict[str, float]:
    # Calibration-preserving: the selected occupancy vector remains an existing
    # calibrated fusion output. Recovery only decides candidate-set policy.
    action, _, _ = recovery_action(recovery_row)
    if action == "conservative_mode":
        return routed_distribution(routing_row) if routing_row else distribution_from_row(fusion_row, "full_fusion")
    return distribution_from_row(fusion_row, "full_fusion")


def load_by_key(path: Path) -> dict[str, dict[str, str]]:
    return {row.get("group_key", ""): row for row in read_csv(path)}


def build_handoff_rows(
    fusion_rows: list[dict[str, str]],
    recovery_by_key: dict[str, dict[str, str]],
    routing_by_key: dict[str, dict[str, str]],
    candidates_by_key: dict[str, list[dict[str, str]]],
    errors_by_key: dict[str, dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    handoff_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    for fusion in fusion_rows:
        key = fusion.get("group_key", "")
        recovery = recovery_by_key.get(key, {})
        routing = routing_by_key.get(key, {})
        error = errors_by_key.get(key, {})
        action, reason, widened = recovery_action(recovery)
        guided = recovery_guided_distribution(fusion, routing, recovery)
        target = distribution_from_row(fusion, "target")
        full = distribution_from_row(fusion, "full_fusion")
        routed = routed_distribution(routing) if routing else full
        support = support_distribution(recovery)
        candidates = candidates_by_key.get(key, [])
        fixed = {
            mode: distribution_from_row(fusion, prefix)
            for mode, prefix in FIXED_MODES.items()
        }
        fixed["routed_fusion"] = routed
        fixed["recovery_guided_fusion"] = guided
        top_candidate_set = ";".join(
            f"{row.get('rank')}:{row.get('source_basin')}->{row.get('target_basin')}:{row_float(row.get('recovery_score')):.3f}"
            for row in candidates[:5]
        )
        original_set = ";".join(f"{mode}:{top_basin(probs)}" for mode, probs in fixed.items() if mode != "recovery_guided_fusion")
        fixed_misread = bool(error)
        recovery_fixed_misread = fixed_misread and top_basin(guided) == top_basin(target)
        handoff = {
            "group_key": key,
            "protein": fusion.get("protein", ""),
            "chunk_id": fusion.get("chunk_id", ""),
            "context_id": fusion.get("context_id", ""),
            "context_category": fusion.get("context_category", ""),
            "recovery_action": action,
            "recovery_policy_reason": reason,
            "candidate_set_widened": widened,
            "transition_confidence": recovery.get("transition_confidence", ""),
            "recovery_rank_order": recovery.get("recovery_rank_order", ""),
            "target_transition_rank": recovery.get("target_transition_rank", ""),
            "transition_top1_hit": recovery.get("transition_top1_hit", ""),
            "transition_top5_hit": recovery.get("transition_top5_hit", ""),
            "transition_miss": recovery.get("transition_miss", ""),
            "holdout_reason": recovery.get("holdout_reason", ""),
            "unseen_context_family_holdout": recovery.get("unseen_context_family_holdout", ""),
            "unseen_sequence_family_holdout": recovery.get("unseen_sequence_family_holdout", ""),
            "original_candidate_set": original_set,
            "recovered_candidate_set": top_candidate_set,
            "fusion_mode_used": "full_fusion" if action != "conservative_mode" else routing.get("chosen_fusion_mode", "full_fusion"),
            "final_basin": top_basin(guided),
            "final_ensemble_rank_order": final_rank_order(guided),
            "target_top_basin": top_basin(target),
            "recovery_fixed_misread": recovery_fixed_misread,
            "misread_cause": error.get("misread_cause", ""),
            "misread_explanation": error.get("misread_explanation", ""),
            "support_top_basin": top_basin(support),
        }
        for basin in BASINS:
            handoff[f"candidate_support_{basin}"] = support[basin]
            handoff[f"final_{basin}"] = guided[basin]
        handoff_rows.append(handoff)
        for mode, probs in fixed.items():
            metrics = distribution_metrics(target, probs)
            comparison_rows.append(
                {
                    "group_key": key,
                    "protein": fusion.get("protein", ""),
                    "chunk_id": fusion.get("chunk_id", ""),
                    "context_id": fusion.get("context_id", ""),
                    "context_category": fusion.get("context_category", ""),
                    "model": mode,
                    "top_basin_agreement": metrics["top_basin_hit"],
                    "top2_basin_agreement": metrics["top2_hit"],
                    "top3_basin_agreement": metrics["top3_hit"],
                    "js_divergence": metrics["js_divergence"],
                    "brier_score": metrics["brier_score"],
                    "basin_swap": metrics["basin_swap_rate"],
                    "rank_displacement": metrics["rank_displacement"],
                    "context_sensitivity_index": l1_shift(probs, distribution_from_row(fusion, "raw")),
                    "transition_top1_hit": recovery.get("transition_top1_hit", ""),
                    "transition_top5_hit": recovery.get("transition_top5_hit", ""),
                    "transition_miss": recovery.get("transition_miss", ""),
                    "same_sequence_misread": fixed_misread,
                    "recovery_fixed_misread": recovery_fixed_misread,
                    "recovery_action": action,
                }
            )
    return handoff_rows, comparison_rows


def benchmark_subset(rows: list[dict[str, object]], predicate) -> list[dict[str, object]]:
    subset = [row for row in rows if predicate(row)]
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in subset:
        grouped[str(row.get("model", ""))].append(row)
    output: list[dict[str, object]] = []
    for model, model_rows in sorted(grouped.items()):
        output.append(
            {
                "benchmark_suite": "",
                "model": model,
                "eval_group_count": len(model_rows),
                "top_basin_agreement": float(np.mean([row_float(row.get("top_basin_agreement")) for row in model_rows])),
                "top2_basin_agreement": float(np.mean([row_float(row.get("top2_basin_agreement")) for row in model_rows])),
                "top3_basin_agreement": float(np.mean([row_float(row.get("top3_basin_agreement")) for row in model_rows])),
                "mean_js_divergence": float(np.mean([row_float(row.get("js_divergence")) for row in model_rows])),
                "mean_brier_score": float(np.mean([row_float(row.get("brier_score")) for row in model_rows])),
                "basin_swap_rate": float(np.mean([row_float(row.get("basin_swap")) for row in model_rows])),
                "context_sensitivity_index": float(np.mean([row_float(row.get("context_sensitivity_index")) for row in model_rows])),
                "transition_top1_accuracy": float(np.mean([float(boolish(row.get("transition_top1_hit"))) for row in model_rows])),
                "transition_top5_recall": float(np.mean([float(boolish(row.get("transition_top5_hit"))) for row in model_rows])),
                "transition_miss_rate": float(np.mean([float(boolish(row.get("transition_miss"))) for row in model_rows])),
                "same_sequence_misread_rate": float(np.mean([float(boolish(row.get("same_sequence_misread"))) for row in model_rows])),
                "misread_fix_rate": float(np.mean([float(boolish(row.get("recovery_fixed_misread"))) for row in model_rows])),
            }
        )
    return output


def build_benchmark_rows(comparison_rows: list[dict[str, object]], handoff_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    handoff_by_key = {str(row.get("group_key", "")): row for row in handoff_rows}
    def handoff_for(row: dict[str, object]) -> dict[str, object]:
        return handoff_by_key.get(str(row.get("group_key", "")), {})

    suites = [
        ("all", lambda row: True),
        ("fold_switchers", lambda row: str(row.get("context_category")) == "fold_switcher_or_switching" or "XCL" in str(row.get("protein")) or "2N0A" in str(row.get("protein"))),
        ("apo_holo_pairs", lambda row: str(row.get("context_category")) == "apo_holo_or_ligand"),
        ("hard_benchmark", lambda row: str(row.get("context_category")) == "hard_benchmark"),
        ("unseen_context_family", lambda row: boolish(handoff_for(row).get("unseen_context_family_holdout"))),
        ("unseen_sequence_family", lambda row: boolish(handoff_for(row).get("unseen_sequence_family_holdout"))),
    ]
    output: list[dict[str, object]] = []
    for suite, predicate in suites:
        rows = benchmark_subset(comparison_rows, predicate)
        for row in rows:
            row["benchmark_suite"] = suite
            output.append(row)
    return output


def build_failure_rows(handoff_rows: list[dict[str, object]], comparison_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    full_by_key = {str(row.get("group_key", "")): row for row in comparison_rows if row.get("model") == "full_fusion"}
    guided_by_key = {str(row.get("group_key", "")): row for row in comparison_rows if row.get("model") == "recovery_guided_fusion"}
    failures: list[dict[str, object]] = []
    for row in handoff_rows:
        key = str(row.get("group_key", ""))
        full = full_by_key.get(key, {})
        guided = guided_by_key.get(key, {})
        if boolish(row.get("recovery_fixed_misread")):
            continue
        if boolish(row.get("transition_miss")):
            failure = "missing_candidate"
            reason = "target basin absent from recovered top-k transition candidates"
        elif row_float(row.get("target_transition_rank"), default=1.0) > 1:
            failure = "wrong_transition_rank"
            reason = "target transition recovered but ranked below another candidate"
        elif row_float(row.get("transition_confidence")) < 0.35:
            failure = "low_confidence_recovery"
            reason = "recovery confidence below handoff threshold"
        elif row_float(guided.get("brier_score")) > row_float(full.get("brier_score")) + 0.0005:
            failure = "fusion_calibration_loss"
            reason = "guided candidate handoff worsened calibration"
        elif boolish(row.get("candidate_set_widened")):
            failure = "ambiguous_same_sequence_transition"
            reason = "candidate set required widening and remained ambiguous"
        else:
            continue
        failures.append(
            {
                "group_key": key,
                "protein": row.get("protein", ""),
                "chunk_id": row.get("chunk_id", ""),
                "context_id": row.get("context_id", ""),
                "context_category": row.get("context_category", ""),
                "failure_class": failure,
                "failure_reason": reason,
                "recovery_action": row.get("recovery_action", ""),
                "transition_confidence": row.get("transition_confidence", ""),
                "recovery_rank_order": row.get("recovery_rank_order", ""),
                "target_transition_rank": row.get("target_transition_rank", ""),
                "final_basin": row.get("final_basin", ""),
                "target_top_basin": row.get("target_top_basin", ""),
            }
        )
    return failures


def build_policy(handoff_rows: list[dict[str, object]], benchmark: list[dict[str, object]], failures: list[dict[str, object]]) -> dict[str, object]:
    all_guided = next((row for row in benchmark if row.get("benchmark_suite") == "all" and row.get("model") == "recovery_guided_fusion"), {})
    all_full = next((row for row in benchmark if row.get("benchmark_suite") == "all" and row.get("model") == "full_fusion"), {})
    action_counts = Counter(str(row.get("recovery_action")) for row in handoff_rows)
    failure_counts = Counter(str(row.get("failure_class")) for row in failures)
    calibration_preserved = row_float(all_guided.get("mean_brier_score")) <= row_float(all_full.get("mean_brier_score")) + 1e-9
    if calibration_preserved and row_float(all_guided.get("top_basin_agreement")) >= row_float(all_full.get("top_basin_agreement")):
        recommendation = "use_recovery_handoff_as_optional_upstream_selector"
    else:
        recommendation = "shadow_recovery_handoff_until_calibrated_consumer_is_trained"
    return {
        "frontdoor_default_update": "not_applied",
        "recommendation": recommendation,
        "action_counts": dict(action_counts),
        "failure_counts": dict(failure_counts),
        "policy_actions": {
            "use_transition_recovery": "transition_top5_hit is true, confidence >= 0.55, and candidate set is not ambiguous",
            "ignore_transition_recovery": "confidence is low or candidate support does not improve candidate coverage",
            "widen_candidate_set": "target candidate is present but not top-ranked or recovery reports widened candidates",
            "conservative_mode": "candidate missing, hard benchmark uncertainty, or transition miss remains high",
        },
        "integration_contract": {
            "generator_family_fusion": "read recovered_candidate_set and candidate_support_* as optional support features",
            "shift_prior_fusion": "use recovery_action to decide whether to apply shift prior or widen candidates",
            "occupancy_fusion": "do not overwrite calibrated occupancy probabilities",
            "routing_policy": "route eligible context classes through recovery before final mode selection",
        },
    }


def write_report(path: Path, handoff_rows: list[dict[str, object]], benchmark: list[dict[str, object]], failures: list[dict[str, object]], policy: dict[str, object]) -> None:
    lines = [
        "# Recovery Fusion Handoff Report",
        "",
        "This layer integrates same-sequence transition recovery as an optional upstream candidate selector. It preserves calibrated occupancy probabilities and feeds recovered candidate support into future fusion/routing consumers.",
        "",
        "## Recommendation",
        "",
        f"- `{policy.get('recommendation')}`",
        "",
        "## Benchmark",
        "",
    ]
    for suite in ("all", "fold_switchers", "apo_holo_pairs", "hard_benchmark", "unseen_context_family", "unseen_sequence_family"):
        guided = next((row for row in benchmark if row.get("benchmark_suite") == suite and row.get("model") == "recovery_guided_fusion"), {})
        full = next((row for row in benchmark if row.get("benchmark_suite") == suite and row.get("model") == "full_fusion"), {})
        if not guided:
            continue
        lines.append(
            "- `{suite}`: guided top-1/JS/Brier `{top:.3f}` / `{js:.4f}` / `{brier:.4f}`; full `{ftop:.3f}` / `{fjs:.4f}` / `{fbrier:.4f}`; transition top-5 `{top5:.3f}`.".format(
                suite=suite,
                top=row_float(guided.get("top_basin_agreement")),
                js=row_float(guided.get("mean_js_divergence")),
                brier=row_float(guided.get("mean_brier_score")),
                ftop=row_float(full.get("top_basin_agreement")),
                fjs=row_float(full.get("mean_js_divergence")),
                fbrier=row_float(full.get("mean_brier_score")),
                top5=row_float(guided.get("transition_top5_recall")),
            )
        )
    lines.extend(["", "## Handoff Actions", ""])
    for action, count in Counter(str(row.get("recovery_action")) for row in handoff_rows).most_common():
        lines.append(f"- `{action}`: `{count}`")
    lines.extend(["", "## Failure Classes", ""])
    for failure, count in Counter(str(row.get("failure_class")) for row in failures).most_common():
        lines.append(f"- `{failure}`: `{count}`")
    lines.extend(["", "## Example Handoffs", ""])
    for row in sorted(handoff_rows, key=lambda item: (-row_float(item.get("transition_confidence")), str(item.get("protein"))))[:35]:
        lines.append(
            "- `{protein}` / `{context}`: action `{action}`, recovered `{cands}`, rank `{rank}`, final `{final}`, fixed_misread `{fixed}`.".format(
                protein=row.get("protein", ""),
                context=row.get("context_id", ""),
                action=row.get("recovery_action", ""),
                cands=row.get("recovered_candidate_set", ""),
                rank=row.get("recovery_rank_order", ""),
                final=row.get("final_ensemble_rank_order", ""),
                fixed=row.get("recovery_fixed_misread", ""),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_recovery_fusion_handoff(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    recovery_outputs_path: Path = DEFAULT_RECOVERY_OUTPUTS,
    recovery_candidates_path: Path = DEFAULT_RECOVERY_CANDIDATES,
    recovery_errors_path: Path = DEFAULT_RECOVERY_ERRORS,
    shift_fusion_outputs_path: Path = DEFAULT_SHIFT_FUSION_OUTPUTS,
    routing_decisions_path: Path = DEFAULT_ROUTING_DECISIONS,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    recovery_by_key = load_by_key(recovery_outputs_path)
    routing_by_key = load_by_key(routing_decisions_path)
    errors_by_key = load_by_key(recovery_errors_path)
    candidates_by_key: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(recovery_candidates_path):
        candidates_by_key[row.get("group_key", "")].append(row)
    for rows in candidates_by_key.values():
        rows.sort(key=lambda row: row_float(row.get("rank")))
    fusion_rows = read_csv(shift_fusion_outputs_path)
    handoff_rows, comparison_rows = build_handoff_rows(fusion_rows, recovery_by_key, routing_by_key, candidates_by_key, errors_by_key)
    benchmark = build_benchmark_rows(comparison_rows, handoff_rows)
    failures = build_failure_rows(handoff_rows, comparison_rows)
    policy = build_policy(handoff_rows, benchmark, failures)
    write_csv(out_dir / "recovery_fusion_handoff.csv", handoff_rows)
    write_csv(out_dir / "recovery_fusion_comparison.csv", comparison_rows)
    write_csv(out_dir / "recovery_fusion_benchmark.csv", benchmark)
    write_csv(out_dir / "recovery_fusion_failure_analysis.csv", failures)
    (out_dir / "recovery_fusion_policy.json").write_text(json.dumps(policy, indent=2, sort_keys=True), encoding="utf-8")
    write_report(out_dir / "recovery_fusion_report.md", handoff_rows, benchmark, failures, policy)
    all_guided = next((row for row in benchmark if row.get("benchmark_suite") == "all" and row.get("model") == "recovery_guided_fusion"), {})
    metadata = {
        "handoff_rows": len(handoff_rows),
        "comparison_rows": len(comparison_rows),
        "benchmark_rows": len(benchmark),
        "failure_rows": len(failures),
        "recommendation": policy.get("recommendation"),
        "guided_top_basin_agreement": row_float(all_guided.get("top_basin_agreement")),
        "guided_js_divergence": row_float(all_guided.get("mean_js_divergence")),
        "guided_brier_score": row_float(all_guided.get("mean_brier_score")),
        "frontdoor_default_update": "not_applied",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG recovery-guided fusion handoff artifacts.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--recovery-outputs", type=Path, default=DEFAULT_RECOVERY_OUTPUTS)
    parser.add_argument("--recovery-candidates", type=Path, default=DEFAULT_RECOVERY_CANDIDATES)
    parser.add_argument("--recovery-errors", type=Path, default=DEFAULT_RECOVERY_ERRORS)
    parser.add_argument("--shift-fusion-outputs", type=Path, default=DEFAULT_SHIFT_FUSION_OUTPUTS)
    parser.add_argument("--routing-decisions", type=Path, default=DEFAULT_ROUTING_DECISIONS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_recovery_fusion_handoff(
        out_dir=args.out_dir,
        recovery_outputs_path=args.recovery_outputs,
        recovery_candidates_path=args.recovery_candidates,
        recovery_errors_path=args.recovery_errors,
        shift_fusion_outputs_path=args.shift_fusion_outputs,
        routing_decisions_path=args.routing_decisions,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
