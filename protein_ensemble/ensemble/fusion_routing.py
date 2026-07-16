from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, write_csv
from protein_ensemble.ensemble.basin_occupancy import BASINS
from protein_ensemble.ensemble.generator_family_shift_fusion import (
    blend,
    distribution_metrics,
    entropy,
    l1_shift,
    normalize,
    top_basin,
)


DEFAULT_OUT_DIR = Path("data/peg_fusion_routing")
DEFAULT_SHIFT_FUSION_DIR = Path("data/peg_generator_family_shift_fusion")
DEFAULT_SHIFT_FUSION_OUTPUTS = DEFAULT_SHIFT_FUSION_DIR / "generator_family_shift_fusion_outputs.csv"
DEFAULT_FAMILY_SCORES = DEFAULT_SHIFT_FUSION_DIR / "fused_generator_family_scores.csv"

ROUTING_MODES = (
    "raw_calibrated_occupancy",
    "family_fusion",
    "shift_prior_fusion",
    "full_fusion",
    "widen_candidate_basins",
    "conservative_mode",
)
POLICY_THRESHOLDS = {
    "low_shift_prior": 0.35,
    "novel_raw_gap": 0.18,
    "hard_uncertainty": 0.85,
    "hard_top_gap": 0.015,
    "widen_uncertainty": 0.86,
    "widen_top_gap": 0.012,
    "widen_shift_prior": 0.55,
    "shift_prior_only_min": 0.60,
    "shift_prior_only_confidence": 0.55,
}


def distribution_from_row(row: dict[str, object], prefix: str) -> dict[str, float]:
    return normalize({basin: row_float(row.get(f"{prefix}_{basin}")) for basin in BASINS})


def top_gap(probs: dict[str, float]) -> float:
    values = sorted(probs.values(), reverse=True)
    if len(values) < 2:
        return 0.0
    return values[0] - values[1]


def soften(probs: dict[str, float], amount: float) -> dict[str, float]:
    amount = min(1.0, max(0.0, amount))
    return normalize({basin: (1.0 - amount) * probs.get(basin, 0.0) + amount / len(BASINS) for basin in BASINS})


def final_rank_order(probs: dict[str, float]) -> str:
    return ">".join(basin for basin, _ in sorted(probs.items(), key=lambda item: item[1], reverse=True))


def uncertainty_level(value: float) -> str:
    if value >= 0.75:
        return "high"
    if value >= 0.45:
        return "medium"
    return "low"


def known_case_match(row: dict[str, object]) -> bool:
    text = " ".join(str(row.get(key, "")) for key in ("protein", "chunk_id", "context_category")).lower()
    return any(token in text for token in ("xcl1", "rfah", "2n0a", "5k5g", "2oug", "fold_switch", "switch", "antibody", "apo_holo"))


def load_family_scores(path: Path) -> dict[str, dict[str, str]]:
    return {row.get("group_key", ""): row for row in read_csv(path)}


def build_routing_features(row: dict[str, object], family_score: dict[str, object]) -> dict[str, object]:
    raw = distribution_from_row(row, "raw")
    family = distribution_from_row(row, "family_prior")
    current = distribution_from_row(row, "current_fusion")
    shift = distribution_from_row(row, "shift_prior_fusion")
    full = distribution_from_row(row, "full_fusion")
    prior = row_float(row.get("context_shift_prior"))
    confidence = row_float(row.get("shift_confidence"))
    uncertainty = row_float(row.get("shift_uncertainty"), default=1.0)
    family_after = row_float(family_score.get("active_family_score_after"), default=0.0)
    promoted_score = row_float(family_score.get("promoted_family_score"), default=0.0)
    compression_coverage = min(1.0, max(family_after, promoted_score / 50.0))
    context_novelty = float(prior < 0.05 or str(row.get("top_context_driver", "")) in {"", "none"})
    sequence_novelty = float(not str(row.get("example_transition_pairs", "")))
    return {
        "occupancy_entropy_raw": entropy(raw),
        "occupancy_entropy_family_fusion": entropy(current),
        "occupancy_entropy_full_fusion": entropy(full),
        "raw_top1_top2_gap": top_gap(raw),
        "family_fusion_top1_top2_gap": top_gap(current),
        "full_fusion_top1_top2_gap": top_gap(full),
        "generator_family_margin": top_gap(family),
        "shift_prior_magnitude": prior,
        "shift_confidence": confidence,
        "shift_uncertainty": uncertainty,
        "context_sensitivity_score": l1_shift(current, raw),
        "context_sensitivity_index": l1_shift(full, raw),
        "same_sequence_shift_significance": confidence,
        "shard_transition_confidence": prior * confidence,
        "family_compression_coverage": compression_coverage,
        "known_case_match_flag": float(known_case_match(row)),
        "context_novelty": context_novelty,
        "sequence_novelty": sequence_novelty,
        "calibration_risk": min(1.0, uncertainty * 0.65 + entropy(full) * 0.25 + (1.0 - compression_coverage) * 0.10),
    }


def mode_distribution(row: dict[str, object], mode: str) -> dict[str, float]:
    raw = distribution_from_row(row, "raw")
    current = distribution_from_row(row, "current_fusion")
    shift = distribution_from_row(row, "shift_prior_fusion")
    full = distribution_from_row(row, "full_fusion")
    if mode == "raw_calibrated_occupancy":
        return raw
    if mode == "family_fusion":
        return current
    if mode == "shift_prior_fusion":
        return shift
    if mode == "full_fusion":
        return full
    if mode == "widen_candidate_basins":
        return soften(full, 0.06)
    if mode == "conservative_mode":
        return blend(raw, current, 0.20)
    raise ValueError(f"Unknown routing mode: {mode}")


def choose_route(row: dict[str, object], features: dict[str, object]) -> tuple[str, str, bool]:
    category = str(row.get("context_category", ""))
    action = str(row.get("recommended_fusion_action", ""))
    prior = row_float(features.get("shift_prior_magnitude"))
    confidence = row_float(features.get("shift_confidence"))
    uncertainty = row_float(features.get("shift_uncertainty"))
    full_gap = row_float(features.get("full_fusion_top1_top2_gap"))
    raw_gap = row_float(features.get("raw_top1_top2_gap"))
    context_novel = row_float(features.get("context_novelty")) > 0.5
    if context_novel and raw_gap >= POLICY_THRESHOLDS["novel_raw_gap"] and category not in {"fold_switcher_or_switching", "apo_holo_or_ligand"}:
        return "raw_calibrated_occupancy", "novel or unsupported context with confident raw occupancy anchor", False
    if category == "hard_benchmark" and uncertainty >= POLICY_THRESHOLDS["hard_uncertainty"] and full_gap < POLICY_THRESHOLDS["hard_top_gap"]:
        return "conservative_mode", "hard benchmark row with high uncertainty and low top-basin margin", False
    if (
        prior >= POLICY_THRESHOLDS["widen_shift_prior"]
        and uncertainty >= POLICY_THRESHOLDS["widen_uncertainty"]
        and full_gap < POLICY_THRESHOLDS["widen_top_gap"]
        and action == "widen_candidate_basins_and_track_swap"
    ):
        return "widen_candidate_basins", "high shift prior but low top-basin margin, so keep alternate basins open", True
    if prior < POLICY_THRESHOLDS["low_shift_prior"]:
        return "family_fusion", "low context-shift prior, so keep calibrated family fusion as stable anchor", False
    if (
        prior >= POLICY_THRESHOLDS["shift_prior_only_min"]
        and confidence >= POLICY_THRESHOLDS["shift_prior_only_confidence"]
        and action == "retain_as_uncertain_context_signal"
        and row_float(features.get("context_sensitivity_score")) > row_float(features.get("context_sensitivity_index")) + 0.02
    ):
        return "shift_prior_fusion", "shift signal is useful but full fusion adds unnecessary family movement", False
    return "full_fusion", "context shift prior is supported and calibration guard favors full fusion", False


def build_decision_rows(rows: list[dict[str, str]], family_scores: dict[str, dict[str, str]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    decisions: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    for row in rows:
        family_score = family_scores.get(row.get("group_key", ""), {})
        features = build_routing_features(row, family_score)
        mode, reason, widened = choose_route(row, features)
        final = mode_distribution(row, mode)
        target = distribution_from_row(row, "target")
        metrics = distribution_metrics(target, final)
        decision = {
            "group_key": row.get("group_key", ""),
            "protein": row.get("protein", ""),
            "chunk_id": row.get("chunk_id", ""),
            "context_id": row.get("context_id", ""),
            "context_category": row.get("context_category", ""),
            "chosen_fusion_mode": mode,
            "routing_reason": reason,
            "uncertainty_level": uncertainty_level(row_float(features.get("shift_uncertainty"))),
            "key_context_feature": row.get("top_context_driver", ""),
            "basins_widened": widened,
            "final_ensemble_rank_order": final_rank_order(final),
            "target_top_basin": top_basin(target),
            "final_top_basin": top_basin(final),
            "top_basin_hit": bool(metrics["top_basin_hit"]),
            "js_divergence": metrics["js_divergence"],
            "brier_score": metrics["brier_score"],
            "rank_displacement": metrics["rank_displacement"],
            "context_shift_prior": row.get("context_shift_prior", ""),
            "shift_confidence": row.get("shift_confidence", ""),
            "shift_uncertainty": row.get("shift_uncertainty", ""),
            "recommended_fusion_action": row.get("recommended_fusion_action", ""),
            "promoted_family": row.get("promoted_family", ""),
            "suppressed_family": row.get("suppressed_family", ""),
        }
        for basin in BASINS:
            decision[f"final_{basin}"] = final[basin]
            decision[f"target_{basin}"] = target[basin]
            decision[f"raw_{basin}"] = distribution_from_row(row, "raw")[basin]
        decisions.append(decision)
        feature_rows.append({**{key: decision[key] for key in ("group_key", "protein", "chunk_id", "context_id", "context_category", "chosen_fusion_mode")}, **features})
    return decisions, feature_rows


def evaluate_rows(rows: list[dict[str, str]], mode: str) -> dict[str, float]:
    if not rows:
        return {
            "eval_group_count": 0,
            "top_basin_agreement": 0.0,
            "top2_basin_agreement": 0.0,
            "top3_basin_agreement": 0.0,
            "mean_js_divergence": 0.0,
            "mean_brier_score": 0.0,
            "basin_swap_rate": 0.0,
            "context_sensitivity_index": 0.0,
        }
    metrics = []
    csi = []
    for row in rows:
        target = distribution_from_row(row, "target")
        raw = distribution_from_row(row, "raw")
        predicted = mode_distribution(row, mode)
        metrics.append(distribution_metrics(target, predicted))
        csi.append(l1_shift(predicted, raw))
    return {
        "eval_group_count": len(rows),
        "top_basin_agreement": float(np.mean([row["top_basin_hit"] for row in metrics])),
        "top2_basin_agreement": float(np.mean([row["top2_hit"] for row in metrics])),
        "top3_basin_agreement": float(np.mean([row["top3_hit"] for row in metrics])),
        "mean_js_divergence": float(np.mean([row["js_divergence"] for row in metrics])),
        "mean_brier_score": float(np.mean([row["brier_score"] for row in metrics])),
        "basin_swap_rate": float(np.mean([row["basin_swap_rate"] for row in metrics])),
        "mean_rank_displacement": float(np.mean([row["rank_displacement"] for row in metrics])),
        "context_sensitivity_index": float(np.mean(csi)),
    }


def evaluate_decisions(decisions: list[dict[str, object]]) -> dict[str, float]:
    if not decisions:
        return {
            "eval_group_count": 0,
            "top_basin_agreement": 0.0,
            "top2_basin_agreement": 0.0,
            "top3_basin_agreement": 0.0,
            "mean_js_divergence": 0.0,
            "mean_brier_score": 0.0,
            "basin_swap_rate": 0.0,
            "context_sensitivity_index": 0.0,
        }
    metrics = []
    csi = []
    for row in decisions:
        target = normalize({basin: row_float(row.get(f"target_{basin}")) for basin in BASINS})
        final = normalize({basin: row_float(row.get(f"final_{basin}")) for basin in BASINS})
        raw = distribution_from_row(row, "raw") if "raw_A" in row else final
        metrics.append(distribution_metrics(target, final))
        csi.append(l1_shift(final, raw))
    return {
        "eval_group_count": len(decisions),
        "top_basin_agreement": float(np.mean([row["top_basin_hit"] for row in metrics])),
        "top2_basin_agreement": float(np.mean([row["top2_hit"] for row in metrics])),
        "top3_basin_agreement": float(np.mean([row["top3_hit"] for row in metrics])),
        "mean_js_divergence": float(np.mean([row["js_divergence"] for row in metrics])),
        "mean_brier_score": float(np.mean([row["brier_score"] for row in metrics])),
        "basin_swap_rate": float(np.mean([row["basin_swap_rate"] for row in metrics])),
        "mean_rank_displacement": float(np.mean([row["rank_displacement"] for row in metrics])),
        "context_sensitivity_index": float(np.mean(csi)),
    }


def build_benchmark(rows: list[dict[str, str]], decisions: list[dict[str, object]]) -> list[dict[str, object]]:
    fixed_modes = (
        ("raw_calibrated_occupancy", "raw_calibrated_occupancy"),
        ("family_fusion", "family_fusion"),
        ("shift_prior_fusion", "shift_prior_fusion"),
        ("full_fusion", "full_fusion"),
        ("routed_fusion", "routed"),
    )
    rows_by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
    decisions_by_category: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        rows_by_category[str(row.get("context_category", "general"))].append(row)
    for row in decisions:
        decisions_by_category[str(row.get("context_category", "general"))].append(row)
    categories = sorted(set(rows_by_category) | {"all"})
    output: list[dict[str, object]] = []
    for label, mode in fixed_modes:
        for category in categories:
            if mode == "routed":
                subset = decisions if category == "all" else decisions_by_category.get(category, [])
                metrics = evaluate_decisions(subset)
            else:
                subset_rows = rows if category == "all" else rows_by_category.get(category, [])
                metrics = evaluate_rows(subset_rows, mode)
            output.append({"model": label, "benchmark_class": category, **metrics})
    return output


def build_policy_json(decisions: list[dict[str, object]], benchmark: list[dict[str, object]]) -> dict[str, object]:
    mode_counts = Counter(str(row.get("chosen_fusion_mode")) for row in decisions)
    routed = next((row for row in benchmark if row.get("model") == "routed_fusion" and row.get("benchmark_class") == "all"), {})
    full = next((row for row in benchmark if row.get("model") == "full_fusion" and row.get("benchmark_class") == "all"), {})
    return {
        "policy_type": "context_aware_fusion_routing_rules_v1",
        "frontdoor_default_update": "not_applied",
        "routing_modes": list(ROUTING_MODES),
        "thresholds": POLICY_THRESHOLDS,
        "safe_defaults": {
            "use_shift_prior_fusion": "when shift prior is high but full family movement is unnecessary",
            "use_full_fusion": "when context-shift prior is supported and calibration guard favors full fusion",
            "use_family_fusion": "when context-shift prior is low or stable",
            "use_raw_calibrated_occupancy": "when context is novel or unsupported and raw top-gap is confident",
            "widen_candidate_basins": "when uncertainty is high and top-basin margin is low",
            "conservative_mode": "when hard benchmark or out-of-distribution risk is high",
        },
        "mode_counts": dict(mode_counts),
        "calibration_summary": {
            "routed_js": row_float(routed.get("mean_js_divergence")),
            "routed_brier": row_float(routed.get("mean_brier_score")),
            "full_fusion_js": row_float(full.get("mean_js_divergence")),
            "full_fusion_brier": row_float(full.get("mean_brier_score")),
        },
    }


def write_report(path: Path, decisions: list[dict[str, object]], benchmark: list[dict[str, object]], policy: dict[str, object]) -> None:
    mode_counts = Counter(str(row.get("chosen_fusion_mode")) for row in decisions)
    routed = next((row for row in benchmark if row.get("model") == "routed_fusion" and row.get("benchmark_class") == "all"), {})
    full = next((row for row in benchmark if row.get("model") == "full_fusion" and row.get("benchmark_class") == "all"), {})
    family = next((row for row in benchmark if row.get("model") == "family_fusion" and row.get("benchmark_class") == "all"), {})
    lines = [
        "# Fusion Routing Report",
        "",
        "This internal policy chooses among calibrated occupancy, family fusion, shift-prior fusion, full fusion, basin widening, and conservative mode. The PEG front door remains unchanged.",
        "",
        "## Overall Benchmark",
        "",
        f"- Routed top-1/top-2/top-3: `{row_float(routed.get('top_basin_agreement')):.3f}` / `{row_float(routed.get('top2_basin_agreement')):.3f}` / `{row_float(routed.get('top3_basin_agreement')):.3f}`",
        f"- Routed JS/Brier: `{row_float(routed.get('mean_js_divergence')):.4f}` / `{row_float(routed.get('mean_brier_score')):.4f}`",
        f"- Full fusion JS/Brier: `{row_float(full.get('mean_js_divergence')):.4f}` / `{row_float(full.get('mean_brier_score')):.4f}`",
        f"- Family fusion JS/Brier: `{row_float(family.get('mean_js_divergence')):.4f}` / `{row_float(family.get('mean_brier_score')):.4f}`",
        "",
        "## Routing Mix",
        "",
    ]
    for mode, count in sorted(mode_counts.items()):
        lines.append(f"- `{mode}`: `{count}`")
    lines.extend(["", "## Example Decisions", ""])
    for row in sorted(decisions, key=lambda item: (-row_float(item.get("context_shift_prior")), str(item.get("protein"))))[:30]:
        lines.append(
            "- `{protein}` / `{context}`: `{mode}` because {reason}; driver `{driver}`, uncertainty `{unc}`, rank `{rank}`.".format(
                protein=row.get("protein", ""),
                context=row.get("context_id", ""),
                mode=row.get("chosen_fusion_mode", ""),
                reason=row.get("routing_reason", ""),
                driver=row.get("key_context_feature", ""),
                unc=row.get("uncertainty_level", ""),
                rank=row.get("final_ensemble_rank_order", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Policy Defaults",
            "",
            "- Use `full_fusion` when the context-shift prior is supported and calibrated.",
            "- Use `family_fusion` when shift evidence is weak or stable.",
            "- Use `widen_candidate_basins` only when uncertainty is high and the top-basin margin is low.",
            "- Use `conservative_mode` for hard or novel cases with calibration risk.",
            "- Keep the PEG front door unchanged until this internal policy is promoted explicitly.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_fusion_routing(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    shift_fusion_outputs_path: Path = DEFAULT_SHIFT_FUSION_OUTPUTS,
    family_scores_path: Path = DEFAULT_FAMILY_SCORES,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(shift_fusion_outputs_path)
    family_scores = load_family_scores(family_scores_path)
    decisions, features = build_decision_rows(rows, family_scores)
    benchmark = build_benchmark(rows, decisions)
    policy = build_policy_json(decisions, benchmark)
    write_csv(out_dir / "fusion_routing_decisions.csv", decisions)
    write_csv(out_dir / "fusion_routing_features.csv", features)
    write_csv(out_dir / "fusion_routing_benchmark.csv", benchmark)
    (out_dir / "fusion_routing_policy.json").write_text(json.dumps(policy, indent=2, sort_keys=True), encoding="utf-8")
    write_report(out_dir / "fusion_routing_report.md", decisions, benchmark, policy)
    routed = next((row for row in benchmark if row.get("model") == "routed_fusion" and row.get("benchmark_class") == "all"), {})
    metadata = {
        "decision_count": len(decisions),
        "benchmark_rows": len(benchmark),
        "mode_counts": dict(Counter(str(row.get("chosen_fusion_mode")) for row in decisions)),
        "routed_top_basin_agreement": row_float(routed.get("top_basin_agreement")),
        "routed_js_divergence": row_float(routed.get("mean_js_divergence")),
        "routed_brier_score": row_float(routed.get("mean_brier_score")),
        "frontdoor_default_update": "not_applied",
        "note": "Internal context-aware fusion routing policy for PEG.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG context-aware fusion routing decisions.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shift-fusion-outputs", type=Path, default=DEFAULT_SHIFT_FUSION_OUTPUTS)
    parser.add_argument("--family-scores", type=Path, default=DEFAULT_FAMILY_SCORES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_fusion_routing(
        out_dir=args.out_dir,
        shift_fusion_outputs_path=args.shift_fusion_outputs,
        family_scores_path=args.family_scores,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
