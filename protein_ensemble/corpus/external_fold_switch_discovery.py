from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, row_int


DEFAULT_HOLDOUT_DIR = Path("data/peg_shard_reranker_external_holdout")
DEFAULT_GEOMETRY_RECOVERY_DIR = Path("data/psibelius_fold_switch_geometry_recovery")
DEFAULT_PRESWITCH_ANALYSIS_DIR = Path("data/psibelius_preswitch_geometry_analysis")
DEFAULT_OUT_DIR = Path("data/peg_external_fold_switch_discovery")


def safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def split_words(value: object) -> list[str]:
    return [part for part in str(value or "").split() if part]


def transition_pair_parts(value: object) -> tuple[str, str]:
    text = str(value or "")
    if "->" not in text:
        return text, ""
    left, right = text.split("->", 1)
    return left, right


def load_known_atlas(
    *,
    geometry_recovery_dir: Path = DEFAULT_GEOMETRY_RECOVERY_DIR,
    preswitch_analysis_dir: Path = DEFAULT_PRESWITCH_ANALYSIS_DIR,
) -> dict[str, set[str]]:
    precursor_families: set[str] = set()
    known_transition_pairs: set[str] = set()
    known_generator_families: set[str] = set()
    known_neighborhoods: set[str] = set()
    for row in read_csv(geometry_recovery_dir / "switch_precursor_generators.csv"):
        precursor = row.get("precursor_generator", "")
        if precursor:
            precursor_families.add(precursor)
            known_generator_families.add(precursor)
        transition = row.get("switch_generator_transition", "")
        if transition:
            known_transition_pairs.add(transition)
            known_generator_families.update(part for part in transition.split("->") if part)
    for row in read_csv(geometry_recovery_dir / "fold_switch_generator_transitions_rebuilt.csv"):
        source = row.get("source_generator", "")
        target = row.get("target_generator", "")
        if source:
            known_generator_families.add(source)
        if target:
            known_generator_families.add(target)
        if source and target:
            known_transition_pairs.add(f"{source}->{target}")
    for row in read_csv(preswitch_analysis_dir / "preswitch_generator_candidates.csv"):
        family = row.get("family", "") or row.get("generator", "")
        if family:
            precursor_families.add(family)
            known_generator_families.add(family)
        for token in str(row.get("neighborhood", "")).replace(";", ":").split(":"):
            if token.startswith("preswitch_neighborhood_"):
                known_neighborhoods.add(token)
    return {
        "precursor_families": precursor_families,
        "known_transition_pairs": known_transition_pairs,
        "known_generator_families": known_generator_families,
        "known_neighborhoods": known_neighborhoods,
    }


def coverage_class(transition_pair: str, known: dict[str, set[str]]) -> tuple[str, float]:
    source, target = transition_pair_parts(transition_pair)
    if transition_pair in known["known_transition_pairs"]:
        return "already_represented_transition", 0.05
    source_known = source in known["known_generator_families"]
    target_known = target in known["known_generator_families"]
    if source_known and target_known:
        return "near_neighbor_known_families_new_transition", 0.45
    if source_known or target_known:
        return "partial_neighbor_single_known_family", 0.7
    return "truly_novel_family_pair", 1.0


def rank_score(rank: object) -> float:
    rank_value = row_int(rank)
    if rank_value <= 0:
        return 0.0
    return 1.0 / rank_value


def geometry_change_score(row: dict[str, str]) -> float:
    source, target = transition_pair_parts(row.get("transition_family_pair", ""))
    if not source or not target:
        return 0.0
    if source == target:
        return 0.35
    return 1.0


def ambiguity_score(row: dict[str, str]) -> float:
    det_rank = row_int(row.get("deterministic_target_rank"))
    neural_rank = row_int(row.get("neural_target_rank"))
    hybrid_rank = row_int(row.get("hybrid_target_rank"))
    score = 0.0
    if boolish(row.get("used_neural_reranking")):
        score += 0.25
    if det_rank == 0 and (neural_rank > 0 or hybrid_rank > 0):
        score += 0.35
    if det_rank and neural_rank and det_rank != neural_rank:
        score += 0.2
    if "same_sequence" in str(row.get("benchmark_class", "")):
        score += 0.2
    return min(1.0, score)


def score_candidate(row: dict[str, str], known: dict[str, set[str]]) -> dict[str, object]:
    transition_pair = row.get("transition_family_pair", "")
    cov_class, novelty = coverage_class(transition_pair, known)
    neural_signal = row_float(row.get("neural_transition_score"))
    precursor_family_signal = 1.0 if transition_pair_parts(transition_pair)[0] in known["precursor_families"] else 0.0
    hybrid_support = rank_score(row.get("hybrid_target_rank"))
    geom_change = geometry_change_score(row)
    ambiguity = ambiguity_score(row)
    externality = 1.0 if row.get("externality_status") == "truly_external_proxy" else 0.35
    failure_penalty = 0.2 if row.get("failure_mode") not in {"deterministic_already_optimal", "no_error_or_neural_helped"} else 0.0
    score = (
        0.24 * neural_signal
        + 0.16 * precursor_family_signal
        + 0.18 * geom_change
        + 0.18 * novelty
        + 0.12 * ambiguity
        + 0.08 * hybrid_support
        + 0.04 * externality
        - failure_penalty
    )
    score = max(0.0, min(1.0, score))
    discovery_priority = score * (0.35 + 0.65 * novelty)
    out = dict(row)
    out.update(
        {
            "coverage_class": cov_class,
            "atlas_gap_score": novelty,
            "precursor_family_signal": precursor_family_signal,
            "geometry_shard_change_signal": geom_change,
            "same_sequence_ambiguity_signal": ambiguity,
            "hybrid_support_score": hybrid_support,
            "externality_score": externality,
            "fold_switch_likelihood": score,
            "discovery_priority_score": discovery_priority,
        }
    )
    return out


def merge_external_rows(holdout_dir: Path) -> list[dict[str, str]]:
    suite_by_id = {row.get("example_id", ""): row for row in read_csv(holdout_dir / "external_holdout_suite.csv")}
    rows: list[dict[str, str]] = []
    for interp in read_csv(holdout_dir / "external_interpretability.csv"):
        example_id = interp.get("example_id", "")
        merged = dict(suite_by_id.get(example_id, {}))
        merged.update(interp)
        rows.append(merged)
    return rows


def build_candidate_scores(
    *,
    holdout_dir: Path = DEFAULT_HOLDOUT_DIR,
    known: dict[str, set[str]],
) -> list[dict[str, object]]:
    rows = merge_external_rows(holdout_dir)
    scored = [score_candidate(row, known) for row in rows]
    scored.sort(key=lambda row: row_float(row.get("fold_switch_likelihood")), reverse=True)
    return scored


def aggregate_by_source(scored_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in scored_rows:
        source = str(row.get("source_family", "")) or str(row.get("source_id", "")).split(":")[0]
        groups[source].append(row)
    rankings: list[dict[str, object]] = []
    for source, rows in groups.items():
        scores = [row_float(row.get("fold_switch_likelihood")) for row in rows]
        priorities = [row_float(row.get("discovery_priority_score")) for row in rows]
        neural = [row_float(row.get("neural_transition_score")) for row in rows]
        novelty = [row_float(row.get("atlas_gap_score")) for row in rows]
        geom = [row_float(row.get("geometry_shard_change_signal")) for row in rows]
        external_count = sum(1 for row in rows if row.get("externality_status") == "truly_external_proxy")
        top = max(rows, key=lambda row: row_float(row.get("fold_switch_likelihood")))
        transition_pairs = Counter(str(row.get("transition_family_pair", "")) for row in rows)
        coverage = Counter(str(row.get("coverage_class", "")) for row in rows)
        rankings.append(
            {
                "rank": 0,
                "source_family": source,
                "candidate_count": len(rows),
                "external_proxy_count": external_count,
                "best_example_id": top.get("example_id", ""),
                "best_example_type": top.get("example_type", ""),
                "best_transition_family_pair": top.get("transition_family_pair", ""),
                "best_context_flags": top.get("context_flags", ""),
                "max_fold_switch_likelihood": max(scores) if scores else 0.0,
                "mean_fold_switch_likelihood": safe_mean(scores),
                "max_discovery_priority_score": max(priorities) if priorities else 0.0,
                "mean_discovery_priority_score": safe_mean(priorities),
                "mean_neural_transition_signal": safe_mean(neural),
                "mean_atlas_gap_score": safe_mean(novelty),
                "mean_geometry_change_signal": safe_mean(geom),
                "dominant_transition_pair": transition_pairs.most_common(1)[0][0] if transition_pairs else "",
                "dominant_coverage_class": coverage.most_common(1)[0][0] if coverage else "",
                "recommendation": source_recommendation(
                    max(scores) if scores else 0.0,
                    max(priorities) if priorities else 0.0,
                    safe_mean(novelty),
                    external_count,
                ),
            }
        )
    rankings.sort(
        key=lambda row: (
            row_float(row.get("max_discovery_priority_score")),
            row_float(row.get("max_fold_switch_likelihood")),
            row_float(row.get("mean_atlas_gap_score")),
        ),
        reverse=True,
    )
    for index, row in enumerate(rankings, start=1):
        row["rank"] = index
    return rankings


def source_recommendation(score: float, priority: float, novelty: float, external_count: int) -> str:
    if priority >= 0.48 and novelty >= 0.65 and external_count:
        return "queue_for_manual_follow_up"
    if score >= 0.55 and novelty >= 0.45:
        return "keep_as_medium_confidence_candidate"
    if score >= 0.45:
        return "keep_low_confidence_precursor_candidate"
    return "likely_false_positive_or_background"


def shortlist_candidates(scored_rows: list[dict[str, object]], rankings: list[dict[str, object]], limit: int = 100) -> list[dict[str, object]]:
    keep_sources = {row.get("source_family", "") for row in rankings[: min(limit, len(rankings))]}
    shortlist = [
        row
        for row in scored_rows
        if row.get("source_family", "") in keep_sources
        and row_float(row.get("fold_switch_likelihood")) >= 0.45
        and row.get("coverage_class") != "already_represented_transition"
    ]
    shortlist.sort(
        key=lambda row: (
            row_float(row.get("discovery_priority_score")),
            row_float(row.get("fold_switch_likelihood")),
        ),
        reverse=True,
    )
    return shortlist[:limit]


def cluster_families(shortlist: list[dict[str, object]], known: dict[str, set[str]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in shortlist:
        pair = str(row.get("transition_family_pair", ""))
        context = str(row.get("context_flags", ""))
        key = f"{pair}|{context}"
        groups[key].append(row)
    clusters: list[dict[str, object]] = []
    for key, rows in groups.items():
        pair, context = key.split("|", 1)
        cov_class, novelty = coverage_class(pair, known)
        source_counter = Counter(str(row.get("source_family", "")) for row in rows)
        precursor_counter = Counter(transition_pair_parts(str(row.get("transition_family_pair", "")))[0] for row in rows)
        examples = sorted(rows, key=lambda row: row_float(row.get("fold_switch_likelihood")), reverse=True)
        clusters.append(
            {
                "cluster_id": f"extfs_cluster_{stable_hash(key) % 10**10:010d}",
                "transition_family_pair": pair,
                "context_imprint": context,
                "candidate_count": len(rows),
                "representative_source_family": source_counter.most_common(1)[0][0] if source_counter else "",
                "representative_example_id": examples[0].get("example_id", "") if examples else "",
                "shared_precursor_geometry": precursor_counter.most_common(1)[0][0] if precursor_counter else "",
                "mean_fold_switch_likelihood": safe_mean([row_float(row.get("fold_switch_likelihood")) for row in rows]),
                "max_fold_switch_likelihood": max([row_float(row.get("fold_switch_likelihood")) for row in rows] or [0.0]),
                "mean_neural_transition_signal": safe_mean([row_float(row.get("neural_transition_score")) for row in rows]),
                "mean_atlas_gap_score": safe_mean([row_float(row.get("atlas_gap_score")) for row in rows]),
                "coverage_class": cov_class,
                "already_represented_in_current_atlas": cov_class == "already_represented_transition",
                "novelty_score": novelty,
                "source_families": ";".join(sorted(source_counter)),
            }
        )
    clusters.sort(key=lambda row: (row_float(row.get("mean_fold_switch_likelihood")), row_float(row.get("novelty_score"))), reverse=True)
    return clusters


def motif_candidates(shortlist: list[dict[str, object]], known: dict[str, set[str]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in shortlist:
        families = split_words(row.get("generator_family"))
        subfamilies = split_words(row.get("generator_subfamily"))
        tokens = split_words(row.get("shard_tokens"))
        family_motif = " ".join(families[-3:]) if len(families) >= 3 else " ".join(families)
        subfamily_motif = " ".join(subfamilies[-3:]) if len(subfamilies) >= 3 else " ".join(subfamilies)
        shard_motif = " ".join(tokens[-3:]) if len(tokens) >= 3 else " ".join(tokens)
        key = f"{family_motif}|{subfamily_motif}|{row.get('context_flags', '')}"
        out = dict(row)
        out["family_motif"] = family_motif
        out["subfamily_motif"] = subfamily_motif
        out["shard_transition_motif"] = shard_motif
        groups[key].append(out)
    motifs: list[dict[str, object]] = []
    for key, rows in groups.items():
        family_motif, subfamily_motif, context = key.split("|", 2)
        source_counter = Counter(str(row.get("source_family", "")) for row in rows)
        represented = any(fam in known["precursor_families"] for fam in family_motif.split())
        motifs.append(
            {
                "motif_id": f"extmotif_{stable_hash(key) % 10**10:010d}",
                "family_motif": family_motif,
                "subfamily_motif": subfamily_motif,
                "context_support_pattern": context,
                "candidate_count": len(rows),
                "source_family_count": len(source_counter),
                "representative_source_family": source_counter.most_common(1)[0][0] if source_counter else "",
                "mean_fold_switch_likelihood": safe_mean([row_float(row.get("fold_switch_likelihood")) for row in rows]),
                "mean_neural_transition_signal": safe_mean([row_float(row.get("neural_transition_score")) for row in rows]),
                "already_contains_known_precursor_family": represented,
                "motif_novelty": 0.25 if represented else 1.0,
                "example_ids": ";".join(str(row.get("example_id", "")) for row in rows[:10]),
            }
        )
    motifs.sort(key=lambda row: (row_float(row.get("mean_fold_switch_likelihood")), row_float(row.get("motif_novelty"))), reverse=True)
    return motifs


def coverage_gap_rows(scored_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in scored_rows:
        groups[str(row.get("coverage_class", ""))].append(row)
    out: list[dict[str, object]] = []
    for coverage, rows in sorted(groups.items()):
        out.append(
            {
                "coverage_class": coverage,
                "candidate_count": len(rows),
                "high_confidence_count": sum(1 for row in rows if row_float(row.get("fold_switch_likelihood")) >= 0.65),
                "medium_confidence_count": sum(1 for row in rows if row_float(row.get("fold_switch_likelihood")) >= 0.55),
                "external_proxy_count": sum(1 for row in rows if row.get("externality_status") == "truly_external_proxy"),
                "mean_fold_switch_likelihood": safe_mean([row_float(row.get("fold_switch_likelihood")) for row in rows]),
                "mean_neural_transition_signal": safe_mean([row_float(row.get("neural_transition_score")) for row in rows]),
                "mean_atlas_gap_score": safe_mean([row_float(row.get("atlas_gap_score")) for row in rows]),
                "assessment": coverage_assessment(coverage, rows),
            }
        )
    return out


def coverage_assessment(coverage: str, rows: list[dict[str, object]]) -> str:
    high = sum(1 for row in rows if row_float(row.get("fold_switch_likelihood")) >= 0.65)
    medium = sum(1 for row in rows if row_float(row.get("fold_switch_likelihood")) >= 0.55)
    if coverage == "truly_novel_family_pair" and high:
        return "candidate_new_atlas_family"
    if coverage == "truly_novel_family_pair" and medium:
        return "medium_confidence_novel_family_follow_up"
    if "near_neighbor" in coverage and high:
        return "near_neighbor_expand_existing_family"
    if ("near_neighbor" in coverage or "partial_neighbor" in coverage) and medium:
        return "medium_confidence_near_neighbor_follow_up"
    if coverage == "already_represented_transition":
        return "already_represented_or_positive_control"
    return "limited_support_or_likely_false_positive"


def write_reports(
    *,
    out_dir: Path,
    rankings: list[dict[str, object]],
    clusters: list[dict[str, object]],
    motifs: list[dict[str, object]],
    coverage: list[dict[str, object]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = out_dir / "reports"
    report_dir.mkdir(exist_ok=True)
    lines = [
        "# External Fold-Switch Discovery Report",
        "",
        "This discovery pass uses the frozen PEG stack. It does not retrain, retune, or change the PEG front door.",
        "",
        f"- Ranked source candidates: `{len(rankings)}`",
        f"- Candidate family clusters: `{len(clusters)}`",
        f"- Precursor motif candidates: `{len(motifs)}`",
        "",
        "## Top Candidate Sources",
        "",
    ]
    for row in rankings[:15]:
        lines.append(
            f"- `{row.get('source_family')}`: priority `{row.get('max_discovery_priority_score')}`, score `{row.get('max_fold_switch_likelihood')}`, transition `{row.get('best_transition_family_pair')}`, coverage `{row.get('dominant_coverage_class')}`, recommendation `{row.get('recommendation')}`"
        )
    lines.extend(["", "## Coverage Gaps", ""])
    for row in coverage:
        lines.append(
            f"- `{row.get('coverage_class')}`: candidates `{row.get('candidate_count')}`, high-confidence `{row.get('high_confidence_count')}`, assessment `{row.get('assessment')}`"
        )
    recommendation = overall_recommendation(rankings, clusters)
    lines.extend(["", "## Recommendation", "", recommendation])
    (out_dir / "external_fold_switch_discovery_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    family_lines = [
        "# External Fold-Switch Family Report",
        "",
        "Candidate clusters are grouped by transition-family pair and context imprint.",
        "",
    ]
    for cluster in clusters[:30]:
        family_lines.append(
            f"- `{cluster.get('cluster_id')}`: pair `{cluster.get('transition_family_pair')}`, context `{cluster.get('context_imprint')}`, representative `{cluster.get('representative_source_family')}`, score `{cluster.get('mean_fold_switch_likelihood')}`, coverage `{cluster.get('coverage_class')}`"
        )
    (out_dir / "external_fold_switch_family_report.md").write_text("\n".join(family_lines) + "\n", encoding="utf-8")
    motif_lines = [
        "# External Precursor Motif Summary",
        "",
        "Motifs are local generator/subfamily/shard patterns enriched among shortlisted external candidates.",
        "",
    ]
    for motif in motifs[:30]:
        motif_lines.append(
            f"- `{motif.get('motif_id')}`: family motif `{motif.get('family_motif')}`, context `{motif.get('context_support_pattern')}`, count `{motif.get('candidate_count')}`, novelty `{motif.get('motif_novelty')}`"
        )
    (out_dir / "external_precursor_motif_summary.md").write_text("\n".join(motif_lines) + "\n", encoding="utf-8")
    coverage_lines = [
        "# External Coverage Gap Report",
        "",
        "Coverage classes compare candidate transitions against recovered fold-switch and precursor generator families.",
        "",
    ]
    for row in coverage:
        coverage_lines.append(
            f"- `{row.get('coverage_class')}`: `{row.get('assessment')}` with mean score `{row.get('mean_fold_switch_likelihood')}`"
        )
    (out_dir / "external_coverage_gap_report.md").write_text("\n".join(coverage_lines) + "\n", encoding="utf-8")
    for cluster in clusters[:10]:
        path = report_dir / f"{cluster.get('cluster_id')}.md"
        content = [
            f"# {cluster.get('cluster_id')}",
            "",
            f"- Transition family pair: `{cluster.get('transition_family_pair')}`",
            f"- Representative source: `{cluster.get('representative_source_family')}`",
            f"- Context imprint: `{cluster.get('context_imprint')}`",
            f"- Mean fold-switch likelihood: `{cluster.get('mean_fold_switch_likelihood')}`",
            f"- Mean neural transition signal: `{cluster.get('mean_neural_transition_signal')}`",
            f"- Coverage class: `{cluster.get('coverage_class')}`",
            f"- Already represented: `{cluster.get('already_represented_in_current_atlas')}`",
            "",
            "Why interesting: frozen-stack evidence suggests this cluster has recurring local transition geometry, external or under-covered source support, and a candidate precursor/generator motif worth manual atlas review.",
        ]
        path.write_text("\n".join(content) + "\n", encoding="utf-8")


def overall_recommendation(rankings: list[dict[str, object]], clusters: list[dict[str, object]]) -> str:
    queue = sum(1 for row in rankings if row.get("recommendation") == "queue_for_manual_follow_up")
    novel_clusters = sum(1 for row in clusters if row.get("coverage_class") in {"truly_novel_family_pair", "partial_neighbor_single_known_family"})
    if queue and novel_clusters:
        return "`queue for manual follow-up`: frozen-stack evidence finds medium-confidence external candidates, but they should expand the atlas only after structure/state review."
    if queue:
        return "`keep candidates as medium-confidence`: the candidates are interesting but mostly near current atlas families."
    return "`keep candidates as low-confidence only`: no strong novel family survived frozen-stack prioritization."


def build_external_fold_switch_discovery(
    *,
    holdout_dir: Path = DEFAULT_HOLDOUT_DIR,
    geometry_recovery_dir: Path = DEFAULT_GEOMETRY_RECOVERY_DIR,
    preswitch_analysis_dir: Path = DEFAULT_PRESWITCH_ANALYSIS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    shortlist_limit: int = 100,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    known = load_known_atlas(geometry_recovery_dir=geometry_recovery_dir, preswitch_analysis_dir=preswitch_analysis_dir)
    scored = build_candidate_scores(holdout_dir=holdout_dir, known=known)
    rankings = aggregate_by_source(scored)
    shortlist = shortlist_candidates(scored, rankings, limit=shortlist_limit)
    clusters = cluster_families(shortlist, known)
    motifs = motif_candidates(shortlist, known)
    coverage = coverage_gap_rows(scored)
    write_csv(out_dir / "external_fold_switch_candidate_scores.csv", scored)
    write_csv(out_dir / "external_discovery_ranking.csv", rankings)
    write_csv(out_dir / "external_fold_switch_candidate_shortlist.csv", shortlist)
    write_csv(out_dir / "external_fold_switch_family_clusters.csv", clusters)
    write_csv(out_dir / "external_precursor_motif_candidates.csv", motifs)
    write_csv(out_dir / "external_coverage_gap_analysis.csv", coverage)
    write_reports(out_dir=out_dir, rankings=rankings, clusters=clusters, motifs=motifs, coverage=coverage)
    metadata = {
        "output_dir": str(out_dir),
        "scored_candidates": len(scored),
        "ranked_sources": len(rankings),
        "shortlist_rows": len(shortlist),
        "family_clusters": len(clusters),
        "motif_candidates": len(motifs),
        "known_precursor_families": len(known["precursor_families"]),
        "known_transition_pairs": len(known["known_transition_pairs"]),
        "recommendation": overall_recommendation(rankings, clusters),
        "outputs": {
            "candidate_scores": str(out_dir / "external_fold_switch_candidate_scores.csv"),
            "candidate_shortlist": str(out_dir / "external_fold_switch_candidate_shortlist.csv"),
            "family_clusters": str(out_dir / "external_fold_switch_family_clusters.csv"),
            "motif_candidates": str(out_dir / "external_precursor_motif_candidates.csv"),
            "coverage_gap_analysis": str(out_dir / "external_coverage_gap_analysis.csv"),
            "discovery_ranking": str(out_dir / "external_discovery_ranking.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mine frozen PEG external holdouts for fold-switch candidates.")
    parser.add_argument("--holdout-dir", type=Path, default=DEFAULT_HOLDOUT_DIR)
    parser.add_argument("--geometry-recovery-dir", type=Path, default=DEFAULT_GEOMETRY_RECOVERY_DIR)
    parser.add_argument("--preswitch-analysis-dir", type=Path, default=DEFAULT_PRESWITCH_ANALYSIS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shortlist-limit", type=int, default=100)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_external_fold_switch_discovery(
        holdout_dir=args.holdout_dir,
        geometry_recovery_dir=args.geometry_recovery_dir,
        preswitch_analysis_dir=args.preswitch_analysis_dir,
        out_dir=args.out_dir,
        shortlist_limit=args.shortlist_limit,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
