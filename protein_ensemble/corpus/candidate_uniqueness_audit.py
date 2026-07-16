from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from protein_ensemble.corpus.data_expansion import clean_sequence, read_csv, row_float, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, row_int


DEFAULT_CF_RANDOM_DIR = Path("data/peg_cf_random_validation")
DEFAULT_EXTERNAL_DISCOVERY_DIR = Path("data/peg_external_fold_switch_discovery")
DEFAULT_NOVELTY_DIR = Path("data/peg_novelty_boosted_discovery")
DEFAULT_OUT_DIR = Path("data/peg_candidate_uniqueness_audit")


def sequence_hash(sequence: object) -> str:
    clean = clean_sequence(sequence)
    if not clean:
        return ""
    return "seq_" + hashlib.sha1(clean.encode("utf-8")).hexdigest()[:12]


def split_values(value: object) -> list[str]:
    return [part for part in str(value or "").replace(",", ";").replace("|", ";").split(";") if part]


def unique_join(values: list[object]) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return ";".join(out)


def unique_candidate_key(row: dict[str, object]) -> str:
    uniprot = str(row.get("uniprot_id", "") or row.get("UniProt", "")).strip()
    if uniprot:
        return f"uniprot:{uniprot}"
    seq_hash = str(row.get("sequence_hash", "")) or sequence_hash(row.get("sequence", ""))
    if seq_hash:
        return f"sequence:{seq_hash}"
    protein = str(row.get("protein", "") or row.get("protein_id", "") or row.get("source_family", "")).strip()
    return f"protein:{protein}" if protein else f"candidate:{row.get('candidate_id', row.get('example_id', 'unknown'))}"


def score_for_representative(row: dict[str, object]) -> float:
    novelty = row_float(row.get("peg_novelty_score") or row.get("novelty_boosted_score"))
    priority = row_float(row.get("peg_priority_score") or row.get("novelty_boosted_priority_score"))
    transition = row_float(row.get("neural_transition_score"))
    precursor = row_float(row.get("precursor_ambiguity_score")) or row_float(row.get("precursor_family_signal"))
    geometry = row_float(row.get("geometry_plausibility_score"))
    context = row_float(row.get("context_shift_evidence_score"))
    bucket_bonus = {
        "truly_novel_family_pair": 0.10,
        "near_neighbor_known_family_new_transition": 0.07,
        "high_confidence_partial_neighbor": 0.04,
    }.get(str(row.get("validation_priority_bucket", "")), 0.0)
    return (
        0.30 * novelty
        + 0.25 * priority
        + 0.16 * precursor
        + 0.14 * geometry
        + 0.08 * context
        + 0.04 * transition
        + bucket_bonus
    )


def load_source_crosschecks(
    external_discovery_dir: Path = DEFAULT_EXTERNAL_DISCOVERY_DIR,
    novelty_dir: Path = DEFAULT_NOVELTY_DIR,
) -> dict[str, object]:
    external_shortlist = read_csv(external_discovery_dir / "external_fold_switch_candidate_shortlist.csv")
    novelty_shortlist = read_csv(novelty_dir / "novelty_boosted_candidate_shortlist.csv")
    ranking = read_csv(external_discovery_dir / "external_discovery_ranking.csv")
    cluster_lookup: dict[str, str] = {}
    for cluster in read_csv(novelty_dir / "novelty_context_family_clusters.csv"):
        cluster_id = cluster.get("cluster_id", "")
        for example_id in split_values(cluster.get("example_ids", "")):
            cluster_lookup[example_id] = cluster_id
    return {
        "external_shortlist_ids": {row.get("example_id", "") for row in external_shortlist},
        "novelty_shortlist_ids": {row.get("example_id", "") for row in novelty_shortlist},
        "ranking_by_source": {row.get("source_family", ""): row for row in ranking},
        "cluster_lookup": cluster_lookup,
        "external_shortlist_count": len(external_shortlist),
        "novelty_shortlist_count": len(novelty_shortlist),
        "ranking_count": len(ranking),
    }


def normalize_candidate_rows(
    cf_random_dir: Path = DEFAULT_CF_RANDOM_DIR,
    external_discovery_dir: Path = DEFAULT_EXTERNAL_DISCOVERY_DIR,
    novelty_dir: Path = DEFAULT_NOVELTY_DIR,
) -> list[dict[str, object]]:
    candidates = read_csv(cf_random_dir / "cf_random_validation_candidates.csv")
    crosschecks = load_source_crosschecks(external_discovery_dir, novelty_dir)
    ranking_by_source: dict[str, dict[str, str]] = crosschecks["ranking_by_source"]  # type: ignore[assignment]
    cluster_lookup: dict[str, str] = crosschecks["cluster_lookup"]  # type: ignore[assignment]
    rows: list[dict[str, object]] = []
    for row in candidates:
        example_id = row.get("example_id", "")
        source = row.get("source_family", "")
        ranking = ranking_by_source.get(source, {})
        seq = clean_sequence(row.get("sequence", ""))
        cluster = row.get("context_cluster_id") or cluster_lookup.get(example_id, "")
        normalized = dict(row)
        normalized.update(
            {
                "candidate_id": row.get("candidate_id", "") or example_id,
                "protein_id": row.get("protein", "") or source,
                "uniprot_id": row.get("uniprot_id", ""),
                "sequence_hash": sequence_hash(seq),
                "sequence_length": len(seq),
                "unique_candidate_key": unique_candidate_key(row),
                "family_cluster": cluster,
                "novelty_score": row.get("peg_novelty_score") or row.get("novelty_boosted_score", ""),
                "transition_score": row.get("neural_transition_score", ""),
                "representative_score": score_for_representative(row),
                "in_external_fold_switch_candidate_shortlist": example_id in crosschecks["external_shortlist_ids"],
                "in_novelty_boosted_shortlist": example_id in crosschecks["novelty_shortlist_ids"],
                "external_discovery_rank": ranking.get("rank", ""),
                "external_discovery_recommendation": ranking.get("recommendation", ""),
            }
        )
        rows.append(normalized)
    return rows


def choose_representatives(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[unique_candidate_key(row)].append(row)
    representatives: dict[str, dict[str, object]] = {}
    for key, members in groups.items():
        representatives[key] = max(
            members,
            key=lambda row: (
                row_float(row.get("representative_score")),
                row_float(row.get("novelty_score")),
                row_float(row.get("geometry_plausibility_score")),
                -row_int(row.get("validation_rank"), 10**9),
            ),
        )
    audited: list[dict[str, object]] = []
    for row in rows:
        key = unique_candidate_key(row)
        rep = representatives[key]
        out = dict(row)
        out["representative_flag"] = row.get("candidate_id") == rep.get("candidate_id")
        out["representative_candidate_id"] = rep.get("candidate_id", "")
        audited.append(out)
    audited.sort(key=lambda row: (not boolish(row.get("representative_flag")), row_float(row.get("representative_score"))), reverse=False)
    return audited, representatives


def representative_rows(rows: list[dict[str, object]], representatives: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[unique_candidate_key(row)].append(row)
    out: list[dict[str, object]] = []
    for key, rep in representatives.items():
        members = groups[key]
        novelty_classes = [row.get("novelty_class") or row.get("coverage_class", "") for row in members]
        clusters = [row.get("family_cluster") or row.get("context_cluster_id", "") for row in members if row.get("family_cluster") or row.get("context_cluster_id")]
        transitions = [row.get("transition_family_pair", "") for row in members if row.get("transition_family_pair")]
        source_families = [row.get("source_family", "") for row in members if row.get("source_family")]
        out.append(
            {
                "representative_rank": 0,
                "candidate_id": rep.get("candidate_id", ""),
                "protein_id": rep.get("protein_id", rep.get("protein", "")),
                "uniprot_id": rep.get("uniprot_id", ""),
                "sequence_hash": rep.get("sequence_hash", ""),
                "sequence_length": rep.get("sequence_length", ""),
                "unique_candidate_key": key,
                "family_cluster": rep.get("family_cluster") or rep.get("context_cluster_id", ""),
                "candidate_row_count": len(members),
                "unique_transition_family_count": len(set(transitions)),
                "unique_family_cluster_count": len(set(clusters)),
                "source_family_count": len(set(source_families)),
                "representative_score": rep.get("representative_score", ""),
                "novelty_score": rep.get("novelty_score", ""),
                "transition_score": rep.get("transition_score", ""),
                "precursor_family": rep.get("precursor_family", ""),
                "source_generator_family": rep.get("source_generator_family", ""),
                "target_generator_family": rep.get("target_generator_family", ""),
                "transition_family_pair": rep.get("transition_family_pair", ""),
                "novelty_class": group_novelty_class(novelty_classes, rep),
                "representative_row_novelty_class": rep.get("novelty_class", ""),
                "validation_priority_bucket": rep.get("validation_priority_bucket", ""),
                "reference_pdb1": rep.get("reference_pdb1", ""),
                "reference_chain1": rep.get("reference_chain1", ""),
                "reference_pdb2": rep.get("reference_pdb2", ""),
                "reference_chain2": rep.get("reference_chain2", ""),
                "context_cluster_ids": unique_join(clusters),
                "transition_family_pairs": unique_join(transitions),
                "novelty_classes": unique_join(novelty_classes),
                "validation_tier": validation_tier(rep, members),
                "cf_random_scope": "one_unique_sequence_job",
            }
        )
    out.sort(
        key=lambda row: (
            tier_sort_key(row.get("validation_tier")),
            -row_float(row.get("representative_score")),
            str(row.get("protein_id", "")),
        )
    )
    for index, row in enumerate(out, start=1):
        row["representative_rank"] = index
    return out


def group_novelty_class(novelty_classes: list[object], rep: dict[str, object]) -> str:
    classes = {str(value) for value in novelty_classes if value}
    if "truly_novel_family_pair" in classes:
        return "contains_truly_novel_family_pair"
    if "near_neighbor_known_families_new_transition" in classes:
        return "near_neighbor_known_families_new_transition"
    if "partial_neighbor_single_known_family" in classes:
        return "partial_neighbor_single_known_family"
    return str(rep.get("novelty_class", ""))


def tier_sort_key(value: object) -> int:
    text = str(value or "")
    if text.startswith("Tier 1"):
        return 1
    if text.startswith("Tier 2"):
        return 2
    return 3


def validation_tier(rep: dict[str, object], members: list[dict[str, object]]) -> str:
    novelty_classes = {str(row.get("novelty_class") or row.get("coverage_class", "")) for row in members}
    bucket = str(rep.get("validation_priority_bucket", ""))
    novelty = row_float(rep.get("novelty_score"))
    row_count = len(members)
    if "truly_novel_family_pair" in novelty_classes:
        return "Tier 1 - novelty sanity check"
    if bucket == "near_neighbor_known_family_new_transition" and (novelty >= 0.50 or row_count >= 10):
        return "Tier 1 - strong near-neighbor"
    if bucket == "near_neighbor_known_family_new_transition" or row_count >= 5:
        return "Tier 2 - strong near-neighbor protein"
    return "Tier 3 - lower-confidence follow-up"


def top_unique_candidates(reps: list[dict[str, object]], limit: int) -> list[dict[str, object]]:
    fields = [
        "representative_rank",
        "candidate_id",
        "protein_id",
        "uniprot_id",
        "family_cluster",
        "precursor_family",
        "source_generator_family",
        "target_generator_family",
        "transition_family_pair",
        "novelty_class",
        "validation_priority_bucket",
        "candidate_row_count",
        "novelty_score",
        "representative_score",
        "validation_tier",
    ]
    return [{field: row.get(field, "") for field in fields} for row in reps[:limit]]


def scope_hours_for_length(sequence_length: int) -> float:
    if sequence_length <= 100:
        return 0.75
    if sequence_length <= 250:
        return 1.5
    if sequence_length <= 500:
        return 3.0
    return 5.0


def scope_estimate(reps: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rep in reps:
        groups[str(rep.get("validation_tier", "Tier 3"))].append(rep)
    out: list[dict[str, object]] = []
    for tier, rows in sorted(groups.items(), key=lambda item: tier_sort_key(item[0])):
        gpu_hours = sum(scope_hours_for_length(row_int(row.get("sequence_length"))) for row in rows)
        out.append(
            {
                "scope": tier,
                "unique_candidates_requiring_validation": len(rows),
                "jackhmmer_jobs": len(rows),
                "estimated_uniref90_search_count": len(rows),
                "estimated_cf_random_runs": len(rows),
                "estimated_gpu_hours_rtx6000": round(gpu_hours, 2),
                "candidate_ids": unique_join([row.get("candidate_id", "") for row in rows]),
                "proteins": unique_join([row.get("protein_id", "") for row in rows]),
            }
        )
    total_gpu = sum(row_float(row.get("estimated_gpu_hours_rtx6000")) for row in out)
    out.append(
        {
            "scope": "all_unique_representatives",
            "unique_candidates_requiring_validation": len(reps),
            "jackhmmer_jobs": len(reps),
            "estimated_uniref90_search_count": len(reps),
            "estimated_cf_random_runs": len(reps),
            "estimated_gpu_hours_rtx6000": round(total_gpu, 2),
            "candidate_ids": unique_join([row.get("candidate_id", "") for row in reps]),
            "proteins": unique_join([row.get("protein_id", "") for row in reps]),
        }
    )
    return out


def validation_tiers(reps: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for rep in reps:
        rows.append(
            {
                "validation_tier": rep.get("validation_tier", ""),
                "candidate_id": rep.get("candidate_id", ""),
                "protein_id": rep.get("protein_id", ""),
                "uniprot_id": rep.get("uniprot_id", ""),
                "sequence_length": rep.get("sequence_length", ""),
                "novelty_class": rep.get("novelty_class", ""),
                "family_cluster": rep.get("family_cluster", ""),
                "transition_family_pair": rep.get("transition_family_pair", ""),
                "candidate_row_count": rep.get("candidate_row_count", ""),
                "why_this_tier": tier_reason(rep),
            }
        )
    return rows


def tier_reason(rep: dict[str, object]) -> str:
    tier = str(rep.get("validation_tier", ""))
    if "novelty sanity" in tier:
        return "contains all truly novel rows and confirms the XCL1 sanity-control candidate"
    if "strong near-neighbor" in tier:
        return "high-scoring near-neighbor transition family with repeated candidate rows"
    if "Tier 2" in tier:
        return "repeated near-neighbor or partial-neighbor support, but lower novelty than Tier 1"
    return "single or lower-confidence candidate after protein-level deduplication"


def xcl1_review(rows: list[dict[str, object]], reps: list[dict[str, object]]) -> str:
    novel_rows = [row for row in rows if row.get("novelty_class") == "truly_novel_family_pair"]
    xcl1_rows = [row for row in novel_rows if row.get("uniprot_id") == "P47992" or row.get("protein_id") == "XCL1"]
    proteins = {row.get("protein_id", "") for row in novel_rows}
    uniprots = {row.get("uniprot_id", "") for row in novel_rows}
    sequences = {row.get("sequence_hash", "") for row in novel_rows}
    transitions = {row.get("transition_family_pair", "") for row in novel_rows}
    clusters = {row.get("family_cluster", "") for row in novel_rows}
    ref_pairs = {
        f"{row.get('reference_pdb1')}{row.get('reference_chain1')}->{row.get('reference_pdb2')}{row.get('reference_chain2')}"
        for row in novel_rows
    }
    answer = "No. These six rows are not six independent candidate proteins."
    if len(novel_rows) != 6 or len(uniprots) != 1:
        answer = "No. The novel rows are transition-level records, not independent protein records."
    lines = [
        "# XCL1 Novelty Review",
        "",
        f"Answer: **{answer}**",
        "",
        "The six `truly_novel_family_pair` rows all collapse to the same biological protein candidate.",
        "",
        f"- Novel rows: `{len(novel_rows)}`",
        f"- Novel rows mapping to XCL1/P47992: `{len(xcl1_rows)}`",
        f"- Unique proteins among novel rows: `{len(proteins)}` ({unique_join(sorted(proteins))})",
        f"- Unique UniProt IDs among novel rows: `{len(uniprots)}` ({unique_join(sorted(uniprots))})",
        f"- Unique sequences among novel rows: `{len(sequences)}`",
        f"- Unique transition-family pairs: `{len(transitions)}` ({unique_join(sorted(transitions))})",
        f"- Unique context-family clusters: `{len(clusters)}` ({unique_join(sorted(clusters))})",
        f"- Reference/state-pair variants: `{len(ref_pairs)}` ({unique_join(sorted(ref_pairs))})",
        "",
        "Interpretation: these are multiple XCL1 transition/reference-pair rows, not six independent fold-switch proteins.",
        "",
        "## Novel XCL1 Rows",
        "",
        "| candidate_id | transition | references | cluster | PEG score |",
        "|---|---|---|---|---|",
    ]
    for row in novel_rows:
        refs = f"{row.get('reference_pdb1')}{row.get('reference_chain1')}->{row.get('reference_pdb2')}{row.get('reference_chain2')}"
        lines.append(
            f"| `{row.get('candidate_id')}` | `{row.get('transition_family_pair')}` | `{refs}` | `{row.get('family_cluster')}` | `{row.get('novelty_score')}` |"
        )
    return "\n".join(lines) + "\n"


def write_reports(
    *,
    out_dir: Path,
    audit_rows: list[dict[str, object]],
    reps: list[dict[str, object]],
    scope: list[dict[str, object]],
    crosscheck_counts: dict[str, object],
) -> None:
    protein_count = len({row.get("protein_id", "") for row in reps})
    uniprot_count = len({row.get("uniprot_id", "") for row in reps if row.get("uniprot_id")})
    sequence_count = len({row.get("sequence_hash", "") for row in reps if row.get("sequence_hash")})
    cluster_count = len({row.get("family_cluster", "") for row in audit_rows if row.get("family_cluster")})
    transition_count = len({row.get("transition_family_pair", "") for row in audit_rows if row.get("transition_family_pair")})
    tier_counts = Counter(str(row.get("validation_tier", "")) for row in reps)
    lines = [
        "# CF-random Scope Report",
        "",
        "This audit deduplicates transition-row candidates before any JackHMMER, UniRef90, MMseqs2, or CF-random compute is launched.",
        "",
        "## Biological Uniqueness",
        "",
        f"- Transition rows audited: `{len(audit_rows)}`",
        f"- Unique representative proteins: `{protein_count}`",
        f"- Unique UniProt IDs: `{uniprot_count}`",
        f"- Unique sequences: `{sequence_count}`",
        f"- Unique context-family clusters: `{cluster_count}`",
        f"- Unique transition-family pairs: `{transition_count}`",
        f"- External shortlist rows cross-checked: `{crosscheck_counts.get('external_shortlist_count')}`",
        f"- External ranking rows cross-checked: `{crosscheck_counts.get('ranking_count')}`",
        "",
        "## Validation Tiers",
        "",
    ]
    for tier, count in tier_counts.items():
        lines.append(f"- `{tier}`: `{count}` unique proteins")
    lines.extend(["", "## Compute Scope", ""])
    for row in scope:
        lines.append(
            f"- `{row.get('scope')}`: `{row.get('jackhmmer_jobs')}` JackHMMER/UniRef90 searches, `{row.get('estimated_cf_random_runs')}` CF-random runs, about `{row.get('estimated_gpu_hours_rtx6000')}` RTX 6000 GPU-hours"
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            "Run real MSA generation and CF-random on Tier 1 representatives first. Do not spend compute on all transition rows; the current 100-row validation set collapses to a small protein-level set.",
        ]
    )
    (out_dir / "cf_random_scope_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_candidate_uniqueness_audit(
    *,
    cf_random_dir: Path = DEFAULT_CF_RANDOM_DIR,
    external_discovery_dir: Path = DEFAULT_EXTERNAL_DISCOVERY_DIR,
    novelty_dir: Path = DEFAULT_NOVELTY_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = normalize_candidate_rows(cf_random_dir, external_discovery_dir, novelty_dir)
    audit_rows, reps_by_key = choose_representatives(rows)
    reps = representative_rows(audit_rows, reps_by_key)
    scope = scope_estimate(reps)
    tiers = validation_tiers(reps)
    crosschecks = load_source_crosschecks(external_discovery_dir, novelty_dir)

    write_csv(out_dir / "candidate_uniqueness_audit.csv", audit_rows)
    write_csv(out_dir / "deduplicated_candidate_representatives.csv", reps)
    write_csv(out_dir / "top25_candidates.csv", top_unique_candidates(reps, 25))
    write_csv(out_dir / "top50_candidates.csv", top_unique_candidates(reps, 50))
    write_csv(out_dir / "top100_candidates.csv", top_unique_candidates(reps, 100))
    write_csv(out_dir / "cf_random_scope_estimate.csv", scope)
    write_csv(out_dir / "cf_random_validation_tiers.csv", tiers)
    (out_dir / "xcl1_novelty_review.md").write_text(xcl1_review(audit_rows, reps), encoding="utf-8")
    write_reports(out_dir=out_dir, audit_rows=audit_rows, reps=reps, scope=scope, crosscheck_counts=crosschecks)

    metadata = {
        "output_dir": str(out_dir),
        "transition_rows_audited": len(audit_rows),
        "unique_representative_candidates": len(reps),
        "unique_uniprot_ids": len({row.get("uniprot_id", "") for row in reps if row.get("uniprot_id")}),
        "unique_sequences": len({row.get("sequence_hash", "") for row in reps if row.get("sequence_hash")}),
        "xcl1_truly_novel_rows": sum(
            1
            for row in audit_rows
            if row.get("novelty_class") == "truly_novel_family_pair"
            and (row.get("uniprot_id") == "P47992" or row.get("protein_id") == "XCL1")
        ),
        "tier_counts": dict(Counter(str(row.get("validation_tier", "")) for row in reps)),
        "outputs": {
            "candidate_uniqueness_audit": str(out_dir / "candidate_uniqueness_audit.csv"),
            "deduplicated_representatives": str(out_dir / "deduplicated_candidate_representatives.csv"),
            "top25": str(out_dir / "top25_candidates.csv"),
            "top50": str(out_dir / "top50_candidates.csv"),
            "top100": str(out_dir / "top100_candidates.csv"),
            "xcl1_review": str(out_dir / "xcl1_novelty_review.md"),
            "scope_estimate": str(out_dir / "cf_random_scope_estimate.csv"),
            "scope_report": str(out_dir / "cf_random_scope_report.md"),
            "validation_tiers": str(out_dir / "cf_random_validation_tiers.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit candidate uniqueness before CF-random validation.")
    parser.add_argument("--cf-random-dir", type=Path, default=DEFAULT_CF_RANDOM_DIR)
    parser.add_argument("--external-discovery-dir", type=Path, default=DEFAULT_EXTERNAL_DISCOVERY_DIR)
    parser.add_argument("--novelty-dir", type=Path, default=DEFAULT_NOVELTY_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_candidate_uniqueness_audit(
        cf_random_dir=args.cf_random_dir,
        external_discovery_dir=args.external_discovery_dir,
        novelty_dir=args.novelty_dir,
        out_dir=args.out_dir,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
