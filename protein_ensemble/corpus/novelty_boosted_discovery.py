from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.external_fold_switch_discovery import transition_pair_parts
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, row_int


DEFAULT_PREVIOUS_DISCOVERY_DIR = Path("data/peg_external_fold_switch_discovery")
DEFAULT_SHARD_GRAMMAR_DIR = Path("data/psibelius_shard_grammar")
DEFAULT_OUT_DIR = Path("data/peg_novelty_boosted_discovery")

CONTEXT_TERMS = {
    "metal": ("metal", "zn", "zinc", "ca_", "mg_", "ion"),
    "ligand": ("ligand", "holo", "apo_holo", "cofactor"),
    "interface": ("interface", "inter_chain", "assembly", "oligomer", "dimer", "partner"),
    "same_sequence": ("same_sequence", "same-sequence"),
    "pH_like": ("ph", "acidic", "endosomal", "lysosomal"),
    "redox_like": ("redox", "oxidation", "disulfide", "cys"),
    "antibody_like": ("antibody", "antigen"),
    "precursor": ("precursor", "pre-switch", "preswitch"),
}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def split_tokens(value: object) -> list[str]:
    return [token for token in re.split(r"[;,\s|]+", str(value or "").strip()) if token]


def signature_terms(value: object) -> set[str]:
    terms: set[str] = set()
    for part in re.split(r"[;,\s|]+", str(value or "")):
        clean = part.strip().lower()
        if not clean:
            continue
        if ":" in clean:
            key, raw = clean.split(":", 1)
            terms.add(key)
            try:
                amount = float(raw)
            except ValueError:
                continue
            if amount > 0:
                terms.add(f"{key}>0")
        else:
            terms.add(clean)
    return terms


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / len(left | right)


def context_text(row: dict[str, object]) -> str:
    fields = [
        row.get("context_flags", ""),
        row.get("benchmark_class", ""),
        row.get("external_holdout_classes", ""),
        row.get("externality_status", ""),
        row.get("example_type", ""),
        row.get("gate_reason", ""),
    ]
    return " ".join(str(field).lower() for field in fields)


def context_class(row: dict[str, object]) -> str:
    text = context_text(row)
    classes = [name for name, terms in CONTEXT_TERMS.items() if any(term in text for term in terms)]
    return ";".join(classes) if classes else "geometry_only"


def context_shift_score(row: dict[str, object]) -> float:
    classes = set(split_tokens(context_class(row)))
    score = 0.0
    if "same_sequence" in classes:
        score += 0.28
    if "interface" in classes:
        score += 0.22
    if "metal" in classes:
        score += 0.20
    if "ligand" in classes:
        score += 0.18
    if "pH_like" in classes or "redox_like" in classes:
        score += 0.16
    if "antibody_like" in classes:
        score += 0.12
    if "precursor" in classes:
        score += 0.10
    if context_class(row) != "geometry_only":
        score += 0.06
    return clamp(score)


def same_sequence_support(row: dict[str, object]) -> float:
    text = context_text(row)
    score = 0.0
    if "same_sequence" in text:
        score += 0.55
    if row_float(row.get("same_sequence_ambiguity_signal")) > 0:
        score += 0.25 * row_float(row.get("same_sequence_ambiguity_signal"))
    if "same-sequence" in text:
        score += 0.10
    return clamp(score)


def precursor_ambiguity_score(row: dict[str, object]) -> float:
    score = 0.0
    if boolish(row.get("precursor_label")):
        score += 0.22
    if boolish(row.get("transition_prone_label")):
        score += 0.20
    coverage = str(row.get("coverage_class", ""))
    if coverage == "partial_neighbor_single_known_family":
        score += 0.28
    elif coverage == "near_neighbor_known_families_new_transition":
        score += 0.22
    elif coverage == "truly_novel_family_pair":
        score += 0.12
    det_rank = row_int(row.get("deterministic_target_rank"))
    neural_rank = row_int(row.get("neural_target_rank"))
    hybrid_rank = row_int(row.get("hybrid_target_rank"))
    if det_rank == 0 and (neural_rank > 0 or hybrid_rank > 0):
        score += 0.20
    if boolish(row.get("used_neural_reranking")):
        score += 0.08
    score += 0.12 * row_float(row.get("precursor_family_signal"))
    return clamp(score)


def load_token_attributes(shard_grammar_dir: Path = DEFAULT_SHARD_GRAMMAR_DIR) -> dict[str, dict[str, str]]:
    rows = read_csv(shard_grammar_dir / "shard_tokenization_manifest.csv")
    return {row.get("token_id", ""): row for row in rows if row.get("token_id")}


def token_rows_for_candidate(row: dict[str, object], token_attributes: dict[str, dict[str, str]]) -> list[dict[str, str] | None]:
    return [token_attributes.get(token) for token in split_tokens(row.get("shard_tokens"))]


def geometry_plausibility(row: dict[str, object], token_attributes: dict[str, dict[str, str]]) -> dict[str, object]:
    tokens = split_tokens(row.get("shard_tokens"))
    attrs = token_rows_for_candidate(row, token_attributes)
    if not tokens:
        return {
            "token_count": 0,
            "found_token_count": 0,
            "shard_consistency_score": 0.0,
            "generator_family_consistency_score": 0.0,
            "local_torsion_continuity_score": 0.0,
            "torsion_signature_completeness": 0.0,
            "contact_topology_score": 0.0,
            "secondary_structure_completeness": 0.0,
            "geometry_plausibility_score": 0.0,
            "geometry_gate_status": "rejected_geometry_issue",
            "geometry_gate_pass": False,
            "geometry_reason_codes": "missing_shard_path",
        }
    found = [attr for attr in attrs if attr]
    found_ratio = len(found) / len(tokens)
    row_families = split_tokens(row.get("generator_family"))
    family_matches = 0
    family_checks = 0
    for index, attr in enumerate(attrs):
        if not attr:
            continue
        expected = row_families[index] if index < len(row_families) else ""
        if expected:
            family_checks += 1
            family_matches += int(attr.get("generator_family") == expected)
    family_consistency = family_matches / family_checks if family_checks else found_ratio
    torsion_sets = [signature_terms(attr.get("torsion_signature", "")) for attr in found]
    torsion_completeness = sum(1 for terms in torsion_sets if terms) / len(tokens)
    contact_terms = [signature_terms(attr.get("contact_signature", "")) for attr in found]
    contact_completeness = sum(1 for terms in contact_terms if terms) / len(tokens)
    secondary_completeness = sum(
        1 for attr in found if str(attr.get("secondary_structure_signature", "")).strip()
    ) / len(tokens)
    if len(torsion_sets) <= 1:
        torsion_continuity = 0.75 if torsion_sets and torsion_sets[0] else 0.0
    else:
        pair_scores = [jaccard(left, right) for left, right in zip(torsion_sets, torsion_sets[1:])]
        torsion_continuity = 0.25 + 0.75 * safe_mean(pair_scores)
    if len(contact_terms) <= 1:
        contact_topology = contact_completeness
    else:
        pair_contact = [jaccard(left, right) for left, right in zip(contact_terms, contact_terms[1:])]
        contact_topology = 0.5 * contact_completeness + 0.5 * (0.25 + 0.75 * safe_mean(pair_contact))
    geometry_score = clamp(
        0.24 * found_ratio
        + 0.20 * family_consistency
        + 0.20 * torsion_completeness
        + 0.14 * torsion_continuity
        + 0.14 * contact_topology
        + 0.08 * secondary_completeness
    )
    reason_codes: list[str] = []
    if found_ratio < 0.6:
        reason_codes.append("missing_shard_tokens")
    if family_consistency < 0.55:
        reason_codes.append("generator_family_inconsistent")
    if torsion_completeness < 0.6:
        reason_codes.append("incomplete_torsion_signature")
    if contact_topology < 0.45:
        reason_codes.append("weak_contact_topology")
    if geometry_score >= 0.72 and found_ratio >= 0.8 and family_consistency >= 0.7:
        status = "accepted_geometry_clean"
        gate_pass = True
    elif geometry_score >= 0.56 and found_ratio >= 0.6 and family_consistency >= 0.55:
        status = "accepted_geometry_borderline"
        gate_pass = True
    elif found_ratio < 0.6 or torsion_completeness < 0.5:
        status = "rejected_geometry_issue"
        gate_pass = False
    else:
        status = "rejected_plausibility_issue"
        gate_pass = False
    return {
        "token_count": len(tokens),
        "found_token_count": len(found),
        "shard_consistency_score": found_ratio,
        "generator_family_consistency_score": family_consistency,
        "local_torsion_continuity_score": torsion_continuity,
        "torsion_signature_completeness": torsion_completeness,
        "contact_topology_score": contact_topology,
        "secondary_structure_completeness": secondary_completeness,
        "geometry_plausibility_score": geometry_score,
        "geometry_gate_status": status,
        "geometry_gate_pass": gate_pass,
        "geometry_reason_codes": ";".join(reason_codes) if reason_codes else "geometry_plausible",
    }


def support_counts(rows: list[dict[str, object]]) -> dict[str, Counter[str]]:
    pair_counts: Counter[str] = Counter()
    pair_context_counts: Counter[str] = Counter()
    motif_counts: Counter[str] = Counter()
    for row in rows:
        pair = str(row.get("transition_family_pair", ""))
        ctx = context_class(row)
        families = split_tokens(row.get("generator_family"))
        motif = " ".join(families[-3:]) if len(families) >= 3 else " ".join(families)
        pair_counts[pair] += 1
        pair_context_counts[f"{pair}|{ctx}"] += 1
        motif_counts[f"{motif}|{ctx}"] += 1
    return {"pair": pair_counts, "pair_context": pair_context_counts, "motif": motif_counts}


def coherence_score(row: dict[str, object], counts: dict[str, Counter[str]]) -> float:
    pair = str(row.get("transition_family_pair", ""))
    ctx = context_class(row)
    families = split_tokens(row.get("generator_family"))
    motif = " ".join(families[-3:]) if len(families) >= 3 else " ".join(families)
    max_pair = max(counts["pair"].values() or [1])
    max_pair_context = max(counts["pair_context"].values() or [1])
    max_motif = max(counts["motif"].values() or [1])
    pair_score = math.log1p(counts["pair"][pair]) / math.log1p(max_pair)
    pair_context_score = math.log1p(counts["pair_context"][f"{pair}|{ctx}"]) / math.log1p(max_pair_context)
    motif_score = math.log1p(counts["motif"][f"{motif}|{ctx}"]) / math.log1p(max_motif)
    return clamp(0.40 * pair_score + 0.35 * pair_context_score + 0.25 * motif_score)


def novelty_boosted_score(
    row: dict[str, object],
    counts: dict[str, Counter[str]],
    token_attributes: dict[str, dict[str, str]],
) -> dict[str, object]:
    geom = geometry_plausibility(row, token_attributes)
    context_score = context_shift_score(row)
    precursor_score = precursor_ambiguity_score(row)
    same_seq = same_sequence_support(row)
    novelty = row_float(row.get("atlas_gap_score"))
    base = row_float(row.get("fold_switch_likelihood"))
    neural = row_float(row.get("neural_transition_score"))
    coherence = coherence_score(row, counts)
    geom_score = row_float(geom.get("geometry_plausibility_score"))
    raw_score = (
        0.40 * base
        + 0.18 * context_score
        + 0.14 * precursor_score
        + 0.12 * coherence
        + 0.10 * novelty
        + 0.04 * same_seq
        + 0.02 * neural
    )
    if row.get("coverage_class") == "already_represented_transition":
        raw_score *= 0.70
    if not geom.get("geometry_gate_pass"):
        raw_score *= 0.45
    boosted = clamp(raw_score * (0.70 + 0.30 * geom_score))
    priority = clamp(boosted * (0.42 + 0.28 * novelty + 0.20 * context_score + 0.10 * coherence))
    out = dict(row)
    out.update(geom)
    out.update(
        {
            "context_class": context_class(row),
            "context_shift_evidence_score": context_score,
            "precursor_ambiguity_score": precursor_score,
            "same_sequence_support_score": same_seq,
            "weak_coherent_transition_score": coherence,
            "novelty_boosted_score": boosted,
            "novelty_boosted_priority_score": priority,
            "novelty_discovery_label": discovery_label(row, boosted, priority, geom),
        }
    )
    return out


def discovery_label(
    row: dict[str, object],
    boosted_score: float,
    priority_score: float,
    geom: dict[str, object],
) -> str:
    if not geom.get("geometry_gate_pass"):
        return "likely_artifact_failed_geometry_gate"
    coverage = str(row.get("coverage_class", ""))
    ctx = context_shift_score(row)
    if coverage == "truly_novel_family_pair" and priority_score >= 0.42 and ctx >= 0.25:
        return "plausible_novel_context_dependent_candidate"
    if coverage in {"partial_neighbor_single_known_family", "near_neighbor_known_families_new_transition"} and boosted_score >= 0.48:
        return "plausible_near_neighbor_variant"
    if ctx >= 0.35 and boosted_score >= 0.42:
        return "plausible_context_dependent_candidate"
    if boosted_score >= 0.38:
        return "weak_manual_review_candidate"
    return "weak_or_likely_background"


def load_previous_scores(previous_discovery_dir: Path = DEFAULT_PREVIOUS_DISCOVERY_DIR) -> list[dict[str, str]]:
    return read_csv(previous_discovery_dir / "external_fold_switch_candidate_scores.csv")


def build_scored_rows(
    *,
    previous_discovery_dir: Path = DEFAULT_PREVIOUS_DISCOVERY_DIR,
    shard_grammar_dir: Path = DEFAULT_SHARD_GRAMMAR_DIR,
) -> list[dict[str, object]]:
    rows = load_previous_scores(previous_discovery_dir)
    counts = support_counts(rows)
    token_attributes = load_token_attributes(shard_grammar_dir)
    scored = [novelty_boosted_score(row, counts, token_attributes) for row in rows]
    scored.sort(
        key=lambda row: (
            row_float(row.get("novelty_boosted_priority_score")),
            row_float(row.get("novelty_boosted_score")),
            row_float(row.get("geometry_plausibility_score")),
        ),
        reverse=True,
    )
    return scored


def shortlist(scored_rows: list[dict[str, object]], limit: int = 150) -> list[dict[str, object]]:
    rows = [
        row
        for row in scored_rows
        if boolish(row.get("geometry_gate_pass"))
        and row.get("coverage_class") != "already_represented_transition"
        and row_float(row.get("novelty_boosted_score")) >= 0.36
    ]
    rows.sort(
        key=lambda row: (
            row_float(row.get("novelty_boosted_priority_score")),
            row_float(row.get("context_shift_evidence_score")),
            row_float(row.get("geometry_plausibility_score")),
        ),
        reverse=True,
    )
    return rows[:limit]


def threshold_comparison(
    scored_rows: list[dict[str, object]],
    boosted_shortlist: list[dict[str, object]],
    previous_discovery_dir: Path = DEFAULT_PREVIOUS_DISCOVERY_DIR,
) -> list[dict[str, object]]:
    previous = read_csv(previous_discovery_dir / "external_fold_switch_candidate_shortlist.csv")
    previous_ids = {row.get("example_id", "") for row in previous}
    rows_by_threshold: list[dict[str, object]] = []
    for threshold in (0.36, 0.40, 0.45, 0.50, 0.55):
        kept = [
            row
            for row in scored_rows
            if boolish(row.get("geometry_gate_pass"))
            and row.get("coverage_class") != "already_represented_transition"
            and row_float(row.get("novelty_boosted_score")) >= threshold
        ]
        ids = {str(row.get("example_id", "")) for row in kept}
        rows_by_threshold.append(
            {
                "novelty_score_threshold": threshold,
                "candidate_count": len(kept),
                "recovered_from_previous_shortlist": len(ids & previous_ids),
                "new_candidate_count": len(ids - previous_ids),
                "near_neighbor_count": sum(
                    1
                    for row in kept
                    if row.get("coverage_class")
                    in {"partial_neighbor_single_known_family", "near_neighbor_known_families_new_transition"}
                ),
                "truly_novel_count": sum(1 for row in kept if row.get("coverage_class") == "truly_novel_family_pair"),
                "plausible_context_dependent_count": sum(
                    1
                    for row in kept
                    if row_float(row.get("context_shift_evidence_score")) >= 0.25
                    and row_float(row.get("geometry_plausibility_score")) >= 0.56
                ),
                "likely_artifact_count": sum(
                    1
                    for row in kept
                    if row.get("novelty_discovery_label") == "likely_artifact_failed_geometry_gate"
                ),
                "mean_geometry_plausibility": safe_mean(
                    [row_float(row.get("geometry_plausibility_score")) for row in kept]
                ),
                "mean_context_shift_evidence": safe_mean(
                    [row_float(row.get("context_shift_evidence_score")) for row in kept]
                ),
            }
        )
    shortlist_ids = {str(row.get("example_id", "")) for row in boosted_shortlist}
    rows_by_threshold.append(
        {
            "novelty_score_threshold": "shortlist",
            "candidate_count": len(boosted_shortlist),
            "recovered_from_previous_shortlist": len(shortlist_ids & previous_ids),
            "new_candidate_count": len(shortlist_ids - previous_ids),
            "near_neighbor_count": sum(
                1
                for row in boosted_shortlist
                if row.get("coverage_class")
                in {"partial_neighbor_single_known_family", "near_neighbor_known_families_new_transition"}
            ),
            "truly_novel_count": sum(1 for row in boosted_shortlist if row.get("coverage_class") == "truly_novel_family_pair"),
            "plausible_context_dependent_count": sum(
                1
                for row in boosted_shortlist
                if row_float(row.get("context_shift_evidence_score")) >= 0.25
                and row_float(row.get("geometry_plausibility_score")) >= 0.56
            ),
            "likely_artifact_count": sum(
                1 for row in boosted_shortlist if row.get("novelty_discovery_label") == "likely_artifact_failed_geometry_gate"
            ),
            "mean_geometry_plausibility": safe_mean(
                [row_float(row.get("geometry_plausibility_score")) for row in boosted_shortlist]
            ),
            "mean_context_shift_evidence": safe_mean(
                [row_float(row.get("context_shift_evidence_score")) for row in boosted_shortlist]
            ),
        }
    )
    return rows_by_threshold


def context_family_clusters(shortlisted: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in shortlisted:
        families = split_tokens(row.get("generator_family"))
        motif = " ".join(families[-3:]) if len(families) >= 3 else " ".join(families)
        key = f"{row.get('transition_family_pair', '')}|{context_class(row)}|{motif}"
        groups[key].append(row)
    clusters: list[dict[str, object]] = []
    for key, rows in groups.items():
        pair, ctx, motif = key.split("|", 2)
        source_counter = Counter(str(row.get("source_family", "")) for row in rows)
        label_counter = Counter(str(row.get("novelty_discovery_label", "")) for row in rows)
        coverage_counter = Counter(str(row.get("coverage_class", "")) for row in rows)
        representative = max(rows, key=lambda row: row_float(row.get("novelty_boosted_priority_score")))
        clusters.append(
            {
                "cluster_id": f"novctx_{stable_hash(key) % 10**10:010d}",
                "transition_family_pair": pair,
                "context_class": ctx,
                "precursor_or_generator_motif": motif,
                "candidate_count": len(rows),
                "source_family_count": len(source_counter),
                "representative_example_id": representative.get("example_id", ""),
                "representative_source_family": representative.get("source_family", ""),
                "dominant_label": label_counter.most_common(1)[0][0] if label_counter else "",
                "dominant_coverage_class": coverage_counter.most_common(1)[0][0] if coverage_counter else "",
                "mean_novelty_boosted_score": safe_mean([row_float(row.get("novelty_boosted_score")) for row in rows]),
                "max_novelty_boosted_score": max([row_float(row.get("novelty_boosted_score")) for row in rows] or [0.0]),
                "mean_priority_score": safe_mean([row_float(row.get("novelty_boosted_priority_score")) for row in rows]),
                "mean_geometry_plausibility": safe_mean([row_float(row.get("geometry_plausibility_score")) for row in rows]),
                "mean_context_shift_evidence": safe_mean([row_float(row.get("context_shift_evidence_score")) for row in rows]),
                "mean_precursor_ambiguity": safe_mean([row_float(row.get("precursor_ambiguity_score")) for row in rows]),
                "source_families": ";".join(sorted(source_counter)),
                "example_ids": ";".join(str(row.get("example_id", "")) for row in rows[:20]),
                "cluster_recommendation": cluster_recommendation(rows),
            }
        )
    clusters.sort(
        key=lambda row: (
            row_float(row.get("mean_priority_score")),
            row_float(row.get("mean_context_shift_evidence")),
            int(row.get("source_family_count", 0)),
        ),
        reverse=True,
    )
    return clusters


def cluster_recommendation(rows: list[dict[str, object]]) -> str:
    labels = Counter(str(row.get("novelty_discovery_label", "")) for row in rows)
    coverage = Counter(str(row.get("coverage_class", "")) for row in rows)
    mean_geom = safe_mean([row_float(row.get("geometry_plausibility_score")) for row in rows])
    mean_ctx = safe_mean([row_float(row.get("context_shift_evidence_score")) for row in rows])
    if mean_geom < 0.56:
        return "discard_or_recheck_geometry"
    if labels["plausible_novel_context_dependent_candidate"] and mean_ctx >= 0.25:
        return "manual_review_plausible_novel_context_family"
    if coverage["partial_neighbor_single_known_family"] or coverage["near_neighbor_known_families_new_transition"]:
        return "split_as_known_neighbor_variant"
    return "manual_review_low_frequency_novel_candidate"


def geometry_plausibility_rows(scored_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in scored_rows:
        groups[str(row.get("geometry_gate_status", ""))].append(row)
    out: list[dict[str, object]] = []
    for status, rows in sorted(groups.items()):
        out.append(
            {
                "geometry_gate_status": status,
                "candidate_count": len(rows),
                "gate_pass": status.startswith("accepted"),
                "mean_geometry_plausibility": safe_mean([row_float(row.get("geometry_plausibility_score")) for row in rows]),
                "mean_shard_consistency": safe_mean([row_float(row.get("shard_consistency_score")) for row in rows]),
                "mean_family_consistency": safe_mean(
                    [row_float(row.get("generator_family_consistency_score")) for row in rows]
                ),
                "mean_torsion_continuity": safe_mean(
                    [row_float(row.get("local_torsion_continuity_score")) for row in rows]
                ),
                "mean_contact_topology": safe_mean([row_float(row.get("contact_topology_score")) for row in rows]),
                "top_reason_codes": ";".join(
                    code
                    for code, _ in Counter(
                        code
                        for row in rows
                        for code in split_tokens(row.get("geometry_reason_codes"))
                    ).most_common(6)
                ),
            }
        )
    return out


def geometry_plausibility_candidate_rows(scored_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    fields = [
        "example_id",
        "source_family",
        "transition_family_pair",
        "coverage_class",
        "context_class",
        "geometry_gate_status",
        "geometry_gate_pass",
        "geometry_plausibility_score",
        "shard_consistency_score",
        "generator_family_consistency_score",
        "local_torsion_continuity_score",
        "torsion_signature_completeness",
        "contact_topology_score",
        "secondary_structure_completeness",
        "geometry_reason_codes",
        "novelty_boosted_score",
        "novelty_boosted_priority_score",
        "novelty_discovery_label",
    ]
    return [{field: row.get(field, "") for field in fields} for row in scored_rows]


def transition_review_rows(shortlisted: list[dict[str, object]], limit: int = 100) -> list[dict[str, object]]:
    review: list[dict[str, object]] = []
    for row in shortlisted[:limit]:
        source, target = transition_pair_parts(row.get("transition_family_pair", ""))
        geom_score = row_float(row.get("geometry_plausibility_score"))
        ctx = row_float(row.get("context_shift_evidence_score"))
        precursor = row_float(row.get("precursor_ambiguity_score"))
        alternate_mechanism = geom_score >= 0.56 and ctx >= 0.25 and (source != target)
        if not boolish(row.get("geometry_gate_pass")):
            label = "likely_artifact_geometry_failed"
        elif alternate_mechanism and row.get("coverage_class") == "truly_novel_family_pair":
            label = "plausible_novel_alternate_mechanism"
        elif alternate_mechanism:
            label = "plausible_context_biased_transition"
        elif precursor >= 0.4:
            label = "precursor_like_manual_review"
        else:
            label = "weak_transition_evidence"
        review.append(
            {
                "example_id": row.get("example_id", ""),
                "source_family": row.get("source_family", ""),
                "transition_family_pair": row.get("transition_family_pair", ""),
                "source_generator_family": source,
                "target_generator_family": target,
                "coverage_class": row.get("coverage_class", ""),
                "context_class": row.get("context_class", ""),
                "geometry_plausible_in_both_states": boolish(row.get("geometry_gate_pass")),
                "context_difference_plausibly_biases_transition": ctx >= 0.25,
                "resembles_known_precursor_family": precursor >= 0.35
                or row.get("coverage_class")
                in {"partial_neighbor_single_known_family", "near_neighbor_known_families_new_transition"},
                "supports_plausible_alternate_mechanism": alternate_mechanism,
                "novelty_boosted_score": row.get("novelty_boosted_score", 0.0),
                "novelty_boosted_priority_score": row.get("novelty_boosted_priority_score", 0.0),
                "geometry_plausibility_score": geom_score,
                "context_shift_evidence_score": ctx,
                "precursor_ambiguity_score": precursor,
                "review_label": label,
            }
        )
    return review


def atlas_expansion_recommendation(
    shortlisted: list[dict[str, object]],
    clusters: list[dict[str, object]],
    geometry_summary: list[dict[str, object]],
) -> str:
    plausible_novel = sum(
        1 for row in shortlisted if row.get("novelty_discovery_label") == "plausible_novel_context_dependent_candidate"
    )
    near_neighbor = sum(
        1
        for row in shortlisted
        if row.get("novelty_discovery_label")
        in {"plausible_near_neighbor_variant", "plausible_context_dependent_candidate"}
    )
    accepted = sum(int(row.get("candidate_count", 0)) for row in geometry_summary if boolish(row.get("gate_pass")))
    rejected = sum(int(row.get("candidate_count", 0)) for row in geometry_summary if not boolish(row.get("gate_pass")))
    novel_clusters = sum(
        1
        for row in clusters
        if row.get("cluster_recommendation") == "manual_review_plausible_novel_context_family"
    )
    if plausible_novel >= 10 and novel_clusters >= 2 and accepted >= rejected:
        return "expand the atlas with a small manually reviewed set of novelty-boosted candidates"
    if near_neighbor >= 10 and plausible_novel:
        return "split candidates into known-neighbor variants and plausible-novel manual-review classes"
    if shortlisted:
        return "keep the candidates as manual follow-up only"
    return "discard the boosted set as weak artifacts"


def write_reports(
    *,
    out_dir: Path,
    scored_rows: list[dict[str, object]],
    boosted_shortlist: list[dict[str, object]],
    thresholds: list[dict[str, object]],
    clusters: list[dict[str, object]],
    geometry_summary: list[dict[str, object]],
    review: list[dict[str, object]],
) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    recommendation = atlas_expansion_recommendation(boosted_shortlist, clusters, geometry_summary)

    threshold_lines = [
        "# Novelty Threshold Report",
        "",
        "The novelty-boosted pass reuses the frozen external discovery set, increases weight on context-sensitive and near-neighbor evidence, and keeps geometry plausibility as the hard shortlist gate.",
        "",
    ]
    for row in thresholds:
        threshold_lines.append(
            f"- Threshold `{row.get('novelty_score_threshold')}`: candidates `{row.get('candidate_count')}`, new `{row.get('new_candidate_count')}`, recovered `{row.get('recovered_from_previous_shortlist')}`, near-neighbor `{row.get('near_neighbor_count')}`, truly novel `{row.get('truly_novel_count')}`"
        )
    threshold_lines.extend(["", "## Recommendation", "", recommendation])
    (out_dir / "novelty_threshold_report.md").write_text("\n".join(threshold_lines) + "\n", encoding="utf-8")

    family_lines = [
        "# Novelty Context Family Report",
        "",
        "Clusters group boosted candidates by generator-family transition, context class, and local motif. These are discovery families, not retrained model labels.",
        "",
    ]
    for cluster in clusters[:30]:
        family_lines.append(
            f"- `{cluster.get('cluster_id')}`: pair `{cluster.get('transition_family_pair')}`, context `{cluster.get('context_class')}`, count `{cluster.get('candidate_count')}`, mean score `{cluster.get('mean_novelty_boosted_score')}`, recommendation `{cluster.get('cluster_recommendation')}`"
        )
    (out_dir / "novelty_context_family_report.md").write_text("\n".join(family_lines) + "\n", encoding="utf-8")

    geometry_lines = [
        "# Novelty Geometry Plausibility Report",
        "",
        "Geometry gate components include shard-token recovery, generator-family consistency, torsion signature completeness, local torsion continuity, and contact topology.",
        "",
    ]
    for row in geometry_summary:
        geometry_lines.append(
            f"- `{row.get('geometry_gate_status')}`: candidates `{row.get('candidate_count')}`, mean plausibility `{row.get('mean_geometry_plausibility')}`, reasons `{row.get('top_reason_codes')}`"
        )
    (out_dir / "novelty_geometry_plausibility_report.md").write_text("\n".join(geometry_lines) + "\n", encoding="utf-8")

    transition_lines = [
        "# Novelty Context Transition Report",
        "",
        "Top candidates were reviewed for two-state geometry plausibility, context bias, precursor resemblance, and alternate-mechanism support.",
        "",
    ]
    label_counts = Counter(str(row.get("review_label", "")) for row in review)
    for label, count in label_counts.most_common():
        transition_lines.append(f"- `{label}`: `{count}`")
    transition_lines.extend(["", "## Top Reviewed Transitions", ""])
    for row in review[:25]:
        transition_lines.append(
            f"- `{row.get('example_id')}`: `{row.get('transition_family_pair')}`, context `{row.get('context_class')}`, label `{row.get('review_label')}`, score `{row.get('novelty_boosted_score')}`"
        )
    (out_dir / "novelty_context_transition_report.md").write_text("\n".join(transition_lines) + "\n", encoding="utf-8")

    for cluster in clusters[:10]:
        path = report_dir / f"{cluster.get('cluster_id')}.md"
        content = [
            f"# {cluster.get('cluster_id')}",
            "",
            f"- Transition family pair: `{cluster.get('transition_family_pair')}`",
            f"- Context class: `{cluster.get('context_class')}`",
            f"- Candidate count: `{cluster.get('candidate_count')}`",
            f"- Representative source: `{cluster.get('representative_source_family')}`",
            f"- Representative example: `{cluster.get('representative_example_id')}`",
            f"- Mean novelty-boosted score: `{cluster.get('mean_novelty_boosted_score')}`",
            f"- Mean geometry plausibility: `{cluster.get('mean_geometry_plausibility')}`",
            f"- Mean context shift evidence: `{cluster.get('mean_context_shift_evidence')}`",
            f"- Recommendation: `{cluster.get('cluster_recommendation')}`",
            "",
            "Why it was missed before: the conservative pass prioritized frozen-stack confidence and atlas coverage, while this pass gives extra support to context-sensitive, same-sequence, and near-neighbor transition evidence.",
            "",
            "Why it remains plausible: the cluster survived shard-token, generator-family, torsion-continuity, and contact-topology checks before entering the shortlist.",
        ]
        path.write_text("\n".join(content) + "\n", encoding="utf-8")

    summary_lines = [
        "# Novelty-Boosted External Discovery Summary",
        "",
        "This run does not retrain or retune the frozen stack and does not change the PEG front door.",
        "",
        f"- Scored candidates: `{len(scored_rows)}`",
        f"- Shortlisted candidates: `{len(boosted_shortlist)}`",
        f"- Context-family clusters: `{len(clusters)}`",
        f"- Reviewed transitions: `{len(review)}`",
        f"- Recommendation: `{recommendation}`",
        "",
        "## Top Shortlist",
        "",
    ]
    for row in boosted_shortlist[:15]:
        summary_lines.append(
            f"- `{row.get('example_id')}`: priority `{row.get('novelty_boosted_priority_score')}`, score `{row.get('novelty_boosted_score')}`, transition `{row.get('transition_family_pair')}`, context `{row.get('context_class')}`, label `{row.get('novelty_discovery_label')}`"
        )
    (out_dir / "novelty_boosted_discovery_report.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    return recommendation


def build_novelty_boosted_discovery(
    *,
    previous_discovery_dir: Path = DEFAULT_PREVIOUS_DISCOVERY_DIR,
    shard_grammar_dir: Path = DEFAULT_SHARD_GRAMMAR_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    shortlist_limit: int = 150,
    review_limit: int = 100,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scored = build_scored_rows(previous_discovery_dir=previous_discovery_dir, shard_grammar_dir=shard_grammar_dir)
    boosted_shortlist = shortlist(scored, limit=shortlist_limit)
    thresholds = threshold_comparison(scored, boosted_shortlist, previous_discovery_dir=previous_discovery_dir)
    clusters = context_family_clusters(boosted_shortlist)
    geometry_summary = geometry_plausibility_rows(scored)
    geometry_candidates = geometry_plausibility_candidate_rows(scored)
    review = transition_review_rows(boosted_shortlist, limit=review_limit)

    write_csv(out_dir / "novelty_boosted_candidate_scores.csv", scored)
    write_csv(out_dir / "novelty_boosted_candidate_shortlist.csv", boosted_shortlist)
    write_csv(out_dir / "novelty_threshold_comparison.csv", thresholds)
    write_csv(out_dir / "novelty_context_family_clusters.csv", clusters)
    write_csv(out_dir / "novelty_geometry_plausibility.csv", geometry_candidates)
    write_csv(out_dir / "novelty_geometry_plausibility_summary.csv", geometry_summary)
    write_csv(out_dir / "novelty_context_transition_review.csv", review)
    recommendation = write_reports(
        out_dir=out_dir,
        scored_rows=scored,
        boosted_shortlist=boosted_shortlist,
        thresholds=thresholds,
        clusters=clusters,
        geometry_summary=geometry_summary,
        review=review,
    )
    metadata = {
        "output_dir": str(out_dir),
        "previous_discovery_dir": str(previous_discovery_dir),
        "shard_grammar_dir": str(shard_grammar_dir),
        "scored_candidates": len(scored),
        "shortlist_rows": len(boosted_shortlist),
        "context_family_clusters": len(clusters),
        "reviewed_transitions": len(review),
        "atlas_expansion_recommendation": recommendation,
        "outputs": {
            "candidate_scores": str(out_dir / "novelty_boosted_candidate_scores.csv"),
            "candidate_shortlist": str(out_dir / "novelty_boosted_candidate_shortlist.csv"),
            "threshold_comparison": str(out_dir / "novelty_threshold_comparison.csv"),
            "context_family_clusters": str(out_dir / "novelty_context_family_clusters.csv"),
            "geometry_plausibility": str(out_dir / "novelty_geometry_plausibility.csv"),
            "geometry_plausibility_summary": str(out_dir / "novelty_geometry_plausibility_summary.csv"),
            "transition_review": str(out_dir / "novelty_context_transition_review.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a novelty-boosted external fold-switch discovery pass.")
    parser.add_argument("--previous-discovery-dir", type=Path, default=DEFAULT_PREVIOUS_DISCOVERY_DIR)
    parser.add_argument("--shard-grammar-dir", type=Path, default=DEFAULT_SHARD_GRAMMAR_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shortlist-limit", type=int, default=150)
    parser.add_argument("--review-limit", type=int, default=100)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_novelty_boosted_discovery(
        previous_discovery_dir=args.previous_discovery_dir,
        shard_grammar_dir=args.shard_grammar_dir,
        out_dir=args.out_dir,
        shortlist_limit=args.shortlist_limit,
        review_limit=args.review_limit,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
