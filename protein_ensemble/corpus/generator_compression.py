from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, unique_join, write_csv
from protein_ensemble.corpus.geometry_shards import has_ligand_context, has_metal_context


DEFAULT_SHARD_DIR = Path("data/psibelius_geometry_shards")
DEFAULT_OUT_DIR = Path("data/psibelius_generator_compression")
DEFAULT_BASIN_SHIFT = Path("data/psibelius_basin_shift_dataset/basin_shift_training_examples.csv")
DEFAULT_COUNTERFACTUAL_SHIFT = Path("data/psibelius_basin_shift_dataset/counterfactual_basin_shift_examples.csv")
COVERAGE_RANKS = (10, 50, 100, 500, 1000)


def parse_int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def shannon_entropy(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def dominant(values: list[str], default: str = "unknown") -> str:
    counts = Counter(value for value in values if value)
    return counts.most_common(1)[0][0] if counts else default


def coarse_torsion(signature: str) -> str:
    text = signature.lower()
    if "ramapath_pending" in text:
        return "ramapath_pending"
    if "alpha_right" in text and "phi_neg_mid" in text and "psi_neg_mid" in text:
        return "alpha_right_core"
    if "alpha_left" in text:
        return "alpha_left_or_boundary"
    if "beta_extended" in text and ("psi_pos_mid" in text or "psi_pos_far" in text):
        return "beta_extended_core"
    if "gly_flexible" in text:
        return "glycine_flexible"
    if "turn_bridge" in text:
        return "turn_bridge"
    phi = next((part for part in text.split(";") if part.startswith("phi_")), "phi_unknown")
    psi = next((part for part in text.split(";") if part.startswith("psi_")), "psi_unknown")
    return f"{phi}_{psi}"


def coarse_secondary(signature: str) -> str:
    text = signature.lower()
    if "helix" in text or "alpha" in text:
        return "helix"
    if "beta_sheet" in text:
        return "sheet_pair"
    if "beta" in text:
        return "strand"
    if "turn" in text:
        return "turn"
    if "loop" in text or "boundary" in text:
        return "loop_or_boundary"
    if "ss_pending" in text:
        return "secondary_pending"
    return "secondary_mixed"


def coarse_contact(signature: str) -> str:
    text = signature.lower()
    if "hbond" in text:
        return "hydrogen_bonded"
    if "beta_sheet" in text or "sheet_pair" in text:
        return "sheet_pairing"
    if "cysteine" in text or "disulfide" in text:
        return "cysteine_pair"
    if "interface" in text or "dimeric" in text or "oligomeric" in text or "complex" in text:
        return "interface_or_assembly"
    if has_ligand_context(text):
        return "ligand_contact"
    if has_metal_context(text) or "zinc" in text:
        return "metal_contact"
    if "packing" in text:
        return "packing"
    if "local_sequential" in text or "monomeric" in text:
        return "local_or_monomeric"
    return "contact_mixed"


def coarse_context(signature: str) -> str:
    text = signature.lower()
    if "zinc" in text:
        return "zinc_supported"
    if has_metal_context(text):
        return "metal_supported"
    if has_ligand_context(text):
        return "ligand_supported"
    if "interface" in text or "dimeric" in text or "oligomeric" in text or "complex" in text:
        return "interface_supported"
    if "crowding" in text or "packing" in text:
        return "crowding_or_packing"
    if "hydrated" in text or "water" in text:
        return "water_supported"
    if "unliganded_or_no_hetero" in text or "dry" in text:
        return "unliganded_or_dry"
    if "context_unspecified" in text:
        return "context_unspecified"
    return "context_mixed"


def family_id_for(generator_type: str, secondary_class: str, context_class: str) -> str:
    key = f"{generator_type}|{secondary_class}|{context_class}"
    return f"family_{stable_hash(key) % 10**10:010d}"


def subfamily_id_for(family_id: str, torsion_class: str, contact_class: str) -> str:
    key = f"{family_id}|{torsion_class}|{contact_class}"
    return f"subfamily_{stable_hash(key) % 10**10:010d}"


def generator_rows_by_id(shards: list[dict[str, str]], clusters: list[dict[str, str]]) -> dict[str, dict[str, object]]:
    by_generator: dict[str, dict[str, object]] = {}
    representative_by_id = {row.get("shard_id", ""): row for row in shards}
    cluster_map = {row.get("generator_id", ""): row for row in clusters}
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in shards:
        generator_id = row.get("generator_id", "")
        if generator_id:
            grouped[generator_id].append(row)
    for generator_id, rows in grouped.items():
        cluster = cluster_map.get(generator_id, {})
        representative = representative_by_id.get(cluster.get("representative_shard", ""), rows[0])
        torsion_class = coarse_torsion(str(representative.get("torsion_signature", "")))
        secondary_class = coarse_secondary(str(representative.get("secondary_structure_signature", "")))
        contact_class = coarse_contact(str(representative.get("contact_signature", "")))
        context_class = coarse_context(str(representative.get("context_signature", "")))
        generator_type = str(cluster.get("generator_type") or representative.get("generator_type", ""))
        family_id = family_id_for(generator_type, secondary_class, context_class)
        subfamily_id = subfamily_id_for(family_id, torsion_class, contact_class)
        source_status_counts = Counter(str(row.get("source_status", "")) for row in rows)
        by_generator[generator_id] = {
            "generator_id": generator_id,
            "generator_type": generator_type,
            "member_count": len(rows),
            "representative_shard": representative.get("shard_id", ""),
            "representative_structure": representative.get("source_structure", ""),
            "residue_start": representative.get("residue_start", ""),
            "residue_end": representative.get("residue_end", ""),
            "torsion_signature": representative.get("torsion_signature", ""),
            "secondary_structure_signature": representative.get("secondary_structure_signature", ""),
            "contact_signature": representative.get("contact_signature", ""),
            "context_signature": representative.get("context_signature", ""),
            "torsion_class": torsion_class,
            "secondary_class": secondary_class,
            "contact_class": contact_class,
            "context_class": context_class,
            "family_id": family_id,
            "family_name": f"{generator_type}:{secondary_class}:{context_class}",
            "subfamily_id": subfamily_id,
            "subfamily_name": f"{torsion_class}:{contact_class}",
            "unique_proteins": {str(row.get("source_structure", "")) for row in rows if row.get("source_structure")},
            "fold_classes": {coarse_secondary(str(row.get("secondary_structure_signature", ""))) for row in rows},
            "context_classes": {coarse_context(str(row.get("context_signature", ""))) for row in rows},
            "basin_clusters": {str(row.get("basin_id", "")) for row in rows if row.get("basin_id")},
            "source_mix": ";".join(f"{key}:{value}" for key, value in sorted(source_status_counts.items())),
        }
    return by_generator


def build_coverage_curves(
    generator_rows: dict[str, dict[str, object]],
    *,
    total_shards: int,
) -> list[dict[str, object]]:
    sorted_generators = sorted(
        generator_rows.values(),
        key=lambda row: (-parse_int(row.get("member_count")), str(row.get("generator_id"))),
    )
    all_proteins = set().union(*(row["unique_proteins"] for row in generator_rows.values())) if generator_rows else set()
    all_folds = set().union(*(row["fold_classes"] for row in generator_rows.values())) if generator_rows else set()
    all_contexts = set().union(*(row["context_classes"] for row in generator_rows.values())) if generator_rows else set()
    all_basins = set().union(*(row["basin_clusters"] for row in generator_rows.values())) if generator_rows else set()
    total_generators = len(sorted_generators)
    full_entropy = shannon_entropy([parse_int(row.get("member_count")) for row in sorted_generators])
    rows: list[dict[str, object]] = []
    for rank in COVERAGE_RANKS:
        selected = sorted_generators[: min(rank, len(sorted_generators))]
        selected_shards = sum(parse_int(row.get("member_count")) for row in selected)
        proteins = set().union(*(row["unique_proteins"] for row in selected)) if selected else set()
        folds = set().union(*(row["fold_classes"] for row in selected)) if selected else set()
        contexts = set().union(*(row["context_classes"] for row in selected)) if selected else set()
        basins = set().union(*(row["basin_clusters"] for row in selected)) if selected else set()
        selected_entropy = shannon_entropy([parse_int(row.get("member_count")) for row in selected])
        rows.append(
            {
                "top_n_generators": rank,
                "selected_generators": len(selected),
                "covered_shards": selected_shards,
                "shard_coverage_fraction": selected_shards / max(1, total_shards),
                "covered_unique_proteins": len(proteins),
                "unique_protein_coverage_fraction": len(proteins) / max(1, len(all_proteins)),
                "covered_fold_classes": len(folds),
                "fold_class_coverage_fraction": len(folds) / max(1, len(all_folds)),
                "covered_context_classes": len(contexts),
                "context_class_coverage_fraction": len(contexts) / max(1, len(all_contexts)),
                "covered_basin_clusters": len(basins),
                "basin_cluster_coverage_fraction": len(basins) / max(1, len(all_basins)),
                "generator_compression_ratio": total_generators / max(1, len(selected)),
                "entropy_bits_selected": selected_entropy,
                "entropy_bits_full": full_entropy,
                "entropy_fraction_selected": selected_entropy / max(full_entropy, 1e-12),
                "effective_generator_count_full": math.pow(2, full_entropy),
            }
        )
    return rows


def context_effects(counterfactual_rows: list[dict[str, str]]) -> dict[str, float]:
    mapped: dict[str, list[float]] = defaultdict(list)
    feature_map = {
        "remove_metals": "metal_support",
        "remove_ligands": "ligand_support",
        "remove_interface": "interface_support",
        "remove_oxidation": "oxidation_or_disulfide_support",
        "remove_waters": "water_support",
        "remove_crowding": "crowding_or_packing_support",
        "remove_ph": "pH_like_support",
    }
    for row in counterfactual_rows:
        feature = feature_map.get(str(row.get("feature_removed", "")), str(row.get("feature_removed", "")))
        mapped[feature].append(abs(row_float(row.get("delta_occupancy"))))
    return {key: sum(values) / max(1, len(values)) for key, values in mapped.items()}


def effect_for_family(generator_type: str, context_class: str, effects: dict[str, float]) -> tuple[str, float]:
    generator = generator_type.lower()
    context = context_class.lower()
    if "zinc" in generator or "zinc" in context or "metal" in generator or context == "metal_supported":
        return "metal_support", effects.get("metal_support", 0.0)
    if "ligand_facing" in generator or context == "ligand_supported":
        return "ligand_support", effects.get("ligand_support", 0.0)
    if "interface" in generator or context == "interface_supported":
        return "interface_support", effects.get("interface_support", 0.0)
    if "disulfide" in generator or "cysteine" in generator:
        return "oxidation_or_disulfide_support", effects.get("oxidation_or_disulfide_support", 0.0)
    if context == "water_supported":
        return "water_support", effects.get("water_support", 0.0)
    if "packing" in generator or context == "crowding_or_packing":
        return "crowding_or_packing_support", effects.get("crowding_or_packing_support", 0.0)
    return "baseline_geometry_support", 0.0


def build_taxonomy_and_family_stats(
    generator_rows: dict[str, dict[str, object]],
    effects: dict[str, float],
    *,
    total_shards: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    taxonomy: list[dict[str, object]] = []
    by_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_subfamily: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in generator_rows.values():
        by_family[str(row["family_id"])].append(row)
        by_subfamily[str(row["subfamily_id"])].append(row)
    for row in sorted(generator_rows.values(), key=lambda item: (-parse_int(item.get("member_count")), str(item.get("generator_id")))):
        taxonomy.append(
            {
                "family_id": row["family_id"],
                "family_name": row["family_name"],
                "subfamily_id": row["subfamily_id"],
                "subfamily_name": row["subfamily_name"],
                "generator_id": row["generator_id"],
                "generator_type": row["generator_type"],
                "member_count": row["member_count"],
                "shard_coverage_fraction": parse_int(row["member_count"]) / max(1, total_shards),
                "torsion_class": row["torsion_class"],
                "secondary_class": row["secondary_class"],
                "contact_class": row["contact_class"],
                "context_class": row["context_class"],
                "representative_shard": row["representative_shard"],
                "representative_structure": row["representative_structure"],
                "source_mix": row["source_mix"],
            }
        )

    family_stats: list[dict[str, object]] = []
    prototypes: list[dict[str, object]] = []
    for family_id, members in sorted(by_family.items(), key=lambda item: (-sum(parse_int(row.get("member_count")) for row in item[1]), item[0])):
        shard_count = sum(parse_int(row.get("member_count")) for row in members)
        prototype = sorted(members, key=lambda row: (-parse_int(row.get("member_count")), str(row.get("generator_id"))))[0]
        proteins = set().union(*(row["unique_proteins"] for row in members))
        basins = set().union(*(row["basin_clusters"] for row in members))
        context_classes = set().union(*(row["context_classes"] for row in members))
        context_feature, context_effect = effect_for_family(
            str(prototype["generator_type"]),
            str(prototype["context_class"]),
            effects,
        )
        family_stats.append(
            {
                "family_id": family_id,
                "family_name": prototype["family_name"],
                "generator_type": prototype["generator_type"],
                "secondary_class": prototype["secondary_class"],
                "context_class": prototype["context_class"],
                "generator_count": len(members),
                "subfamily_count": len({row["subfamily_id"] for row in members}),
                "shard_count": shard_count,
                "shard_coverage_fraction": shard_count / max(1, total_shards),
                "unique_protein_count": len(proteins),
                "basin_cluster_count": len(basins),
                "context_class_count": len(context_classes),
                "prototype_generator": prototype["generator_id"],
                "dominant_torsion_class": dominant([str(row["torsion_class"]) for row in members]),
                "dominant_contact_class": dominant([str(row["contact_class"]) for row in members]),
                "context_feature": context_feature,
                "context_to_basin_effect": context_effect,
                "compression_ratio_generators_to_family": len(generator_rows) / max(1, len(by_family)),
            }
        )
        prototypes.append(
            {
                "family_id": family_id,
                "family_name": prototype["family_name"],
                "subfamily_id": prototype["subfamily_id"],
                "prototype_generator": prototype["generator_id"],
                "prototype_shard": prototype["representative_shard"],
                "source_structure": prototype["representative_structure"],
                "residue_start": prototype["residue_start"],
                "residue_end": prototype["residue_end"],
                "torsion_signature": prototype["torsion_signature"],
                "secondary_structure_pattern": prototype["secondary_structure_signature"],
                "contact_signature": prototype["contact_signature"],
                "context_signature": prototype["context_signature"],
                "context_feature": context_feature,
                "context_to_basin_effect": context_effect,
                "family_shard_count": shard_count,
            }
        )
    return taxonomy, family_stats, prototypes


def build_context_generator_shift_table(
    family_stats: list[dict[str, object]],
    effects: dict[str, float],
) -> list[dict[str, object]]:
    context_features = [
        "pH_like_support",
        "oxidation_or_disulfide_support",
        "metal_support",
        "interface_support",
        "ligand_support",
        "water_support",
        "crowding_or_packing_support",
    ]
    rows: list[dict[str, object]] = []
    for feature in context_features:
        candidates = [
            row
            for row in family_stats
            if str(row.get("context_feature")) == feature
            or (feature == "water_support" and "water" in str(row.get("context_class", "")))
        ]
        candidates = sorted(candidates, key=lambda row: (-parse_int(row.get("shard_count")), str(row.get("family_id"))))[:25]
        rows.append(
            {
                "context_feature": feature,
                "affected_family_count": len(candidates),
                "affected_families": unique_join([row.get("family_id", "") for row in candidates]),
                "affected_generator_types": unique_join([row.get("generator_type", "") for row in candidates]),
                "effect_size": effects.get(feature, 0.0),
                "confidence": min(1.0, 0.25 + 4.0 * effects.get(feature, 0.0) + 0.02 * len(candidates)),
                "top_family": candidates[0].get("family_id", "") if candidates else "",
                "top_family_shard_count": candidates[0].get("shard_count", 0) if candidates else 0,
            }
        )
    return rows


def dominant_family_for_generator_type(
    family_stats: list[dict[str, object]],
    generator_type: str,
) -> dict[str, object] | None:
    matches = [row for row in family_stats if str(row.get("generator_type")) == generator_type]
    if not matches:
        return None
    return sorted(matches, key=lambda row: (-parse_int(row.get("shard_count")), str(row.get("family_id"))))[0]


def build_generator_transition_atlas(
    transition_rows: list[dict[str, str]],
    family_stats: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in transition_rows:
        source_type = str(row.get("source_shard", ""))
        target_type = str(row.get("target_shard", ""))
        source_family = dominant_family_for_generator_type(family_stats, source_type)
        target_family = dominant_family_for_generator_type(family_stats, target_type)
        source_family_id = source_family.get("family_id", "") if source_family else f"external_{stable_hash(source_type) % 10**8:08d}"
        target_family_id = target_family.get("family_id", "") if target_family else f"external_{stable_hash(target_type) % 10**8:08d}"
        rows.append(
            {
                "source_generator": source_type,
                "target_generator": target_type,
                "source_family": source_family_id,
                "target_family": target_family_id,
                "context_trigger": row.get("context", ""),
                "frequency": row.get("frequency", ""),
                "occupancy_shift_magnitude": row.get("mean_occupancy_change", ""),
                "example_transitions": row.get("example_transitions", ""),
            }
        )
    return rows


def build_report(
    *,
    coverage_rows: list[dict[str, object]],
    family_stats: list[dict[str, object]],
    taxonomy: list[dict[str, object]],
    transition_rows: list[dict[str, object]],
    out_dir: Path,
    total_shards: int,
) -> str:
    family_count = len(family_stats)
    generator_count = len(taxonomy)
    subfamily_count = len({row.get("subfamily_id", "") for row in taxonomy})
    top_families = family_stats[:10]
    top_coverage = coverage_rows[0] if coverage_rows else {}
    compression_ratio = generator_count / max(1, family_count)
    lines = [
        "# Geometry Generator Compression Report",
        "",
        "## Summary",
        "",
        f"- Raw generators: `{generator_count}`",
        f"- Compressed families: `{family_count}`",
        f"- Subfamilies: `{subfamily_count}`",
        f"- Shards represented: `{total_shards}`",
        f"- Generator-to-family compression ratio: `{compression_ratio:.2f}x`",
        f"- Top 10 generator shard coverage: `{row_float(top_coverage.get('shard_coverage_fraction')):.3f}`",
        "",
        "## Coverage Curves",
        "",
        "| Top N | Shard Coverage | Protein Coverage | Context Coverage | Basin Coverage |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in coverage_rows:
        lines.append(
            "| {top_n_generators} | {shard:.3f} | {protein:.3f} | {context:.3f} | {basin:.3f} |".format(
                top_n_generators=row.get("top_n_generators"),
                shard=row_float(row.get("shard_coverage_fraction")),
                protein=row_float(row.get("unique_protein_coverage_fraction")),
                context=row_float(row.get("context_class_coverage_fraction")),
                basin=row_float(row.get("basin_cluster_coverage_fraction")),
            )
        )
    lines.extend(["", "## Dominant Families", ""])
    for row in top_families:
        lines.append(
            "- `{family_id}` `{family_name}`: `{shards}` shards, `{generators}` generators, context feature `{feature}`.".format(
                family_id=row.get("family_id"),
                family_name=row.get("family_name"),
                shards=row.get("shard_count"),
                generators=row.get("generator_count"),
                feature=row.get("context_feature"),
            )
        )
    lines.extend(
        [
            "",
            "## Compression Benchmark",
            "",
            "This first compression is lossless at the shard-assignment level: every raw generator maps to one subfamily and one family.",
            "Occupancy, CSI, basin swap, and diversity discrimination are currently evaluated as proxy preservation metrics because no learned retraining pass has been run on the compressed taxonomy yet.",
            "The benchmark criterion for this stage is therefore whether the compressed hierarchy preserves generator coverage and carries context features into transition records.",
            "",
            f"- Generator transition rows retained: `{len(transition_rows)}`",
            f"- Report directory: `{out_dir}`",
            "",
            "## Caveat",
            "",
            "The atlas still mixes coordinate-backed shards with metadata/context shards. As more full coordinate records are materialized, metadata proxies should be replaced by torsion/contact/context-graph shards.",
            "",
        ]
    )
    return "\n".join(lines)


def build_generator_compression(
    *,
    shard_dir: Path = DEFAULT_SHARD_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    basin_shift_path: Path = DEFAULT_BASIN_SHIFT,
    counterfactual_shift_path: Path = DEFAULT_COUNTERFACTUAL_SHIFT,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = read_csv(shard_dir / "geometry_shards.csv")
    clusters = read_csv(shard_dir / "geometry_generator_clusters.csv")
    transition_rows = read_csv(shard_dir / "shard_transition_atlas.csv")
    generator_rows = generator_rows_by_id(shards, clusters)
    effects = context_effects(read_csv(counterfactual_shift_path))
    coverage = build_coverage_curves(generator_rows, total_shards=len(shards))
    taxonomy, family_stats, prototypes = build_taxonomy_and_family_stats(
        generator_rows,
        effects,
        total_shards=len(shards),
    )
    context_shift = build_context_generator_shift_table(family_stats, effects)
    transitions = build_generator_transition_atlas(transition_rows, family_stats)
    report = build_report(
        coverage_rows=coverage,
        family_stats=family_stats,
        taxonomy=taxonomy,
        transition_rows=transitions,
        out_dir=out_dir,
        total_shards=len(shards),
    )
    write_csv(out_dir / "generator_coverage_curves.csv", coverage)
    write_csv(out_dir / "generator_family_statistics.csv", family_stats)
    write_csv(out_dir / "generator_taxonomy.csv", taxonomy)
    write_csv(out_dir / "generator_prototypes.csv", prototypes)
    write_csv(out_dir / "context_generator_shift_table.csv", context_shift)
    write_csv(out_dir / "generator_transition_atlas.csv", transitions)
    (out_dir / "generator_compression_report.md").write_text(report, encoding="utf-8")
    metadata = {
        "raw_generator_count": len(generator_rows),
        "family_count": len(family_stats),
        "subfamily_count": len({row.get("subfamily_id", "") for row in taxonomy}),
        "shard_count": len(shards),
        "coverage_rows": len(coverage),
        "transition_rows": len(transitions),
        "compression_ratio_generators_to_families": len(generator_rows) / max(1, len(family_stats)),
        "basin_shift_rows": len(read_csv(basin_shift_path)),
        "counterfactual_shift_rows": len(read_csv(counterfactual_shift_path)),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compress PEG geometry generators into reusable families.")
    parser.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--basin-shift", type=Path, default=DEFAULT_BASIN_SHIFT)
    parser.add_argument("--counterfactual-shift", type=Path, default=DEFAULT_COUNTERFACTUAL_SHIFT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_generator_compression(
        shard_dir=args.shard_dir,
        out_dir=args.out_dir,
        basin_shift_path=args.basin_shift,
        counterfactual_shift_path=args.counterfactual_shift,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
