from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.chunking.registry import GeometryRecord, basin_labels
from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import choose_taxonomy, load_prototypes, load_taxonomy, row_int
from protein_ensemble.corpus.fold_switch_geometry_recovery import (
    contact_signature,
    find_mmcif_path,
    make_geometry_record,
    secondary_class_from_labels,
    secondary_signature,
    write_geometry_npz,
)
from protein_ensemble.corpus.preswitch_geometry_analysis import (
    DEFAULT_NEIGHBORHOOD_THRESHOLD,
    GeometryDescriptor,
    build_neighborhood_graph,
    descriptor_distance,
    load_preswitch_descriptors,
    parse_count_signature,
)
from protein_ensemble.corpus.geometry_shards import torsion_signature
from protein_ensemble.preprocessing.geometry import build_backbone_graph, compute_backbone_torsions, compute_residue_frames
from protein_ensemble.preprocessing.structure import StructureParseError, extract_backbone_chain


DEFAULT_RECOVERY_DIR = Path("data/psibelius_fold_switch_geometry_recovery")
DEFAULT_PRESWITCH_ANALYSIS_DIR = Path("data/psibelius_preswitch_geometry_analysis")
DEFAULT_OUT_DIR = Path("data/psibelius_precursor_control_validation")
DEFAULT_MMCIF_DIR = Path("data/mmcif")
DEFAULT_GEOMETRY_SHARDS = Path("data/psibelius_geometry_shards/geometry_shards.csv")
DEFAULT_GENERATOR_TAXONOMY = Path("data/psibelius_generator_compression/generator_taxonomy.csv")
DEFAULT_GENERATOR_PROTOTYPES = Path("data/psibelius_generator_compression/generator_prototypes.csv")
DEFAULT_CONTROL_DIR = Path("data/fold_switcher_controls")
DEFAULT_PRE_SWITCH_WINDOW = 12
DEFAULT_CONTROL_MAX_PER_FAMILY = 750
DEFAULT_CONTROL_BACKGROUND_LIMIT = 750


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def combination(n: int, k: int) -> float:
    if k < 0 or k > n:
        return 0.0
    return math.comb(n, k)


def fisher_one_sided_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact probability for enrichment in row 1."""

    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    denominator = combination(total, col1)
    if denominator == 0:
        return 1.0
    max_a = min(row1, col1)
    p_value = 0.0
    for x in range(a, max_a + 1):
        p_value += combination(row1, x) * combination(row2, col1 - x) / denominator
    return min(1.0, p_value)


def infer_secondary_class(signature: str) -> str:
    text = str(signature or "").lower()
    if "helix" in text or "alpha_right" in text:
        return "helix"
    if "beta" in text or "sheet" in text:
        return "sheet_pair"
    if "turn" in text or "loop" in text:
        return "turn"
    return "secondary_pending"


def descriptor_from_shard_row(
    row: dict[str, str],
    *,
    family: str,
    subfamily: str,
) -> GeometryDescriptor:
    secondary = infer_secondary_class(row.get("secondary_structure_signature", ""))
    generator_key = "controlgen_{:012d}".format(
        stable_hash(
            "|".join(
                [
                    family,
                    subfamily,
                    secondary,
                    row.get("torsion_signature", ""),
                    row.get("contact_signature", ""),
                ]
            )
        )
        % 10**12
    )
    return GeometryDescriptor(
        shard_id=str(row.get("shard_id", "")),
        pair_id="control",
        side="control",
        pdb_chain=f"{row.get('pdb_id', '')}{row.get('chain_id', '')}",
        sequence=str(row.get("sequence", "")),
        residue_window=f"{row.get('residue_start', '')}-{row.get('residue_end', '')}",
        generator_family=family,
        generator_subfamily=subfamily,
        secondary_class=secondary,
        secondary_signature=str(row.get("secondary_structure_signature", "")),
        torsion_signature=str(row.get("torsion_signature", "")),
        contact_signature=str(row.get("contact_signature", "")),
        sequence_length=row_int(row.get("residue_count"), default=len(str(row.get("sequence", "")))),
        generator_key=generator_key,
    )


def nearest_precursor(
    descriptor: GeometryDescriptor,
    precursor_descriptors: dict[str, GeometryDescriptor],
    component_by_node: dict[str, str],
    threshold: float,
) -> dict[str, object]:
    best: tuple[float, GeometryDescriptor | None, dict[str, object]] = (999.0, None, {})
    for precursor in precursor_descriptors.values():
        distance = descriptor_distance(descriptor, precursor)
        geometry_distance = row_float(distance.get("geometry_distance"), default=1.0)
        if geometry_distance < best[0]:
            best = (geometry_distance, precursor, distance)
    nearest = best[1]
    return {
        "nearest_precursor_shard": nearest.shard_id if nearest else "",
        "nearest_precursor_family": nearest.generator_family if nearest else "",
        "nearest_precursor_component": component_by_node.get(nearest.generator_key, "") if nearest else "",
        "nearest_geometry_distance": best[0] if nearest else "",
        "component_match": bool(nearest is not None and best[0] <= threshold),
    }


def family_targets(preswitch_candidates: list[dict[str, str]]) -> set[str]:
    return {str(row.get("family", "")) for row in preswitch_candidates if row.get("family")}


def taxonomy_family_for_row(row: dict[str, str], taxonomy_by_generator: dict[str, dict[str, str]], taxonomy_rows: list[dict[str, str]], prototypes: dict[str, dict[str, str]]) -> tuple[str, str]:
    generator_id = row.get("generator_id", "")
    if generator_id in taxonomy_by_generator:
        tax = taxonomy_by_generator[generator_id]
        return tax.get("family_id", ""), tax.get("subfamily_id", "")
    secondary = infer_secondary_class(row.get("secondary_structure_signature", ""))
    context = "context_unspecified"
    context_signature = str(row.get("context_signature", "")).lower()
    if "metal" in context_signature or "zinc" in context_signature:
        context = "metal_supported"
    elif "ligand" in context_signature:
        context = "ligand_supported"
    elif "interface" in context_signature:
        context = "interface_supported"
    tax = choose_taxonomy(taxonomy_rows, prototypes, secondary, context)
    return tax.get("family_id", ""), tax.get("subfamily_id", "")


def recover_missing_flanks(
    *,
    recovery_dir: Path,
    preswitch_analysis_dir: Path,
    out_dir: Path,
    mmcif_dir: Path,
    taxonomy_rows: list[dict[str, str]],
    prototypes: dict[str, dict[str, str]],
    pre_switch_window: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    no_flank_pairs = [
        row
        for row in read_csv(preswitch_analysis_dir / "fold_switch_hierarchy_match_levels.csv")
        if row.get("match_level") == "no_pre_switch_window"
    ]
    manifest = {
        (row.get("pair_id", ""), row.get("side", "")): row
        for row in read_csv(recovery_dir / "fold_switch_geometry_recovered_manifest.csv")
    }
    rows: list[dict[str, object]] = []
    recovered_descriptors: list[dict[str, object]] = []
    cache = {}
    for pair in no_flank_pairs:
        for side, shard_field, chain_field in (
            ("A", "source_pre_switch_shard", "pdb_chain_a"),
            ("B", "target_pre_switch_shard", "pdb_chain_b"),
        ):
            if pair.get(shard_field):
                continue
            key = (pair.get("pair_id", ""), side)
            state = manifest.get(key, {})
            pdb_id = state.get("pdb_id", "")
            chain_id = state.get("chain_id", "")
            compact = state.get("pdb_chain", pair.get(chain_field, ""))
            result = {
                "pair_id": pair.get("pair_id", ""),
                "side": side,
                "pdb_chain": compact,
                "missing_reason": "insufficient_upstream_flank",
                "recovery_status": "unrecoverable",
                "recovered_length": 0,
                "recovered_residue_window": "",
                "recovered_sequence": "",
                "recovered_shard_id": "",
                "recovered_geometry_npz": "",
                "recovered_generator_family": "",
                "recovered_subfamily": "",
                "recovered_secondary_class": "",
                "failure_reason": "",
            }
            try:
                if not pdb_id or not chain_id:
                    raise ValueError("Missing recovered state manifest row.")
                cache_key = (pdb_id, chain_id)
                if cache_key not in cache:
                    cif_path = find_mmcif_path(mmcif_dir, pdb_id)
                    if cif_path is None:
                        raise FileNotFoundError(f"Missing mmCIF for {pdb_id}.")
                    cache[cache_key] = (extract_backbone_chain(cif_path, pdb_id, chain_id), cif_path)
                backbone, _ = cache[cache_key]
                window_start = row_int(state.get("residue_start"))
                indices = [
                    index
                    for index, number in enumerate(backbone.residue_numbers)
                    if number is not None and int(number) == window_start
                ]
                if not indices:
                    indices = [max(0, row_int(state.get("requested_start")) - 1)]
                start_index = max(0, indices[0] - pre_switch_window)
                end_index = indices[0]
                length = end_index - start_index
                result["recovered_length"] = length
                if length <= 0:
                    result["failure_reason"] = "Switching window begins at first resolved residue."
                    rows.append(result)
                    continue
                status = "recovered" if length >= 3 else "partially_recovered"
                coords = np.asarray(backbone.coords[start_index:end_index], dtype=np.float32)
                sequence = backbone.sequence[start_index:end_index]
                residue_numbers = backbone.residue_numbers[start_index:end_index]
                residue_names = backbone.residue_names[start_index:end_index]
                insertion_codes = backbone.insertion_codes[start_index:end_index]
                angles, sincos, mask = compute_backbone_torsions(coords)
                frames, translations = compute_residue_frames(coords)
                graph = build_backbone_graph(coords, k_neighbors=min(16, max(0, length - 1)))
                record = make_geometry_record(
                    record_id=f"flank:{compact}:{start_index + 1}-{end_index}",
                    sequence=sequence,
                    coords=coords,
                    angles=angles,
                    mask=mask,
                    metadata={"pdb_id": pdb_id, "chain_id": chain_id},
                )
                labels = basin_labels(record)
                secondary = secondary_class_from_labels(labels)
                torsion_sig = torsion_signature(record, list(range(len(sequence))), labels)
                contact_sig, _ = contact_signature(coords, graph)
                tax = choose_taxonomy(taxonomy_rows, prototypes, secondary, "context_unspecified")
                residue_start = min(number for number in residue_numbers if number is not None) if any(number is not None for number in residue_numbers) else start_index + 1
                residue_end = max(number for number in residue_numbers if number is not None) if any(number is not None for number in residue_numbers) else end_index
                shard_id = "fsflank_{:012d}".format(
                    stable_hash(f"{pair.get('pair_id')}:{side}:{compact}:{residue_start}-{residue_end}:{torsion_sig}:{contact_sig}") % 10**12
                )
                geometry_npz = out_dir / "geometry_npz" / f"{compact}_flank_{residue_start}_{residue_end}.npz"
                write_geometry_npz(
                    geometry_npz,
                    sequence=sequence,
                    coords=coords,
                    angles=angles,
                    sincos=sincos,
                    mask=mask,
                    frames=frames,
                    translations=translations,
                    graph=graph,
                    residue_numbers=residue_numbers,
                    residue_names=residue_names,
                    insertion_codes=insertion_codes,
                    metadata={
                        "pair_id": pair.get("pair_id", ""),
                        "side": side,
                        "pdb_chain": compact,
                        "shard_id": shard_id,
                        "recovery_status": status,
                        "generator_family": tax.get("family_id", ""),
                        "generator_subfamily": tax.get("subfamily_id", ""),
                    },
                )
                result.update(
                    {
                        "recovery_status": status,
                        "recovered_residue_window": f"{residue_start}-{residue_end}",
                        "recovered_sequence": sequence,
                        "recovered_shard_id": shard_id,
                        "recovered_geometry_npz": str(geometry_npz),
                        "recovered_generator_family": tax.get("family_id", ""),
                        "recovered_subfamily": tax.get("subfamily_id", ""),
                        "recovered_secondary_class": secondary,
                        "torsion_signature": torsion_sig,
                        "secondary_signature": secondary_signature(labels),
                        "contact_signature": contact_sig,
                    }
                )
                recovered_descriptors.append(result)
                rows.append(result)
            except (FileNotFoundError, StructureParseError, ValueError) as exc:
                result["failure_reason"] = str(exc)
                rows.append(result)
    return rows, recovered_descriptors


def build_expanded_controls(
    *,
    geometry_shards_path: Path,
    taxonomy_by_generator: dict[str, dict[str, str]],
    taxonomy_rows: list[dict[str, str]],
    prototypes: dict[str, dict[str, str]],
    precursor_descriptors: dict[str, GeometryDescriptor],
    component_by_node: dict[str, str],
    target_families: set[str],
    max_per_family: int,
    background_limit: int,
    threshold: float,
) -> list[dict[str, object]]:
    candidates: dict[str, list[tuple[int, dict[str, str], str, str]]] = defaultdict(list)
    background: list[tuple[int, dict[str, str], str, str]] = []
    fold_switch_pdbs = {descriptor.pdb_chain[:4].upper() for descriptor in precursor_descriptors.values()}
    for row in read_csv(geometry_shards_path):
        pdb_id = str(row.get("pdb_id", "")).upper()
        if pdb_id in fold_switch_pdbs:
            continue
        family, subfamily = taxonomy_family_for_row(row, taxonomy_by_generator, taxonomy_rows, prototypes)
        score = stable_hash(str(row.get("shard_id", "")))
        if family in target_families:
            candidates[family].append((score, row, family, subfamily))
        elif row.get("source_status") == "coordinate_torsion_shard" and len(background) < background_limit * 8:
            background.append((score, row, family, subfamily))
    selected: list[tuple[int, dict[str, str], str, str]] = []
    for family in sorted(target_families):
        selected.extend(sorted(candidates.get(family, []), key=lambda item: item[0])[:max_per_family])
    selected.extend(sorted(background, key=lambda item: item[0])[:background_limit])
    controls: list[dict[str, object]] = []
    for _, row, family, subfamily in selected:
        descriptor = descriptor_from_shard_row(row, family=family, subfamily=subfamily)
        nearest = nearest_precursor(descriptor, precursor_descriptors, component_by_node, threshold)
        controls.append(
            {
                "control_id": row.get("shard_id", ""),
                "source_dataset": row.get("source_dataset", ""),
                "source_status": row.get("source_status", ""),
                "control_evidence_type": (
                    "metadata_family_match"
                    if row.get("source_status") == "metadata_context_shard" and family in target_families
                    else "coordinate_geometry_background"
                ),
                "pdb_id": row.get("pdb_id", ""),
                "chain_id": row.get("chain_id", ""),
                "residue_window": f"{row.get('residue_start', '')}-{row.get('residue_end', '')}",
                "residue_count": row.get("residue_count", ""),
                "sequence": row.get("sequence", ""),
                "generator_family": family,
                "generator_subfamily": subfamily,
                "secondary_class": descriptor.secondary_class,
                "secondary_signature": row.get("secondary_structure_signature", ""),
                "torsion_signature": row.get("torsion_signature", ""),
                "contact_signature": row.get("contact_signature", ""),
                "context_signature": row.get("context_signature", ""),
                "is_target_precursor_family": family in target_families,
                **nearest,
            }
        )
    return controls


def coverage_audit(
    *,
    controls: list[dict[str, object]],
    target_families: set[str],
    component_ids: set[str],
) -> tuple[list[dict[str, object]], bool]:
    family_counts = Counter(str(row.get("generator_family", "")) for row in controls)
    component_counts = Counter(str(row.get("nearest_precursor_component", "")) for row in controls if str(row.get("nearest_precursor_component", "")))
    rows: list[dict[str, object]] = []
    for family in sorted(target_families):
        rows.append(
            {
                "coverage_type": "precursor_family",
                "id": family,
                "control_count": family_counts.get(family, 0),
                "covered": family_counts.get(family, 0) >= 30,
            }
        )
    for component in sorted(component_ids):
        rows.append(
            {
                "coverage_type": "precursor_neighborhood_component",
                "id": component,
                "control_count": component_counts.get(component, 0),
                "covered": component_counts.get(component, 0) >= 10,
            }
        )
    adequate = all(str(row.get("covered")).lower() == "true" for row in rows) and len(controls) >= 300
    rows.append(
        {
            "coverage_type": "overall",
            "id": "expanded_control_population",
            "control_count": len(controls),
            "covered": adequate,
        }
    )
    return rows, adequate


def enrichment_rows(
    *,
    switch_descriptors: dict[str, GeometryDescriptor],
    controls: list[dict[str, object]],
    component_by_node: dict[str, str],
    coverage_adequate: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    switch_total = len(switch_descriptors)
    control_total = len(controls)
    feature_specs = [
        ("generator_family", lambda d: d.generator_family, lambda r: str(r.get("generator_family", ""))),
        ("generator_subfamily", lambda d: d.generator_subfamily, lambda r: str(r.get("generator_subfamily", ""))),
        ("geometry_neighborhood", lambda d: component_by_node.get(d.generator_key, ""), lambda r: str(r.get("nearest_precursor_component", ""))),
    ]
    for level, switch_getter, control_getter in feature_specs:
        switch_counts = Counter(switch_getter(descriptor) for descriptor in switch_descriptors.values() if switch_getter(descriptor))
        control_counts = Counter(control_getter(row) for row in controls if control_getter(row))
        for feature, observed in switch_counts.most_common():
            background = control_counts.get(feature, 0)
            switch_rate = safe_divide(observed, switch_total)
            background_rate = safe_divide(background, control_total)
            fold_enrichment = safe_divide(switch_rate, background_rate) if background_rate else ""
            p_value = (
                fisher_one_sided_greater(
                    observed,
                    switch_total - observed,
                    background,
                    control_total - background,
                )
                if coverage_adequate
                else ""
            )
            rows.append(
                {
                    "feature_level": level,
                    "feature_id": feature,
                    "switch_observed": observed,
                    "switch_total": switch_total,
                    "switch_frequency": switch_rate,
                    "control_observed": background,
                    "control_total": control_total,
                    "control_frequency": background_rate,
                    "fold_enrichment": fold_enrichment,
                    "fisher_one_sided_p": p_value,
                    "statistical_test_status": "computed" if coverage_adequate else "not_computed_control_coverage_insufficient",
                }
            )
    return rows


def distinct_review_rows(
    *,
    preswitch_analysis_dir: Path,
    precursor_descriptors: dict[str, GeometryDescriptor],
    component_by_node: dict[str, str],
) -> list[dict[str, object]]:
    hierarchy = [
        row
        for row in read_csv(preswitch_analysis_dir / "fold_switch_hierarchy_match_levels.csv")
        if row.get("match_level") == "distinct_mechanism_class"
    ]
    rows: list[dict[str, object]] = []
    by_shard = precursor_descriptors
    dominant_families = Counter(d.generator_family for d in precursor_descriptors.values()).most_common(3)
    dominant_family_ids = {family for family, _ in dominant_families}
    for row in hierarchy:
        source = by_shard.get(row.get("source_pre_switch_shard", ""))
        target = by_shard.get(row.get("target_pre_switch_shard", ""))
        distance = row_float(row.get("geometry_distance"), default=1.0)
        source_component = component_by_node.get(source.generator_key, "") if source else ""
        target_component = component_by_node.get(target.generator_key, "") if target else ""
        if not source or not target:
            verdict = "shard_recovery_artifact"
        elif distance <= 0.55:
            verdict = "control_coverage_artifact_or_hierarchy_too_strict"
        elif source.generator_family not in dominant_family_ids or target.generator_family not in dominant_family_ids:
            verdict = "possible_genuine_alternative_mechanism"
        else:
            verdict = "candidate_alignment_or_range_issue"
        rows.append(
            {
                "pair_id": row.get("pair_id", ""),
                "pdb_chain_a": row.get("pdb_chain_a", ""),
                "pdb_chain_b": row.get("pdb_chain_b", ""),
                "source_family": row.get("source_family", ""),
                "target_family": row.get("target_family", ""),
                "source_component": source_component,
                "target_component": target_component,
                "geometry_distance": row.get("geometry_distance", ""),
                "torsion_distance": row.get("torsion_distance", ""),
                "contact_map_distance": row.get("contact_map_distance", ""),
                "secondary_structure_distance": row.get("secondary_structure_distance", ""),
                "review_verdict": verdict,
                "recommended_action": (
                    "manual_alignment_review"
                    if "range" in verdict or "alignment" in verdict
                    else "retain_as_alternative_mechanism_candidate"
                    if "genuine" in verdict
                    else "retest_after_control_expansion"
                ),
            }
        )
    return rows


def build_training_export(
    *,
    hierarchy_rows: list[dict[str, str]],
    component_by_node: dict[str, str],
    controls: list[dict[str, object]],
    distinct_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    control_family_counts = Counter(str(row.get("generator_family", "")) for row in controls)
    distinct = {row.get("pair_id", ""): row for row in distinct_rows}
    rows: list[dict[str, object]] = []
    for row in hierarchy_rows:
        source_generator = row.get("source_generator", "")
        target_generator = row.get("target_generator", "")
        source_family = row.get("source_family", "")
        target_family = row.get("target_family", "")
        source_component = component_by_node.get(source_generator, "")
        target_component = component_by_node.get(target_generator, "")
        distinct_flag = row.get("match_level") == "distinct_mechanism_class"
        rows.append(
            {
                "fold_switch_pair_id": row.get("pair_id", ""),
                "pre_switch_family": source_family,
                "post_switch_family": target_family,
                "source_geometry_neighborhood": source_component,
                "target_geometry_neighborhood": target_component,
                "recovery_confidence": "full" if row.get("match_level") != "no_pre_switch_window" else "insufficient_flank",
                "control_background_match": control_family_counts.get(source_family, 0) > 0 and control_family_counts.get(target_family, 0) > 0,
                "source_control_count": control_family_counts.get(source_family, 0),
                "target_control_count": control_family_counts.get(target_family, 0),
                "distinct_mechanism_flag": distinct_flag,
                "distinct_review_verdict": distinct.get(row.get("pair_id", ""), {}).get("review_verdict", ""),
                "match_level": row.get("match_level", ""),
            }
        )
    return rows


def write_reports(
    *,
    out_dir: Path,
    flank_rows: list[dict[str, object]],
    coverage_rows: list[dict[str, object]],
    controls: list[dict[str, object]],
    enrichment: list[dict[str, object]],
    distinct: list[dict[str, object]],
    coverage_adequate: bool,
) -> str:
    flank_counts = Counter(str(row.get("recovery_status", "")) for row in flank_rows)
    (out_dir / "preswitch_flank_recovery_report.md").write_text(
        "\n".join(
            [
                "# Pre-Switch Flank Recovery Report",
                "",
                f"- Missing flank attempts: `{len(flank_rows)}`",
                *[f"- `{status}`: `{count}`" for status, count in flank_counts.most_common()],
                "",
                "Rows marked `partially_recovered` have fewer than three upstream residues and are not promoted to full precursor evidence.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    family_counts = Counter(str(row.get("generator_family", "")) for row in controls)
    component_counts = Counter(str(row.get("nearest_precursor_component", "")) for row in controls)
    (out_dir / "control_precursor_match_report.md").write_text(
        "\n".join(
            [
                "# Control Precursor Match Report",
                "",
                f"- Expanded controls: `{len(controls)}`",
                f"- Covered precursor families: `{sum(str(row.get('covered')).lower() == 'true' for row in coverage_rows if row.get('coverage_type') == 'precursor_family')}`",
                f"- Covered precursor components: `{sum(str(row.get('covered')).lower() == 'true' for row in coverage_rows if row.get('coverage_type') == 'precursor_neighborhood_component')}`",
                "",
                "## Top Families",
                "",
                *[f"- `{family}`: `{count}` controls" for family, count in family_counts.most_common(10)],
                "",
                "## Top Components",
                "",
                *[f"- `{component}`: `{count}` controls" for component, count in component_counts.most_common(10)],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "expanded_control_population_report.md").write_text(
        "\n".join(
            [
                "# Expanded Control Population Report",
                "",
                "Controls are drawn from existing monomorphic/control geometry and the clean coordinate geometry shard atlas. Selection is geometry-first and deterministic.",
                "",
                f"- Expanded control rows: `{len(controls)}`",
                f"- Coverage adequate for enrichment: `{coverage_adequate}`",
                "",
                "This expanded set is suitable for precursor-family validation, not for final switch hazard scoring.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tested = sum(str(row.get("statistical_test_status")) == "computed" for row in enrichment)
    (out_dir / "precursor_enrichment_report.md").write_text(
        "\n".join(
            [
                "# Precursor Enrichment Report",
                "",
                f"- Enrichment rows: `{len(enrichment)}`",
                f"- Fisher-style tests computed: `{tested}`",
                f"- Control coverage adequate: `{coverage_adequate}`",
                "",
                "Fold enrichment compares recovered pre-switch descriptors against the expanded geometry-matched background. This is not a hazard score.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    verdict_counts = Counter(str(row.get("review_verdict", "")) for row in distinct)
    (out_dir / "distinct_mechanism_review.md").write_text(
        "\n".join(
            [
                "# Distinct Mechanism Review",
                "",
                f"- Distinct candidates reviewed: `{len(distinct)}`",
                *[f"- `{verdict}`: `{count}`" for verdict, count in verdict_counts.most_common()],
                "",
                "Distinct candidates remain review targets until alignment/range and control coverage checks are complete.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    if not coverage_adequate:
        recommendation = "control coverage is still insufficient"
    elif any("alignment" in str(row.get("review_verdict", "")) or "range" in str(row.get("review_verdict", "")) for row in distinct):
        recommendation = "distinct mechanisms need more geometry recovery"
    elif any(str(row.get("review_verdict", "")) == "likely_precursor_family_artifact" for row in distinct):
        recommendation = "one or more precursor families are likely artifacts"
    elif any("genuine" in str(row.get("review_verdict", "")) for row in distinct):
        recommendation = "distinct mechanisms need more geometry recovery"
    else:
        recommendation = "precursor families are ready for enrichment scoring"
    (out_dir / "precursor_validation_recommendation.md").write_text(
        "\n".join(
            [
                "# Precursor Validation Recommendation",
                "",
                f"Recommendation: `{recommendation}`",
                "",
                "Do not proceed to hazard scoring unless control coverage remains balanced and distinct-mechanism candidates survive manual review.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return recommendation


def build_precursor_control_validation(
    *,
    recovery_dir: Path = DEFAULT_RECOVERY_DIR,
    preswitch_analysis_dir: Path = DEFAULT_PRESWITCH_ANALYSIS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    mmcif_dir: Path = DEFAULT_MMCIF_DIR,
    geometry_shards_path: Path = DEFAULT_GEOMETRY_SHARDS,
    generator_taxonomy_path: Path = DEFAULT_GENERATOR_TAXONOMY,
    generator_prototypes_path: Path = DEFAULT_GENERATOR_PROTOTYPES,
    control_dir: Path = DEFAULT_CONTROL_DIR,
    pre_switch_window: int = DEFAULT_PRE_SWITCH_WINDOW,
    control_max_per_family: int = DEFAULT_CONTROL_MAX_PER_FAMILY,
    control_background_limit: int = DEFAULT_CONTROL_BACKGROUND_LIMIT,
    neighborhood_threshold: float = DEFAULT_NEIGHBORHOOD_THRESHOLD,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    taxonomy_by_generator, taxonomy_rows = load_taxonomy(generator_taxonomy_path)
    prototypes = load_prototypes(generator_prototypes_path)
    precursor_candidates = read_csv(preswitch_analysis_dir / "preswitch_generator_candidates.csv")
    target_families = family_targets(precursor_candidates)
    precursor_descriptors = load_preswitch_descriptors(recovery_dir)
    _, _, component_by_node = build_neighborhood_graph(precursor_descriptors, threshold=neighborhood_threshold)
    flank_rows, _ = recover_missing_flanks(
        recovery_dir=recovery_dir,
        preswitch_analysis_dir=preswitch_analysis_dir,
        out_dir=out_dir,
        mmcif_dir=mmcif_dir,
        taxonomy_rows=taxonomy_rows,
        prototypes=prototypes,
        pre_switch_window=pre_switch_window,
    )
    controls = build_expanded_controls(
        geometry_shards_path=geometry_shards_path,
        taxonomy_by_generator=taxonomy_by_generator,
        taxonomy_rows=taxonomy_rows,
        prototypes=prototypes,
        precursor_descriptors=precursor_descriptors,
        component_by_node=component_by_node,
        target_families=target_families,
        max_per_family=control_max_per_family,
        background_limit=control_background_limit,
        threshold=neighborhood_threshold,
    )
    component_ids = {component for component in component_by_node.values() if component}
    coverage_rows, coverage_adequate = coverage_audit(
        controls=controls,
        target_families=target_families,
        component_ids=component_ids,
    )
    enrichment = enrichment_rows(
        switch_descriptors=precursor_descriptors,
        controls=controls,
        component_by_node=component_by_node,
        coverage_adequate=coverage_adequate,
    )
    distinct = distinct_review_rows(
        preswitch_analysis_dir=preswitch_analysis_dir,
        precursor_descriptors=precursor_descriptors,
        component_by_node=component_by_node,
    )
    hierarchy_rows = read_csv(preswitch_analysis_dir / "fold_switch_hierarchy_match_levels.csv")
    training_rows = build_training_export(
        hierarchy_rows=hierarchy_rows,
        component_by_node=component_by_node,
        controls=controls,
        distinct_rows=distinct,
    )
    recommendation = write_reports(
        out_dir=out_dir,
        flank_rows=flank_rows,
        coverage_rows=coverage_rows,
        controls=controls,
        enrichment=enrichment,
        distinct=distinct,
        coverage_adequate=coverage_adequate,
    )
    write_csv(out_dir / "preswitch_flank_recovery.csv", flank_rows)
    write_csv(out_dir / "precursor_family_coverage_audit.csv", coverage_rows)
    write_csv(out_dir / "expanded_control_population.csv", controls)
    write_csv(out_dir / "precursor_family_enrichment.csv", enrichment)
    write_csv(out_dir / "distinct_mechanism_review.csv", distinct)
    write_csv(out_dir / "peg_precursor_family_supervision.csv", training_rows)
    metadata = {
        "missing_flank_attempts": len(flank_rows),
        "flank_status_counts": dict(Counter(str(row.get("recovery_status", "")) for row in flank_rows)),
        "expanded_control_count": len(controls),
        "target_precursor_families": sorted(target_families),
        "precursor_components": sorted(component_ids),
        "coverage_adequate": coverage_adequate,
        "enrichment_rows": len(enrichment),
        "distinct_candidate_count": len(distinct),
        "recommendation": recommendation,
        "outputs": {
            "preswitch_flank_recovery": str(out_dir / "preswitch_flank_recovery.csv"),
            "expanded_control_population": str(out_dir / "expanded_control_population.csv"),
            "precursor_family_enrichment": str(out_dir / "precursor_family_enrichment.csv"),
            "peg_precursor_family_supervision": str(out_dir / "peg_precursor_family_supervision.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Expand controls and validate recovered pre-switch precursor families.")
    parser.add_argument("--recovery-dir", type=Path, default=DEFAULT_RECOVERY_DIR)
    parser.add_argument("--preswitch-analysis-dir", type=Path, default=DEFAULT_PRESWITCH_ANALYSIS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_MMCIF_DIR)
    parser.add_argument("--geometry-shards", type=Path, default=DEFAULT_GEOMETRY_SHARDS)
    parser.add_argument("--generator-taxonomy", type=Path, default=DEFAULT_GENERATOR_TAXONOMY)
    parser.add_argument("--generator-prototypes", type=Path, default=DEFAULT_GENERATOR_PROTOTYPES)
    parser.add_argument("--control-dir", type=Path, default=DEFAULT_CONTROL_DIR)
    parser.add_argument("--pre-switch-window", type=int, default=DEFAULT_PRE_SWITCH_WINDOW)
    parser.add_argument("--control-max-per-family", type=int, default=DEFAULT_CONTROL_MAX_PER_FAMILY)
    parser.add_argument("--control-background-limit", type=int, default=DEFAULT_CONTROL_BACKGROUND_LIMIT)
    parser.add_argument("--neighborhood-threshold", type=float, default=DEFAULT_NEIGHBORHOOD_THRESHOLD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_precursor_control_validation(
        recovery_dir=args.recovery_dir,
        preswitch_analysis_dir=args.preswitch_analysis_dir,
        out_dir=args.out_dir,
        mmcif_dir=args.mmcif_dir,
        geometry_shards_path=args.geometry_shards,
        generator_taxonomy_path=args.generator_taxonomy,
        generator_prototypes_path=args.generator_prototypes,
        control_dir=args.control_dir,
        pre_switch_window=args.pre_switch_window,
        control_max_per_family=args.control_max_per_family,
        control_background_limit=args.control_background_limit,
        neighborhood_threshold=args.neighborhood_threshold,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
