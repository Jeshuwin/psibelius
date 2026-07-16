from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.pdbe_experimental import read_csv, write_csv
from protein_ensemble.ensemble.basin_occupancy import (
    BASINS,
    DEFAULT_OCCUPANCY_MODEL,
    compute_context_occupancy,
    estimate_occupancy,
    load_model,
    row_float,
)
from protein_ensemble.ensemble.context_presets import ContextPreset, build_context_imprint
from protein_ensemble.ensemble.peg_inference import clean_sequence, infer_chunk_plan, read_sequence
from protein_ensemble.ensemble.torsion_path_sampler import safe_id


DEFAULT_ATTRIBUTION_OUT = Path("data/peg_context_attribution")
DEFAULT_CONTEXTS = (
    "default_cellular",
    "extracellular",
    "acidic_endosomal",
    "lysosomal",
    "antigen_bound",
    "tumor_like_extracellular",
    "thermophile_like",
    "halophile_like",
    "acidophile_like",
    "deep_sea_like",
)
FEATURE_GROUPS = (
    "pH",
    "oxidation",
    "zinc",
    "metals",
    "ligands",
    "ions",
    "ionic_strength",
    "crowding",
    "interface",
    "membrane",
    "antibody_mode",
)


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def context_distance(a: ContextPreset, b: ContextPreset, feature: str) -> float:
    if feature == "pH":
        return abs(a.pH - b.pH)
    if feature == "ionic_strength":
        return abs(a.ionic_strength_mM - b.ionic_strength_mM) / 150.0
    if feature in {"zinc", "metals", "ligands", "ions"}:
        return 1.0
    if feature in {"crowding", "interface", "membrane", "antibody_mode", "oxidation"}:
        return 1.0
    return 1.0


def remove_zinc(preset: ContextPreset) -> ContextPreset:
    metals = tuple(metal for metal in preset.metals if metal.upper() != "ZN")
    ions = tuple(ion for ion in preset.ions if ion.upper() != "ZN")
    return replace(preset, preset_id=f"{preset.preset_id}__no_zinc", display_name=f"{preset.display_name} / no Zn", metals=metals, ions=ions)


def counterfactual_presets(base: ContextPreset) -> list[dict[str, object]]:
    variants: list[dict[str, object]] = []

    def add(feature: str, variant: ContextPreset, description: str) -> None:
        variants.append({"feature": feature, "variant": variant, "description": description})

    if abs(base.pH - 7.2) > 0.05:
        add("pH", replace(base, preset_id=f"{base.preset_id}__neutral_pH", display_name=f"{base.display_name} / neutral pH", pH=7.2), "neutralize pH to 7.2")
    add("pH", replace(base, preset_id=f"{base.preset_id}__acidic_pH", display_name=f"{base.display_name} / acidic pH", pH=max(4.2, base.pH - 1.0)), "lower pH by 1 unit")
    add("pH", replace(base, preset_id=f"{base.preset_id}__alkaline_pH", display_name=f"{base.display_name} / alkaline pH", pH=min(9.0, base.pH + 1.0)), "raise pH by 1 unit")
    if base.redox_state != "reducing":
        add("oxidation", replace(base, preset_id=f"{base.preset_id}__reducing", display_name=f"{base.display_name} / reducing", redox_state="reducing"), "switch to reducing redox state")
    if base.redox_state != "oxidizing":
        add("oxidation", replace(base, preset_id=f"{base.preset_id}__oxidizing", display_name=f"{base.display_name} / oxidizing", redox_state="oxidizing"), "switch to oxidizing redox state")
    if any(metal.upper() == "ZN" for metal in base.metals + base.ions):
        add("zinc", remove_zinc(base), "remove zinc")
    if base.metals:
        add("metals", replace(base, preset_id=f"{base.preset_id}__no_metals", display_name=f"{base.display_name} / no metals", metals=()), "remove all metals")
    if base.ligands:
        add("ligands", replace(base, preset_id=f"{base.preset_id}__no_ligands", display_name=f"{base.display_name} / no ligands", ligands=()), "remove ligands")
    if base.ions:
        add("ions", replace(base, preset_id=f"{base.preset_id}__minimal_ions", display_name=f"{base.display_name} / minimal ions", ions=("Na", "Cl")), "reduce ions to Na/Cl")
    if base.ionic_strength_mM > 80:
        add("ionic_strength", replace(base, preset_id=f"{base.preset_id}__low_salt", display_name=f"{base.display_name} / low salt", ionic_strength_mM=80.0), "lower ionic strength")
    if base.crowding not in {"low", "none"}:
        add("crowding", replace(base, preset_id=f"{base.preset_id}__low_crowding", display_name=f"{base.display_name} / low crowding", crowding="low"), "reduce crowding")
    if base.partner_chain_assumption not in {"", "none"}:
        add("interface", replace(base, preset_id=f"{base.preset_id}__no_interface", display_name=f"{base.display_name} / no interface", partner_chain_assumption="none"), "remove partner-chain/interface assumption")
    if base.membrane_assumption not in {"", "none"}:
        add("membrane", replace(base, preset_id=f"{base.preset_id}__no_membrane", display_name=f"{base.display_name} / no membrane", membrane_assumption="none"), "remove membrane assumption")
    if base.antibody_mode not in {"", "none"}:
        add("antibody_mode", replace(base, preset_id=f"{base.preset_id}__no_antibody_mode", display_name=f"{base.display_name} / no antibody mode", antibody_mode="none"), "remove antibody-specific mode")
    return variants


def residue_feature_weight(aa: str, feature: str) -> float:
    aa = aa.upper()
    if feature in {"zinc", "metals"}:
        return 1.0 if aa in "CHDE" else 0.15 if aa in "NQSTY" else 0.0
    if feature == "oxidation":
        return 1.0 if aa == "C" else 0.1 if aa in "MHWY" else 0.0
    if feature == "pH":
        return 1.0 if aa in "HDEKR" else 0.2 if aa in "NQSTY" else 0.0
    if feature in {"interface", "crowding"}:
        return 1.0 if aa in "AILMFWYVDEKRH" else 0.25
    if feature == "ligands":
        return 1.0 if aa in "FWYHCHDE" else 0.15
    if feature in {"ions", "ionic_strength"}:
        return 1.0 if aa in "DEKRH" else 0.1
    if feature == "membrane":
        return 1.0 if aa in "AILMFWYVC" else 0.0
    if feature == "antibody_mode":
        return 0.8 if aa in "GYSDNWT" else 0.25
    return 0.1


def chunk_response_score(sequence: str, start: int, end: int, feature: str, driver_score: float) -> float:
    chunk = sequence[start - 1 : end]
    if not chunk:
        return 0.0
    sensitivity = sum(residue_feature_weight(aa, feature) for aa in chunk) / len(chunk)
    return float(driver_score * sensitivity)


def sensitive_residues(sequence: str, feature_scores: dict[str, float], limit: int = 12) -> list[dict[str, object]]:
    scored: list[tuple[float, int, str, str]] = []
    for index, aa in enumerate(sequence, start=1):
        best_feature = ""
        best_score = 0.0
        for feature, score in feature_scores.items():
            value = score * residue_feature_weight(aa, feature)
            if value > best_score:
                best_score = value
                best_feature = feature
        if best_score > 0:
            scored.append((best_score, index, aa, best_feature))
    scored.sort(reverse=True)
    return [
        {
            "residue_rank": rank,
            "residue_index": index,
            "aa": aa,
            "driver": feature,
            "sensitivity_score": score,
        }
        for rank, (score, index, aa, feature) in enumerate(scored[:limit], start=1)
    ]


def ramapath_region_for(feature: str, basin: str) -> str:
    if feature == "pH":
        return f"basin_{basin}_charged_histidine_boundary_regions"
    if feature in {"zinc", "metals"}:
        return f"basin_{basin}_metal_ligating_cys_his_asp_glu_regions"
    if feature == "oxidation":
        return f"basin_{basin}_cysteine_disulfide_constrained_regions"
    if feature in {"interface", "crowding"}:
        return f"basin_{basin}_packing_beta_or_turn_boundary_regions"
    if feature == "ligands":
        return f"basin_{basin}_aromatic_or_polar_binding_neighborhood_regions"
    if feature == "membrane":
        return f"basin_{basin}_hydrophobic_surface_ramapath_regions"
    return f"basin_{basin}_{feature}_responsive_regions"


def attribution_for_sequence(
    *,
    sequence: str,
    protein_id: str,
    base_context: ContextPreset,
    model,
) -> dict[str, list[dict[str, object]]]:
    sequence = clean_sequence(sequence)
    base_probs, base_meta = estimate_occupancy(sequence=sequence, preset=base_context, model=model)
    variants = counterfactual_presets(base_context)
    counterfactual_rows: list[dict[str, object]] = []
    basin_delta_by_feature: dict[str, dict[str, float]] = defaultdict(lambda: {basin: 0.0 for basin in BASINS})
    feature_total_shift: dict[str, float] = defaultdict(float)
    tipping_rows: list[dict[str, object]] = []
    for item in variants:
        feature = str(item["feature"])
        variant = item["variant"]
        probs, meta = estimate_occupancy(sequence=sequence, preset=variant, model=model)
        total_shift = 0.5 * sum(abs(probs[basin] - base_probs[basin]) for basin in BASINS)
        distance = max(1e-6, context_distance(base_context, variant, feature))
        top_swap = meta["dominant_basin"] != base_meta["dominant_basin"]
        for basin in BASINS:
            delta = probs[basin] - base_probs[basin]
            basin_delta_by_feature[feature][basin] += abs(delta)
            counterfactual_rows.append(
                {
                    "protein_id": protein_id,
                    "base_context": base_context.preset_id,
                    "counterfactual_context": variant.preset_id,
                    "feature": feature,
                    "description": item["description"],
                    "basin_id": basin,
                    "base_occupancy": base_probs[basin],
                    "counterfactual_occupancy": probs[basin],
                    "delta_occupancy": delta,
                    "abs_delta_occupancy": abs(delta),
                    "total_occupancy_shift": total_shift,
                    "top_basin_before": base_meta["dominant_basin"],
                    "top_basin_after": meta["dominant_basin"],
                    "top_basin_swap": top_swap,
                }
            )
        feature_total_shift[feature] += total_shift
        tipping_score = total_shift / distance
        if top_swap or tipping_score >= 0.06:
            tipping_rows.append(
                {
                    "protein_id": protein_id,
                    "base_context": base_context.preset_id,
                    "feature": feature,
                    "counterfactual_context": variant.preset_id,
                    "total_occupancy_shift": total_shift,
                    "perturbation_magnitude": distance,
                    "tipping_score": tipping_score,
                    "top_basin_before": base_meta["dominant_basin"],
                    "top_basin_after": meta["dominant_basin"],
                    "top_basin_swap": top_swap,
                }
            )
    attribution_rows: list[dict[str, object]] = []
    ramapath_rows: list[dict[str, object]] = []
    for basin in BASINS:
        total = sum(basin_delta_by_feature[feature][basin] for feature in basin_delta_by_feature) or 1.0
        for feature, basin_values in sorted(basin_delta_by_feature.items()):
            contribution = basin_values[basin] / total
            attribution_rows.append(
                {
                    "protein_id": protein_id,
                    "base_context": base_context.preset_id,
                    "basin_id": basin,
                    "feature": feature,
                    "feature_contribution": contribution,
                    "feature_contribution_percent": 100.0 * contribution,
                    "abs_delta_sum": basin_values[basin],
                }
            )
            if contribution >= 0.08:
                ramapath_rows.append(
                    {
                        "protein_id": protein_id,
                        "base_context": base_context.preset_id,
                        "basin_id": basin,
                        "feature": feature,
                        "enabled_ramapath_region": ramapath_region_for(feature, basin),
                        "accessibility_score": contribution,
                    }
                )
    feature_scores = {feature: feature_total_shift[feature] for feature in feature_total_shift}
    chunk_rows: list[dict[str, object]] = []
    for chunk in infer_chunk_plan(sequence, safe_id(protein_id)):
        start = int(chunk.get("chunk_start_1based", chunk.get("start", 1)))
        end = int(chunk.get("chunk_end_1based", chunk.get("end", start)))
        for feature, score in sorted(feature_scores.items()):
            response = chunk_response_score(sequence, start, end, feature, score)
            if response <= 0:
                continue
            chunk_rows.append(
                {
                    "protein_id": protein_id,
                    "base_context": base_context.preset_id,
                    "chunk_id": chunk["chunk_id"],
                    "chunk_start": start,
                    "chunk_end": end,
                    "feature": feature,
                    "chunk_response_score": response,
                    "context_sensitive_flag": response >= 0.01,
                }
            )
    sensitivity_rows = [
        {
            "protein_id": protein_id,
            "base_context": base_context.preset_id,
            "dominant_basin": base_meta["dominant_basin"],
            "dominant_probability": base_meta["dominant_probability"],
            "top_driver": max(feature_scores.items(), key=lambda item: item[1])[0] if feature_scores else "",
            "top_driver_shift": max(feature_scores.values()) if feature_scores else 0.0,
            "total_counterfactual_shift": sum(feature_scores.values()),
            "stable_driver_count": sum(1 for value in feature_scores.values() if value < 0.01),
        }
    ]
    residue_rows = [
        {
            "protein_id": protein_id,
            "base_context": base_context.preset_id,
            **row,
        }
        for row in sensitive_residues(sequence, feature_scores)
    ]
    return {
        "counterfactuals": counterfactual_rows,
        "attributions": attribution_rows,
        "sensitivity": sensitivity_rows,
        "chunks": chunk_rows,
        "ramapath": ramapath_rows,
        "tipping": tipping_rows,
        "residues": residue_rows,
    }


def write_biological_report(
    *,
    out_path: Path,
    protein_id: str,
    sequence: str,
    base_context: ContextPreset,
    occupancy_rows: list[dict[str, object]],
    attribution_rows: list[dict[str, object]],
    counterfactual_rows: list[dict[str, object]],
    chunk_rows: list[dict[str, object]],
    residue_rows: list[dict[str, object]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base = next(
        (row for row in occupancy_rows if row.get("context_preset") == base_context.preset_id),
        occupancy_rows[0] if occupancy_rows else {},
    )
    lines = [
        f"# PEG Context Attribution Report: {protein_id}",
        "",
        f"- Sequence length: {len(sequence)}",
        f"- Base context: {base_context.preset_id}",
        "",
        "## Basin Occupancy",
    ]
    for basin in BASINS:
        value = row_float(base.get(f"basin_{basin}_probability"))
        lines.append(f"- Basin {basin}: {100.0 * value:.1f}%")
    lines.extend(["", "## Context Drivers"])
    top_attr = sorted(attribution_rows, key=lambda row: row_float(row.get("feature_contribution")), reverse=True)[:8]
    for row in top_attr:
        lines.append(
            f"- Basin {row['basin_id']} / {row['feature']}: {row_float(row.get('feature_contribution_percent')):.1f}%"
        )
    lines.extend(["", "## Counterfactuals"])
    top_cf = sorted(counterfactual_rows, key=lambda row: row_float(row.get("abs_delta_occupancy")), reverse=True)[:8]
    for row in top_cf:
        lines.append(
            f"- {row['description']} changes basin {row['basin_id']} "
            f"{100.0 * row_float(row.get('base_occupancy')):.1f}% -> "
            f"{100.0 * row_float(row.get('counterfactual_occupancy')):.1f}%"
        )
    lines.extend(["", "## Sensitive Chunks"])
    for row in sorted(chunk_rows, key=lambda item: row_float(item.get("chunk_response_score")), reverse=True)[:8]:
        lines.append(
            f"- {row['chunk_id']} ({row['chunk_start']}-{row['chunk_end']}): "
            f"{row['feature']} score {row_float(row.get('chunk_response_score')):.3f}"
        )
    lines.extend(["", "## Sensitive Residues"])
    for row in residue_rows[:10]:
        lines.append(
            f"- {row['aa']}{row['residue_index']}: {row['driver']} score {row_float(row.get('sensitivity_score')):.3f}"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_context_attribution(
    *,
    sequence: str | None = None,
    fasta: Path | None = None,
    protein_id: str = "query",
    benchmark_manifest: Path | None = None,
    out_dir: Path = DEFAULT_ATTRIBUTION_OUT,
    model_path: Path = DEFAULT_OCCUPANCY_MODEL,
    context_id: str = "extracellular",
    contexts: tuple[str, ...] = DEFAULT_CONTEXTS,
    limit: int | None = None,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(model_path)
    input_rows: list[dict[str, object]] = []
    if benchmark_manifest is not None:
        for row in read_csv(benchmark_manifest):
            seq = clean_sequence(row.get("sequence", ""))
            if seq:
                input_rows.append({"protein_id": row.get("protein_id") or row.get("benchmark_id") or f"row_{len(input_rows)}", "sequence": seq})
            if limit is not None and len(input_rows) >= limit:
                break
    else:
        seq = read_sequence(sequence=sequence, fasta=fasta)
        input_rows.append({"protein_id": protein_id, "sequence": seq})
    all_counterfactuals: list[dict[str, object]] = []
    all_attributions: list[dict[str, object]] = []
    all_sensitivity: list[dict[str, object]] = []
    all_chunks: list[dict[str, object]] = []
    all_ramapath: list[dict[str, object]] = []
    all_tipping: list[dict[str, object]] = []
    all_residues: list[dict[str, object]] = []
    report_rows: list[dict[str, object]] = []
    for item in input_rows:
        seq = clean_sequence(str(item["sequence"]))
        pid = safe_id(str(item["protein_id"]))
        base_context = build_context_imprint(context_id)
        occ_rows, _ = compute_context_occupancy(sequence=seq, context_ids=contexts, model=model)
        result = attribution_for_sequence(sequence=seq, protein_id=pid, base_context=base_context, model=model)
        all_counterfactuals.extend(result["counterfactuals"])
        all_attributions.extend(result["attributions"])
        all_sensitivity.extend(result["sensitivity"])
        all_chunks.extend(result["chunks"])
        all_ramapath.extend(result["ramapath"])
        all_tipping.extend(result["tipping"])
        all_residues.extend(result["residues"])
        report_path = out_dir / "reports" / pid / "context_attribution_report.md"
        write_biological_report(
            out_path=report_path,
            protein_id=pid,
            sequence=seq,
            base_context=base_context,
            occupancy_rows=occ_rows,
            attribution_rows=result["attributions"],
            counterfactual_rows=result["counterfactuals"],
            chunk_rows=result["chunks"],
            residue_rows=result["residues"],
        )
        report_rows.append({"protein_id": pid, "report_path": str(report_path), "sequence_length": len(seq)})
    write_csv(out_dir / "counterfactual_contexts.csv", all_counterfactuals)
    write_csv(out_dir / "context_attribution_scores.csv", all_attributions)
    write_csv(out_dir / "context_sensitivity_profiles.csv", all_sensitivity)
    write_csv(out_dir / "context_sensitive_chunks.csv", all_chunks)
    write_csv(out_dir / "ramapath_attribution.csv", all_ramapath)
    write_csv(out_dir / "context_tipping_points.csv", all_tipping)
    write_csv(out_dir / "sensitive_residues.csv", all_residues)
    write_csv(out_dir / "biological_reports.csv", report_rows)
    metadata = {
        "protein_count": len(input_rows),
        "context_id": context_id,
        "context_count": len(contexts),
        "counterfactual_count": len(all_counterfactuals),
        "tipping_point_count": len(all_tipping),
        "model_path": str(model_path),
        "outputs": {
            "counterfactual_contexts": str(out_dir / "counterfactual_contexts.csv"),
            "context_attribution_scores": str(out_dir / "context_attribution_scores.csv"),
            "context_sensitive_chunks": str(out_dir / "context_sensitive_chunks.csv"),
            "ramapath_attribution": str(out_dir / "ramapath_attribution.csv"),
            "context_tipping_points": str(out_dir / "context_tipping_points.csv"),
            "biological_reports": str(out_dir / "biological_reports.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def parse_contexts(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in str(value or "").split(",") if part.strip()) or DEFAULT_CONTEXTS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PEG context/basin-shift attribution.")
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--sequence", type=str)
    input_group.add_argument("--fasta", type=Path)
    input_group.add_argument("--benchmark-manifest", type=Path)
    parser.add_argument("--protein-id", type=str, default="query")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ATTRIBUTION_OUT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_OCCUPANCY_MODEL)
    parser.add_argument("--context", type=str, default="extracellular")
    parser.add_argument("--contexts", type=str, default=",".join(DEFAULT_CONTEXTS))
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = run_context_attribution(
        sequence=args.sequence,
        fasta=args.fasta,
        protein_id=args.protein_id,
        benchmark_manifest=args.benchmark_manifest,
        out_dir=args.out_dir,
        model_path=args.model_path,
        context_id=args.context,
        contexts=parse_contexts(args.contexts),
        limit=args.limit,
    )
    print(
        "Done: "
        f"{metadata['protein_count']} proteins, "
        f"{metadata['counterfactual_count']} counterfactual rows, "
        f"{metadata['tipping_point_count']} tipping points. "
        f"Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
