from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path


CONSERVATIVE = {
    "A": "V",
    "V": "L",
    "L": "I",
    "I": "L",
    "M": "L",
    "F": "Y",
    "Y": "F",
    "W": "F",
    "D": "E",
    "E": "D",
    "K": "R",
    "R": "K",
    "H": "N",
    "S": "T",
    "T": "S",
    "N": "Q",
    "Q": "N",
    "C": "S",
    "G": "A",
    "P": "A",
}

STRONG = {
    "A": "D",
    "V": "D",
    "L": "D",
    "I": "D",
    "M": "D",
    "F": "D",
    "Y": "D",
    "W": "D",
    "D": "K",
    "E": "K",
    "K": "E",
    "R": "E",
    "H": "E",
    "S": "W",
    "T": "W",
    "N": "W",
    "Q": "W",
    "C": "A",
    "G": "P",
    "P": "G",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fasta_wrap(seq: str, width: int = 80) -> str:
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def mutate_sequence(seq: str, mutations: list[tuple[int, str]]) -> str:
    chars = list(seq)
    for pos, mut in mutations:
        if 1 <= pos <= len(chars):
            chars[pos - 1] = mut
    return "".join(chars)


def choose_mutation(wt: str, mode: str) -> str:
    table = STRONG if mode == "strong" else CONSERVATIVE
    mut = table.get(wt, "A")
    if mut == wt:
        return "A" if wt != "A" else "G"
    return mut


def stable_pick(values: list[int], key: str) -> int | None:
    if not values:
        return None
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return values[int(digest[:8], 16) % len(values)]


def variant_id(protein: str, kind: str, mutations: list[tuple[int, str, str]]) -> str:
    mut_part = "_".join(f"{wt}{pos}{mut}" for pos, wt, mut in mutations) if mutations else "WT"
    raw = f"{protein}_{kind}_{mut_part}"
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)


def validation_tier(protein: str) -> str:
    if protein == "XRCC1":
        return "tier1_xrcc1_anchor_test"
    if protein in {"SNCA", "XCL1"}:
        return "tier2_comparative_switch_context"
    return "tier3_secondary_controls"


def parse_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def select_anchor_pairs(anchor_rows: list[dict[str, str]], max_pairs: int) -> dict[str, list[dict[str, str]]]:
    by_protein: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in anchor_rows:
        if not row.get("sequence_i") or not row.get("sequence_j"):
            continue
        by_protein[row.get("protein_id", "")].append(row)

    selected: dict[str, list[dict[str, str]]] = {}
    preferred = {
        "XRCC1": [("36", "64"), ("34", "64"), ("40", "68"), ("49", "64"), ("34", "63")],
    }
    for protein, rows in by_protein.items():
        rows = sorted(rows, key=lambda r: parse_float(r.get("transition_anchor_score", "")), reverse=True)
        keep: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for pair in preferred.get(protein, []):
            for row in rows:
                key = tuple(sorted((row["sequence_i"], row["sequence_j"])))
                if key == tuple(sorted(pair)) and key not in seen:
                    keep.append(row)
                    seen.add(key)
                    break
        for row in rows:
            key = tuple(sorted((row["sequence_i"], row["sequence_j"])))
            if key in seen:
                continue
            keep.append(row)
            seen.add(key)
            if len(keep) >= max_pairs:
                break
        selected[protein] = keep[:max_pairs]
    return selected


def copy_structure_refs(meta: dict[str, str], ref_root: Path, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for pdb_key, chain_key in (("reference_pdb1", "reference_chain1"), ("reference_pdb2", "reference_chain2")):
        pdb = meta.get(pdb_key, "").lower()
        chain = meta.get(chain_key, "")
        if not pdb or not chain:
            continue
        src = ref_root / f"{pdb}_{chain}.pdb"
        if not src.exists():
            continue
        dst = out_dir / src.name
        shutil.copy2(src, dst)
        copied.append(str(dst).replace("\\", "/"))
    return copied


def add_variant(
    rows: list[dict[str, object]],
    fasta_dir: Path,
    protein: str,
    meta: dict[str, str],
    kind: str,
    mutations: list[tuple[int, str, str]],
    source_anchor: dict[str, str] | None,
    control_for: str = "",
    seen_variants: set[str] | None = None,
) -> str | None:
    seq = meta["sequence"]
    mutant_seq = mutate_sequence(seq, [(pos, mut) for pos, _, mut in mutations])
    vid = variant_id(protein, kind, mutations)
    if seen_variants is not None:
        if vid in seen_variants:
            return None
        seen_variants.add(vid)
    fasta_path = fasta_dir / f"{vid}.fasta"
    mutation_notation = ";".join(f"{wt}{pos}{mut}" for pos, wt, mut in mutations) if mutations else "WT"
    header_bits = [
        vid,
        protein,
        meta.get("uniprot_id", ""),
        kind,
        mutation_notation,
    ]
    fasta_path.write_text(f">{'|'.join(header_bits)}\n{fasta_wrap(mutant_seq)}\n", encoding="utf-8")
    anchor = source_anchor or {}
    rows.append(
        {
            "variant_id": vid,
            "protein_id": protein,
            "candidate_id": meta.get("candidate_id", ""),
            "uniprot_id": meta.get("uniprot_id", ""),
            "validation_tier": validation_tier(protein),
            "mutation_class": kind,
            "mutation_notation": mutation_notation,
            "residue_position": ";".join(str(pos) for pos, _, _ in mutations),
            "wild_type_residue": ";".join(wt for _, wt, _ in mutations),
            "mutant_residue": ";".join(mut for _, _, mut in mutations),
            "partner_residue": anchor.get("sequence_j", "") if anchor else "",
            "source_anchor_pair": f"{anchor.get('sequence_i', '')}-{anchor.get('sequence_j', '')}" if anchor else "",
            "anchor_score": anchor.get("transition_anchor_score", ""),
            "anchor_class": anchor.get("anchor_class", ""),
            "ace_support": anchor.get("ace_match_mode", ""),
            "gremlin_support": anchor.get("gremlin_zscore", ""),
            "distance_class": anchor.get("distance_class", ""),
            "distance_change": anchor.get("abs_distance_change", ""),
            "transition_anchor_rank": anchor.get("transition_anchor_rank", ""),
            "control_for_variant": control_for,
            "sequence_length": len(seq),
            "mutant_sequence": mutant_seq,
            "fasta_path": str(fasta_path).replace("\\", "/"),
        }
    )
    return vid


def make_reports(out_dir: Path, selected: dict[str, list[dict[str, str]]], variants: list[dict[str, object]]) -> None:
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    variants_by_protein: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in variants:
        variants_by_protein[str(row["protein_id"])].append(row)

    for protein in ["XRCC1", "SNCA", "XCL1", "BAX", "SNAP25"]:
        anchors = selected.get(protein, [])
        lines = [
            f"# {protein} Anchor Mutagenesis Report",
            "",
            "## Status",
            "",
            "Prediction status: `pending_prediction`.",
            "",
            "This report is generated before ColabFold/CF-random-style prediction. It records the planned perturbations and the evidence that motivated them.",
            "",
            "## Selected anchor pairs",
            "",
            "| Pair | Score | Class | GREMLIN | ACE | Distance class | Distance change |",
            "|---|---:|---|---:|---|---|---:|",
        ]
        for anchor in anchors:
            lines.append(
                f"| {anchor.get('sequence_i','')}<->{anchor.get('sequence_j','')} | "
                f"{anchor.get('transition_anchor_score','')} | {anchor.get('anchor_class','')} | "
                f"{anchor.get('gremlin_zscore','')} | {anchor.get('ace_match_mode','')} | "
                f"{anchor.get('distance_class','')} | {anchor.get('abs_distance_change','')} |"
            )
        lines.extend(["", "## Planned variants", "", "| Variant | Class | Mutation | Control for |", "|---|---|---|---|"])
        for row in variants_by_protein.get(protein, []):
            lines.append(
                f"| {row['variant_id']} | {row['mutation_class']} | "
                f"{row['mutation_notation']} | "
                f"{row['control_for_variant']} |"
            )
        lines.extend(
            [
                "",
                "## Interpretation rule",
                "",
                "A causal transition-anchor hit should shift ensemble occupancy, fold-switch-region geometry, or alternative-state access more than matched nearby controls. A mutation that simply destroys all confidence should be treated as destabilization, not as a clean anchor hit.",
                "",
            ]
        )
        (reports / f"{protein.lower()}_anchor_mutagenesis_report.md").write_text("\n".join(lines), encoding="utf-8")


def build(args: argparse.Namespace) -> None:
    atlas = Path(args.atlas_dir)
    out = Path(args.out_dir)
    fasta_dir = out / "anchor_mutagenesis_fasta"
    ref_out = out / "anchor_mutagenesis_structure_refs"
    cmd_dir = out / "commands"
    for generated_dir in (fasta_dir, ref_out, cmd_dir, out / "reports"):
        if generated_dir.exists():
            shutil.rmtree(generated_dir)
    fasta_dir.mkdir(parents=True, exist_ok=True)
    ref_out.mkdir(parents=True, exist_ok=True)
    cmd_dir.mkdir(parents=True, exist_ok=True)

    manifest = {r["candidate_id"]: r for r in read_csv(atlas / "transition_anchor_candidate_manifest.csv")}
    links = read_csv(atlas / "transition_anchor_generator_links.csv")
    distance = {
        (r["candidate_id"], r["sequence_i"], r["sequence_j"]): r
        for r in read_csv(atlas / "inverted_coupling_distance_atlas.csv")
    }
    intersection = {
        (r["candidate_id"], r["sequence_i"], r["sequence_j"]): r
        for r in read_csv(atlas / "ace_gremlin_intersection.csv")
        if r.get("source_class") != "ACE-only"
    }

    anchors: list[dict[str, str]] = []
    for row in links:
        key = (row["candidate_id"], row["sequence_i"], row["sequence_j"])
        merged = dict(row)
        merged.update(distance.get(key, {}))
        merged.update(intersection.get(key, {}))
        anchors.append(merged)

    selected = select_anchor_pairs(anchors, args.max_anchor_pairs_per_protein)
    candidate_rows: list[dict[str, object]] = []
    input_rows: list[dict[str, object]] = []
    grammar_rows: list[dict[str, object]] = []
    seen_variants: set[str] = set()

    for cid, meta in manifest.items():
        protein = meta["protein_id"]
        if protein not in {"XRCC1", "SNCA", "XCL1", "BAX", "SNAP25"}:
            continue
        refs = copy_structure_refs(meta, atlas / "reference_pdbs", ref_out / protein)
        add_variant(candidate_rows, fasta_dir, protein, meta, "wild_type", [], None, seen_variants=seen_variants)

        protein_anchors = selected.get(protein, [])
        anchor_positions = {
            int(pos)
            for anchor in protein_anchors
            for pos in (anchor.get("sequence_i", ""), anchor.get("sequence_j", ""))
            if str(pos).isdigit()
        }
        seq = meta["sequence"]

        for rank, anchor in enumerate(protein_anchors, start=1):
            anchor["transition_anchor_rank"] = str(rank)
            positions = [int(anchor["sequence_i"]), int(anchor["sequence_j"])]
            single_variant_ids: list[str] = []
            for pos in positions:
                wt = seq[pos - 1]
                cons = choose_mutation(wt, "conservative")
                before = len(candidate_rows)
                vid = add_variant(
                    candidate_rows,
                    fasta_dir,
                    protein,
                    meta,
                    "anchor_single_conservative",
                    [(pos, wt, cons)],
                    anchor,
                    seen_variants=seen_variants,
                )
                if vid:
                    single_variant_ids.append(str(vid))
                strong = choose_mutation(wt, "strong")
                if strong != cons and rank <= args.strong_mutation_top_pairs:
                    add_variant(
                        candidate_rows,
                        fasta_dir,
                        protein,
                        meta,
                        "anchor_single_strong",
                        [(pos, wt, strong)],
                        anchor,
                        seen_variants=seen_variants,
                    )

            pair_muts = [(pos, seq[pos - 1], choose_mutation(seq[pos - 1], "conservative")) for pos in positions]
            add_variant(
                candidate_rows,
                fasta_dir,
                protein,
                meta,
                "anchor_pair_conservative",
                pair_muts,
                anchor,
                seen_variants=seen_variants,
            )

            nearby_pool = []
            for pos in positions:
                for delta in (-3, -2, 2, 3):
                    c = pos + delta
                    if 1 <= c <= len(seq) and c not in anchor_positions:
                        nearby_pool.append(c)
            nearby = stable_pick(sorted(set(nearby_pool)), f"{protein}:{positions}:{rank}:nearby")
            if nearby is not None:
                wt = seq[nearby - 1]
                add_variant(
                    candidate_rows,
                    fasta_dir,
                    protein,
                    meta,
                    "nearby_control_conservative",
                    [(nearby, wt, choose_mutation(wt, "conservative"))],
                    anchor,
                    control_for=single_variant_ids[0] if single_variant_ids else "",
                    seen_variants=seen_variants,
                )

        non_anchor = [i for i in range(1, len(seq) + 1) if i not in anchor_positions]
        for idx in range(args.random_controls_per_protein):
            pos = stable_pick(non_anchor, f"{protein}:control:{idx}")
            if pos is None:
                continue
            wt = seq[pos - 1]
            add_variant(
                candidate_rows,
                fasta_dir,
                protein,
                meta,
                "deterministic_nonanchor_control",
                [(pos, wt, choose_mutation(wt, "conservative"))],
                None,
                seen_variants=seen_variants,
            )

        for row in [r for r in candidate_rows if r["protein_id"] == protein]:
            input_rows.append(
                {
                    "variant_id": row["variant_id"],
                    "protein_id": protein,
                    "candidate_id": cid,
                    "uniprot_id": meta.get("uniprot_id", ""),
                    "validation_tier": row.get("validation_tier", ""),
                    "fasta_path": row["fasta_path"],
                    "reference_pdbs": ";".join(refs),
                    "prediction_engine": "colabfold_single_sequence_first;cf_random_optional_followup",
                    "prediction_status": "pending_prediction",
                    "output_dir": str(out / "predictions" / str(row["variant_id"])).replace("\\", "/"),
                }
            )
            grammar_rows.append(
                {
                    "variant_id": row["variant_id"],
                    "protein_id": protein,
                    "candidate_id": cid,
                    "validation_tier": row.get("validation_tier", ""),
                    "mutation_class": row["mutation_class"],
                    "source_anchor_pair": row["source_anchor_pair"],
                    "anchor_score": row["anchor_score"],
                    "precursor_family": meta.get("precursor_family", ""),
                    "generator_family": meta.get("generator_family", ""),
                    "transition_family_pair": meta.get("transition_family_pair", ""),
                    "grammar_family_count_reference": 22,
                    "grammar_subfamily_count_reference": 98,
                    "family_subfamily_combo_reference": 2156,
                    "grammar_mapping_status": "family_level_proxy_until_subfamily_anchor_assignments_exist",
                }
            )

    candidate_rows.sort(key=lambda r: (str(r["protein_id"]), str(r["mutation_class"]), str(r["variant_id"])))
    write_csv(out / "anchor_mutagenesis_candidates.csv", candidate_rows)
    write_csv(out / "anchor_mutagenesis_inputs.csv", input_rows)
    write_csv(out / "anchor_mutagenesis_grammar_mapping.csv", grammar_rows)

    result_rows = []
    shift_rows = []
    praba_rows = []
    for row in input_rows:
        base = {
            "variant_id": row["variant_id"],
            "protein_id": row["protein_id"],
            "candidate_id": row["candidate_id"],
            "prediction_status": "pending_prediction",
        }
        result_rows.append(
            {
                **base,
                "dominant_prediction": "",
                "alternative_prediction": "",
                "mean_plddt": "",
                "ptm": "",
                "ensemble_diversity": "",
                "fold_switch_like_state_change": "",
                "conformational_ambiguity_change": "",
            }
        )
        shift_rows.append(
            {
                **base,
                "top_state_change": "",
                "occupancy_shift": "",
                "fold_switch_region_tm_change": "",
                "contact_map_perturbation": "",
                "predicted_state_count_change": "",
                "mutation_sensitivity_score": "",
            }
        )
        for k in (2, 5, 10):
            praba_rows.append(
                {
                    **base,
                    "praba_k": k,
                    "weighted_ensemble_compatibility": "",
                    "best_state_score": "",
                    "worst_state_score": "",
                    "state_score_variance": "",
                }
            )
    write_csv(out / "anchor_mutagenesis_results.csv", result_rows)
    write_csv(out / "anchor_mutagenesis_shift_scores.csv", shift_rows)
    write_csv(out / "anchor_mutagenesis_praba_scores.csv", praba_rows)

    control_rows = []
    for row in candidate_rows:
        if "control" in str(row["mutation_class"]):
            control_rows.append(
                {
                    "control_variant_id": row["variant_id"],
                    "protein_id": row["protein_id"],
                    "control_class": row["mutation_class"],
                    "control_for_variant": row["control_for_variant"],
                    "comparison_status": "pending_prediction",
                    "anchor_shift_score": "",
                    "control_shift_score": "",
                    "anchor_minus_control_shift": "",
                }
            )
    write_csv(out / "anchor_mutagenesis_control_comparison.csv", control_rows)

    make_reports(out, selected, candidate_rows)

    combined_fasta = out / "anchor_mutagenesis_all_variants.fasta"
    with combined_fasta.open("w", encoding="utf-8") as handle:
        for row in candidate_rows:
            handle.write(f">{row['variant_id']}|{row['protein_id']}|{row['mutation_class']}\n")
            handle.write(fasta_wrap(str(row["mutant_sequence"])) + "\n")

    for tier in sorted({str(r["validation_tier"]) for r in candidate_rows}):
        tier_fasta = out / f"anchor_mutagenesis_{tier}.fasta"
        with tier_fasta.open("w", encoding="utf-8") as handle:
            for row in candidate_rows:
                if row["validation_tier"] != tier:
                    continue
                handle.write(f">{row['variant_id']}|{row['protein_id']}|{row['mutation_class']}\n")
                handle.write(fasta_wrap(str(row["mutant_sequence"])) + "\n")

    run_script = cmd_dir / "run_anchor_mutagenesis_colabfold.sh"
    run_script.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail

PEG_ROOT="${{PEG_ROOT:-/mnt/d/jeshuwin_plm}}"
INPUT_FASTA="${{INPUT_FASTA:-$PEG_ROOT/{combined_fasta.as_posix()}}}"
OUT_DIR="${{OUT_DIR:-$PEG_ROOT/{(out / 'colabfold_predictions').as_posix()}}}"

mkdir -p "$OUT_DIR"

export XLA_PYTHON_CLIENT_PREALLOCATE="${{XLA_PYTHON_CLIENT_PREALLOCATE:-false}}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${{XLA_PYTHON_CLIENT_MEM_FRACTION:-0.80}}"
export TF_FORCE_GPU_ALLOW_GROWTH="${{TF_FORCE_GPU_ALLOW_GROWTH:-true}}"

colabfold_batch \\
  --msa-mode single_sequence \\
  --model-type alphafold2_ptm \\
  --num-models "${{NUM_MODELS:-5}}" \\
  --num-recycle "${{NUM_RECYCLE:-1}}" \\
  --num-seeds "${{NUM_SEEDS:-3}}" \\
  "$INPUT_FASTA" "$OUT_DIR"
""",
        encoding="utf-8",
    )

    metadata = {
        "variant_count": len(candidate_rows),
        "input_count": len(input_rows),
        "protein_count": len({r["protein_id"] for r in candidate_rows}),
        "out_dir": str(out),
        "colabfold_script": str(run_script),
        "combined_fasta": str(combined_fasta),
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare in silico anchor mutagenesis scan inputs.")
    parser.add_argument("--atlas-dir", default="data/peg_transition_anchor_atlas")
    parser.add_argument("--out-dir", default="data/peg_anchor_mutagenesis")
    parser.add_argument("--max-anchor-pairs-per-protein", type=int, default=5)
    parser.add_argument("--strong-mutation-top-pairs", type=int, default=2)
    parser.add_argument("--random-controls-per-protein", type=int, default=2)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
