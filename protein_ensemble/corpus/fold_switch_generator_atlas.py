from __future__ import annotations

import argparse
import csv
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.data_expansion import read_csv, row_float, stable_hash, write_csv


DEFAULT_OUT_DIR = Path("data/psibelius_fold_switch_generator_atlas")
DEFAULT_PAIR_METRICS = Path("Fold_switching_pairs_str_com.xlsx")
DEFAULT_RANGE_FILE = Path("range_fs_pairs_all.txt")
DEFAULT_GEOMETRY_SHARDS = Path("data/psibelius_geometry_shards/geometry_shards.csv")
DEFAULT_GENERATOR_TAXONOMY = Path("data/psibelius_generator_compression/generator_taxonomy.csv")
DEFAULT_GENERATOR_PROTOTYPES = Path("data/psibelius_generator_compression/generator_prototypes.csv")
DEFAULT_BASIN_SPACE = Path("data/psibelius_basin_space/basin_space_manifest.csv")
DEFAULT_TORSION_DIR = Path("data/fold_switchers/tables/torsions")
DEFAULT_CONTEXT_FEATURES = Path("data/fold_switcher_context/residue_context_features.csv")
DEFAULT_STATE_CONTEXT_COMPARISONS = Path("data/fold_switcher_context/state_context_comparisons.csv")
DEFAULT_TRANSITION_RECOVERY_CANDIDATES = Path("data/peg_same_sequence_transition_recovery/transition_recovery_candidates.csv")

RANGE_RE = re.compile(r"^\s*(-?\d+)\s*-\s*(-?\d+)\s*$")


def boolish(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def row_int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def norm_pdb_chain(value: str) -> tuple[str, str, str]:
    token = str(value or "").strip().replace("-", "_")
    if "_" in token:
        pdb, chain = token.split("_", 1)
    else:
        pdb, chain = token[:4], token[4:]
    pdb = pdb.upper()
    chain = chain.upper()
    return pdb, chain, f"{pdb}{chain}"


def compact_chain(value: str) -> str:
    return norm_pdb_chain(value)[2]


def parse_range(value: str) -> tuple[int, int]:
    match = RANGE_RE.match(str(value or ""))
    if not match:
        return 0, 0
    start, end = int(match.group(1)), int(match.group(2))
    if end < start:
        start, end = end, start
    return start, end


def range_len(start: int, end: int) -> int:
    if not start or not end:
        return 0
    return max(0, end - start + 1)


def overlap_len(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    if not all((a_start, a_end, b_start, b_end)):
        return 0
    return max(0, min(a_end, b_end) - max(a_start, b_start) + 1)


def read_xlsx_rows(path: Path) -> list[dict[str, object]]:
    try:
        import openpyxl  # type: ignore

        workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
        sheet = workbook[workbook.sheetnames[0]]
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            return []
        headers = [str(value or "").strip() for value in rows[0]]
        return [
            {header: value for header, value in zip(headers, row)}
            for row in rows[1:]
            if any(value not in {None, ""} for value in row)
        ]
    except Exception:
        return read_xlsx_rows_stdlib(path)


def read_xlsx_rows_stdlib(path: Path) -> list[dict[str, object]]:
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for item in root.findall("a:si", ns):
                shared.append("".join(text.text or "" for text in item.findall(".//a:t", ns)))
        sheet_name = "xl/worksheets/sheet1.xml"
        root = ET.fromstring(archive.read(sheet_name))
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    table: list[list[object]] = []
    for row in root.findall(".//a:row", ns):
        values: list[object] = []
        last_col = 0
        for cell in row.findall("a:c", ns):
            ref = cell.attrib.get("r", "")
            col_text = "".join(ch for ch in ref if ch.isalpha())
            col = 0
            for ch in col_text:
                col = col * 26 + ord(ch.upper()) - ord("A") + 1
            while last_col + 1 < col:
                values.append("")
                last_col += 1
            cell_type = cell.attrib.get("t", "")
            value_node = cell.find("a:v", ns)
            value = value_node.text if value_node is not None else ""
            if cell_type == "s" and value != "":
                parsed: object = shared[int(value)]
            else:
                try:
                    parsed = float(value) if value not in {"", None} else ""
                except ValueError:
                    parsed = value or ""
            values.append(parsed)
            last_col = col
        table.append(values)
    if not table:
        return []
    headers = [str(value or "").strip() for value in table[0]]
    return [
        {header: value for header, value in zip(headers, row)}
        for row in table[1:]
        if any(value not in {None, ""} for value in row)
    ]


def read_pair_metrics(path: Path) -> list[dict[str, object]]:
    if path.suffix.lower() == ".xlsx":
        rows = read_xlsx_rows(path)
    else:
        rows = read_csv(path)
    output: list[dict[str, object]] = []
    for row in rows:
        fold_a = str(row.get("Fold1") or row.get("fold1") or row.get("pdb_a") or "").strip()
        fold_b = str(row.get("Fold2") or row.get("fold2") or row.get("pdb_b") or "").strip()
        if not fold_a or not fold_b:
            continue
        output.append(
            {
                "fold_a": fold_a,
                "fold_b": fold_b,
                "whole_tm_score": row_float(row.get("wTM-score") or row.get("whole_tm_score")),
                "whole_rmsd": row_float(row.get("wRMSD") or row.get("whole_rmsd")),
                "fold_switch_tm_score": row_float(row.get("fsTM-score") or row.get("fold_switch_tm_score")),
                "fold_switch_rmsd": row_float(row.get("fsRMSD") or row.get("fold_switch_rmsd")),
                "sequence_identity": row_float(row.get("SeqID") or row.get("sequence_identity")),
            }
        )
    return output


def pair_keys(a: str, b: str) -> tuple[str, str]:
    return (compact_chain(a), compact_chain(b))


def read_range_rows(path: Path) -> dict[tuple[str, str], dict[str, object]]:
    rows: dict[tuple[str, str], dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        fold_a, fold_b, pred_a, pred_b, fs_a, fs_b = parts[:6]
        pred_a_start, pred_a_end = parse_range(pred_a)
        pred_b_start, pred_b_end = parse_range(pred_b)
        fs_a_start, fs_a_end = parse_range(fs_a)
        fs_b_start, fs_b_end = parse_range(fs_b)
        row = {
            "fold_a": fold_a,
            "fold_b": fold_b,
            "predicted_range_a": pred_a,
            "predicted_range_b": pred_b,
            "switching_range_a": fs_a,
            "switching_range_b": fs_b,
            "predicted_start_a": pred_a_start,
            "predicted_end_a": pred_a_end,
            "predicted_start_b": pred_b_start,
            "predicted_end_b": pred_b_end,
            "switching_start_a": fs_a_start,
            "switching_end_a": fs_a_end,
            "switching_start_b": fs_b_start,
            "switching_end_b": fs_b_end,
            "switching_length_a": range_len(fs_a_start, fs_a_end),
            "switching_length_b": range_len(fs_b_start, fs_b_end),
        }
        key = pair_keys(fold_a, fold_b)
        rows[key] = row
        rows[(key[1], key[0])] = {
            **row,
            "fold_a": fold_b,
            "fold_b": fold_a,
            "predicted_range_a": pred_b,
            "predicted_range_b": pred_a,
            "switching_range_a": fs_b,
            "switching_range_b": fs_a,
            "predicted_start_a": pred_b_start,
            "predicted_end_a": pred_b_end,
            "predicted_start_b": pred_a_start,
            "predicted_end_b": pred_a_end,
            "switching_start_a": fs_b_start,
            "switching_end_a": fs_b_end,
            "switching_start_b": fs_a_start,
            "switching_end_b": fs_a_end,
            "switching_length_a": range_len(fs_b_start, fs_b_end),
            "switching_length_b": range_len(fs_a_start, fs_a_end),
        }
    return rows


def build_pair_manifest(metrics_path: Path, range_path: Path) -> list[dict[str, object]]:
    ranges = read_range_rows(range_path)
    rows: list[dict[str, object]] = []
    for index, metric in enumerate(read_pair_metrics(metrics_path), start=1):
        key = pair_keys(str(metric["fold_a"]), str(metric["fold_b"]))
        range_row = ranges.get(key, {})
        pair_id = f"fs_pair_{stable_hash(key[0] + '->' + key[1]) % 10**12:012d}"
        rows.append(
            {
                "pair_id": pair_id,
                "pair_index": index,
                "pdb_a": key[0][:4],
                "chain_a": key[0][4:],
                "pdb_chain_a": key[0],
                "pdb_b": key[1][:4],
                "chain_b": key[1][4:],
                "pdb_chain_b": key[1],
                "sequence_identity": metric["sequence_identity"],
                "whole_tm_score": metric["whole_tm_score"],
                "fold_switch_tm_score": metric["fold_switch_tm_score"],
                "tm_delta_whole_minus_switch": row_float(metric["whole_tm_score"]) - row_float(metric["fold_switch_tm_score"]),
                "whole_rmsd": metric["whole_rmsd"],
                "fold_switch_rmsd": metric["fold_switch_rmsd"],
                "rmsd_delta_switch_minus_whole": row_float(metric["fold_switch_rmsd"]) - row_float(metric["whole_rmsd"]),
                "predicted_range_a": range_row.get("predicted_range_a", ""),
                "predicted_range_b": range_row.get("predicted_range_b", ""),
                "switching_range_a": range_row.get("switching_range_a", ""),
                "switching_range_b": range_row.get("switching_range_b", ""),
                "switching_start_a": range_row.get("switching_start_a", ""),
                "switching_end_a": range_row.get("switching_end_a", ""),
                "switching_start_b": range_row.get("switching_start_b", ""),
                "switching_end_b": range_row.get("switching_end_b", ""),
                "switching_length_a": range_row.get("switching_length_a", ""),
                "switching_length_b": range_row.get("switching_length_b", ""),
                "range_source_status": "matched_range_file" if range_row else "missing_range_file_row",
            }
        )
    return rows


def target_chains(pair_manifest: list[dict[str, object]]) -> set[tuple[str, str]]:
    output: set[tuple[str, str]] = set()
    for row in pair_manifest:
        output.add((str(row["pdb_a"]).upper(), str(row["chain_a"]).upper()))
        output.add((str(row["pdb_b"]).upper(), str(row["chain_b"]).upper()))
    return output


def load_taxonomy(path: Path) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    rows = read_csv(path)
    return {row.get("generator_id", ""): row for row in rows}, rows


def load_prototypes(path: Path) -> dict[str, dict[str, str]]:
    return {row.get("family_id", ""): row for row in read_csv(path)}


def load_shards(path: Path, targets: set[tuple[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    output: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    if not path.exists():
        return output
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (str(row.get("pdb_id", "")).upper(), str(row.get("chain_id", "")).upper())
            if key in targets:
                output[key].append(row)
    return output


def load_basin_rows(path: Path, targets: set[tuple[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    output: dict[tuple[str, str], dict[str, str]] = {}
    if not path.exists():
        return output
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (str(row.get("pdb_id", "")).upper(), str(row.get("chain_id", "")).upper())
            if key in targets and key not in output:
                output[key] = row
    return output


def index_torsion_files(path: Path) -> dict[str, Path]:
    if not path.exists():
        return {}
    return {file.stem.split("_")[-1].upper(): file for file in path.glob("*.csv")}


def rama_region(phi: float, psi: float) -> str:
    if not math.isfinite(phi) or not math.isfinite(psi):
        return "unknown"
    if -100 <= phi <= -30 and -85 <= psi <= 5:
        return "alpha"
    if -180 <= phi <= -65 and 45 <= psi <= 180:
        return "beta"
    if phi > 0:
        return "gly_left_or_positive_phi"
    return "turn_or_other"


def torsion_stats_for(compact: str, start: int, end: int, torsion_files: dict[str, Path]) -> dict[str, object]:
    file_path = torsion_files.get(compact.upper())
    if not file_path or not file_path.exists():
        return {
            "torsion_projection_status": "missing_torsion_table",
            "region_residue_count": range_len(start, end),
            "observed_residue_count": 0,
            "torsion_signature": "ramapath_pending_torsion_record",
            "secondary_class": "secondary_pending",
            "ramapath_shift_score": 0.0,
        }
    rows = read_csv(file_path)
    selected = [
        row
        for row in rows
        if start <= row_int(row.get("residue_number"), default=-10**9) <= end
    ]
    if not selected:
        selected = [
            row
            for row in rows
            if start <= row_int(row.get("residue_index"), default=-10**9) <= end
        ]
    counts = Counter()
    displacements: list[float] = []
    for row in selected:
        phi = row_float(row.get("phi_deg"), default=float("nan"))
        psi = row_float(row.get("psi_deg"), default=float("nan"))
        counts[rama_region(phi, psi)] += 1
    observed = sum(counts.values())
    alpha = counts["alpha"] / max(1, observed)
    beta = counts["beta"] / max(1, observed)
    positive = counts["gly_left_or_positive_phi"] / max(1, observed)
    if alpha >= 0.50:
        secondary = "helix"
    elif beta >= 0.42:
        secondary = "sheet_pair"
    elif positive >= 0.20 or counts["turn_or_other"] / max(1, observed) >= 0.45:
        secondary = "turn"
    else:
        secondary = "secondary_pending"
    signature = ";".join(f"{key}:{counts[key]}" for key in sorted(counts)) or "ramapath_pending_torsion_record"
    return {
        "torsion_projection_status": "region_torsion_table",
        "region_residue_count": range_len(start, end),
        "observed_residue_count": observed,
        "torsion_signature": signature,
        "secondary_class": secondary,
        "alpha_fraction": alpha,
        "beta_fraction": beta,
        "positive_phi_fraction": positive,
        "ramapath_shift_score": float(np.mean(displacements)) if displacements else 0.0,
    }


def load_context_stats(path: Path, targets: dict[str, tuple[int, int]]) -> dict[str, dict[str, object]]:
    stats: dict[str, dict[str, object]] = defaultdict(lambda: {"rows": 0, "interface": [], "ligand": [], "ion": [], "water": [], "hetero": [], "ligand_types": Counter(), "ion_types": Counter()})
    if not path.exists() or not targets:
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            compact = str(row.get("pdb_chain", "")).upper()
            if compact not in targets:
                continue
            start, end = targets[compact]
            residue_number = row_int(row.get("residue_number"), default=-10**9)
            residue_index = row_int(row.get("residue_index"), default=-10**9)
            if not (start <= residue_number <= end or start <= residue_index <= end):
                continue
            target = stats[compact]
            target["rows"] = row_int(target["rows"]) + 1
            target["interface"].append(row_float(row.get("interface_contact_count")))
            target["ligand"].append(row_float(row.get("nearby_ligand_atom_count_6A")))
            target["ion"].append(row_float(row.get("nearby_ion_count_6A")))
            target["water"].append(row_float(row.get("nearby_water_atom_count_6A")))
            target["hetero"].append(row_float(row.get("nearby_heteroatom_count_6A")))
            for token in str(row.get("nearby_ligand_types_6A", "")).split(";"):
                if token:
                    target["ligand_types"][token] += 1
            for token in str(row.get("nearby_ion_types_6A", "")).split(";"):
                if token:
                    target["ion_types"][token] += 1
    output: dict[str, dict[str, object]] = {}
    for compact, values in stats.items():
        output[compact] = {
            "context_rows": values["rows"],
            "mean_interface_contacts": float(np.mean(values["interface"])) if values["interface"] else 0.0,
            "mean_ligand_atoms_6A": float(np.mean(values["ligand"])) if values["ligand"] else 0.0,
            "mean_ion_count_6A": float(np.mean(values["ion"])) if values["ion"] else 0.0,
            "mean_water_atoms_6A": float(np.mean(values["water"])) if values["water"] else 0.0,
            "mean_hetero_atoms_6A": float(np.mean(values["hetero"])) if values["hetero"] else 0.0,
            "ligand_types": ";".join(token for token, _ in values["ligand_types"].most_common(5)),
            "ion_types": ";".join(token for token, _ in values["ion_types"].most_common(5)),
        }
    return output


def choose_context_class(context: dict[str, object], fallback: str = "") -> tuple[str, str]:
    ligand = row_float(context.get("mean_ligand_atoms_6A")) > 0 or bool(context.get("ligand_types"))
    metal = row_float(context.get("mean_ion_count_6A")) > 0 or bool(context.get("ion_types"))
    interface = row_float(context.get("mean_interface_contacts")) >= 3
    text = " ".join(str(value).lower() for value in (fallback, context.get("ligand_types", ""), context.get("ion_types", "")))
    if metal or "zn" in text or "mg" in text or "ca" in text:
        return "metal_supported", "metal_coordination"
    if ligand:
        return "ligand_supported", "ligand_binding"
    if interface:
        return "interface_supported", "interface_change"
    return "context_unspecified", "baseline_geometry_support"


def taxonomy_score(row: dict[str, str], secondary: str, context_class: str) -> tuple[int, int, int]:
    family_name = str(row.get("family_name", "")).lower()
    secondary_class = str(row.get("secondary_class", "")).lower()
    context = str(row.get("context_class", "")).lower()
    generator_type = str(row.get("generator_type", "")).lower()
    secondary_score = int(secondary.lower() in secondary_class or secondary.lower() in family_name)
    context_score = int(context_class.lower() in context or context_class.lower() in family_name)
    if secondary == "sheet_pair" and ("beta" in family_name or "sheet" in family_name or "beta" in generator_type):
        secondary_score += 1
    if secondary == "turn" and ("turn" in family_name or "closure" in generator_type):
        secondary_score += 1
    if secondary == "helix" and ("helix" in family_name or "hbond" in generator_type):
        secondary_score += 1
    member_count = row_int(row.get("member_count"))
    return context_score, secondary_score, member_count


def choose_taxonomy(
    taxonomy_rows: list[dict[str, str]],
    prototypes_by_family: dict[str, dict[str, str]],
    secondary: str,
    context_class: str,
) -> dict[str, str]:
    if not taxonomy_rows:
        return {}
    best = max(taxonomy_rows, key=lambda row: taxonomy_score(row, secondary, context_class))
    proto = prototypes_by_family.get(best.get("family_id", ""), {})
    return {
        **best,
        "prototype_generator": proto.get("prototype_generator", best.get("generator_id", "")),
        "prototype_shard": proto.get("prototype_shard", best.get("representative_shard", "")),
        "context_feature": proto.get("context_feature", ""),
    }


def make_projection(
    *,
    pair_id: str,
    side: str,
    pdb_chain: str,
    start: int,
    end: int,
    pair_row: dict[str, object],
    shards_by_chain: dict[tuple[str, str], list[dict[str, str]]],
    basin_by_chain: dict[tuple[str, str], dict[str, str]],
    taxonomy_by_generator: dict[str, dict[str, str]],
    taxonomy_rows: list[dict[str, str]],
    prototypes_by_family: dict[str, dict[str, str]],
    torsion_files: dict[str, Path],
    context_stats: dict[str, dict[str, object]],
) -> dict[str, object]:
    pdb, chain, compact = norm_pdb_chain(pdb_chain)
    key = (pdb, chain)
    shards = shards_by_chain.get(key, [])
    region_length = range_len(start, end)
    best_shard: dict[str, str] | None = None
    best_overlap = 0
    for shard in shards:
        shard_start = row_int(shard.get("residue_start"))
        shard_end = row_int(shard.get("residue_end"))
        overlap = overlap_len(start, end, shard_start, shard_end)
        if overlap > best_overlap:
            best_overlap = overlap
            best_shard = shard
    projection_status = "range_overlap_shard" if best_shard else ""
    if best_shard is None and shards:
        best_shard = shards[0]
        best_overlap = region_length
        projection_status = "chain_metadata_projection"
    context = context_stats.get(compact, {})
    torsion = torsion_stats_for(compact, start, end, torsion_files)
    context_class, context_feature = choose_context_class(context, str(best_shard.get("context_signature", "") if best_shard else ""))
    if best_shard and best_shard.get("generator_id") in taxonomy_by_generator:
        tax = taxonomy_by_generator[best_shard["generator_id"]]
        proto = prototypes_by_family.get(tax.get("family_id", ""), {})
    else:
        tax = choose_taxonomy(taxonomy_rows, prototypes_by_family, str(torsion.get("secondary_class", "secondary_pending")), context_class)
        proto = prototypes_by_family.get(tax.get("family_id", ""), {})
    if best_shard is None:
        projection_status = "range_only_projection"
    shard_id = best_shard.get("shard_id", "") if best_shard else f"fsproj_{stable_hash(pair_id + side + compact + str(start) + str(end)) % 10**12:012d}"
    generator_id = best_shard.get("generator_id", "") if best_shard else tax.get("prototype_generator", tax.get("generator_id", ""))
    basin = basin_by_chain.get(key, {})
    basin_id = best_shard.get("basin_id", "") if best_shard else basin.get("basin_id", "")
    if not basin_id:
        basin_id = f"basin_fs_{stable_hash(str(tax.get('family_id', '')) + str(torsion.get('secondary_class')) + context_class) % 10**10:010d}"
    overlap_fraction = best_overlap / max(1, region_length)
    return {
        "pair_id": pair_id,
        "side": side,
        "pdb_chain": compact,
        "pdb_id": pdb,
        "chain_id": chain,
        "switching_start": start,
        "switching_end": end,
        "switching_length": region_length,
        "shard_id": shard_id,
        "source_shard_id": best_shard.get("shard_id", "") if best_shard else "",
        "projection_status": projection_status,
        "projection_basis": projection_status,
        "residue_start": best_shard.get("residue_start", start) if best_shard else start,
        "residue_end": best_shard.get("residue_end", end) if best_shard else end,
        "switching_overlap": best_overlap,
        "switching_overlap_fraction": overlap_fraction,
        "shard_context": best_shard.get("context_signature", "") if best_shard else context_class,
        "generator_id": generator_id,
        "generator_type": tax.get("generator_type", best_shard.get("generator_type", "") if best_shard else ""),
        "generator_family": tax.get("family_id", ""),
        "generator_family_name": tax.get("family_name", ""),
        "generator_subfamily": tax.get("subfamily_id", ""),
        "generator_subfamily_name": tax.get("subfamily_name", ""),
        "prototype_shard": proto.get("prototype_shard", tax.get("representative_shard", "")),
        "context_class": tax.get("context_class", context_class),
        "context_feature": proto.get("context_feature", context_feature) or context_feature,
        "torsion_signature": best_shard.get("torsion_signature", torsion.get("torsion_signature", "")) if best_shard else torsion.get("torsion_signature", ""),
        "secondary_structure_signature": best_shard.get("secondary_structure_signature", torsion.get("secondary_class", "")) if best_shard else torsion.get("secondary_class", ""),
        "basin_id": basin_id,
        "basin_key": basin.get("basin_key", ""),
        "context_rows": context.get("context_rows", 0),
        "mean_interface_contacts": context.get("mean_interface_contacts", 0.0),
        "mean_ligand_atoms_6A": context.get("mean_ligand_atoms_6A", 0.0),
        "mean_ion_count_6A": context.get("mean_ion_count_6A", 0.0),
        "mean_water_atoms_6A": context.get("mean_water_atoms_6A", 0.0),
        "ligand_types": context.get("ligand_types", ""),
        "ion_types": context.get("ion_types", ""),
        "torsion_projection_status": torsion.get("torsion_projection_status", ""),
        "observed_residue_count": torsion.get("observed_residue_count", 0),
    }


def build_projections(
    pair_manifest: list[dict[str, object]],
    shards_by_chain: dict[tuple[str, str], list[dict[str, str]]],
    basin_by_chain: dict[tuple[str, str], dict[str, str]],
    taxonomy_by_generator: dict[str, dict[str, str]],
    taxonomy_rows: list[dict[str, str]],
    prototypes_by_family: dict[str, dict[str, str]],
    torsion_files: dict[str, Path],
    context_stats: dict[str, dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    shard_rows: list[dict[str, object]] = []
    generator_rows: list[dict[str, object]] = []
    transition_rows: list[dict[str, object]] = []
    for pair in pair_manifest:
        proj_a = make_projection(
            pair_id=str(pair["pair_id"]),
            side="A",
            pdb_chain=str(pair["pdb_chain_a"]),
            start=row_int(pair.get("switching_start_a")),
            end=row_int(pair.get("switching_end_a")),
            pair_row=pair,
            shards_by_chain=shards_by_chain,
            basin_by_chain=basin_by_chain,
            taxonomy_by_generator=taxonomy_by_generator,
            taxonomy_rows=taxonomy_rows,
            prototypes_by_family=prototypes_by_family,
            torsion_files=torsion_files,
            context_stats=context_stats,
        )
        proj_b = make_projection(
            pair_id=str(pair["pair_id"]),
            side="B",
            pdb_chain=str(pair["pdb_chain_b"]),
            start=row_int(pair.get("switching_start_b")),
            end=row_int(pair.get("switching_end_b")),
            pair_row=pair,
            shards_by_chain=shards_by_chain,
            basin_by_chain=basin_by_chain,
            taxonomy_by_generator=taxonomy_by_generator,
            taxonomy_rows=taxonomy_rows,
            prototypes_by_family=prototypes_by_family,
            torsion_files=torsion_files,
            context_stats=context_stats,
        )
        for projection in (proj_a, proj_b):
            shard_rows.append(
                {
                    "pair_id": projection["pair_id"],
                    "side": projection["side"],
                    "pdb_chain": projection["pdb_chain"],
                    "shard_id": projection["shard_id"],
                    "source_shard_id": projection["source_shard_id"],
                    "residue_range": f"{projection['residue_start']}-{projection['residue_end']}",
                    "switching_range": f"{projection['switching_start']}-{projection['switching_end']}",
                    "switching_overlap": projection["switching_overlap"],
                    "switching_overlap_fraction": projection["switching_overlap_fraction"],
                    "shard_context": projection["shard_context"],
                    "projection_status": projection["projection_status"],
                    "projection_basis": projection["projection_basis"],
                    "torsion_projection_status": projection["torsion_projection_status"],
                }
            )
            generator_rows.append(
                {
                    "pair_id": projection["pair_id"],
                    "side": projection["side"],
                    "pdb_chain": projection["pdb_chain"],
                    "generator_family": projection["generator_family"],
                    "generator_family_name": projection["generator_family_name"],
                    "generator_subfamily": projection["generator_subfamily"],
                    "generator_subfamily_name": projection["generator_subfamily_name"],
                    "generator_id": projection["generator_id"],
                    "shard_id": projection["shard_id"],
                    "switching_overlap": projection["switching_overlap"],
                    "switching_overlap_fraction": projection["switching_overlap_fraction"],
                    "secondary_structure_signature": projection["secondary_structure_signature"],
                    "torsion_signature": projection["torsion_signature"],
                    "context_class": projection["context_class"],
                    "context_feature": projection["context_feature"],
                    "basin_id": projection["basin_id"],
                    "projection_status": projection["projection_status"],
                }
            )
        context_trigger = context_trigger_for(proj_a, proj_b)
        transition_rows.append(
            {
                "pair_id": pair["pair_id"],
                "pdb_chain_a": pair["pdb_chain_a"],
                "pdb_chain_b": pair["pdb_chain_b"],
                "source_generator": proj_a["generator_family"],
                "target_generator": proj_b["generator_family"],
                "source_subfamily": proj_a["generator_subfamily"],
                "target_subfamily": proj_b["generator_subfamily"],
                "source_shard": proj_a["shard_id"],
                "target_shard": proj_b["shard_id"],
                "sequence_identity": pair["sequence_identity"],
                "region_length": min(row_int(pair.get("switching_length_a")), row_int(pair.get("switching_length_b"))),
                "context": context_trigger,
                "tm_delta": pair["tm_delta_whole_minus_switch"],
                "rmsd_delta": pair["rmsd_delta_switch_minus_whole"],
                "whole_tm_score": pair["whole_tm_score"],
                "fold_switch_tm_score": pair["fold_switch_tm_score"],
                "whole_rmsd": pair["whole_rmsd"],
                "fold_switch_rmsd": pair["fold_switch_rmsd"],
                "source_basin": proj_a["basin_id"],
                "target_basin": proj_b["basin_id"],
                "basin_shift": str(proj_a["basin_id"]) != str(proj_b["basin_id"]),
                "source_projection_status": proj_a["projection_status"],
                "target_projection_status": proj_b["projection_status"],
            }
        )
    return shard_rows, generator_rows, transition_rows


def context_trigger_for(proj_a: dict[str, object], proj_b: dict[str, object]) -> str:
    ligand_delta = abs(row_float(proj_b.get("mean_ligand_atoms_6A")) - row_float(proj_a.get("mean_ligand_atoms_6A")))
    ion_delta = abs(row_float(proj_b.get("mean_ion_count_6A")) - row_float(proj_a.get("mean_ion_count_6A")))
    interface_delta = abs(row_float(proj_b.get("mean_interface_contacts")) - row_float(proj_a.get("mean_interface_contacts")))
    water_delta = abs(row_float(proj_b.get("mean_water_atoms_6A")) - row_float(proj_a.get("mean_water_atoms_6A")))
    if ion_delta > 0.1 or "metal" in str(proj_a.get("context_class", "")) + str(proj_b.get("context_class", "")):
        return "metal_coordination"
    if ligand_delta > 0.1 or "ligand" in str(proj_a.get("context_class", "")) + str(proj_b.get("context_class", "")):
        return "ligand_binding"
    if interface_delta >= 2:
        return "interface_change"
    if water_delta >= 4:
        return "water_network_change"
    if str(proj_a.get("secondary_structure_signature")) != str(proj_b.get("secondary_structure_signature")):
        return "geometry_only_secondary_shift"
    return "geometry_only"


def transition_key(row: dict[str, object]) -> tuple[str, str]:
    return str(row.get("source_generator", "")), str(row.get("target_generator", ""))


def build_frequency_rows(transitions: list[dict[str, object]]) -> list[dict[str, object]]:
    by_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in transitions:
        by_family[str(row.get("source_generator", ""))].append(row)
        by_family[str(row.get("target_generator", ""))].append(row)
    rows: list[dict[str, object]] = []
    for family, items in sorted(by_family.items()):
        partners = Counter(
            str(item.get("target_generator" if item.get("source_generator") == family else "source_generator", ""))
            for item in items
        )
        rows.append(
            {
                "generator_family": family,
                "switch_frequency": len(items),
                "switch_partner_frequency": len(partners),
                "top_switch_partners": ";".join(f"{partner}:{count}" for partner, count in partners.most_common(8)),
                "average_tm_delta": float(np.mean([row_float(item.get("tm_delta")) for item in items])),
                "average_rmsd_delta": float(np.mean([row_float(item.get("rmsd_delta")) for item in items])),
            }
        )
    return rows


def build_network_rows(transitions: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in transitions:
        grouped[transition_key(row)].append(row)
    rows: list[dict[str, object]] = []
    for (source, target), items in sorted(grouped.items()):
        contexts = Counter(str(item.get("context", "")) for item in items)
        basin_shift_rate = float(np.mean([float(boolish(item.get("basin_shift"))) for item in items]))
        rows.append(
            {
                "source_generator_family": source,
                "target_generator_family": target,
                "transition_edge": f"{source}->{target}",
                "frequency": len(items),
                "context": ";".join(f"{context}:{count}" for context, count in contexts.most_common()),
                "occupancy_change": basin_shift_rate,
                "basin_shift_rate": basin_shift_rate,
                "average_tm_delta": float(np.mean([row_float(item.get("tm_delta")) for item in items])),
                "average_rmsd_delta": float(np.mean([row_float(item.get("rmsd_delta")) for item in items])),
                "example_pairs": ";".join(str(item.get("pair_id", "")) for item in items[:10]),
            }
        )
    return rows


def build_basin_linkage(transitions: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {
            "pair_id": row.get("pair_id", ""),
            "generator_transition": f"{row.get('source_generator')}->{row.get('target_generator')}",
            "source_basin": row.get("source_basin", ""),
            "target_basin": row.get("target_basin", ""),
            "basin_shift": row.get("basin_shift", ""),
            "tm_delta": row.get("tm_delta", ""),
            "rmsd_delta": row.get("rmsd_delta", ""),
            "context": row.get("context", ""),
        }
        for row in transitions
    ]


def build_context_linkage(transitions: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in transitions:
        grouped[(str(row.get("context", "")), f"{row.get('source_generator')}->{row.get('target_generator')}")].append(row)
    return [
        {
            "context": context,
            "generator_transition": transition,
            "frequency": len(items),
            "average_tm_delta": float(np.mean([row_float(item.get("tm_delta")) for item in items])),
            "average_rmsd_delta": float(np.mean([row_float(item.get("rmsd_delta")) for item in items])),
            "basin_shift_rate": float(np.mean([float(boolish(item.get("basin_shift"))) for item in items])),
            "example_pairs": ";".join(str(item.get("pair_id", "")) for item in items[:10]),
        }
        for (context, transition), items in sorted(grouped.items())
    ]


def grammar_rule(row: dict[str, object], family_names: dict[str, str]) -> str:
    source = str(row.get("source_generator", ""))
    target = str(row.get("target_generator", ""))
    source_name = family_names.get(source, source).lower()
    target_name = family_names.get(target, target).lower()
    context = str(row.get("context", ""))
    def label(name: str) -> str:
        if "helix" in name:
            return "Helix Generator"
        if "sheet" in name or "beta" in name:
            return "Beta/Sheet Generator"
        if "metal" in name:
            return "Metal-Coordinated Generator"
        if "ligand" in name:
            return "Ligand-Facing Generator"
        if "turn" in name:
            return "Turn/Closure Generator"
        return "Generic Local Geometry Generator"
    if context == "metal_coordination":
        return f"{label(source_name)} -> Metal-Coordinated Generator"
    if context == "ligand_binding":
        return f"{label(source_name)} -> Ligand-Facing Generator"
    if context == "interface_change":
        return f"{label(source_name)} -> Interface-Stabilized Generator"
    return f"{label(source_name)} -> {label(target_name)}"


def build_grammar_rows(transitions: list[dict[str, object]], generator_manifest: list[dict[str, object]]) -> list[dict[str, object]]:
    family_names = {
        str(row.get("generator_family", "")): str(row.get("generator_family_name", ""))
        for row in generator_manifest
    }
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in transitions:
        grouped[grammar_rule(row, family_names)].append(row)
    output: list[dict[str, object]] = []
    for rule, items in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
        contexts = Counter(str(item.get("context", "")) for item in items)
        output.append(
            {
                "grammar_rule": rule,
                "frequency": len(items),
                "context_support": ";".join(f"{context}:{count}" for context, count in contexts.most_common()),
                "average_tm_delta": float(np.mean([row_float(item.get("tm_delta")) for item in items])),
                "average_rmsd_delta": float(np.mean([row_float(item.get("rmsd_delta")) for item in items])),
                "basin_shift_rate": float(np.mean([float(boolish(item.get("basin_shift"))) for item in items])),
                "example_pairs": ";".join(str(item.get("pair_id", "")) for item in items[:10]),
            }
        )
    return output


def load_existing_recovery_transition_counts(path: Path) -> Counter:
    counts: Counter = Counter()
    if not path.exists():
        return counts
    for row in read_csv(path):
        source = row.get("source_family", "")
        target = row.get("target_family", "")
        if source and target:
            counts[(source, target)] += max(1.0, row_float(row.get("recovery_score"), default=1.0))
    return counts


def rank_target(source: str, target: str, counts: Counter, fallback_counts: Counter) -> tuple[int, int, str]:
    candidates = [(dst, score) for (src, dst), score in counts.items() if src == source]
    source_status = "source_specific"
    if not candidates:
        candidates = list(fallback_counts.items())
        source_status = "global_fallback" if candidates else "miss_no_candidates"
    ranked = sorted(candidates, key=lambda item: (-item[1], item[0]))
    for index, (candidate, _) in enumerate(ranked, start=1):
        if candidate == target:
            return index, len(ranked), source_status
    return 999999, len(ranked), source_status


def build_recovery_benchmark(transitions: list[dict[str, object]], existing_candidates_path: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    existing_counts = load_existing_recovery_transition_counts(existing_candidates_path)
    existing_global = Counter()
    for (_, target), score in existing_counts.items():
        existing_global[target] += score
    fold_counts = Counter(transition_key(row) for row in transitions)
    fold_global = Counter()
    for (_, target), score in fold_counts.items():
        fold_global[target] += score
    rows: list[dict[str, object]] = []
    for row in transitions:
        source, target = transition_key(row)
        leave_one_counts = Counter(fold_counts)
        leave_one_counts[(source, target)] -= 1
        if leave_one_counts[(source, target)] <= 0:
            del leave_one_counts[(source, target)]
        leave_one_global = Counter()
        for (_, dst), score in leave_one_counts.items():
            leave_one_global[dst] += score
        current_rank, current_n, current_source = rank_target(source, target, existing_counts, existing_global)
        generator_rank, generator_n, generator_source = rank_target(source, target, leave_one_counts, leave_one_global)
        rows.append(
            {
                "pair_id": row.get("pair_id", ""),
                "source_generator": source,
                "target_generator": target,
                "current_transition_recovery_rank": current_rank,
                "current_transition_recovery_candidate_count": current_n,
                "current_transition_recovery_source": current_source,
                "current_top1_hit": current_rank == 1,
                "current_top5_hit": current_rank <= 5,
                "current_miss": current_rank > current_n,
                "generator_transition_recovery_rank": generator_rank,
                "generator_transition_recovery_candidate_count": generator_n,
                "generator_transition_recovery_source": generator_source,
                "generator_top1_hit": generator_rank == 1,
                "generator_top5_hit": generator_rank <= 5,
                "generator_miss": generator_rank > generator_n,
            }
        )
    summary_rows = []
    for model, prefix in (("current_transition_recovery", "current"), ("generator_level_transition_recovery", "generator")):
        summary_rows.append(
            {
                "model": model,
                "eval_count": len(rows),
                "top1": float(np.mean([float(boolish(row.get(f"{prefix}_top1_hit"))) for row in rows])) if rows else 0.0,
                "top5": float(np.mean([float(boolish(row.get(f"{prefix}_top5_hit"))) for row in rows])) if rows else 0.0,
                "recall": float(np.mean([float(not boolish(row.get(f"{prefix}_miss"))) for row in rows])) if rows else 0.0,
                "miss_rate": float(np.mean([float(boolish(row.get(f"{prefix}_miss"))) for row in rows])) if rows else 0.0,
            }
        )
    return rows, summary_rows


def write_grammar_report(path: Path, grammar_rows: list[dict[str, object]], frequency_rows: list[dict[str, object]], recovery_summary: list[dict[str, object]], metadata: dict[str, object]) -> None:
    lines = [
        "# Fold-Switch Generator Grammar Report",
        "",
        "This atlas projects fold-switching residue ranges into PEG geometry shards and compressed generator families. Range-only rows are explicit fallbacks where the current shard atlas lacks residue-window coverage for the fold-switch PDB chain.",
        "",
        "## Summary",
        "",
        f"- Fold-switch pairs: `{metadata.get('pair_count')}`",
        f"- Generator transitions: `{metadata.get('transition_count')}`",
        f"- Projection statuses: `{metadata.get('projection_status_counts')}`",
        "",
        "## Top Switching Generators",
        "",
    ]
    for row in sorted(frequency_rows, key=lambda item: -row_float(item.get("switch_frequency")))[:15]:
        lines.append(f"- `{row.get('generator_family')}`: frequency `{row.get('switch_frequency')}`, partners `{row.get('top_switch_partners')}`")
    lines.extend(["", "## Top Grammar Rules", ""])
    for row in grammar_rows[:15]:
        lines.append(
            f"- `{row.get('grammar_rule')}`: frequency `{row.get('frequency')}`, contexts `{row.get('context_support')}`, basin-shift rate `{row_float(row.get('basin_shift_rate')):.3f}`"
        )
    lines.extend(["", "## Transition Recovery", ""])
    for row in recovery_summary:
        lines.append(
            f"- `{row.get('model')}`: top-1 `{row_float(row.get('top1')):.3f}`, top-5 `{row_float(row.get('top5')):.3f}`, recall `{row_float(row.get('recall')):.3f}`, miss `{row_float(row.get('miss_rate')):.3f}`"
        )
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "- `range_overlap_shard` rows are direct residue-window projections into existing geometry shards.",
            "- `chain_metadata_projection` rows use an existing PDB/chain shard without residue-window coordinates.",
            "- `range_only_projection` rows use the supplied fold-switch range plus torsion/context summaries to map into the compressed generator alphabet.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_fold_switch_generator_atlas(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    pair_metrics_path: Path = DEFAULT_PAIR_METRICS,
    range_file_path: Path = DEFAULT_RANGE_FILE,
    geometry_shards_path: Path = DEFAULT_GEOMETRY_SHARDS,
    generator_taxonomy_path: Path = DEFAULT_GENERATOR_TAXONOMY,
    generator_prototypes_path: Path = DEFAULT_GENERATOR_PROTOTYPES,
    basin_space_path: Path = DEFAULT_BASIN_SPACE,
    torsion_dir: Path = DEFAULT_TORSION_DIR,
    context_features_path: Path = DEFAULT_CONTEXT_FEATURES,
    transition_recovery_candidates_path: Path = DEFAULT_TRANSITION_RECOVERY_CANDIDATES,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_manifest = build_pair_manifest(pair_metrics_path, range_file_path)
    targets = target_chains(pair_manifest)
    compact_ranges = {}
    for row in pair_manifest:
        compact_ranges[str(row["pdb_chain_a"])] = (row_int(row.get("switching_start_a")), row_int(row.get("switching_end_a")))
        compact_ranges[str(row["pdb_chain_b"])] = (row_int(row.get("switching_start_b")), row_int(row.get("switching_end_b")))
    taxonomy_by_generator, taxonomy_rows = load_taxonomy(generator_taxonomy_path)
    prototypes_by_family = load_prototypes(generator_prototypes_path)
    shards_by_chain = load_shards(geometry_shards_path, targets)
    basin_by_chain = load_basin_rows(basin_space_path, targets)
    torsion_files = index_torsion_files(torsion_dir)
    context_stats = load_context_stats(context_features_path, compact_ranges)
    shard_manifest, generator_manifest, transitions = build_projections(
        pair_manifest,
        shards_by_chain,
        basin_by_chain,
        taxonomy_by_generator,
        taxonomy_rows,
        prototypes_by_family,
        torsion_files,
        context_stats,
    )
    frequency_rows = build_frequency_rows(transitions)
    network_rows = build_network_rows(transitions)
    basin_rows = build_basin_linkage(transitions)
    context_rows = build_context_linkage(transitions)
    grammar_rows = build_grammar_rows(transitions, generator_manifest)
    recovery_rows, recovery_summary = build_recovery_benchmark(transitions, transition_recovery_candidates_path)
    projection_counts = dict(Counter(str(row.get("projection_status")) for row in shard_manifest))
    metadata = {
        "pair_count": len(pair_manifest),
        "shard_projection_rows": len(shard_manifest),
        "generator_projection_rows": len(generator_manifest),
        "transition_count": len(transitions),
        "frequency_rows": len(frequency_rows),
        "network_edges": len(network_rows),
        "grammar_rules": len(grammar_rows),
        "projection_status_counts": projection_counts,
        "target_chain_count": len(targets),
        "chain_shard_match_count": sum(1 for target in targets if target in shards_by_chain),
        "chain_basin_match_count": sum(1 for target in targets if target in basin_by_chain),
        "outputs": {
            "fold_switch_pair_manifest": str(out_dir / "fold_switch_pair_manifest.csv"),
            "fold_switch_shard_manifest": str(out_dir / "fold_switch_shard_manifest.csv"),
            "fold_switch_generator_manifest": str(out_dir / "fold_switch_generator_manifest.csv"),
            "fold_switch_generator_transitions": str(out_dir / "fold_switch_generator_transitions.csv"),
            "fold_switch_grammar_report": str(out_dir / "fold_switch_grammar_report.md"),
        },
    }
    write_csv(out_dir / "fold_switch_pair_manifest.csv", pair_manifest)
    write_csv(out_dir / "fold_switch_shard_manifest.csv", shard_manifest)
    write_csv(out_dir / "fold_switch_generator_manifest.csv", generator_manifest)
    write_csv(out_dir / "fold_switch_generator_transitions.csv", transitions)
    write_csv(out_dir / "generator_switch_frequency.csv", frequency_rows)
    write_csv(out_dir / "generator_switch_network.csv", network_rows)
    write_csv(out_dir / "generator_transition_recovery_benchmark.csv", recovery_rows)
    write_csv(out_dir / "generator_transition_recovery_summary.csv", recovery_summary)
    write_csv(out_dir / "generator_to_basin_shift.csv", basin_rows)
    write_csv(out_dir / "context_generator_transition.csv", context_rows)
    write_csv(out_dir / "fold_switch_grammar.csv", grammar_rows)
    write_grammar_report(out_dir / "fold_switch_grammar_report.md", grammar_rows, frequency_rows, recovery_summary, metadata)
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build PEG fold-switch generator transition atlas.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pair-metrics", type=Path, default=DEFAULT_PAIR_METRICS)
    parser.add_argument("--range-file", type=Path, default=DEFAULT_RANGE_FILE)
    parser.add_argument("--geometry-shards", type=Path, default=DEFAULT_GEOMETRY_SHARDS)
    parser.add_argument("--generator-taxonomy", type=Path, default=DEFAULT_GENERATOR_TAXONOMY)
    parser.add_argument("--generator-prototypes", type=Path, default=DEFAULT_GENERATOR_PROTOTYPES)
    parser.add_argument("--basin-space", type=Path, default=DEFAULT_BASIN_SPACE)
    parser.add_argument("--torsion-dir", type=Path, default=DEFAULT_TORSION_DIR)
    parser.add_argument("--context-features", type=Path, default=DEFAULT_CONTEXT_FEATURES)
    parser.add_argument("--transition-recovery-candidates", type=Path, default=DEFAULT_TRANSITION_RECOVERY_CANDIDATES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_fold_switch_generator_atlas(
        out_dir=args.out_dir,
        pair_metrics_path=args.pair_metrics,
        range_file_path=args.range_file,
        geometry_shards_path=args.geometry_shards,
        generator_taxonomy_path=args.generator_taxonomy,
        generator_prototypes_path=args.generator_prototypes,
        basin_space_path=args.basin_space,
        torsion_dir=args.torsion_dir,
        context_features_path=args.context_features,
        transition_recovery_candidates_path=args.transition_recovery_candidates,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
