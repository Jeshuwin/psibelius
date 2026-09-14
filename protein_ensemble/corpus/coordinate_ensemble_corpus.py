"""Compile coordinate-bearing experimental records into PEG 1.0 supervision.

The existing PDBe experimental corpus owns parsing, SIFTS mapping, assembly context,
and geometry extraction.  This module deliberately does not parse a second version of
the PDB.  It converts those records into a small, explicit contract for a learned
sequence-to-ensemble model:

* a row points to an immutable N/CA/C/O geometry NPZ;
* same-sequence observations are grouped before any split is made;
* basin labels are empirical clusters within a same-sequence group;
* splits are by UniProt/family key, never individual rows.

Large corpus construction is resumable by building PDBe corpus shards first and then
passing all shard directories to this compiler.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_SOURCE_DIRS = (
    Path("data/psibelius_experimental_atlas"),
    Path("data/pdbe_experimental_corpus"),
    Path("data/psibelius_switching_atlas"),
)
DEFAULT_OUT_DIR = Path("data/peg_coordinate_training_corpus")
KNOWN_BENCHMARK_TEXT = ("xcl1", "xcl2", "rfah", "2n0a", "5k5g", "2oug")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean_sequence(value: object) -> str:
    return "".join(char for char in str(value or "").upper() if char.isalpha())


def row_float(row: dict[str, object], key: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(key, default) or default)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def stable_hash(value: object) -> int:
    return int(hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:12], 16)


def sequence_hash(sequence: str) -> str:
    return hashlib.sha1(sequence.encode("ascii", errors="ignore")).hexdigest()[:16]


def context_vector(row: dict[str, object]) -> list[float]:
    """Small portable context vector; retain the full source fields in the CSV."""

    scope = str(row.get("context_scope", "")).lower()
    assembly = str(row.get("assembly_class", "")).lower()
    return [
        min(1.0, row_float(row, "source_ligand_count") / 4.0),
        min(1.0, row_float(row, "source_ion_count") / 3.0),
        min(1.0, math.log1p(row_float(row, "source_water_count")) / math.log(301.0)),
        min(1.0, row_float(row, "interface_residue_count") / 40.0),
        min(1.0, row_float(row, "mean_interface_contact_count") / 8.0),
        min(1.0, row_float(row, "modified_residue_count") / 4.0),
        float("oligomer" in assembly or "complex" in assembly),
        float("biological_assembly" in scope),
    ]


def secondary_signature(labels: np.ndarray) -> tuple[str, np.ndarray]:
    values = [str(value) for value in np.asarray(labels).tolist()]
    if not values:
        return "", np.zeros(3, dtype=np.float32)
    # Existing records use DSSP-like H/E/C labels. Unknowns remain coil-like.
    compact = "".join("H" if value.startswith("H") else "E" if value.startswith("E") else "C" for value in values)
    fractions = np.asarray([compact.count("H"), compact.count("E"), compact.count("C")], dtype=np.float32) / len(compact)
    return compact, fractions


def contact_matrix(coords: np.ndarray, cutoff: float = 8.0) -> np.ndarray:
    ca = np.asarray(coords, dtype=np.float32)[:, 1, :]
    distance = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    matrix = (distance <= cutoff) & (distance > 0)
    # Adjacent peptide contacts do not define a basin.
    indices = np.arange(len(ca))
    matrix &= np.abs(indices[:, None] - indices[None, :]) >= 4
    return matrix


def torsion_distance(left: np.ndarray, right: np.ndarray, left_mask: np.ndarray, right_mask: np.ndarray) -> float:
    usable = np.asarray(left_mask, dtype=bool) & np.asarray(right_mask, dtype=bool)
    if not np.any(usable):
        return 1.0
    delta = np.angle(np.exp(1j * (np.asarray(left) - np.asarray(right))))
    return float(np.mean(np.abs(delta[usable])) / math.pi)


def jaccard_distance(left: np.ndarray, right: np.ndarray) -> float:
    union = np.logical_or(left, right).sum()
    if union == 0:
        return 0.0
    return 1.0 - float(np.logical_and(left, right).sum() / union)


def basin_distance(left: dict[str, object], right: dict[str, object]) -> dict[str, float]:
    torsion = torsion_distance(left["torsions"], right["torsions"], left["torsion_mask"], right["torsion_mask"])
    ss = float(np.mean(np.asarray(left["secondary_fractions"]) != np.asarray(right["secondary_fractions"])))
    # Fractions are continuous; L1 is a better secondary-structure metric.
    ss = float(np.abs(np.asarray(left["secondary_fractions"]) - np.asarray(right["secondary_fractions"])).sum() / 2.0)
    contact = jaccard_distance(left["contacts"], right["contacts"])
    context = float(np.mean(np.abs(np.asarray(left["context_vector"]) - np.asarray(right["context_vector"]))))
    total = 0.52 * torsion + 0.20 * ss + 0.23 * contact + 0.05 * context
    return {"torsion": torsion, "secondary_structure": ss, "contact": contact, "context": context, "total": total}


def connected_components(count: int, edges: Iterable[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right in edges:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(count):
        groups[find(index)].append(index)
    return list(groups.values())


def family_key(row: dict[str, object]) -> str:
    # Domain labels are preferred when present. UniProt comes before a local
    # nonredundancy cluster because ``nr_000001`` is only unique inside one
    # source shard and must never leak across split boundaries.
    for key in ("cath_ids", "scop_ids", "pfam_ids", "uniprot_accession"):
        value = str(row.get(key, "")).strip()
        if value:
            return f"{key}:{value.split(';')[0]}"
    cluster = str(row.get("cluster_id", "")).strip()
    if cluster:
        return f"cluster:{stable_hash(row.get('source_atlas', ''))}:{cluster}"
    return f"sequence:{sequence_hash(clean_sequence(row.get('sequence', '')))}"


def group_key(row: dict[str, object]) -> str:
    sequence = clean_sequence(row.get("sequence", ""))
    accession = str(row.get("uniprot_accession", "")).strip()
    # Exact segment is essential: a full protein and a crystallized domain must not
    # be presented as different states of the same coordinate target.
    segment = f"{row.get('sifts_unp_start', '')}:{row.get('sifts_unp_end', '')}"
    return f"{accession or 'sequence'}:{sequence_hash(sequence)}:{segment}"


def split_for_row(row: dict[str, object], benchmark_names: tuple[str, ...]) -> str:
    text = " ".join(str(row.get(key, "")) for key in ("protein_id", "pdb_id", "gene_name", "molecule_name", "uniprot_accession")) .lower()
    if any(name in text for name in benchmark_names) or str(row.get("heldout_benchmark_flag", "")).lower() == "true":
        return "benchmark"
    bucket = stable_hash(family_key(row)) % 100
    return "train" if bucket < 78 else "val" if bucket < 89 else "test"


def _load_source_rows(source_dirs: tuple[Path, ...]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source_dir in source_dirs:
        for row in read_csv(source_dir / "corpus_manifest.csv"):
            npz_path = Path(row.get("geometry_npz", ""))
            if not npz_path.is_absolute():
                # Corpus manifests are normally rooted at repository root. Fall
                # back to a source-relative geometry record for portable shards.
                candidate = source_dir / npz_path
                if candidate.exists():
                    npz_path = candidate
            if not npz_path.exists():
                continue
            rows.append({**row, "geometry_npz": str(npz_path), "source_atlas": str(source_dir)})
    return rows


def _load_record(row: dict[str, object]) -> dict[str, object] | None:
    try:
        with np.load(Path(str(row["geometry_npz"])), allow_pickle=False) as data:
            sequence = str(data["sequence"].item())
            coords = np.asarray(data["coords"], dtype=np.float32)
            torsions = np.asarray(data["torsion_angles"], dtype=np.float32)
            torsion_mask = np.asarray(data["torsion_mask"], dtype=bool)
            secondary, fractions = secondary_signature(data["secondary_structure"])
    except (OSError, KeyError, ValueError):
        return None
    if len(sequence) < 4 or coords.shape[:2] != (len(sequence), 4):
        return None
    return {
        **row,
        "sequence": sequence,
        "coords": coords,
        "torsions": torsions,
        "torsion_mask": torsion_mask,
        "secondary_signature": secondary,
        "secondary_fractions": fractions,
        "contacts": contact_matrix(coords),
        "context_vector": context_vector(row),
    }


def build_coordinate_training_corpus(
    *,
    source_dirs: tuple[Path, ...] = DEFAULT_SOURCE_DIRS,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_records: int = 0,
    basin_distance_threshold: float = 0.28,
    benchmark_names: tuple[str, ...] = KNOWN_BENCHMARK_TEXT,
) -> dict[str, object]:
    """Compile existing experimental geometry into non-leaky PEG supervision."""

    out_dir.mkdir(parents=True, exist_ok=True)
    source_rows = _load_source_rows(source_dirs)
    records: list[dict[str, object]] = []
    for row in source_rows:
        record = _load_record(row)
        if record is not None:
            records.append(record)
            if max_records and len(records) >= max_records:
                break

    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        groups[group_key(record)].append(record)

    assignment_rows: list[dict[str, object]] = []
    basin_catalog: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    for key, members in sorted(groups.items()):
        edges: list[tuple[int, int]] = []
        distances: list[float] = []
        for left in range(len(members)):
            for right in range(left + 1, len(members)):
                distance = basin_distance(members[left], members[right])
                distances.append(distance["total"])
                if distance["total"] <= basin_distance_threshold:
                    edges.append((left, right))
        components = connected_components(len(members), edges)
        for basin_index, component in enumerate(components, start=1):
            basin_id = f"{key}:b{basin_index:02d}"
            representative = min(component, key=lambda index: row_float(members[index], "resolution", 99.0))
            basin_catalog.append(
                {
                    "empirical_basin_id": basin_id,
                    "same_sequence_group_id": key,
                    "state_count": len(component),
                    "representative_chain_key": members[representative].get("chain_key", ""),
                    "representative_geometry_npz": members[representative].get("geometry_npz", ""),
                    "mean_secondary_structure": ";".join(f"{value:.4f}" for value in np.mean([members[index]["secondary_fractions"] for index in component], axis=0)),
                    "context_diversity": float(np.mean(np.std([members[index]["context_vector"] for index in component], axis=0))) if len(component) > 1 else 0.0,
                }
            )
            for index in component:
                members[index]["empirical_basin_id"] = basin_id
                members[index]["basin_support_count"] = len(component)
        group_rows.append(
            {
                "same_sequence_group_id": key,
                "sequence": members[0]["sequence"],
                "uniprot_accession": members[0].get("uniprot_accession", ""),
                "state_count": len(members),
                "empirical_basin_count": len(components),
                "max_pairwise_basin_distance": max(distances) if distances else 0.0,
                "mean_pairwise_basin_distance": float(np.mean(distances)) if distances else 0.0,
                "transition_evidence": "observed_alternate_states" if len(components) > 1 else "single_observed_state",
            }
        )
        for member in members:
            assignment_rows.append(
                {
                    "chain_key": member.get("chain_key", ""),
                    "pdb_id": member.get("pdb_id", ""),
                    "chain_id": member.get("chain_id", ""),
                    "same_sequence_group_id": key,
                    "empirical_basin_id": member["empirical_basin_id"],
                    "geometry_npz": member.get("geometry_npz", ""),
                }
            )

    corpus_rows: list[dict[str, object]] = []
    torsion_rows: list[dict[str, object]] = []
    assignments = {str(row["chain_key"]): row for row in assignment_rows}
    for record in records:
        assignment = assignments[str(record.get("chain_key", ""))]
        split = split_for_row(record, benchmark_names)
        base = {
            "example_id": f"coord_{record.get('chain_key', sequence_hash(record['sequence']))}",
            "split": split,
            "family_split_key": family_key(record),
            "same_sequence_group_id": assignment["same_sequence_group_id"],
            "empirical_basin_id": assignment["empirical_basin_id"],
            "basin_support_count": record.get("basin_support_count", 1),
            "pdb_id": record.get("pdb_id", ""),
            "chain_id": record.get("chain_id", ""),
            "chain_key": record.get("chain_key", ""),
            "uniprot_accession": record.get("uniprot_accession", ""),
            "sequence": record["sequence"],
            "sequence_length": len(record["sequence"]),
            "geometry_npz": record["geometry_npz"],
            "secondary_structure_signature": record["secondary_signature"],
            "context_vector": " ".join(f"{value:.6f}" for value in record["context_vector"]),
            "context_scope": record.get("context_scope", ""),
            "assembly_class": record.get("assembly_class", ""),
            "source_ligand_types": record.get("source_ligand_types", ""),
            "source_ion_types": record.get("source_ion_types", ""),
            "source_water_count": record.get("source_water_count", ""),
            "interface_residue_count": record.get("interface_residue_count", ""),
            "resolution": record.get("resolution", ""),
            "source_atlas": record.get("source_atlas", ""),
        }
        corpus_rows.append(base)
        torsion_rows.append({
            **base,
            "torsion_target_format": "npz:torsion_angles,torsion_sincos,torsion_mask",
            "frame_target_format": "npz:frames,frame_origins",
            "coordinate_target_format": "npz:coords[N,CA,C,O]",
        })

    write_csv(out_dir / "coordinate_training_corpus.csv", corpus_rows)
    write_csv(out_dir / "same_sequence_state_groups.csv", group_rows)
    write_csv(out_dir / "torsion_training_examples.csv", torsion_rows)
    write_csv(out_dir / "empirical_basin_catalog.csv", basin_catalog)
    write_csv(out_dir / "basin_cluster_assignments.csv", assignment_rows)
    manifest = {
        "source_record_count": len(source_rows),
        "coordinate_record_count": len(records),
        "same_sequence_group_count": len(groups),
        "empirical_basin_count": len(basin_catalog),
        "split_counts": {split: sum(row["split"] == split for row in corpus_rows) for split in ("train", "val", "test", "benchmark")},
        "basin_distance_threshold": basin_distance_threshold,
        "note": "Observed-state support is not an equilibrium occupancy label. Biological-assembly context is carried from the source PDBe corpus.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile PDBe/mmCIF geometry records into PEG 1.0 coordinate supervision.")
    parser.add_argument("--source-dir", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--basin-distance-threshold", type=float, default=0.28)
    parser.add_argument("--benchmark-name", action="append", default=[])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metadata = build_coordinate_training_corpus(
        source_dirs=tuple(args.source_dir) if args.source_dir else DEFAULT_SOURCE_DIRS,
        out_dir=args.out_dir,
        max_records=args.max_records,
        basin_distance_threshold=args.basin_distance_threshold,
        benchmark_names=tuple(name.lower() for name in args.benchmark_name) or KNOWN_BENCHMARK_TEXT,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
