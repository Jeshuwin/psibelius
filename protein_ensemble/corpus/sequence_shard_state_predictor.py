from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DEFAULT_LANGUAGE_ATLAS_DIR = Path("data/peg_protein_language_atlas")
DEFAULT_STATE_ATLAS_DIR = Path("data/peg_multi_resolution_state_atlas")
DEFAULT_SAME_SEQUENCE_DIR = Path("data/peg_same_sequence_context_explorer")
DEFAULT_SHARD_GRAMMAR_DIR = Path("data/psibelius_shard_grammar")
DEFAULT_RESIDUE_EXACT_DIR = Path("data/peg_residue_exact_structure_benchmark")
DEFAULT_MMCIF_DIR = Path("data/mmcif")
DEFAULT_OUT_DIR = Path("data/peg_sequence_shard_state_predictor")

TARGET_PROTEINS = ("XCL1", "XRCC1", "SNCA", "BAX", "SNAP25")
BASIN_LABELS = ("A", "B", "C", "D", "E")
TOPOLOGY_LABELS = ("basin-like", "bridge-like", "branch-like", "ambiguous")
AA_ALPHABET = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_SPECIALS = ("[PAD]", "[UNK]")
TOKEN_SPECIALS = ("[PAD]", "[UNK]")

CONTEXT_FEATURES = (
    "pH_scaled",
    "oxidizing_flag",
    "mixed_redox_flag",
    "metal_count_scaled",
    "ligand_count_scaled",
    "interface_context_flag",
    "membrane_context_flag",
    "antibody_context_flag",
    "crowding_scaled",
    "acidic_pressure",
    "high_ph_pressure",
    "disulfide_support",
    "metal_support",
    "interface_support",
    "membrane_support",
    "ligand_context_count",
    "ion_context_count",
    "metal_context_count",
    "zinc_context_count",
    "water_context_count",
    "external_chain_context_count",
)


def require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except Exception as exc:  # pragma: no cover - only exercised when torch is absent.
        raise RuntimeError(
            "The sequence-to-shard-state predictor requires PyTorch. "
            "Install torch or rerun with --prepare-only to emit the training tables without training."
        ) from exc
    return torch, nn, DataLoader


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def iter_csv(path: Path):
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def row_float(row: dict[str, object], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return parsed


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def stable_hash(text: object) -> int:
    import hashlib

    digest = hashlib.sha1(str(text).encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def split_words(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").split() if part.strip()]


def split_semicolon(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def normalize_vector(values: list[float]) -> list[float]:
    clean = [max(0.0, float(value)) for value in values]
    total = sum(clean)
    if total <= 0:
        return [1.0 / len(clean)] * len(clean) if clean else []
    return [value / total for value in clean]


def parse_occupancy_vector(text: object) -> list[float]:
    value = str(text or "")
    if not value:
        return []
    found: dict[str, float] = {}
    for part in re.split(r"[;,]\s*", value):
        if not part or ":" not in part:
            continue
        label, number = part.split(":", 1)
        label = label.strip().upper()
        if label in BASIN_LABELS:
            try:
                found[label] = float(number)
            except ValueError:
                continue
    if not found:
        return []
    return normalize_vector([found.get(label, 0.0) for label in BASIN_LABELS])


def occupancy_from_row(row: dict[str, object]) -> list[float]:
    values = [row_float(row, f"occupancy_{label}") for label in BASIN_LABELS]
    if sum(values) <= 0:
        values = [row_float(row, f"raw_occupancy_{label}") for label in BASIN_LABELS]
    return normalize_vector(values) if sum(values) > 0 else []


def occupancy_from_basin_sentence(text: object) -> list[float]:
    counts = Counter(token.upper() for token in split_words(text) if token.upper() in BASIN_LABELS)
    if not counts:
        return [0.7, 0.12, 0.08, 0.06, 0.04]
    return normalize_vector([counts[label] for label in BASIN_LABELS])


def topology_from_row(row: dict[str, object], score_row: dict[str, str] | None = None) -> str:
    values = " ".join(
        str(value or "").lower()
        for value in (
            row.get("transition_class"),
            row.get("state_class"),
            score_row.get("sentence_class", "") if score_row else "",
            row.get("role_sentence"),
            row.get("topology_sentence"),
        )
    )
    if "branch" in values:
        return "branch-like"
    if "bridge" in values:
        return "bridge-like"
    if "basin" in values:
        return "basin-like"
    return "ambiguous"


def deterministic_split(example_id: str, benchmark: bool = False) -> str:
    if benchmark:
        return "benchmark"
    bucket = stable_hash(example_id) % 100
    if bucket < 78:
        return "train"
    if bucket < 89:
        return "val"
    return "test"


def mmcif_path_for_pdb(pdb_id: str, mmcif_dir: Path) -> str:
    pdb = str(pdb_id or "").strip().lower()
    if len(pdb) != 4:
        return ""
    divided = pdb[1:3]
    expected = mmcif_dir / divided / f"{pdb}.cif.gz"
    if expected.exists():
        return str(expected)
    flat = mmcif_dir / f"{pdb}.cif.gz"
    if flat.exists():
        return str(flat)
    return str(expected)


def parse_pdb_chain_refs(state_pair: object) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    pattern = re.compile(r"experimental_pdb_([0-9A-Za-z]{4})_([0-9A-Za-z])")
    for match in pattern.finditer(str(state_pair or "")):
        ref = (match.group(1).upper(), match.group(2))
        if ref not in refs:
            refs.append(ref)
    return refs


def read_mmcif_header(path: str) -> tuple[str, str]:
    if not path:
        return "", ""
    p = Path(path)
    if not p.exists():
        return "", "missing"
    try:
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.startswith("_entry.id"):
                    return line.split()[-1].strip(), "available"
                if line.startswith("data_"):
                    return line[5:].strip(), "available"
    except OSError:
        return "", "unreadable"
    return "", "available"


def load_compact_token_map(grammar_space_path: Path) -> tuple[dict[tuple[str, str], str], dict[str, dict[str, str]]]:
    pair_to_token: dict[tuple[str, str], str] = {}
    token_meta: dict[str, dict[str, str]] = {}
    for row in iter_csv(grammar_space_path):
        token = row.get("compact_token", "")
        family = row.get("family_id", "")
        subfamily = row.get("subfamily_id", "")
        if token:
            token_meta[token] = row
        if family and subfamily and token:
            pair_to_token[(family, subfamily)] = token
    return pair_to_token, token_meta


def context_vector_from_row(row: dict[str, object] | None) -> list[float]:
    if not row:
        return [0.0] * len(CONTEXT_FEATURES)
    vector: list[float] = []
    for key in CONTEXT_FEATURES:
        value = row_float(row, key)
        if key.endswith("_count") or key.endswith("_count_scaled"):
            value = min(1.0, value)
        vector.append(clamp(value))
    return vector


def vector_to_string(values: list[float]) -> str:
    return " ".join(f"{value:.6f}" for value in values)


def project_sentence_to_residues(tokens: list[str], sequence_length: int) -> list[str]:
    if sequence_length <= 0:
        return []
    if not tokens:
        return ["[UNK]"] * sequence_length
    labels: list[str] = []
    for index in range(sequence_length):
        token_index = min(len(tokens) - 1, int(index * len(tokens) / sequence_length))
        labels.append(tokens[token_index])
    return labels


def soft_control_occupancy() -> list[float]:
    return [0.82, 0.07, 0.05, 0.035, 0.025]


def topology_soft_occupancy(topology: str) -> list[float]:
    if topology == "branch-like":
        return [0.34, 0.28, 0.18, 0.13, 0.07]
    if topology == "bridge-like":
        return [0.42, 0.24, 0.17, 0.11, 0.06]
    if topology == "ambiguous":
        return [0.50, 0.20, 0.13, 0.10, 0.07]
    return soft_control_occupancy()


def sequence_rows_by_key(rows: list[dict[str, str]]) -> tuple[
    dict[tuple[str, str, str], list[dict[str, str]]],
    dict[tuple[str, str], list[dict[str, str]]],
    dict[str, list[dict[str, str]]],
]:
    exact: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    by_context: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    by_protein: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        protein = row.get("protein", "")
        context = row.get("context_id", "")
        state_pair = row.get("state_pair", "")
        if protein:
            by_protein[protein].append(row)
            by_context[(protein, context)].append(row)
            exact[(protein, context, state_pair)].append(row)
    return exact, by_context, by_protein


def choose_sequence_row(
    row: dict[str, str],
    exact: dict[tuple[str, str, str], list[dict[str, str]]],
    by_context: dict[tuple[str, str], list[dict[str, str]]],
    by_protein: dict[str, list[dict[str, str]]],
) -> dict[str, str] | None:
    protein = row.get("protein", "")
    context = row.get("context_id", "")
    state_pair = row.get("state_pair", "")
    candidates = exact.get((protein, context, state_pair))
    if not candidates and ";" in state_pair:
        for part in split_semicolon(state_pair):
            candidates = exact.get((protein, context, part))
            if candidates:
                break
    if not candidates:
        candidates = by_context.get((protein, context))
    if not candidates:
        candidates = by_protein.get(protein)
    if not candidates:
        return None
    return max(candidates, key=lambda item: int(float(item.get("sequence_length", "0") or 0)))


def average_occupancy(rows: list[dict[str, str]]) -> list[float]:
    vectors = [occupancy_from_row(row) for row in rows]
    vectors = [vector for vector in vectors if vector]
    if not vectors:
        return []
    return normalize_vector([sum(vector[index] for vector in vectors) for index in range(len(BASIN_LABELS))])


def build_state_sentence_examples(
    *,
    language_rows: list[dict[str, str]],
    score_by_id: dict[str, dict[str, str]],
    sentence_by_id: dict[str, dict[str, str]],
    sequence_exact: dict[tuple[str, str, str], list[dict[str, str]]],
    sequence_by_context: dict[tuple[str, str], list[dict[str, str]]],
    sequence_by_protein: dict[str, list[dict[str, str]]],
    mmcif_dir: Path,
) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    for row in language_rows:
        sentence_id = row.get("sentence_id", "")
        score = score_by_id.get(sentence_id, {})
        sentence = sentence_by_id.get(sentence_id, {})
        seq_row = choose_sequence_row(row, sequence_exact, sequence_by_context, sequence_by_protein)
        sequence = (seq_row or {}).get("sequence", "")
        if not sequence:
            continue
        tokens = split_words(row.get("shard_token_order"))
        residue_labels = project_sentence_to_residues(tokens, len(sequence))
        protein = row.get("protein", "")
        context = row.get("context_id", "")
        context_rows = sequence_by_context.get((protein, context), [])
        occupancy = average_occupancy(context_rows) or occupancy_from_basin_sentence(sentence.get("basin_sentence", ""))
        topology = topology_from_row(row, score)
        pdb_chain_refs = parse_pdb_chain_refs(row.get("state_pair"))
        mmcif_paths = [mmcif_path_for_pdb(pdb, mmcif_dir) for pdb, _chain in pdb_chain_refs]
        mmcif_status = "available" if any(Path(path).exists() for path in mmcif_paths) else "missing"
        chain_ids = ";".join(dict.fromkeys(chain for _pdb, chain in pdb_chain_refs))
        example_id = f"seqstate_{sentence_id}"
        benchmark = protein in TARGET_PROTEINS
        state_weight = 6.0 if topology in {"bridge-like", "branch-like"} else 2.0
        examples.append(
            {
                "example_id": example_id,
                "split": deterministic_split(example_id, benchmark=False),
                "benchmark_protein": str(benchmark),
                "example_type": "state_shard_sentence",
                "label_source": "multi_resolution_state_atlas_sentence",
                "label_mapping_status": "sentence_to_residue_even_segment_projection",
                "source_format": "mmCIF",
                "source_mmcif_paths": ";".join(mmcif_paths),
                "mmcif_resolution_status": mmcif_status,
                "protein": protein,
                "uniprot_id": row.get("uniprot_id", ""),
                "processed_segment": (seq_row or {}).get("processed_segment", ""),
                "segment_start": (seq_row or {}).get("segment_start", ""),
                "segment_end": (seq_row or {}).get("segment_end", ""),
                "chain_id": chain_ids,
                "pdb_chain_refs": ";".join(f"{pdb}_{chain}" for pdb, chain in pdb_chain_refs),
                "state_pair": row.get("state_pair", ""),
                "state_or_basin_label": "ensemble_state_sentence",
                "context_id": context,
                "context_category": row.get("context_category", ""),
                "context_fingerprint": (seq_row or {}).get("context_fingerprint", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "shard_sentence": " ".join(tokens),
                "residue_shard_labels": " ".join(residue_labels),
                "sentence_token_count": len(tokens),
                "occupancy_target": vector_to_string(occupancy),
                "topology_target": topology,
                "grammar_score": row.get("grammar_score", score.get("grammar_coherence", "")),
                "bridge_markers": row.get("bridge_markers", ""),
                "branch_markers": row.get("branch_markers", ""),
                "insertion_code_policy": "preserved_by_upstream_mmcif_mapping_when_available",
                "altloc_policy": "primary_or_highest_occupancy_from_upstream_mmcif_pipeline",
                "context_vector": vector_to_string(context_vector_from_row(seq_row)),
                "example_weight": state_weight if benchmark else max(1.0, state_weight * 0.5),
            }
        )
    return examples


def build_same_sequence_context_examples(
    *,
    sequence_rows: list[dict[str, str]],
    pair_to_token: dict[tuple[str, str], str],
    mmcif_dir: Path,
    limit: int,
) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    for row in sequence_rows[: max(0, limit)]:
        sequence = row.get("sequence", "")
        family = row.get("generator_family", "")
        subfamily = row.get("generator_subfamily", "")
        token = pair_to_token.get((family, subfamily), "F00-S00")
        if not sequence or token == "F00-S00":
            continue
        occupancy = occupancy_from_row(row) or soft_control_occupancy()
        pdb_chain_refs = []
        for pdb_key, chain_key in (("state_a_pdb", "state_a_chain"), ("state_b_pdb", "state_b_chain")):
            pdb = row.get(pdb_key, "")
            chain = row.get(chain_key, "")
            if pdb and chain:
                ref = (pdb.upper(), chain)
                if ref not in pdb_chain_refs:
                    pdb_chain_refs.append(ref)
        mmcif_paths = [mmcif_path_for_pdb(pdb, mmcif_dir) for pdb, _chain in pdb_chain_refs]
        protein = row.get("protein", "")
        context = row.get("context_id", "")
        example_id = f"same_seq_{row.get('node_id') or stable_hash(row)}"
        examples.append(
            {
                "example_id": example_id,
                "split": deterministic_split(example_id, benchmark=False),
                "benchmark_protein": str(protein in TARGET_PROTEINS),
                "example_type": "same_sequence_context_shard",
                "label_source": "same_sequence_context_explorer",
                "label_mapping_status": "single_context_shard_projected_across_processed_segment",
                "source_format": "mmCIF",
                "source_mmcif_paths": ";".join(mmcif_paths),
                "mmcif_resolution_status": "available" if any(Path(path).exists() for path in mmcif_paths) else "missing",
                "protein": protein,
                "uniprot_id": row.get("uniprot_id", ""),
                "processed_segment": row.get("processed_segment", ""),
                "segment_start": row.get("segment_start", ""),
                "segment_end": row.get("segment_end", ""),
                "chain_id": ";".join(dict.fromkeys(chain for _pdb, chain in pdb_chain_refs)),
                "pdb_chain_refs": ";".join(f"{pdb}_{chain}" for pdb, chain in pdb_chain_refs),
                "state_pair": row.get("state_pair", ""),
                "state_or_basin_label": row.get("basin_label", ""),
                "context_id": context,
                "context_category": row.get("context_category", ""),
                "context_fingerprint": row.get("context_fingerprint", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "shard_sentence": token,
                "residue_shard_labels": " ".join([token] * len(sequence)),
                "sentence_token_count": 1,
                "occupancy_target": vector_to_string(occupancy),
                "topology_target": "basin-like",
                "grammar_score": "",
                "bridge_markers": "",
                "branch_markers": "",
                "insertion_code_policy": "preserved_by_upstream_mmcif_mapping_when_available",
                "altloc_policy": "primary_or_highest_occupancy_from_upstream_mmcif_pipeline",
                "context_vector": vector_to_string(context_vector_from_row(row)),
                "example_weight": 0.75,
            }
        )
    return examples


def build_monomorphic_control_examples(
    *,
    shard_rows: list[dict[str, str]],
    pair_to_token: dict[tuple[str, str], str],
    mmcif_dir: Path,
    limit: int,
) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    selected = []
    seen_keys = set()
    for row in shard_rows:
        sequence = row.get("sequence", "")
        family = row.get("generator_family", "")
        subfamily = row.get("generator_subfamily", "")
        key = (row.get("pdb_id", ""), row.get("chain_id", ""), row.get("residue_start", ""), family, subfamily)
        if not sequence or key in seen_keys:
            continue
        seen_keys.add(key)
        selected.append(row)
        if len(selected) >= limit:
            break
    for row in selected:
        sequence = row.get("sequence", "")
        token = pair_to_token.get((row.get("generator_family", ""), row.get("generator_subfamily", "")), "F00-S00")
        if not sequence or token == "F00-S00":
            continue
        pdb_id = row.get("pdb_id", "")
        chain_id = row.get("chain_id", "")
        mmcif_path = mmcif_path_for_pdb(pdb_id, mmcif_dir)
        example_id = f"mono_{row.get('token_id') or stable_hash(row)}"
        examples.append(
            {
                "example_id": example_id,
                "split": deterministic_split(example_id, benchmark=False),
                "benchmark_protein": "False",
                "example_type": "monomorphic_mmcif_control",
                "label_source": "mmcif_shard_grammar_soft_control",
                "label_mapping_status": "residue_window_token_from_mmcif_shard_tokenization",
                "source_format": "mmCIF",
                "source_mmcif_paths": mmcif_path,
                "mmcif_resolution_status": "available" if Path(mmcif_path).exists() else "missing",
                "protein": row.get("source_structure", ""),
                "uniprot_id": "",
                "processed_segment": f"{pdb_id}_{chain_id}_{row.get('residue_start', '')}_{row.get('residue_end', '')}",
                "segment_start": row.get("residue_start", ""),
                "segment_end": row.get("residue_end", ""),
                "chain_id": chain_id,
                "pdb_chain_refs": f"{pdb_id}_{chain_id}",
                "state_pair": "",
                "state_or_basin_label": row.get("basin_id", "control_basin"),
                "context_id": "mmcif_geometry_control",
                "context_category": "monomorphic_control",
                "context_fingerprint": row.get("context_signature", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "shard_sentence": token,
                "residue_shard_labels": " ".join([token] * len(sequence)),
                "sentence_token_count": 1,
                "occupancy_target": vector_to_string(soft_control_occupancy()),
                "topology_target": "basin-like",
                "grammar_score": "",
                "bridge_markers": "",
                "branch_markers": "",
                "insertion_code_policy": "pdbx_PDB_ins_code_preserved_in_canonical_mmcif_source",
                "altloc_policy": "mmcif_altloc_available_to_upstream_parser; this row stores selected shard token only",
                "context_vector": vector_to_string([0.0] * len(CONTEXT_FEATURES)),
                "example_weight": 0.35,
            }
        )
    return examples


def build_residue_exact_window_examples(
    *,
    residue_exact_dir: Path,
    limit: int,
) -> list[dict[str, object]]:
    window_rows = read_csv(residue_exact_dir / "residue_window_shard_labels.csv")
    examples: list[dict[str, object]] = []
    accepted = {
        "residue_exact_mmcif_verified",
        "residue_exact_with_missing_positions",
    }
    for row in window_rows:
        if row.get("label_status", "") not in accepted:
            continue
        sequence = row.get("observed_sequence", "") or row.get("source_sequence", "")
        token = row.get("compact_token", "")
        if not sequence or not token or token == "F00-S00":
            continue
        topology = row.get("topology_label", "") or "basin-like"
        source = row.get("source", "")
        example_id = f"residue_exact_{row.get('window_id') or stable_hash(row)}"
        is_switch_window = source == "fold_switch_geometry_recovery" or topology in {"branch-like", "bridge-like"}
        status = row.get("label_status", "")
        weight = 3.0 if status == "residue_exact_mmcif_verified" else 1.2
        if is_switch_window:
            weight *= 2.0
        examples.append(
            {
                "example_id": example_id,
                "split": deterministic_split(example_id, benchmark=False),
                "benchmark_protein": "False",
                "example_type": "residue_exact_window_shard",
                "label_source": "residue_exact_mmcif_shard_labels",
                "label_mapping_status": status,
                "source_format": "mmCIF",
                "source_mmcif_paths": row.get("source_mmcif_path", ""),
                "mmcif_resolution_status": "available",
                "protein": f"{row.get('pdb_id', '')}_{row.get('chain_id', '')}",
                "uniprot_id": "",
                "processed_segment": f"{row.get('pdb_id', '')}_{row.get('chain_id', '')}_{row.get('residue_start', '')}_{row.get('residue_end', '')}",
                "segment_start": row.get("residue_start", ""),
                "segment_end": row.get("residue_end", ""),
                "chain_id": row.get("chain_id", ""),
                "pdb_chain_refs": f"{row.get('pdb_id', '')}_{row.get('chain_id', '')}",
                "state_pair": "",
                "state_or_basin_label": row.get("basin_id", ""),
                "context_id": row.get("context_signature", "") or "residue_exact_mmcif",
                "context_category": "residue_exact_geometry",
                "context_fingerprint": row.get("context_signature", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "shard_sentence": token,
                "residue_shard_labels": " ".join([token] * len(sequence)),
                "sentence_token_count": 1,
                "occupancy_target": vector_to_string(topology_soft_occupancy(topology)),
                "topology_target": topology if topology in TOPOLOGY_LABELS else "ambiguous",
                "grammar_score": "",
                "bridge_markers": token if topology in {"bridge-like", "branch-like"} else "",
                "branch_markers": token if topology == "branch-like" else "",
                "insertion_code_policy": row.get("insertion_code_policy", "auth_seq_id plus insertion code retained"),
                "altloc_policy": row.get("altloc_policy", "mmCIF altloc retained in source mapping"),
                "context_vector": vector_to_string([0.0] * len(CONTEXT_FEATURES)),
                "example_weight": weight,
            }
        )
        if limit and len(examples) >= limit:
            break
    return examples


def build_training_examples(args: argparse.Namespace) -> tuple[list[dict[str, object]], dict[str, dict[str, str]]]:
    language_rows = read_csv(args.language_atlas_dir / "peg_protein_language_atlas.csv")
    score_rows = read_csv(args.language_atlas_dir / "shard_sentence_scores.csv")
    sentence_rows = read_csv(args.language_atlas_dir / "state_shard_sentences.csv")
    same_sequence_rows = read_csv(args.same_sequence_dir / "same_sequence_shard_manifest.csv")
    shard_rows = read_csv(args.shard_grammar_dir / "shard_tokenization_manifest.csv")
    pair_to_token, token_meta = load_compact_token_map(args.language_atlas_dir / "grammar_space_2156_analysis.csv")

    score_by_id = {row.get("sentence_id", ""): row for row in score_rows}
    sentence_by_id = {row.get("sentence_id", ""): row for row in sentence_rows}
    sequence_exact, sequence_by_context, sequence_by_protein = sequence_rows_by_key(same_sequence_rows)

    examples: list[dict[str, object]] = []
    if not args.disable_residue_exact and args.residue_exact_limit:
        examples.extend(
            build_residue_exact_window_examples(
                residue_exact_dir=args.residue_exact_dir,
                limit=args.residue_exact_limit,
            )
        )
    examples.extend(
        build_state_sentence_examples(
            language_rows=language_rows,
            score_by_id=score_by_id,
            sentence_by_id=sentence_by_id,
            sequence_exact=sequence_exact,
            sequence_by_context=sequence_by_context,
            sequence_by_protein=sequence_by_protein,
            mmcif_dir=args.mmcif_dir,
        )
    )
    if args.same_sequence_limit:
        examples.extend(
            build_same_sequence_context_examples(
                sequence_rows=same_sequence_rows,
                pair_to_token=pair_to_token,
                mmcif_dir=args.mmcif_dir,
                limit=args.same_sequence_limit,
            )
        )
    if args.control_limit:
        examples.extend(
            build_monomorphic_control_examples(
                shard_rows=shard_rows,
                pair_to_token=pair_to_token,
                mmcif_dir=args.mmcif_dir,
                limit=args.control_limit,
            )
        )
    return examples, token_meta


def build_vocabs(examples: list[dict[str, object]], token_meta: dict[str, dict[str, str]]) -> dict[str, Any]:
    aa_to_id = {token: index for index, token in enumerate(AA_SPECIALS)}
    for aa in AA_ALPHABET:
        aa_to_id[aa] = len(aa_to_id)
    token_to_id = {token: index for index, token in enumerate(TOKEN_SPECIALS)}
    for token in sorted(token_meta):
        if token not in token_to_id:
            token_to_id[token] = len(token_to_id)
    for row in examples:
        for token in split_words(row.get("residue_shard_labels")) + split_words(row.get("shard_sentence")):
            if token not in token_to_id:
                token_to_id[token] = len(token_to_id)
    topology_to_id = {label: index for index, label in enumerate(TOPOLOGY_LABELS)}
    return {
        "aa_to_id": aa_to_id,
        "token_to_id": token_to_id,
        "topology_to_id": topology_to_id,
        "basin_labels": list(BASIN_LABELS),
        "context_features": list(CONTEXT_FEATURES),
        "token_metadata": token_meta,
    }


def encode_sequence(sequence: object, aa_to_id: dict[str, int], max_len: int) -> list[int]:
    unk = aa_to_id["[UNK]"]
    values = [aa_to_id.get(aa.upper(), unk) for aa in str(sequence or "")[:max_len]]
    return values


def encode_token_labels(labels: object, token_to_id: dict[str, int], max_len: int) -> list[int]:
    unk = token_to_id["[UNK]"]
    return [token_to_id.get(token, unk) for token in split_words(labels)[:max_len]]


def parse_float_vector(text: object, expected: int) -> list[float]:
    values: list[float] = []
    for part in str(text or "").split():
        try:
            values.append(float(part))
        except ValueError:
            values.append(0.0)
    values = values[:expected]
    if len(values) < expected:
        values.extend([0.0] * (expected - len(values)))
    return values


class SequenceShardDataset:
    def __init__(self, rows: list[dict[str, object]], vocabs: dict[str, Any], max_len: int):
        self.rows = rows
        self.vocabs = vocabs
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        return {
            "row": row,
            "aa_ids": encode_sequence(row.get("sequence"), self.vocabs["aa_to_id"], self.max_len),
            "token_ids": encode_token_labels(row.get("residue_shard_labels"), self.vocabs["token_to_id"], self.max_len),
            "sentence_token_ids": [
                self.vocabs["token_to_id"].get(token, self.vocabs["token_to_id"]["[UNK]"])
                for token in split_words(row.get("shard_sentence"))
            ],
            "occupancy": parse_float_vector(row.get("occupancy_target"), len(BASIN_LABELS)),
            "topology_id": self.vocabs["topology_to_id"].get(str(row.get("topology_target", "")), self.vocabs["topology_to_id"]["ambiguous"]),
            "context_vector": parse_float_vector(row.get("context_vector"), len(CONTEXT_FEATURES)),
            "example_weight": row_float(row, "example_weight", 1.0),
        }


def make_collate(torch: Any, vocabs: dict[str, Any], max_len: int):
    pad_aa = vocabs["aa_to_id"]["[PAD]"]
    pad_token = vocabs["token_to_id"]["[PAD]"]
    vocab_size = len(vocabs["token_to_id"])

    def collate(records: list[dict[str, object]]) -> dict[str, Any]:
        batch = len(records)
        aa_ids = torch.full((batch, max_len), pad_aa, dtype=torch.long)
        token_ids = torch.full((batch, max_len), pad_token, dtype=torch.long)
        mask = torch.zeros((batch, max_len), dtype=torch.float32)
        sentence_targets = torch.zeros((batch, vocab_size), dtype=torch.float32)
        occupancy = torch.zeros((batch, len(BASIN_LABELS)), dtype=torch.float32)
        topology = torch.zeros(batch, dtype=torch.long)
        context = torch.zeros((batch, len(CONTEXT_FEATURES)), dtype=torch.float32)
        weights = torch.ones(batch, dtype=torch.float32)
        rows = []
        for row_index, record in enumerate(records):
            aa = record["aa_ids"][:max_len]
            labels = record["token_ids"][:max_len]
            length = min(len(aa), len(labels), max_len)
            if length:
                aa_ids[row_index, :length] = torch.tensor(aa[:length], dtype=torch.long)
                token_ids[row_index, :length] = torch.tensor(labels[:length], dtype=torch.long)
                mask[row_index, :length] = 1.0
            for token_id in record["sentence_token_ids"]:
                if 0 <= int(token_id) < vocab_size:
                    sentence_targets[row_index, int(token_id)] = 1.0
            occupancy[row_index] = torch.tensor(record["occupancy"], dtype=torch.float32)
            topology[row_index] = int(record["topology_id"])
            context[row_index] = torch.tensor(record["context_vector"], dtype=torch.float32)
            weights[row_index] = float(record["example_weight"])
            rows.append(record["row"])
        return {
            "aa_ids": aa_ids,
            "token_ids": token_ids,
            "mask": mask,
            "sentence_targets": sentence_targets,
            "occupancy": occupancy,
            "topology": topology,
            "context": context,
            "weights": weights,
            "rows": rows,
        }

    return collate


def build_model_class(torch: Any, nn: Any):
    class SequenceShardStateModel(nn.Module):
        def __init__(
            self,
            *,
            aa_vocab_size: int,
            token_vocab_size: int,
            topology_size: int,
            context_size: int,
            max_len: int,
            d_model: int,
            n_heads: int,
            n_layers: int,
            dropout: float,
        ):
            super().__init__()
            self.max_len = max_len
            self.aa_embed = nn.Embedding(aa_vocab_size, d_model)
            self.pos_embed = nn.Embedding(max_len, d_model)
            self.context_proj = nn.Linear(context_size, d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.token_head = nn.Linear(d_model, token_vocab_size)
            self.sentence_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, token_vocab_size))
            self.occupancy_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, len(BASIN_LABELS)))
            self.topology_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, topology_size))

        def forward(self, aa_ids: Any, mask: Any, context: Any) -> dict[str, Any]:
            batch, length = aa_ids.shape
            positions = torch.arange(length, device=aa_ids.device).unsqueeze(0).expand(batch, length)
            x = self.aa_embed(aa_ids) + self.pos_embed(positions)
            x = x + self.context_proj(context).unsqueeze(1)
            padding_mask = mask <= 0
            encoded = self.encoder(x, src_key_padding_mask=padding_mask)
            masked = encoded * mask.unsqueeze(-1)
            pooled = masked.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            return {
                "token_logits": self.token_head(encoded),
                "sentence_logits": self.sentence_head(pooled),
                "occupancy_logits": self.occupancy_head(pooled),
                "topology_logits": self.topology_head(pooled),
            }

    return SequenceShardStateModel


def move_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if key == "rows":
            moved[key] = value
        elif hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def weighted_mean(losses: Any, weights: Any) -> Any:
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)


def compute_loss(torch: Any, batch: dict[str, Any], out: dict[str, Any], args: argparse.Namespace) -> tuple[Any, dict[str, float]]:
    import torch.nn.functional as F

    token_logits = out["token_logits"]
    batch_size, length, vocab_size = token_logits.shape
    token_losses = F.cross_entropy(
        token_logits.reshape(batch_size * length, vocab_size),
        batch["token_ids"].reshape(batch_size * length),
        reduction="none",
        ignore_index=0,
        label_smoothing=args.label_smoothing,
    ).reshape(batch_size, length)
    token_per_example = (token_losses * batch["mask"]).sum(dim=1) / batch["mask"].sum(dim=1).clamp_min(1.0)
    token_loss = weighted_mean(token_per_example, batch["weights"])

    sentence_bce = F.binary_cross_entropy_with_logits(
        out["sentence_logits"], batch["sentence_targets"], reduction="none"
    ).mean(dim=1)
    sentence_loss = weighted_mean(sentence_bce, batch["weights"])

    target_occ = batch["occupancy"] / batch["occupancy"].sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
    occupancy_loss = F.kl_div(F.log_softmax(out["occupancy_logits"], dim=-1), target_occ, reduction="batchmean")

    topology_weight = getattr(args, "_topology_class_weights", None)
    topology_losses = F.cross_entropy(
        out["topology_logits"],
        batch["topology"],
        reduction="none",
        label_smoothing=args.label_smoothing,
        weight=topology_weight,
    )
    topology_loss = weighted_mean(topology_losses, batch["weights"])

    token_probs = F.softmax(token_logits, dim=-1)
    if length > 1:
        smooth_losses = ((token_probs[:, 1:, :] - token_probs[:, :-1, :]) ** 2).mean(dim=-1)
        smooth_mask = batch["mask"][:, 1:] * batch["mask"][:, :-1]
        smoothness_loss = (smooth_losses * smooth_mask).sum() / smooth_mask.sum().clamp_min(1.0)
    else:
        smoothness_loss = token_logits.sum() * 0.0
    entropy = -(token_probs * token_probs.clamp_min(1e-8).log()).sum(dim=-1)
    entropy_loss = -((entropy * batch["mask"]).sum() / batch["mask"].sum().clamp_min(1.0))

    total = (
        args.lambda_token * token_loss
        + args.lambda_sentence * sentence_loss
        + args.lambda_occupancy * occupancy_loss
        + args.lambda_topology * topology_loss
        + args.lambda_smoothness * smoothness_loss
        + args.lambda_entropy * entropy_loss
    )
    metrics = {
        "loss": float(total.detach().cpu()),
        "token_loss": float(token_loss.detach().cpu()),
        "sentence_loss": float(sentence_loss.detach().cpu()),
        "occupancy_loss": float(occupancy_loss.detach().cpu()),
        "topology_loss": float(topology_loss.detach().cpu()),
        "smoothness_loss": float(smoothness_loss.detach().cpu()),
        "entropy_loss": float(entropy_loss.detach().cpu()),
    }
    return total, metrics


def train_model(
    *,
    examples: list[dict[str, object]],
    vocabs: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[Any, dict[str, Any], list[dict[str, object]]]:
    torch, nn, DataLoader = require_torch()
    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_class = build_model_class(torch, nn)
    model = model_class(
        aa_vocab_size=len(vocabs["aa_to_id"]),
        token_vocab_size=len(vocabs["token_to_id"]),
        topology_size=len(vocabs["topology_to_id"]),
        context_size=len(CONTEXT_FEATURES),
        max_len=args.max_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)

    collate = make_collate(torch, vocabs, args.max_len)
    split_rows = {
        split: [row for row in examples if row.get("split") == split]
        for split in ("train", "val", "test")
    }
    train_rows = split_rows["train"]
    if not train_rows:
        raise RuntimeError("No training rows were generated.")
    topo_counts = Counter(str(row.get("topology_target", "ambiguous")) for row in train_rows)
    topo_weights = []
    train_total = max(1, sum(topo_counts.values()))
    for label in TOPOLOGY_LABELS:
        count = max(1, topo_counts[label])
        topo_weights.append(train_total / (len(TOPOLOGY_LABELS) * count))
    mean_weight = sum(topo_weights) / max(1, len(topo_weights))
    topo_weights = [min(8.0, value / max(mean_weight, 1e-6)) for value in topo_weights]
    args._topology_class_weights = torch.tensor(topo_weights, dtype=torch.float32, device=device)
    train_loader = DataLoader(
        SequenceShardDataset(train_rows, vocabs, args.max_len),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        SequenceShardDataset(split_rows["val"] or split_rows["test"] or train_rows[: min(64, len(train_rows))], vocabs, args.max_len),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    history: list[dict[str, object]] = []
    best_val = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sums: Counter = Counter()
        train_batches = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch["aa_ids"], batch["mask"], batch["context"])
            loss, metrics = compute_loss(torch, batch, out, args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_sums.update(metrics)
            train_batches += 1
        model.eval()
        val_sums: Counter = Counter()
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = move_batch(batch, device)
                out = model(batch["aa_ids"], batch["mask"], batch["context"])
                _loss, metrics = compute_loss(torch, batch, out, args)
                val_sums.update(metrics)
                val_batches += 1
        row = {
            "epoch": epoch,
            **{f"train_{key}": value / max(1, train_batches) for key, value in train_sums.items()},
            **{f"val_{key}": value / max(1, val_batches) for key, value in val_sums.items()},
        }
        history.append(row)
        if row.get("val_loss", float("inf")) < best_val:
            best_val = float(row["val_loss"])
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocabs": vocabs,
        "config": {
            "max_len": args.max_len,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "dropout": args.dropout,
            "context_features": list(CONTEXT_FEATURES),
            "basin_labels": list(BASIN_LABELS),
            "topology_labels": list(TOPOLOGY_LABELS),
        },
        "history": history,
    }
    torch.save(checkpoint, out_dir / "sequence_shard_state_model.pt")
    return model, {"device": device, "history": history}, history


def top_k_from_probs(probs: Any, id_to_label: dict[int, str], k: int) -> list[dict[str, object]]:
    values, indices = probs.topk(min(k, probs.shape[-1]))
    return [
        {"label": id_to_label.get(int(index), "[UNK]"), "probability": float(value)}
        for value, index in zip(values.detach().cpu().tolist(), indices.detach().cpu().tolist())
    ]


def token_topology_label(token: str, vocabs: dict[str, Any]) -> str:
    meta = vocabs.get("token_metadata", {}).get(token, {})
    text = " ".join(str(meta.get(key, "")) for key in ("state_role", "topology_class", "grammar_space_interpretation")).lower()
    if "branch" in text or "branched" in text:
        return "branch-like"
    if "bridge" in text:
        return "bridge-like"
    if "basin" in text or "observed" in text or "hub" in text:
        return "basin-like"
    return "ambiguous"


def fused_topology_distribution(
    *,
    sentence_probs: Any,
    topology_probs: Any,
    id_to_token: dict[int, str],
    topology_to_id: dict[str, int],
    vocabs: dict[str, Any],
    top_n: int = 5,
) -> dict[str, float]:
    values, indices = sentence_probs.topk(min(top_n, sentence_probs.shape[-1]))
    grammar_scores = {label: 0.0 for label in TOPOLOGY_LABELS}
    for rank, (value, index) in enumerate(zip(values.detach().cpu().tolist(), indices.detach().cpu().tolist()), start=1):
        token = id_to_token.get(int(index), "[UNK]")
        label = token_topology_label(token, vocabs)
        grammar_scores[label] += float(value) / rank
    grammar_total = sum(grammar_scores.values())
    if grammar_total <= 0:
        grammar_scores["ambiguous"] = 1.0
        grammar_total = 1.0
    grammar_scores = {label: score / grammar_total for label, score in grammar_scores.items()}
    output: dict[str, float] = {}
    for label in TOPOLOGY_LABELS:
        idx = topology_to_id[label]
        neural_value = float(topology_probs[idx].detach().cpu())
        output[label] = 0.25 * neural_value + 0.75 * grammar_scores[label]
    total = sum(output.values())
    return {label: value / total for label, value in output.items()}


def predict_rows(
    *,
    model: Any,
    rows: list[dict[str, object]],
    vocabs: dict[str, Any],
    args: argparse.Namespace,
    device: str,
) -> list[dict[str, object]]:
    torch, _nn, DataLoader = require_torch()
    import torch.nn.functional as F

    model.eval()
    id_to_token = {index: token for token, index in vocabs["token_to_id"].items()}
    id_to_topology = {index: label for label, index in vocabs["topology_to_id"].items()}
    topology_to_id = vocabs["topology_to_id"]
    collate = make_collate(torch, vocabs, args.max_len)
    loader = DataLoader(SequenceShardDataset(rows, vocabs, args.max_len), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    outputs: list[dict[str, object]] = []
    with torch.no_grad():
        for batch in loader:
            raw_rows = batch["rows"]
            batch = move_batch(batch, device)
            out = model(batch["aa_ids"], batch["mask"], batch["context"])
            token_probs = F.softmax(out["token_logits"], dim=-1)
            sentence_probs = torch.sigmoid(out["sentence_logits"])
            occupancy_probs = F.softmax(out["occupancy_logits"], dim=-1)
            topology_probs = F.softmax(out["topology_logits"], dim=-1)
            for index, row in enumerate(raw_rows):
                length = min(int(row.get("sequence_length", 0) or 0), args.max_len)
                per_residue = []
                for residue_idx in range(length):
                    per_residue.append(
                        {
                            "residue_index": residue_idx + 1,
                            "aa": str(row.get("sequence", ""))[residue_idx] if residue_idx < len(str(row.get("sequence", ""))) else "",
                            "top_tokens": top_k_from_probs(token_probs[index, residue_idx], id_to_token, args.prediction_top_k),
                        }
                    )
                sentence_top = top_k_from_probs(sentence_probs[index], id_to_token, args.sentence_top_k)
                occupancy = {
                    label: float(occupancy_probs[index, basin_idx].detach().cpu())
                    for basin_idx, label in enumerate(BASIN_LABELS)
                }
                topology = {
                    id_to_topology[topo_idx]: float(topology_probs[index, topo_idx].detach().cpu())
                    for topo_idx in range(len(id_to_topology))
                }
                fused_topology = fused_topology_distribution(
                    sentence_probs=sentence_probs[index],
                    topology_probs=topology_probs[index],
                    id_to_token=id_to_token,
                    topology_to_id=topology_to_id,
                    vocabs=vocabs,
                    top_n=min(args.sentence_top_k, 5),
                )
                outputs.append(
                    {
                        "example_id": row.get("example_id", ""),
                        "protein": row.get("protein", ""),
                        "uniprot_id": row.get("uniprot_id", ""),
                        "context_id": row.get("context_id", ""),
                        "state_pair": row.get("state_pair", ""),
                        "sequence_length": row.get("sequence_length", ""),
                        "source_format": row.get("source_format", ""),
                        "source_mmcif_paths": row.get("source_mmcif_paths", ""),
                        "label_mapping_status": row.get("label_mapping_status", ""),
                        "per_residue_shard_probabilities": per_residue,
                        "top_shard_sentence_tokens": sentence_top,
                        "state_occupancy": occupancy,
                        "topology_class_probabilities": topology,
                        "grammar_fused_topology_class_probabilities": fused_topology,
                        "representative_state_identifiers": split_semicolon(row.get("state_pair"))[:5],
                    }
                )
    return outputs


def evaluate_predictions(
    *,
    model: Any,
    rows: list[dict[str, object]],
    vocabs: dict[str, Any],
    args: argparse.Namespace,
    device: str,
) -> list[dict[str, object]]:
    torch, _nn, DataLoader = require_torch()
    import torch.nn.functional as F

    if not rows:
        return []
    model.eval()
    id_to_token = {index: token for token, index in vocabs["token_to_id"].items()}
    id_to_topology = {index: label for label, index in vocabs["topology_to_id"].items()}
    topology_to_id = vocabs["topology_to_id"]
    collate = make_collate(torch, vocabs, args.max_len)
    loader = DataLoader(SequenceShardDataset(rows, vocabs, args.max_len), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    totals: dict[str, Counter] = defaultdict(Counter)
    per_rows: list[dict[str, object]] = []
    with torch.no_grad():
        for batch in loader:
            raw_rows = batch["rows"]
            batch = move_batch(batch, device)
            out = model(batch["aa_ids"], batch["mask"], batch["context"])
            token_probs = F.softmax(out["token_logits"], dim=-1)
            sentence_probs = torch.sigmoid(out["sentence_logits"])
            occ_probs = F.softmax(out["occupancy_logits"], dim=-1)
            topo_probs = F.softmax(out["topology_logits"], dim=-1)
            top3 = token_probs.topk(min(3, token_probs.shape[-1]), dim=-1).indices
            token_top1 = token_probs.argmax(dim=-1)
            topo_pred = topo_probs.argmax(dim=-1)
            for idx, row in enumerate(raw_rows):
                mask = batch["mask"][idx] > 0
                labels = batch["token_ids"][idx]
                valid = mask & (labels != 0)
                token_count = int(valid.sum().detach().cpu())
                if token_count:
                    top1_hits = int((token_top1[idx][valid] == labels[valid]).sum().detach().cpu())
                    top3_hits = int((top3[idx][valid] == labels[valid].unsqueeze(-1)).any(dim=-1).sum().detach().cpu())
                else:
                    top1_hits = 0
                    top3_hits = 0
                true_tokens = set(split_words(row.get("shard_sentence")))
                pred_sentence_count = max(1, min(len(true_tokens), args.sentence_top_k))
                pred_ids = sentence_probs[idx].topk(pred_sentence_count).indices.detach().cpu().tolist()
                pred_tokens = {id_to_token.get(int(token_id), "[UNK]") for token_id in pred_ids}
                jaccard = len(true_tokens & pred_tokens) / max(1, len(true_tokens | pred_tokens))
                target_occ = batch["occupancy"][idx].detach().cpu()
                pred_occ = occ_probs[idx].detach().cpu()
                occupancy_mse = float(((target_occ - pred_occ) ** 2).mean())
                topo_target = int(batch["topology"][idx].detach().cpu())
                topo_hit = int(topo_pred[idx].detach().cpu()) == topo_target
                fused_topology = fused_topology_distribution(
                    sentence_probs=sentence_probs[idx],
                    topology_probs=topo_probs[idx],
                    id_to_token=id_to_token,
                    topology_to_id=topology_to_id,
                    vocabs=vocabs,
                    top_n=min(args.sentence_top_k, 5),
                )
                fused_pred_label = max(fused_topology, key=fused_topology.get)
                fused_hit = fused_pred_label == id_to_topology.get(topo_target, "")
                protein = str(row.get("protein", ""))
                for key in ("overall", protein):
                    totals[key]["examples"] += 1
                    totals[key]["token_total"] += token_count
                    totals[key]["token_top1_hits"] += top1_hits
                    totals[key]["token_top3_hits"] += top3_hits
                    totals[key]["sentence_jaccard_sum"] += jaccard
                    totals[key]["occupancy_mse_sum"] += occupancy_mse
                    totals[key]["topology_hits"] += int(topo_hit)
                    totals[key]["fused_topology_hits"] += int(fused_hit)
                per_rows.append(
                    {
                        "example_id": row.get("example_id", ""),
                        "protein": protein,
                        "context_id": row.get("context_id", ""),
                        "example_type": row.get("example_type", ""),
                        "token_top1_accuracy": top1_hits / max(1, token_count),
                        "token_top3_accuracy": top3_hits / max(1, token_count),
                        "sentence_jaccard": jaccard,
                        "occupancy_mse": occupancy_mse,
                        "topology_true": id_to_topology.get(topo_target, ""),
                        "topology_pred": id_to_topology.get(int(topo_pred[idx].detach().cpu()), ""),
                        "grammar_fused_topology_pred": fused_pred_label,
                        "topology_hit": str(topo_hit),
                        "grammar_fused_topology_hit": str(fused_hit),
                    }
                )
    summary: list[dict[str, object]] = []
    for group, counts in sorted(totals.items()):
        examples = counts["examples"]
        summary.append(
            {
                "group": group,
                "examples": int(examples),
                "token_top1_accuracy": counts["token_top1_hits"] / max(1, counts["token_total"]),
                "token_top3_accuracy": counts["token_top3_hits"] / max(1, counts["token_total"]),
                "sentence_recovery_jaccard": counts["sentence_jaccard_sum"] / max(1, examples),
                "occupancy_mse": counts["occupancy_mse_sum"] / max(1, examples),
                "topology_accuracy": counts["topology_hits"] / max(1, examples),
                "grammar_fused_topology_accuracy": counts["fused_topology_hits"] / max(1, examples),
            }
        )
    return summary + per_rows


def write_training_report(
    *,
    out_dir: Path,
    examples: list[dict[str, object]],
    history: list[dict[str, object]],
    eval_rows: list[dict[str, object]],
    metadata: dict[str, object],
) -> None:
    counts = Counter(str(row.get("example_type", "")) for row in examples)
    split_counts = Counter(str(row.get("split", "")) for row in examples)
    topology_counts = Counter(str(row.get("topology_target", "")) for row in examples)
    source_counts = Counter(str(row.get("label_mapping_status", "")) for row in examples)
    benchmark = [row for row in eval_rows if row.get("group") in ("overall", *TARGET_PROTEINS)]
    lines = [
        "# Sequence-to-shard-state predictor report",
        "",
        "## Scope",
        "",
        f"- Training rows: {len(examples)}",
        f"- Vocabulary shard tokens: {metadata.get('token_vocab_size')}",
        f"- Amino-acid vocabulary size: {metadata.get('aa_vocab_size')}",
        f"- Source format contract: mmCIF",
        f"- PEG front door changed: {metadata.get('front_door_changed')}",
        "",
        "## Example types",
        "",
    ]
    for label, count in counts.most_common():
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Splits", ""])
    for label, count in split_counts.most_common():
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Topology targets", ""])
    for label, count in topology_counts.most_common():
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Label mapping status", ""])
    for label, count in source_counts.most_common():
        lines.append(f"- {label}: {count}")
    if history:
        last = history[-1]
        lines.extend(
            [
                "",
                "## Last training epoch",
                "",
                f"- Epoch: {last.get('epoch')}",
                f"- Train loss: {float(last.get('train_loss', 0.0)):.4f}",
                f"- Validation loss: {float(last.get('val_loss', 0.0)):.4f}",
            ]
        )
    lines.extend(["", "## Validation protein metrics", ""])
    for row in benchmark:
        if "token_top1_accuracy" not in row or "group" not in row:
            continue
        lines.append(
            f"- {row['group']}: token top-1={float(row['token_top1_accuracy']):.3f}, "
            f"token top-3={float(row['token_top3_accuracy']):.3f}, "
            f"sentence Jaccard={float(row['sentence_recovery_jaccard']):.3f}, "
            f"occupancy MSE={float(row['occupancy_mse']):.4f}, "
            f"topology acc={float(row['topology_accuracy']):.3f}, "
            f"grammar-fused topology acc={float(row.get('grammar_fused_topology_accuracy', 0.0)):.3f}"
        )
    lines.extend(
        [
            "",
            "## Caveat",
            "",
            "The five validation proteins already carry ensemble-style shard sentences. "
            "Where residue-exact shard labels are not available, this first learner projects "
            "state-sentence tokens evenly over the processed segment and records that status per row. "
            "mmCIF remains the canonical coordinate source and the row-level mapping fields preserve chain, "
            "segment, insertion-code policy, and altloc policy for replacement with residue-exact labels.",
        ]
    )
    write_text(out_dir / "sequence_shard_state_training_report.md", "\n".join(lines) + "\n")


def vector_from_prediction(prediction: dict[str, object]) -> list[float]:
    occupancy = prediction.get("state_occupancy", {})
    if isinstance(occupancy, dict):
        return normalize_vector([float(occupancy.get(label, 0.0)) for label in BASIN_LABELS])
    return []


def labels_from_prediction(prediction: dict[str, object], key: str = "top_shard_sentence_tokens") -> list[str]:
    values = prediction.get(key, [])
    labels: list[str] = []
    if isinstance(values, list):
        for item in values:
            if isinstance(item, dict) and item.get("label"):
                labels.append(str(item["label"]))
    return labels


def entropy(values: list[float]) -> float:
    probs = normalize_vector(values)
    return -sum(value * math.log2(max(value, 1e-12)) for value in probs if value > 0)


def top_mass(values: list[float], k: int) -> float:
    return sum(sorted(values, reverse=True)[:k])


def prediction_by_example(predictions: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {str(pred.get("example_id", "")): pred for pred in predictions}


def calibration_rows(
    benchmark_rows: list[dict[str, object]],
    predictions: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], str]:
    pred_by_id = prediction_by_example(predictions)
    rows: list[dict[str, object]] = []
    bins: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for row in benchmark_rows:
        pred = pred_by_id.get(str(row.get("example_id", "")))
        if not pred:
            continue
        target = parse_float_vector(row.get("occupancy_target"), len(BASIN_LABELS))
        target = normalize_vector(target)
        predicted = vector_from_prediction(pred)
        if not predicted:
            continue
        pred_top_idx = max(range(len(predicted)), key=lambda idx: predicted[idx])
        true_top_idx = max(range(len(target)), key=lambda idx: target[idx])
        pred_conf = predicted[pred_top_idx]
        target_support = target[pred_top_idx]
        brier = sum((predicted[idx] - target[idx]) ** 2 for idx in range(len(BASIN_LABELS))) / len(BASIN_LABELS)
        mse = brier
        error = abs(pred_conf - target_support)
        bin_idx = min(9, int(pred_conf * 10))
        bins[bin_idx].append((pred_conf, target_support))
        rows.append(
            {
                "example_id": row.get("example_id", ""),
                "protein": row.get("protein", ""),
                "context_id": row.get("context_id", ""),
                "predicted_top_basin": BASIN_LABELS[pred_top_idx],
                "target_top_basin": BASIN_LABELS[true_top_idx],
                "top_basin_hit": str(pred_top_idx == true_top_idx),
                "predicted_top_confidence": f"{pred_conf:.6f}",
                "target_support_for_predicted_top": f"{target_support:.6f}",
                "occupancy_mse": f"{mse:.6f}",
                "brier_score": f"{brier:.6f}",
                "calibration_abs_error": f"{error:.6f}",
                "top1_state_mass": f"{top_mass(predicted, 1):.6f}",
                "top3_state_mass": f"{top_mass(predicted, 3):.6f}",
                "state_entropy": f"{entropy(predicted):.6f}",
                "confidence_bias": "overconfident" if pred_conf > target_support + 0.05 else ("underconfident" if target_support > pred_conf + 0.05 else "calibrated"),
            }
        )
    ece_parts = []
    total = sum(len(items) for items in bins.values())
    for bin_idx, items in sorted(bins.items()):
        if not items:
            continue
        avg_conf = sum(item[0] for item in items) / len(items)
        avg_support = sum(item[1] for item in items) / len(items)
        ece_parts.append((len(items) / max(1, total)) * abs(avg_conf - avg_support))
    summary = [
        {
            "metric": "occupancy_mse",
            "value": f"{sum(row_float(row, 'occupancy_mse') for row in rows) / max(1, len(rows)):.6f}",
        },
        {
            "metric": "brier_score",
            "value": f"{sum(row_float(row, 'brier_score') for row in rows) / max(1, len(rows)):.6f}",
        },
        {
            "metric": "expected_calibration_error",
            "value": f"{sum(ece_parts):.6f}",
        },
        {
            "metric": "mean_top3_state_mass",
            "value": f"{sum(row_float(row, 'top3_state_mass') for row in rows) / max(1, len(rows)):.6f}",
        },
        {
            "metric": "top_basin_accuracy",
            "value": f"{sum(1 for row in rows if row.get('top_basin_hit') == 'True') / max(1, len(rows)):.6f}",
        },
    ]
    bias_counts = Counter(str(row.get("confidence_bias", "")) for row in rows)
    report = [
        "# Ensemble calibration report",
        "",
        "## Summary",
        "",
    ]
    for item in summary:
        report.append(f"- {item['metric']}: {item['value']}")
    report.extend(["", "## Confidence bias", ""])
    for label, count in bias_counts.most_common():
        report.append(f"- {label}: {count}")
    report.extend(
        [
            "",
            "## Reading",
            "",
            "Calibration is evaluated against observed basin occupancy targets, not a single top-1 structure. "
            "The confidence bias column compares the predicted top basin probability against the target support for that same basin.",
        ]
    )
    return rows, summary, "\n".join(report) + "\n"


def state_recovery_rows(
    benchmark_rows: list[dict[str, object]],
    predictions: list[dict[str, object]],
) -> list[dict[str, object]]:
    pred_by_id = prediction_by_example(predictions)
    rows: list[dict[str, object]] = []
    for row in benchmark_rows:
        pred = pred_by_id.get(str(row.get("example_id", "")))
        if not pred:
            continue
        truth_tokens = split_words(row.get("shard_sentence"))
        truth_set = set(truth_tokens)
        pred_tokens = labels_from_prediction(pred)
        pred_set_top1 = set(pred_tokens[:1])
        pred_set_top3 = set(pred_tokens[:3])
        pred_set_top5 = set(pred_tokens[:5])
        fused = pred.get("grammar_fused_topology_class_probabilities", {})
        fused_label = max(fused, key=fused.get) if isinstance(fused, dict) and fused else ""
        topology_target = str(row.get("topology_target", ""))
        rows.append(
            {
                "example_id": row.get("example_id", ""),
                "protein": row.get("protein", ""),
                "context_id": row.get("context_id", ""),
                "truth_sentence": " ".join(truth_tokens),
                "predicted_sentence_top5": " ".join(pred_tokens[:5]),
                "top1_state_recovery": str(bool(truth_set & pred_set_top1)),
                "top3_state_recovery": str(bool(truth_set & pred_set_top3)),
                "top5_state_recovery": str(bool(truth_set & pred_set_top5)),
                "bridge_state_recovery": str(topology_target == "bridge-like" and fused_label == "bridge-like"),
                "branch_state_recovery": str(topology_target == "branch-like" and fused_label == "branch-like"),
                "target_topology": topology_target,
                "predicted_topology": fused_label,
            }
        )
    return rows


def predicted_transition_residues(pred: dict[str, object], vocabs: dict[str, Any]) -> tuple[set[int], dict[int, str]]:
    residues: set[int] = set()
    tokens_by_residue: dict[int, str] = {}
    for record in pred.get("per_residue_shard_probabilities", []):
        if not isinstance(record, dict):
            continue
        idx = int(record.get("residue_index", 0) or 0)
        top_tokens = record.get("top_tokens", [])
        if not idx or not isinstance(top_tokens, list) or not top_tokens:
            continue
        label = str(top_tokens[0].get("label", ""))
        tokens_by_residue[idx] = label
        if token_topology_label(label, vocabs) in {"branch-like", "bridge-like"}:
            residues.add(idx)
    return residues, tokens_by_residue


def truth_transition_residues(row: dict[str, object], vocabs: dict[str, Any]) -> tuple[set[int], dict[int, str]]:
    residues: set[int] = set()
    tokens_by_residue: dict[int, str] = {}
    for idx, token in enumerate(split_words(row.get("residue_shard_labels")), start=1):
        tokens_by_residue[idx] = token
        if token_topology_label(token, vocabs) in {"branch-like", "bridge-like"}:
            residues.add(idx)
    return residues, tokens_by_residue


def overlap_metrics(predicted: set[int], truth: set[int]) -> tuple[float, float, float]:
    if not predicted and not truth:
        return 1.0, 1.0, 1.0
    overlap = len(predicted & truth)
    precision = overlap / max(1, len(predicted))
    recall = overlap / max(1, len(truth))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


def fold_switch_accuracy_rows(
    benchmark_rows: list[dict[str, object]],
    predictions: list[dict[str, object]],
    vocabs: dict[str, Any],
) -> list[dict[str, object]]:
    pred_by_id = prediction_by_example(predictions)
    rows: list[dict[str, object]] = []
    for row in benchmark_rows:
        pred = pred_by_id.get(str(row.get("example_id", "")))
        if not pred:
            continue
        truth_res, truth_tokens = truth_transition_residues(row, vocabs)
        pred_res, pred_tokens = predicted_transition_residues(pred, vocabs)
        precision, recall, f1 = overlap_metrics(pred_res, truth_res)
        shared_indices = set(truth_tokens) & set(pred_tokens)
        shard_hits = sum(1 for idx in shared_indices if truth_tokens[idx] == pred_tokens[idx])
        shard_accuracy = shard_hits / max(1, len(shared_indices))
        rows.append(
            {
                "example_id": row.get("example_id", ""),
                "protein": row.get("protein", ""),
                "context_id": row.get("context_id", ""),
                "label_mapping_status": row.get("label_mapping_status", ""),
                "fold_switch_region_overlap": len(truth_res & pred_res),
                "fold_switch_region_precision": f"{precision:.6f}",
                "fold_switch_region_recall": f"{recall:.6f}",
                "fold_switch_region_f1": f"{f1:.6f}",
                "fold_switch_region_shard_accuracy": f"{shard_accuracy:.6f}",
                "truth_transition_residue_count": len(truth_res),
                "predicted_transition_residue_count": len(pred_res),
                "state_transition_agreement": "agreement" if f1 >= 0.5 and shard_accuracy >= 0.5 else "weak_or_missing",
            }
        )
    return rows


def sentence_multiplicity_rows(
    benchmark_rows: list[dict[str, object]],
    predictions: list[dict[str, object]],
) -> list[dict[str, object]]:
    pred_by_id = prediction_by_example(predictions)
    rows: list[dict[str, object]] = []
    for row in benchmark_rows:
        pred = pred_by_id.get(str(row.get("example_id", "")))
        if not pred:
            continue
        truth = set(split_words(row.get("shard_sentence")))
        pred_tokens = labels_from_prediction(pred)
        pred_set = set(pred_tokens[: max(1, min(5, len(pred_tokens)))])
        sentence_jaccard = len(truth & pred_set) / max(1, len(truth | pred_set))
        occupancy = vector_from_prediction(pred)
        multiplicity = sum(1 for value in occupancy if value >= 0.10)
        fused = pred.get("grammar_fused_topology_class_probabilities", {})
        fused_label = max(fused, key=fused.get) if isinstance(fused, dict) and fused else ""
        rows.append(
            {
                "example_id": row.get("example_id", ""),
                "protein": row.get("protein", ""),
                "context_id": row.get("context_id", ""),
                "truth_sentence": " ".join(sorted(truth)),
                "predicted_sentence_family": " ".join(pred_tokens[:5]),
                "sentence_jaccard": f"{sentence_jaccard:.6f}",
                "grammar_coherence": row.get("grammar_score", ""),
                "sentence_multiplicity": multiplicity,
                "target_topology": row.get("topology_target", ""),
                "predicted_topology": fused_label,
                "topology_class_accuracy": str(fused_label == row.get("topology_target", "")),
                "multiplicity_class": "single_sentence" if multiplicity <= 1 else ("multi_state_sentence" if multiplicity <= 3 else "branch_or_bridge_family"),
            }
        )
    return rows


def uncertainty_report(
    benchmark_rows: list[dict[str, object]],
    predictions: list[dict[str, object]],
) -> str:
    pred_by_id = prediction_by_example(predictions)
    rows = []
    for row in benchmark_rows:
        pred = pred_by_id.get(str(row.get("example_id", "")))
        if not pred:
            continue
        token_entropies = []
        for residue in pred.get("per_residue_shard_probabilities", []):
            probs = [float(item.get("probability", 0.0)) for item in residue.get("top_tokens", [])]
            if probs:
                token_entropies.append(entropy(probs))
        occupancy = vector_from_prediction(pred)
        target_occ = parse_float_vector(row.get("occupancy_target"), len(BASIN_LABELS))
        rows.append(
            {
                "protein": row.get("protein", ""),
                "token_entropy": sum(token_entropies) / max(1, len(token_entropies)),
                "state_entropy": entropy(occupancy),
                "plausible_state_count": sum(1 for value in occupancy if value >= 0.10),
                "target_state_count": sum(1 for value in target_occ if value >= 0.10),
            }
        )
    protein_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        protein_groups[str(row["protein"])].append(row)
    lines = [
        "# Uncertainty and coverage report",
        "",
        "## Overall",
        "",
        f"- Mean token entropy: {sum(row['token_entropy'] for row in rows) / max(1, len(rows)):.4f}",
        f"- Mean state entropy: {sum(row['state_entropy'] for row in rows) / max(1, len(rows)):.4f}",
        f"- Mean plausible state count: {sum(row['plausible_state_count'] for row in rows) / max(1, len(rows)):.3f}",
        f"- Mean target state count: {sum(row['target_state_count'] for row in rows) / max(1, len(rows)):.3f}",
        "",
        "## Protein-level coverage",
        "",
    ]
    for protein in TARGET_PROTEINS:
        group = protein_groups.get(protein, [])
        if not group:
            continue
        lines.append(
            f"- {protein}: state entropy {sum(row['state_entropy'] for row in group) / len(group):.3f}, "
            f"plausible states {sum(row['plausible_state_count'] for row in group) / len(group):.2f}, "
            f"target states {sum(row['target_state_count'] for row in group) / len(group):.2f}"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "High token entropy indicates uncertain residue-level shard placement. High state entropy indicates a broader predicted ensemble. "
            "The useful behavior for PEG is calibrated breadth: ensemble-rich proteins should retain multiple plausible states without assigning high probability to every basin.",
        ]
    )
    return "\n".join(lines) + "\n"


def peg_ensemble_score_rows(
    benchmark_rows: list[dict[str, object]],
    calibration: list[dict[str, object]],
    state_rows: list[dict[str, object]],
    fold_rows: list[dict[str, object]],
    sentence_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    cal_by_id = {str(row.get("example_id", "")): row for row in calibration}
    state_by_id = {str(row.get("example_id", "")): row for row in state_rows}
    fold_by_id = {str(row.get("example_id", "")): row for row in fold_rows}
    sent_by_id = {str(row.get("example_id", "")): row for row in sentence_rows}
    grouped: dict[str, list[float]] = defaultdict(list)
    detail_rows: list[dict[str, object]] = []
    for row in benchmark_rows:
        example_id = str(row.get("example_id", ""))
        state = state_by_id.get(example_id, {})
        fold = fold_by_id.get(example_id, {})
        sent = sent_by_id.get(example_id, {})
        cal = cal_by_id.get(example_id, {})
        top3 = 1.0 if state.get("top3_state_recovery") == "True" else 0.0
        bridge_branch = 1.0 if sent.get("topology_class_accuracy") == "True" else 0.0
        fold_f1 = row_float(fold, "fold_switch_region_f1")
        sentence = row_float(sent, "sentence_jaccard")
        calibration_score = max(0.0, 1.0 - min(1.0, row_float(cal, "calibration_abs_error") * 4.0))
        score = 0.25 * top3 + 0.20 * calibration_score + 0.20 * bridge_branch + 0.20 * fold_f1 + 0.15 * sentence
        protein = str(row.get("protein", ""))
        grouped[protein].append(score)
        detail_rows.append(
            {
                "protein": protein,
                "example_id": example_id,
                "context_id": row.get("context_id", ""),
                "state_recovery_component": f"{top3:.6f}",
                "calibration_component": f"{calibration_score:.6f}",
                "bridge_branch_component": f"{bridge_branch:.6f}",
                "fold_switch_region_component": f"{fold_f1:.6f}",
                "sentence_multiplicity_component": f"{sentence:.6f}",
                "peg_ensemble_score": f"{score:.6f}",
                "row_type": "example",
            }
        )
    summary: list[dict[str, object]] = []
    for protein in TARGET_PROTEINS:
        values = grouped.get(protein, [])
        if not values:
            continue
        summary.append(
            {
                "protein": protein,
                "example_id": "",
                "context_id": "",
                "state_recovery_component": "",
                "calibration_component": "",
                "bridge_branch_component": "",
                "fold_switch_region_component": "",
                "sentence_multiplicity_component": "",
                "peg_ensemble_score": f"{sum(values) / len(values):.6f}",
                "row_type": "protein_summary",
            }
        )
    return summary + detail_rows


def write_ensemble_quality_outputs(
    *,
    out_dir: Path,
    benchmark_rows: list[dict[str, object]],
    predictions: list[dict[str, object]],
    vocabs: dict[str, Any],
) -> dict[str, int]:
    calibration, calibration_summary, calibration_report = calibration_rows(benchmark_rows, predictions)
    state_rows = state_recovery_rows(benchmark_rows, predictions)
    fold_rows = fold_switch_accuracy_rows(benchmark_rows, predictions, vocabs)
    sentence_rows = sentence_multiplicity_rows(benchmark_rows, predictions)
    score_rows = peg_ensemble_score_rows(benchmark_rows, calibration, state_rows, fold_rows, sentence_rows)
    write_csv(out_dir / "ensemble_calibration_metrics.csv", calibration_summary + calibration)
    write_text(out_dir / "ensemble_calibration_report.md", calibration_report)
    write_csv(out_dir / "ensemble_state_recovery_benchmark.csv", state_rows)
    write_csv(out_dir / "fold_switch_ensemble_accuracy.csv", fold_rows)
    write_csv(out_dir / "sentence_multiplicity_benchmark.csv", sentence_rows)
    write_text(out_dir / "uncertainty_coverage_report.md", uncertainty_report(benchmark_rows, predictions))
    write_csv(out_dir / "peg_ensemble_score.csv", score_rows)
    return {
        "ensemble_calibration_rows": len(calibration),
        "state_recovery_rows": len(state_rows),
        "fold_switch_accuracy_rows": len(fold_rows),
        "sentence_multiplicity_rows": len(sentence_rows),
        "peg_ensemble_score_rows": len(score_rows),
    }


TRAINING_FIELDS = [
    "example_id",
    "split",
    "benchmark_protein",
    "example_type",
    "label_source",
    "label_mapping_status",
    "source_format",
    "source_mmcif_paths",
    "mmcif_resolution_status",
    "protein",
    "uniprot_id",
    "processed_segment",
    "segment_start",
    "segment_end",
    "chain_id",
    "pdb_chain_refs",
    "state_pair",
    "state_or_basin_label",
    "context_id",
    "context_category",
    "context_fingerprint",
    "sequence",
    "sequence_length",
    "shard_sentence",
    "residue_shard_labels",
    "sentence_token_count",
    "occupancy_target",
    "topology_target",
    "grammar_score",
    "bridge_markers",
    "branch_markers",
    "insertion_code_policy",
    "altloc_policy",
    "context_vector",
    "example_weight",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a sequence-to-shard-state multi-task PEG predictor.")
    parser.add_argument("--language-atlas-dir", type=Path, default=DEFAULT_LANGUAGE_ATLAS_DIR)
    parser.add_argument("--state-atlas-dir", type=Path, default=DEFAULT_STATE_ATLAS_DIR)
    parser.add_argument("--same-sequence-dir", type=Path, default=DEFAULT_SAME_SEQUENCE_DIR)
    parser.add_argument("--shard-grammar-dir", type=Path, default=DEFAULT_SHARD_GRAMMAR_DIR)
    parser.add_argument("--residue-exact-dir", type=Path, default=DEFAULT_RESIDUE_EXACT_DIR)
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_MMCIF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--residue-exact-limit", type=int, default=4500)
    parser.add_argument("--disable-residue-exact", action="store_true")
    parser.add_argument("--same-sequence-limit", type=int, default=2000)
    parser.add_argument("--control-limit", type=int, default=2500)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.04)
    parser.add_argument("--lambda-token", type=float, default=1.0)
    parser.add_argument("--lambda-sentence", type=float, default=0.35)
    parser.add_argument("--lambda-occupancy", type=float, default=0.55)
    parser.add_argument("--lambda-topology", type=float, default=0.45)
    parser.add_argument("--lambda-smoothness", type=float, default=0.03)
    parser.add_argument("--lambda-entropy", type=float, default=0.01)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--prediction-top-k", type=int, default=3)
    parser.add_argument("--sentence-top-k", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    examples, token_meta = build_training_examples(args)
    vocabs = build_vocabs(examples, token_meta)
    write_csv(args.out_dir / "sequence_shard_training_examples.csv", examples, TRAINING_FIELDS)
    benchmark_rows = [row for row in examples if row.get("protein") in TARGET_PROTEINS and row.get("example_type") == "state_shard_sentence"]
    residue_exact_eval_rows = [
        row
        for row in examples
        if row.get("example_type") == "residue_exact_window_shard" and row.get("split") in {"val", "test"}
    ][:1000]
    write_csv(args.out_dir / "sequence_shard_benchmark.csv", benchmark_rows, TRAINING_FIELDS)
    write_csv(args.out_dir / "residue_exact_eval_benchmark.csv", residue_exact_eval_rows, TRAINING_FIELDS)
    (args.out_dir / "sequence_shard_vocab.json").write_text(json.dumps(vocabs, indent=2, sort_keys=True), encoding="utf-8")

    history: list[dict[str, object]] = []
    eval_rows: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    train_info: dict[str, object] = {"device": "not_trained"}
    quality_counts: dict[str, int] = {}
    if not args.prepare_only:
        model, train_info, history = train_model(examples=examples, vocabs=vocabs, args=args, out_dir=args.out_dir)
        eval_rows = evaluate_predictions(model=model, rows=benchmark_rows, vocabs=vocabs, args=args, device=str(train_info["device"]))
        predictions = predict_rows(model=model, rows=benchmark_rows, vocabs=vocabs, args=args, device=str(train_info["device"]))
        residue_exact_eval = evaluate_predictions(
            model=model,
            rows=residue_exact_eval_rows,
            vocabs=vocabs,
            args=args,
            device=str(train_info["device"]),
        )
        eval_summary = [row for row in eval_rows if row.get("group")]
        eval_examples = [row for row in eval_rows if not row.get("group")]
        residue_exact_summary = [row for row in residue_exact_eval if row.get("group")]
        residue_exact_examples = [row for row in residue_exact_eval if not row.get("group")]
        write_csv(args.out_dir / "sequence_shard_eval_metrics.csv", eval_summary)
        write_csv(args.out_dir / "sequence_shard_eval_by_example.csv", eval_examples)
        write_csv(args.out_dir / "residue_exact_eval_metrics.csv", residue_exact_summary)
        write_csv(args.out_dir / "residue_exact_eval_by_example.csv", residue_exact_examples)
        write_jsonl(args.out_dir / "sequence_shard_predictions.jsonl", predictions)
        write_csv(args.out_dir / "sequence_shard_training_history.csv", history)
        quality_counts = write_ensemble_quality_outputs(
            out_dir=args.out_dir,
            benchmark_rows=benchmark_rows,
            predictions=predictions,
            vocabs=vocabs,
        )

    metadata = {
        "mission": "sequence_to_shard_state_predictor",
        "training_examples": len(examples),
        "benchmark_examples": len(benchmark_rows),
        "aa_vocab_size": len(vocabs["aa_to_id"]),
        "token_vocab_size": len(vocabs["token_to_id"]),
        "topology_labels": list(TOPOLOGY_LABELS),
        "basin_labels": list(BASIN_LABELS),
        "context_feature_count": len(CONTEXT_FEATURES),
        "source_format": "mmCIF",
        "front_door_changed": False,
        "trained": not args.prepare_only,
        "device": train_info.get("device", "not_trained"),
        "outputs": {
            "training_examples": str(args.out_dir / "sequence_shard_training_examples.csv"),
            "benchmark": str(args.out_dir / "sequence_shard_benchmark.csv"),
            "vocab": str(args.out_dir / "sequence_shard_vocab.json"),
            "model": str(args.out_dir / "sequence_shard_state_model.pt"),
            "predictions": str(args.out_dir / "sequence_shard_predictions.jsonl"),
            "eval_metrics": str(args.out_dir / "sequence_shard_eval_metrics.csv"),
            "eval_by_example": str(args.out_dir / "sequence_shard_eval_by_example.csv"),
            "residue_exact_eval_metrics": str(args.out_dir / "residue_exact_eval_metrics.csv"),
            "ensemble_calibration_metrics": str(args.out_dir / "ensemble_calibration_metrics.csv"),
            "ensemble_state_recovery_benchmark": str(args.out_dir / "ensemble_state_recovery_benchmark.csv"),
            "fold_switch_ensemble_accuracy": str(args.out_dir / "fold_switch_ensemble_accuracy.csv"),
            "sentence_multiplicity_benchmark": str(args.out_dir / "sentence_multiplicity_benchmark.csv"),
            "uncertainty_coverage_report": str(args.out_dir / "uncertainty_coverage_report.md"),
            "peg_ensemble_score": str(args.out_dir / "peg_ensemble_score.csv"),
            "report": str(args.out_dir / "sequence_shard_state_training_report.md"),
        },
        **quality_counts,
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_training_report(out_dir=args.out_dir, examples=examples, history=history, eval_rows=eval_rows, metadata=metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
