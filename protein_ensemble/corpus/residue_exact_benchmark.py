from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import gemmi


DEFAULT_SHARD_GRAMMAR_DIR = Path("data/psibelius_shard_grammar")
DEFAULT_LANGUAGE_ATLAS_DIR = Path("data/peg_protein_language_atlas")
DEFAULT_SEQUENCE_PREDICTOR_DIR = Path("data/peg_sequence_shard_state_predictor")
DEFAULT_MMCIF_DIR = Path("data/mmcif")
DEFAULT_OUT_DIR = Path("data/peg_residue_exact_structure_benchmark")

TARGET_PROTEINS = ("XCL1", "XRCC1", "SNCA", "BAX", "SNAP25")
BASIN_LABELS = ("A", "B", "C", "D", "E")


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


def row_int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value or "")))
    except ValueError:
        return default


def stable_hash(text: object) -> int:
    import hashlib

    return int(hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:12], 16)


def split_words(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").split() if part.strip()]


def split_semicolon(value: object) -> list[str]:
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def parse_range(text: object) -> tuple[int, int] | None:
    value = str(text or "").strip()
    match = re.search(r"(-?\d+)\s*[-:]\s*(-?\d+)", value)
    if not match:
        return None
    start, end = int(match.group(1)), int(match.group(2))
    if end < start:
        start, end = end, start
    return start, end


def mmcif_path_for_pdb(pdb_id: str, mmcif_dir: Path) -> Path:
    pdb = str(pdb_id or "").strip().lower()
    if len(pdb) != 4:
        return Path("")
    candidates = [
        mmcif_dir / pdb[1:3] / f"{pdb}.cif.gz",
        mmcif_dir / pdb[1:3] / f"{pdb}.cif",
        mmcif_dir / f"{pdb}.cif.gz",
        mmcif_dir / f"{pdb}.cif",
        mmcif_dir / f"{pdb.upper()}.cif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def one_letter(residue_name: str) -> str:
    info = gemmi.find_tabulated_residue(residue_name)
    letter = getattr(info, "one_letter_code", "X") or "X"
    if len(letter) != 1:
        return "X"
    return letter.upper()


def chain_residues_from_mmcif(path: Path, chain_id: str) -> list[dict[str, object]]:
    if not path or not path.exists() or not chain_id:
        return []
    try:
        structure = gemmi.read_structure(str(path))
    except Exception:
        return []
    if not structure:
        return []
    model = structure[0]
    chain = None
    for candidate in model:
        if candidate.name == chain_id:
            chain = candidate
            break
    if chain is None:
        return []
    residues: list[dict[str, object]] = []
    seen = set()
    for residue in chain:
        seqid = residue.seqid
        auth_seq_id = int(seqid.num)
        insertion_code = str(seqid.icode).strip()
        key = (auth_seq_id, insertion_code, residue.name)
        if key in seen:
            continue
        seen.add(key)
        residues.append(
            {
                "auth_seq_id": auth_seq_id,
                "insertion_code": insertion_code,
                "residue_name": residue.name,
                "aa": one_letter(residue.name),
            }
        )
    return residues


def load_compact_token_map(language_atlas_dir: Path) -> tuple[dict[tuple[str, str], str], dict[str, dict[str, str]]]:
    pair_to_token: dict[tuple[str, str], str] = {}
    token_meta: dict[str, dict[str, str]] = {}
    for row in iter_csv(language_atlas_dir / "grammar_space_2156_analysis.csv"):
        token = row.get("compact_token", "")
        family = row.get("family_id", "")
        subfamily = row.get("subfamily_id", "")
        if token:
            token_meta[token] = row
        if family and subfamily and token:
            pair_to_token[(family, subfamily)] = token
    return pair_to_token, token_meta


def token_topology_label(token: str, token_meta: dict[str, dict[str, str]]) -> str:
    meta = token_meta.get(token, {})
    text = " ".join(str(meta.get(key, "")) for key in ("state_role", "topology_class", "grammar_space_interpretation")).lower()
    if "branch" in text or "branched" in text:
        return "branch-like"
    if "bridge" in text:
        return "bridge-like"
    if "basin" in text or "observed" in text or "hub" in text:
        return "basin-like"
    return "ambiguous"


def token_from_row(row: dict[str, str], pair_to_token: dict[tuple[str, str], str]) -> str:
    return pair_to_token.get((row.get("generator_family", ""), row.get("generator_subfamily", "")), "F00-S00")


def selected_window_rows(args: argparse.Namespace, pair_to_token: dict[tuple[str, str], str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen = set()

    def add(row: dict[str, str], source_priority: str) -> None:
        pdb_id = row.get("pdb_id", "")
        chain_id = row.get("chain_id", "")
        if not pdb_id or not chain_id or ";" in chain_id:
            return
        start = row.get("residue_start", "") or row.get("requested_start", "")
        end = row.get("residue_end", "") or row.get("requested_end", "")
        key = (pdb_id.upper(), chain_id, start, end, row.get("shard_id", ""))
        if key in seen:
            return
        seen.add(key)
        out = dict(row)
        out["_selection_source"] = source_priority
        rows.append(out)

    for row in read_csv(Path("data/psibelius_fold_switch_geometry_recovery/fold_switch_residue_window_shards.csv")):
        add(row, "fold_switch_geometry_recovery")

    target_refs = set()
    for row in read_csv(args.sequence_predictor_dir / "sequence_shard_benchmark.csv"):
        for ref in split_semicolon(row.get("pdb_chain_refs")):
            if "_" in ref:
                pdb, chain = ref.split("_", 1)
                target_refs.add((pdb.upper(), chain))

    controls_added = 0
    for row in iter_csv(args.shard_grammar_dir / "shard_tokenization_manifest.csv"):
        pdb_id = row.get("pdb_id", "").upper()
        chain_id = row.get("chain_id", "")
        is_target = (pdb_id, chain_id) in target_refs
        is_fold_source = row.get("source", "").startswith("fold_switch")
        if is_target or is_fold_source or controls_added < args.max_control_windows:
            add(row, "benchmark_target_or_control" if is_target else row.get("source", "geometry_shards"))
            if not is_target and not is_fold_source:
                controls_added += 1
        if controls_added >= args.max_control_windows and len(rows) >= args.max_windows:
            break
    return rows[: args.max_windows]


def build_residue_exact_labels(
    *,
    rows: list[dict[str, str]],
    pair_to_token: dict[tuple[str, str], str],
    token_meta: dict[str, dict[str, str]],
    mmcif_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    window_rows: list[dict[str, object]] = []
    residue_rows: list[dict[str, object]] = []
    chain_cache: dict[tuple[str, str], list[dict[str, object]]] = {}
    for index, row in enumerate(rows, start=1):
        pdb_id = str(row.get("pdb_id", "")).upper()
        chain_id = str(row.get("chain_id", ""))
        start = row_int(row.get("residue_start") or row.get("requested_start"))
        end = row_int(row.get("residue_end") or row.get("requested_end"))
        if not pdb_id or not chain_id or not start or not end:
            continue
        if end < start:
            start, end = end, start
        path = Path(row.get("cif_path", "")) if row.get("cif_path") else mmcif_path_for_pdb(pdb_id, mmcif_dir)
        if not path.exists():
            path = mmcif_path_for_pdb(pdb_id, mmcif_dir)
        chain_key = (str(path), chain_id)
        if chain_key not in chain_cache:
            chain_cache[chain_key] = chain_residues_from_mmcif(path, chain_id)
        residues = [res for res in chain_cache[chain_key] if start <= int(res["auth_seq_id"]) <= end]
        token = token_from_row(row, pair_to_token)
        topology = token_topology_label(token, token_meta)
        window_id = f"exact_window_{stable_hash((pdb_id, chain_id, start, end, row.get('shard_id', ''), index)):012d}"
        expected_count = max(0, end - start + 1)
        observed_sequence = "".join(str(res["aa"]) for res in residues)
        source_sequence = str(row.get("sequence", ""))
        sequence_match = bool(source_sequence and source_sequence.upper() in observed_sequence.upper()) or bool(
            source_sequence and observed_sequence.upper() in source_sequence.upper()
        )
        status = "residue_exact_mmcif_verified" if residues else "mmcif_chain_or_range_missing"
        if residues and expected_count and len(residues) < expected_count:
            status = "residue_exact_with_missing_positions"
        window_rows.append(
            {
                "window_id": window_id,
                "source": row.get("_selection_source", row.get("source_dataset", row.get("source", ""))),
                "pdb_id": pdb_id,
                "chain_id": chain_id,
                "source_mmcif_path": str(path),
                "residue_start": start,
                "residue_end": end,
                "expected_residue_count": expected_count,
                "observed_residue_count": len(residues),
                "generator_family": row.get("generator_family", ""),
                "generator_subfamily": row.get("generator_subfamily", ""),
                "compact_token": token,
                "topology_label": topology,
                "shard_id": row.get("shard_id", ""),
                "basin_id": row.get("basin_id", row.get("source_basin_id", "")),
                "secondary_structure_signature": row.get("secondary_structure_signature", row.get("secondary_signature", "")),
                "torsion_signature": row.get("torsion_signature", ""),
                "contact_signature": row.get("contact_signature", ""),
                "context_signature": row.get("context_signature", ""),
                "observed_sequence": observed_sequence,
                "source_sequence": source_sequence,
                "sequence_match": str(sequence_match),
                "label_status": status,
                "insertion_code_policy": "auth_seq_id plus pdbx_PDB_ins_code retained per residue",
                "altloc_policy": "mmCIF altloc groups preserved in source; current label attaches to residue identity/window",
            }
        )
        for offset, residue in enumerate(residues, start=1):
            residue_rows.append(
                {
                    "window_id": window_id,
                    "pdb_id": pdb_id,
                    "chain_id": chain_id,
                    "source_mmcif_path": str(path),
                    "residue_index_in_window": offset,
                    "auth_seq_id": residue["auth_seq_id"],
                    "insertion_code": residue["insertion_code"],
                    "residue_name": residue["residue_name"],
                    "aa": residue["aa"],
                    "residue_level_shard_family": row.get("generator_family", ""),
                    "residue_level_shard_subfamily": row.get("generator_subfamily", ""),
                    "compact_token": token,
                    "topology_label": topology,
                    "shard_id": row.get("shard_id", ""),
                    "basin_id": row.get("basin_id", row.get("source_basin_id", "")),
                    "label_status": status,
                }
            )
    return window_rows, residue_rows


def prediction_jsonl_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_benchmark_manifest(args: argparse.Namespace) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen = set()

    def add(row: dict[str, object]) -> None:
        key = (row.get("benchmark_id"), row.get("protein_id"), row.get("state_pair"), row.get("context_id"))
        if key in seen:
            return
        seen.add(key)
        rows.append(row)

    for row in read_csv(Path("data/psibelius_switching_atlas_v2/switching_atlas_manifest.csv")):
        protein = row.get("protein_id", "")
        label = row.get("label", "")
        subclass = row.get("subclass", "")
        if label in {"positive", "context_sensitive", "ambiguous"} or "fold" in subclass or protein in TARGET_PROTEINS:
            add(
                {
                    "benchmark_id": row.get("atlas_id", f"switch_{stable_hash(row)}"),
                    "protein_id": protein,
                    "uniprot_id": "",
                    "benchmark_class": label or "switching_atlas",
                    "subclass": subclass,
                    "sequence": row.get("sequence", ""),
                    "sequence_length": row.get("sequence_length", ""),
                    "state_a": row.get("state_a", ""),
                    "state_b": row.get("state_b", ""),
                    "state_pair": row.get("state_pair", ""),
                    "context_id": row.get("context", ""),
                    "switching_region": row.get("switching_region", ""),
                    "source": row.get("source", "psibelius_switching_atlas_v2"),
                    "expected_state_count": "2" if row.get("state_b") else "1",
                }
            )

    for row in read_csv(args.sequence_predictor_dir / "sequence_shard_benchmark.csv"):
        add(
            {
                "benchmark_id": row.get("example_id", f"pegbench_{stable_hash(row)}"),
                "protein_id": row.get("protein", ""),
                "uniprot_id": row.get("uniprot_id", ""),
                "benchmark_class": "ensemble_rich_validation",
                "subclass": row.get("topology_target", ""),
                "sequence": row.get("sequence", ""),
                "sequence_length": row.get("sequence_length", ""),
                "state_a": "",
                "state_b": "",
                "state_pair": row.get("state_pair", ""),
                "context_id": row.get("context_id", ""),
                "switching_region": f"{row.get('segment_start', '')}-{row.get('segment_end', '')}",
                "source": "sequence_shard_state_predictor_benchmark",
                "expected_state_count": str(len(set(split_words(row.get("shard_sentence")))) or 1),
            }
        )

    for row in read_csv(Path("data/psibelius_precursor_control_validation/expanded_control_population.csv"))[:300]:
        add(
            {
                "benchmark_id": row.get("control_id", f"control_{stable_hash(row)}"),
                "protein_id": f"{row.get('pdb_id', '')}_{row.get('chain_id', '')}",
                "uniprot_id": "",
                "benchmark_class": "monomorphic_control",
                "subclass": row.get("control_evidence_type", ""),
                "sequence": row.get("sequence", ""),
                "sequence_length": row.get("residue_count", ""),
                "state_a": row.get("pdb_id", ""),
                "state_b": "",
                "state_pair": row.get("pdb_id", ""),
                "context_id": row.get("context_signature", ""),
                "switching_region": row.get("residue_window", ""),
                "source": "precursor_control_validation",
                "expected_state_count": "1",
            }
        )
    return rows


def collect_prediction_files(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    if not root.exists():
        return []
    output: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and any(path.name.lower().endswith(pattern) for pattern in patterns):
            output.append(path)
    return output


def build_external_prediction_table(args: argparse.Namespace, manifest: list[dict[str, object]]) -> list[dict[str, object]]:
    peg_predictions = prediction_jsonl_rows(args.sequence_predictor_dir / "sequence_shard_predictions.jsonl")
    peg_by_protein: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in peg_predictions:
        peg_by_protein[str(row.get("protein", ""))].append(row)

    af_like_files = []
    for root in (
        Path("data/peg_cf_random_blind_validation"),
        Path("data/human_candidate_context"),
        Path("data/human_candidate_structures_experimental_cached"),
    ):
        af_like_files.extend(collect_prediction_files(root, (".pdb", ".cif", ".npz", ".json")))
    boltz_files = []
    for root in (Path("data/boltz"), Path("data/boltz_predictions"), Path("data/external_structure_predictions")):
        boltz_files.extend(collect_prediction_files(root, (".pdb", ".cif", ".bcif", ".npz", ".json")))

    rows: list[dict[str, object]] = []
    proteins = sorted({str(row.get("protein_id", "")) for row in manifest if row.get("protein_id")})
    for protein in proteins:
        peg_rows = peg_by_protein.get(protein, [])
        if peg_rows:
            state_count = max(1, max(sum(1 for v in pred.get("state_occupancy", {}).values() if float(v) >= 0.10) for pred in peg_rows))
            confidence = sum(max(pred.get("state_occupancy", {}).values()) for pred in peg_rows) / max(1, len(peg_rows))
            rows.append(
                {
                    "protein_id": protein,
                    "predictor": "PEG_sequence_shard_state",
                    "prediction_status": "available",
                    "prediction_files": str(args.sequence_predictor_dir / "sequence_shard_predictions.jsonl"),
                    "predicted_state_count": state_count,
                    "confidence_metric": f"mean_top_occupancy={confidence:.4f}",
                    "ensemble_output": "state_occupancy_and_shard_language_jsonl",
                }
            )
        else:
            rows.append(
                {
                    "protein_id": protein,
                    "predictor": "PEG_sequence_shard_state",
                    "prediction_status": "missing_for_this_protein",
                    "prediction_files": "",
                    "predicted_state_count": 0,
                    "confidence_metric": "",
                    "ensemble_output": "",
                }
            )

        protein_af_files = [path for path in af_like_files if protein.lower().replace("-", "_") in str(path).lower()]
        rows.append(
            {
                "protein_id": protein,
                "predictor": "AlphaFold2_style_or_ColabFold",
                "prediction_status": "available" if protein_af_files else "missing",
                "prediction_files": ";".join(str(path) for path in protein_af_files[:25]),
                "predicted_state_count": len(protein_af_files) if protein_af_files else 0,
                "confidence_metric": "file_count_proxy",
                "ensemble_output": "single_or_seeded_structures" if protein_af_files else "",
            }
        )
        protein_boltz_files = [path for path in boltz_files if protein.lower().replace("-", "_") in str(path).lower()]
        rows.append(
            {
                "protein_id": protein,
                "predictor": "Boltz_style",
                "prediction_status": "available" if protein_boltz_files else "missing",
                "prediction_files": ";".join(str(path) for path in protein_boltz_files[:25]),
                "predicted_state_count": len(protein_boltz_files) if protein_boltz_files else 0,
                "confidence_metric": "file_count_proxy",
                "ensemble_output": "structure_predictions" if protein_boltz_files else "",
            }
        )
    return rows


def transition_residues_from_prediction(pred: dict[str, object], token_meta: dict[str, dict[str, str]]) -> set[int]:
    residues = set()
    for residue in pred.get("per_residue_shard_probabilities", []):
        top = residue.get("top_tokens", [])
        if not top:
            continue
        token = top[0].get("label", "")
        if token_topology_label(token, token_meta) in {"branch-like", "bridge-like"}:
            residues.add(int(residue.get("residue_index", 0)))
    return residues


def truth_residues_from_training_row(row: dict[str, str], token_meta: dict[str, dict[str, str]]) -> set[int]:
    residues = set()
    for index, token in enumerate(split_words(row.get("residue_shard_labels")), start=1):
        if token_topology_label(token, token_meta) in {"branch-like", "bridge-like"}:
            residues.add(index)
    return residues


def precision_recall(predicted: set[int], truth: set[int]) -> tuple[float, float, float]:
    if not predicted and not truth:
        return 1.0, 1.0, 1.0
    overlap = len(predicted & truth)
    precision = overlap / max(1, len(predicted))
    recall = overlap / max(1, len(truth))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return precision, recall, f1


def build_fold_switch_region_benchmark(
    args: argparse.Namespace, token_meta: dict[str, dict[str, str]]
) -> list[dict[str, object]]:
    training = {row.get("example_id", ""): row for row in read_csv(args.sequence_predictor_dir / "sequence_shard_benchmark.csv")}
    predictions = prediction_jsonl_rows(args.sequence_predictor_dir / "sequence_shard_predictions.jsonl")
    rows: list[dict[str, object]] = []
    for pred in predictions:
        example_id = str(pred.get("example_id", ""))
        truth_row = training.get(example_id)
        if not truth_row:
            continue
        truth = truth_residues_from_training_row(truth_row, token_meta)
        predicted = transition_residues_from_prediction(pred, token_meta)
        precision, recall, f1 = precision_recall(predicted, truth)
        rows.append(
            {
                "example_id": example_id,
                "protein_id": pred.get("protein", ""),
                "context_id": pred.get("context_id", ""),
                "label_mapping_status": truth_row.get("label_mapping_status", ""),
                "truth_transition_residue_count": len(truth),
                "predicted_transition_residue_count": len(predicted),
                "overlap_count": len(truth & predicted),
                "fold_switch_region_precision": f"{precision:.6f}",
                "fold_switch_region_recall": f"{recall:.6f}",
                "fold_switch_region_f1": f"{f1:.6f}",
                "state_transition_agreement": "agreement" if f1 >= 0.5 else "weak_or_missing",
            }
        )
    return rows


def build_ensemble_recovery_benchmark(
    manifest: list[dict[str, object]], external_predictions: list[dict[str, object]]
) -> list[dict[str, object]]:
    expected_by_protein: dict[str, int] = defaultdict(lambda: 1)
    class_by_protein: dict[str, str] = {}
    for row in manifest:
        protein = str(row.get("protein_id", ""))
        expected_by_protein[protein] = max(expected_by_protein[protein], row_int(row.get("expected_state_count"), 1))
        class_by_protein.setdefault(protein, str(row.get("benchmark_class", "")))
    rows: list[dict[str, object]] = []
    for pred in external_predictions:
        protein = str(pred.get("protein_id", ""))
        expected = expected_by_protein[protein]
        observed = row_int(pred.get("predicted_state_count"), 0)
        coverage = min(1.0, observed / max(1, expected))
        rows.append(
            {
                "protein_id": protein,
                "benchmark_class": class_by_protein.get(protein, ""),
                "predictor": pred.get("predictor", ""),
                "expected_state_count": expected,
                "predicted_state_count": observed,
                "top_k_state_recovery": f"{coverage:.6f}",
                "occupancy_calibration_available": str(pred.get("predictor") == "PEG_sequence_shard_state"),
                "ensemble_diversity_proxy": observed,
                "state_coverage": f"{coverage:.6f}",
            }
        )
    return rows


def build_structure_accuracy_benchmark(args: argparse.Namespace, external_predictions: list[dict[str, object]]) -> list[dict[str, object]]:
    by_example = read_csv(args.sequence_predictor_dir / "sequence_shard_eval_by_example.csv")
    peg_sentence = defaultdict(list)
    for row in by_example:
        peg_sentence[row.get("protein", "")].append(row_float(row, "sentence_jaccard"))
    rows: list[dict[str, object]] = []
    for pred in external_predictions:
        protein = str(pred.get("protein_id", ""))
        predictor = pred.get("predictor", "")
        has_files = pred.get("prediction_status") == "available"
        sentence_similarity = sum(peg_sentence[protein]) / max(1, len(peg_sentence[protein])) if predictor == "PEG_sequence_shard_state" else ""
        rows.append(
            {
                "protein_id": protein,
                "predictor": predictor,
                "tm_score": "",
                "fold_switch_region_tm_score": "",
                "contact_map_similarity": "",
                "shard_sentence_similarity": f"{sentence_similarity:.6f}" if sentence_similarity != "" else "",
                "basin_agreement": "",
                "structure_metric_status": "pending_structure_alignment" if has_files else "missing_prediction",
            }
        )
    return rows


def build_protein_language_benchmark(args: argparse.Namespace) -> list[dict[str, object]]:
    summary = {row.get("group", ""): row for row in read_csv(args.sequence_predictor_dir / "sequence_shard_eval_metrics.csv")}
    overall = summary.get("overall", {})
    return [
        {
            "model_variant": "sequence_only",
            "topology_classification": overall.get("topology_accuracy", ""),
            "sentence_recovery": "",
            "basin_prediction": overall.get("occupancy_mse", ""),
            "branch_prediction": overall.get("topology_accuracy", ""),
            "interpretation": "neural topology head without grammar fusion",
        },
        {
            "model_variant": "sequence_plus_shard_grammar",
            "topology_classification": overall.get("grammar_fused_topology_accuracy", ""),
            "sentence_recovery": overall.get("sentence_recovery_jaccard", ""),
            "basin_prediction": overall.get("occupancy_mse", ""),
            "branch_prediction": overall.get("grammar_fused_topology_accuracy", ""),
            "interpretation": "neural outputs fused with shard grammar topology",
        },
        {
            "model_variant": "sequence_plus_shard_grammar_plus_topology",
            "topology_classification": overall.get("grammar_fused_topology_accuracy", ""),
            "sentence_recovery": overall.get("sentence_recovery_jaccard", ""),
            "basin_prediction": overall.get("occupancy_mse", ""),
            "branch_prediction": overall.get("grammar_fused_topology_accuracy", ""),
            "interpretation": "current PEG language stack used for benchmark reporting",
        },
    ]


def build_failure_analysis(args: argparse.Namespace) -> tuple[list[dict[str, object]], str]:
    rows: list[dict[str, object]] = []
    counters = Counter()
    for row in read_csv(args.sequence_predictor_dir / "sequence_shard_eval_by_example.csv"):
        failures = []
        if row_float(row, "token_top1_accuracy") < 0.75:
            failures.append("incorrect_shard_sentence")
        if row_float(row, "sentence_jaccard") < 0.5:
            failures.append("incorrect_shard_sentence")
        if row_float(row, "occupancy_mse") > 0.02:
            failures.append("occupancy_calibration_drift")
        if str(row.get("grammar_fused_topology_hit", "")).lower() != "true":
            truth = row.get("topology_true", "")
            if truth == "branch-like":
                failures.append("missed_branch_state")
            elif truth == "bridge-like":
                failures.append("missed_bridge_state")
            else:
                failures.append("wrong_basin")
        if not failures:
            failures.append("no_failure_detected")
        for failure in set(failures):
            counters[failure] += 1
        rows.append(
            {
                "example_id": row.get("example_id", ""),
                "protein_id": row.get("protein", ""),
                "context_id": row.get("context_id", ""),
                "failure_class": ";".join(sorted(set(failures))),
                "token_top1_accuracy": row.get("token_top1_accuracy", ""),
                "sentence_jaccard": row.get("sentence_jaccard", ""),
                "occupancy_mse": row.get("occupancy_mse", ""),
                "topology_true": row.get("topology_true", ""),
                "grammar_fused_topology_pred": row.get("grammar_fused_topology_pred", ""),
            }
        )
    report = ["# Benchmark failure analysis", "", "## Failure classes", ""]
    for label, count in counters.most_common():
        report.append(f"- {label}: {count}")
    report.extend(
        [
            "",
            "## Reading",
            "",
            "Most remaining failures are shard-language/topology interpretation failures, not conventional structure-alignment failures. "
            "That is expected at this stage because the benchmark is evaluating PEG's ensemble/state behavior before full AF2/Boltz structural comparisons are available.",
        ]
    )
    return rows, "\n".join(report) + "\n"


def build_value_report(
    *,
    manifest: list[dict[str, object]],
    region_rows: list[dict[str, object]],
    ensemble_rows: list[dict[str, object]],
    structure_rows: list[dict[str, object]],
    language_rows: list[dict[str, object]],
) -> str:
    peg_ensemble = [row for row in ensemble_rows if row.get("predictor") == "PEG_sequence_shard_state"]
    af_ensemble = [row for row in ensemble_rows if row.get("predictor") == "AlphaFold2_style_or_ColabFold"]
    boltz_ensemble = [row for row in ensemble_rows if row.get("predictor") == "Boltz_style"]
    mean = lambda rows, key: sum(row_float(row, key) for row in rows) / max(1, len(rows))
    available_mean = lambda rows, key: sum(row_float(row, key) for row in rows if row_int(row.get("predicted_state_count"), 0) > 0) / max(
        1, sum(1 for row in rows if row_int(row.get("predicted_state_count"), 0) > 0)
    )
    region_f1 = mean(region_rows, "fold_switch_region_f1")
    peg_coverage = mean(peg_ensemble, "state_coverage")
    af_coverage = mean(af_ensemble, "state_coverage")
    boltz_coverage = mean(boltz_ensemble, "state_coverage")
    peg_available_coverage = available_mean(peg_ensemble, "state_coverage")
    af_available_coverage = available_mean(af_ensemble, "state_coverage")
    language_best = language_rows[1] if len(language_rows) > 1 else {}
    lines = [
        "# PEG vs AF2 vs Boltz value assessment",
        "",
        "## Current benchmark status",
        "",
        f"- Benchmark rows: {len(manifest)}",
        f"- Fold-switch/transition region rows: {len(region_rows)}",
        f"- PEG mean state coverage proxy: {peg_coverage:.3f}",
        f"- AF2/ColabFold mean state coverage proxy from available files: {af_coverage:.3f}",
        f"- Boltz mean state coverage proxy from available files: {boltz_coverage:.3f}",
        f"- PEG mean state coverage among available PEG rows: {peg_available_coverage:.3f}",
        f"- AF2/ColabFold mean state coverage among available AF-style rows: {af_available_coverage:.3f}",
        f"- PEG fold-switch region F1 proxy: {region_f1:.3f}",
        f"- Shard grammar fused topology accuracy: {language_best.get('topology_classification', '')}",
        "",
        "## Where PEG currently adds value",
        "",
        "- PEG produces occupancy and shard-language state outputs directly; AF2/Boltz rows are single-structure or missing until external predictions are supplied.",
        "- PEG can report bridge-like and branch-like topology through grammar-fused shard tokens.",
        "- PEG exposes interpretable transition regions as residue-level shard labels.",
        "",
        "## Where this benchmark is not complete yet",
        "",
        "- TM-score and contact-map comparisons are marked pending until aligned AF2/Boltz/PEG structure files are available for every benchmark protein.",
        "- Current fold-switch region labels for the five validation proteins still include projected sentence labels; the new residue-exact mmCIF labels are emitted separately for replacing those rows.",
        "- The region F1 proxy should be treated as a wiring test until the predictor is retrained on residue-exact labels.",
        "",
        "## Recommendation",
        "",
        "Use this benchmark as the validation harness. Next, feed residue-exact labels back into sequence-to-shard training, then rerun AF2/ColabFold and Boltz on the same manifest for full structural metrics.",
    ]
    return "\n".join(lines) + "\n"


def build_residue_label_report(window_rows: list[dict[str, object]], residue_rows: list[dict[str, object]]) -> str:
    status_counts = Counter(str(row.get("label_status", "")) for row in window_rows)
    source_counts = Counter(str(row.get("source", "")) for row in window_rows)
    topology_counts = Counter(str(row.get("topology_label", "")) for row in window_rows)
    lines = [
        "# Residue-exact shard label report",
        "",
        "## Scope",
        "",
        f"- Window labels: {len(window_rows)}",
        f"- Residue labels: {len(residue_rows)}",
        "",
        "## Label status",
        "",
    ]
    for label, count in status_counts.most_common():
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Sources", ""])
    for label, count in source_counts.most_common():
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Topology labels", ""])
    for label, count in topology_counts.most_common():
        lines.append(f"- {label}: {count}")
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "Rows labeled `residue_exact_mmcif_verified` were checked against mmCIF chain residue identities using auth sequence IDs and insertion codes. "
            "`residue_exact_with_missing_positions` means the mmCIF chain was found but fewer residues than the requested window were observed. "
            "`mmcif_chain_or_range_missing` should be excluded from residue-exact training until the source mapping is repaired.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build residue-exact shard labels and a PEG external structure benchmark scaffold.")
    parser.add_argument("--shard-grammar-dir", type=Path, default=DEFAULT_SHARD_GRAMMAR_DIR)
    parser.add_argument("--language-atlas-dir", type=Path, default=DEFAULT_LANGUAGE_ATLAS_DIR)
    parser.add_argument("--sequence-predictor-dir", type=Path, default=DEFAULT_SEQUENCE_PREDICTOR_DIR)
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_MMCIF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-windows", type=int, default=6000)
    parser.add_argument("--max-control-windows", type=int, default=5000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pair_to_token, token_meta = load_compact_token_map(args.language_atlas_dir)
    selected = selected_window_rows(args, pair_to_token)
    window_rows, residue_rows = build_residue_exact_labels(
        rows=selected,
        pair_to_token=pair_to_token,
        token_meta=token_meta,
        mmcif_dir=args.mmcif_dir,
    )
    manifest = build_benchmark_manifest(args)
    external_predictions = build_external_prediction_table(args, manifest)
    region_rows = build_fold_switch_region_benchmark(args, token_meta)
    ensemble_rows = build_ensemble_recovery_benchmark(manifest, external_predictions)
    structure_rows = build_structure_accuracy_benchmark(args, external_predictions)
    language_rows = build_protein_language_benchmark(args)
    failure_rows, failure_report = build_failure_analysis(args)
    value_report = build_value_report(
        manifest=manifest,
        region_rows=region_rows,
        ensemble_rows=ensemble_rows,
        structure_rows=structure_rows,
        language_rows=language_rows,
    )

    write_csv(args.out_dir / "residue_window_shard_labels.csv", window_rows)
    write_csv(args.out_dir / "residue_exact_shard_labels.csv", residue_rows)
    write_csv(args.out_dir / "peg_structure_benchmark_manifest.csv", manifest)
    write_csv(args.out_dir / "external_structure_predictions.csv", external_predictions)
    write_csv(args.out_dir / "fold_switch_region_benchmark.csv", region_rows)
    write_csv(args.out_dir / "ensemble_recovery_benchmark.csv", ensemble_rows)
    write_csv(args.out_dir / "structure_accuracy_benchmark.csv", structure_rows)
    write_csv(args.out_dir / "protein_language_benchmark.csv", language_rows)
    write_csv(args.out_dir / "benchmark_failure_analysis.csv", failure_rows)
    write_text(args.out_dir / "residue_exact_label_report.md", build_residue_label_report(window_rows, residue_rows))
    write_text(args.out_dir / "benchmark_failure_report.md", failure_report)
    write_text(args.out_dir / "peg_vs_af2_vs_boltz_report.md", value_report)

    metadata = {
        "mission": "residue_exact_shard_labeling_and_external_structure_benchmark",
        "selected_windows": len(selected),
        "residue_window_labels": len(window_rows),
        "residue_exact_labels": len(residue_rows),
        "benchmark_manifest_rows": len(manifest),
        "external_prediction_rows": len(external_predictions),
        "fold_switch_region_rows": len(region_rows),
        "ensemble_recovery_rows": len(ensemble_rows),
        "structure_accuracy_rows": len(structure_rows),
        "protein_language_rows": len(language_rows),
        "failure_rows": len(failure_rows),
        "verified_window_labels": sum(1 for row in window_rows if row.get("label_status") == "residue_exact_mmcif_verified"),
        "partial_window_labels": sum(1 for row in window_rows if row.get("label_status") == "residue_exact_with_missing_positions"),
        "missing_window_labels": sum(1 for row in window_rows if row.get("label_status") == "mmcif_chain_or_range_missing"),
        "front_door_changed": False,
        "canonical_structure_source": "mmCIF",
    }
    write_text(args.out_dir / "run_metadata.json", json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
