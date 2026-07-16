from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from protein_ensemble.corpus.data_expansion import clean_sequence, read_csv, row_float, stable_hash, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, row_int


DEFAULT_NOVELTY_DIR = Path("data/peg_novelty_boosted_discovery")
DEFAULT_SAME_SEQUENCE_DIR = Path("data/peg_same_sequence_context_explorer")
DEFAULT_SHARD_GRAMMAR_DIR = Path("data/psibelius_shard_grammar")
DEFAULT_MMCIF_DIR = Path("data/mmcif")
DEFAULT_CF_RANDOM_DIR = Path("external/CF-random_software")
DEFAULT_OUT_DIR = Path("data/peg_cf_random_validation")


def split_tokens(value: object) -> list[str]:
    return [token for token in re.split(r"[;,\s|]+", str(value or "").strip()) if token]


def safe_id(value: object) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return clean.strip("_") or "candidate"


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def load_same_sequence_context(same_sequence_dir: Path = DEFAULT_SAME_SEQUENCE_DIR) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    nodes = {row.get("node_id", ""): row for row in read_csv(same_sequence_dir / "same_sequence_shard_manifest.csv")}
    pairs = {row.get("pair_id", ""): row for row in read_csv(same_sequence_dir / "same_sequence_shard_pairs.csv")}
    return nodes, pairs


def load_token_attributes(shard_grammar_dir: Path = DEFAULT_SHARD_GRAMMAR_DIR) -> dict[str, dict[str, str]]:
    return {
        row.get("token_id", ""): row
        for row in read_csv(shard_grammar_dir / "shard_tokenization_manifest.csv")
        if row.get("token_id")
    }


def cluster_lookup(novelty_dir: Path = DEFAULT_NOVELTY_DIR) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for row in read_csv(novelty_dir / "novelty_context_family_clusters.csv"):
        cluster_id = row.get("cluster_id", "")
        for example_id in split_tokens(row.get("example_ids")):
            lookup[example_id] = cluster_id
    return lookup


def candidate_priority_bucket(row: dict[str, str]) -> tuple[int, str]:
    coverage = row.get("coverage_class", "")
    if coverage == "truly_novel_family_pair":
        return 1, "truly_novel_family_pair"
    if coverage == "near_neighbor_known_families_new_transition":
        return 2, "near_neighbor_known_family_new_transition"
    if coverage == "partial_neighbor_single_known_family":
        return 3, "high_confidence_partial_neighbor"
    return 4, "background_or_represented"


def pair_id_for_row(row: dict[str, str]) -> str:
    for key in ("source_id", "source_family", "shard_neighborhood"):
        value = str(row.get(key, ""))
        if value.startswith("ss_pair_"):
            return value
    match = re.search(r"ss_pair_\d+", " ".join(str(value) for value in row.values()))
    return match.group(0) if match else ""


def token_region(row: dict[str, str], token_attributes: dict[str, dict[str, str]]) -> tuple[str, str, str]:
    starts: list[int] = []
    ends: list[int] = []
    sequences: list[str] = []
    structures: list[str] = []
    for token in split_tokens(row.get("shard_tokens")):
        attr = token_attributes.get(token)
        if not attr:
            continue
        start = row_int(attr.get("residue_start"))
        end = row_int(attr.get("residue_end"))
        if start and end:
            starts.append(start)
            ends.append(end)
        sequence = clean_sequence(attr.get("sequence", ""))
        if sequence:
            sequences.append(sequence)
        structure = attr.get("source_structure", "")
        if structure:
            structures.append(structure)
    region = f"{min(starts)}-{max(ends)}" if starts and ends else ""
    sequence = sequences[0] if sequences else ""
    source_structure = structures[0] if structures else ""
    return region, sequence, source_structure


def mmcif_path_for_pdb(pdb_id: object, mmcif_dir: Path = DEFAULT_MMCIF_DIR) -> Path | None:
    pdb = str(pdb_id or "").strip().lower()
    if len(pdb) != 4:
        return None
    candidates = [
        mmcif_dir / pdb[1:3] / f"{pdb}.cif.gz",
        mmcif_dir / pdb[1:3] / f"{pdb}.cif",
        mmcif_dir / "~" / pdb[1:3] / f"{pdb}.cif.gz",
        mmcif_dir / "~" / pdb[1:3] / f"{pdb}.cif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def write_fasta(path: Path, identifier: str, sequence: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = "\n".join(sequence[index : index + 80] for index in range(0, len(sequence), 80))
    path.write_text(f">{identifier}\n{wrapped}\n", encoding="utf-8")


def write_single_sequence_a3m(path: Path, identifier: str, sequence: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f">{identifier}\n{sequence}\n", encoding="utf-8")


def extract_single_chain_pdb(mmcif_path: Path, chain_id: str, out_pdb: Path) -> tuple[bool, str, int]:
    try:
        import gemmi
    except Exception as exc:  # pragma: no cover - environment-dependent fallback
        return False, f"gemmi_unavailable:{exc}", 0
    try:
        structure = gemmi.read_structure(str(mmcif_path))
    except Exception as exc:
        return False, f"mmcif_read_failed:{exc}", 0
    chain_id = str(chain_id or "").strip()
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    serial = 1
    residue_count = 0
    found_chain = False
    for model in structure:
        for chain in model:
            if chain.name != chain_id:
                continue
            found_chain = True
            for residue in chain:
                resname = str(residue.name).strip()[:3].upper()
                if resname in {"HOH", "WAT", "DOD", "H2O"}:
                    continue
                atom_lines = 0
                for atom in residue:
                    element = str(atom.element.name).strip().upper() if atom.element else ""
                    if element == "H":
                        continue
                    atom_name = str(atom.name).strip()[:4]
                    altloc_value = str(atom.altloc or " ")[:1]
                    altloc = " " if altloc_value == "\x00" else altloc_value
                    seq_num = int(residue.seqid.num) if residue.seqid.num is not None else residue_count + 1
                    icode_value = str(residue.seqid.icode or " ")[:1]
                    icode = " " if icode_value == "\x00" else icode_value
                    occupancy = float(atom.occ) if atom.occ is not None else 1.0
                    b_iso = float(atom.b_iso) if atom.b_iso is not None else 0.0
                    record = "ATOM"
                    lines.append(
                        f"{record:<6}{serial:5d} {atom_name:^4}{altloc}{resname:>3} {chain_id[:1]:1}{seq_num:4d}{icode:1}   "
                        f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}{occupancy:6.2f}{b_iso:6.2f}          {element:>2}"
                    )
                    serial += 1
                    atom_lines += 1
                if atom_lines:
                    residue_count += 1
            break
        if found_chain:
            break
    if not found_chain or not lines:
        return False, "chain_not_found_or_empty", 0
    lines.append("TER")
    lines.append("END")
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True, "prepared", residue_count


def find_existing_msa(candidate: dict[str, object], msa_root: Path | None) -> tuple[str, str, int]:
    if not msa_root or not msa_root.exists():
        return "", "missing_msa_root", 0
    candidate_keys = [
        str(candidate.get("candidate_id", "")),
        str(candidate.get("source_family", "")),
        str(candidate.get("pair_id", "")),
        str(candidate.get("uniprot_id", "")),
        str(candidate.get("processed_segment", "")),
    ]
    for key in candidate_keys:
        if not key:
            continue
        for folder_name in (key, f"{key}-search", safe_id(key), f"{safe_id(key)}-search"):
            folder = msa_root / folder_name
            if folder.exists():
                a3ms = list(folder.rglob("*.a3m"))
                if a3ms:
                    depth = msa_depth(a3ms[0])
                    return str(a3ms[0].parent), "usable_msa" if depth >= 8 else "insufficient_msa_depth", depth
    return "", "missing_msa", 0


def msa_depth(path: Path) -> int:
    try:
        return sum(1 for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.startswith(">"))
    except OSError:
        return 0


def infer_candidate_context(
    row: dict[str, str],
    *,
    nodes: dict[str, dict[str, str]],
    pairs: dict[str, dict[str, str]],
    token_attributes: dict[str, dict[str, str]],
    cluster_ids: dict[str, str],
) -> dict[str, object]:
    pair_id = pair_id_for_row(row)
    pair = pairs.get(pair_id, {})
    node_a = nodes.get(pair.get("node_a", ""), {})
    node_b = nodes.get(pair.get("node_b", ""), {})
    sequence = clean_sequence(node_a.get("sequence") or node_b.get("sequence"))
    fallback_region, fallback_sequence, fallback_structure = token_region(row, token_attributes)
    if not sequence:
        sequence = fallback_sequence
    segment_start = node_a.get("segment_start") or node_b.get("segment_start") or ""
    segment_end = node_a.get("segment_end") or node_b.get("segment_end") or ""
    switching_region = f"{segment_start}-{segment_end}" if segment_start and segment_end else fallback_region
    source_pdb = node_a.get("state_a_pdb") or node_b.get("state_a_pdb") or fallback_structure[:4]
    source_chain = node_a.get("state_a_chain") or node_b.get("state_a_chain") or fallback_structure[4:5]
    target_pdb = node_a.get("state_b_pdb") or node_b.get("state_b_pdb") or ""
    target_chain = node_a.get("state_b_chain") or node_b.get("state_b_chain") or ""
    candidate_id = safe_id(row.get("example_id") or f"cfval_{stable_hash(str(row)) % 10**12:012d}")
    return {
        "candidate_id": candidate_id,
        "example_id": row.get("example_id", ""),
        "pair_id": pair_id,
        "sequence": sequence,
        "sequence_length": len(sequence),
        "sequence_source": "same_sequence_context_explorer" if node_a or node_b else "shard_token_partial",
        "protein": node_a.get("protein") or node_b.get("protein") or row.get("source_family", ""),
        "uniprot_id": node_a.get("uniprot_id") or node_b.get("uniprot_id") or "",
        "processed_segment": pair.get("processed_segment") or node_a.get("processed_segment") or node_b.get("processed_segment") or "",
        "switching_region": switching_region,
        "reference_pdb1": source_pdb,
        "reference_chain1": source_chain,
        "reference_pdb2": target_pdb,
        "reference_chain2": target_chain,
        "context_a": pair.get("context_a") or node_a.get("context_id") or "",
        "context_b": pair.get("context_b") or node_b.get("context_id") or "",
        "context_cluster_id": cluster_ids.get(row.get("example_id", ""), ""),
        "context_delta_score": pair.get("context_delta_score", ""),
        "transition_interpretation": pair.get("transition_interpretation", ""),
    }


def build_validation_candidates(
    *,
    novelty_dir: Path = DEFAULT_NOVELTY_DIR,
    same_sequence_dir: Path = DEFAULT_SAME_SEQUENCE_DIR,
    shard_grammar_dir: Path = DEFAULT_SHARD_GRAMMAR_DIR,
    max_partial_neighbor: int = 35,
) -> list[dict[str, object]]:
    shortlist = read_csv(novelty_dir / "novelty_boosted_candidate_shortlist.csv")
    nodes, pairs = load_same_sequence_context(same_sequence_dir)
    token_attributes = load_token_attributes(shard_grammar_dir)
    clusters = cluster_lookup(novelty_dir)
    enriched: list[dict[str, object]] = []
    partial_kept = 0
    for row in sorted(
        shortlist,
        key=lambda item: (
            candidate_priority_bucket(item)[0],
            -row_float(item.get("novelty_boosted_priority_score")),
            -row_float(item.get("novelty_boosted_score")),
        ),
    ):
        bucket_order, bucket = candidate_priority_bucket(row)
        if bucket_order >= 4:
            continue
        if bucket == "high_confidence_partial_neighbor":
            if partial_kept >= max_partial_neighbor:
                continue
            partial_kept += 1
        context = infer_candidate_context(row, nodes=nodes, pairs=pairs, token_attributes=token_attributes, cluster_ids=clusters)
        source_family, target_family = transition_parts(row.get("transition_family_pair", ""))
        out = dict(row)
        out.update(context)
        out.update(
            {
                "validation_priority_bucket": bucket,
                "source_generator_family": source_family,
                "target_generator_family": target_family,
                "precursor_family": row.get("target_family") or source_family,
                "peg_novelty_score": row.get("novelty_boosted_score", ""),
                "peg_priority_score": row.get("novelty_boosted_priority_score", ""),
                "novelty_class": row.get("coverage_class", ""),
                "sequence_available": bool(clean_sequence(context.get("sequence", ""))),
            }
        )
        enriched.append(out)
    for rank, row in enumerate(enriched, start=1):
        row["validation_rank"] = rank
    return enriched


def transition_parts(value: object) -> tuple[str, str]:
    text = str(value or "")
    if "->" not in text:
        return text, ""
    left, right = text.split("->", 1)
    return left, right


def prepare_cf_random_inputs(
    candidates: list[dict[str, object]],
    *,
    out_dir: Path,
    mmcif_dir: Path = DEFAULT_MMCIF_DIR,
    cf_random_dir: Path = DEFAULT_CF_RANDOM_DIR,
    msa_root: Path | None = None,
    write_single_sequence_msa: bool = True,
    n_msa: int = 5,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    jobs_dir = out_dir / "cf_random_jobs"
    commands: list[dict[str, object]] = []
    updated: list[dict[str, object]] = []
    cf_main = cf_random_dir / "code" / "main.py"
    cf_code_status = "available" if cf_main.exists() else "cf_random_code_missing"
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id"))
        job_dir = jobs_dir / candidate_id
        input_dir = job_dir / "input_files"
        output_dir = job_dir / "output_files"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        sequence = clean_sequence(candidate.get("sequence", ""))
        fasta_path = input_dir / f"{candidate_id}.fasta"
        if sequence:
            write_fasta(fasta_path, candidate_id, sequence)
        msa_path, msa_status, msa_depth_value = find_existing_msa(candidate, msa_root)
        if not msa_path and write_single_sequence_msa and sequence:
            msa_dir = input_dir / f"{candidate_id}-search"
            write_single_sequence_a3m(msa_dir / "0.a3m", candidate_id, sequence)
            msa_path = str(msa_dir)
            msa_status = "single_sequence_placeholder_insufficient"
            msa_depth_value = 1
        pdb1_path = ""
        pdb2_path = ""
        pdb1_status = "missing_reference"
        pdb2_status = "missing_reference"
        pdb1_residues = 0
        pdb2_residues = 0
        pdb1_id = str(candidate.get("reference_pdb1", "")).upper()
        pdb2_id = str(candidate.get("reference_pdb2", "")).upper()
        chain1 = str(candidate.get("reference_chain1", ""))
        chain2 = str(candidate.get("reference_chain2", ""))
        if pdb1_id and chain1:
            mmcif1 = mmcif_path_for_pdb(pdb1_id, mmcif_dir)
            if mmcif1:
                path = input_dir / f"{pdb1_id.lower()}_{chain1}.pdb"
                ok, pdb1_status, pdb1_residues = extract_single_chain_pdb(mmcif1, chain1, path)
                pdb1_path = str(path) if ok else ""
            else:
                pdb1_status = "mmcif_missing"
        if pdb2_id and chain2:
            mmcif2 = mmcif_path_for_pdb(pdb2_id, mmcif_dir)
            if mmcif2:
                path = input_dir / f"{pdb2_id.lower()}_{chain2}.pdb"
                ok, pdb2_status, pdb2_residues = extract_single_chain_pdb(mmcif2, chain2, path)
                pdb2_path = str(path) if ok else ""
            else:
                pdb2_status = "mmcif_missing"
        mode = "FS" if pdb1_path and pdb2_path else "blind"
        range_status = "not_required_for_blind"
        range_path = ""
        if mode == "FS":
            region = str(candidate.get("switching_region", ""))
            if re.match(r"^\d+-\d+$", region):
                length = len(sequence) if sequence else max(pdb1_residues, pdb2_residues)
                prediction_region = f"1-{length}" if length else region
                range_line = f"{Path(pdb1_path).name}, {Path(pdb2_path).name}, {region}, {region}, {prediction_region}, {prediction_region}\n"
                range_path = str(input_dir / "range_fs_pairs_all.txt")
                Path(range_path).write_text(range_line, encoding="utf-8")
                range_status = "approximate_requires_manual_review"
            else:
                range_status = "missing_switch_region"
        if cf_code_status != "available":
            run_status = "blocked_cf_random_code_missing"
        elif msa_status not in {"usable_msa"}:
            run_status = "blocked_msa_insufficient"
        elif mode == "FS" and (not pdb1_path or not pdb2_path or range_status == "missing_switch_region"):
            run_status = "blocked_reference_or_range_missing"
        else:
            run_status = "ready_for_cf_random"
        if mode == "FS":
            command = (
                f"cd {quote_posix(script_path(input_dir))} && python {quote_posix(script_path(cf_main))} "
                f"--fname {quote_posix(Path(msa_path).name if msa_path else '')} "
                f"--pdb1 {quote_posix(Path(pdb1_path).name if pdb1_path else '')} "
                f"--pdb2 {quote_posix(Path(pdb2_path).name if pdb2_path else '')} --option FS --nMSA {n_msa}"
            )
        else:
            command = (
                f"cd {quote_posix(script_path(input_dir))} && python {quote_posix(script_path(cf_main))} "
                f"--pname {quote_posix(candidate_id)} --fname {quote_posix(Path(msa_path).name if msa_path else '')} --option blind --nMSA {n_msa}"
            )
        row = dict(candidate)
        row.update(
            {
                "cf_random_mode": mode,
                "cf_random_job_dir": str(job_dir),
                "cf_random_input_dir": str(input_dir),
                "cf_random_output_dir": str(output_dir),
                "cf_random_code_status": cf_code_status,
                "fasta_path": str(fasta_path) if sequence else "",
                "msa_path": msa_path,
                "msa_status": msa_status,
                "msa_depth": msa_depth_value,
                "pdb1_path": pdb1_path,
                "pdb1_status": pdb1_status,
                "pdb1_residue_count": pdb1_residues,
                "pdb2_path": pdb2_path,
                "pdb2_status": pdb2_status,
                "pdb2_residue_count": pdb2_residues,
                "range_path": range_path,
                "range_status": range_status,
                "cf_random_run_status": run_status,
                "cf_random_command": command,
            }
        )
        updated.append(row)
        commands.append(
            {
                "candidate_id": candidate_id,
                "validation_rank": candidate.get("validation_rank", ""),
                "run_status": run_status,
                "mode": mode,
                "command": command,
            }
        )
    write_command_files(out_dir, commands)
    return updated, commands


def quote_posix(value: object) -> str:
    text = str(value)
    return "'" + text.replace("'", "'\"'\"'") + "'"


def script_path(path: object) -> str:
    return Path(str(path)).as_posix()


def write_command_files(out_dir: Path, commands: list[dict[str, object]]) -> None:
    runnable = [row for row in commands if row.get("run_status") == "ready_for_cf_random"]
    sh_lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    ps_lines = ["# CF-random is Linux-oriented; these commands are emitted for WSL/Linux execution.", ""]
    for row in runnable:
        sh_lines.append(f"# {row.get('candidate_id')}")
        sh_lines.append(str(row.get("command", "")))
        ps_lines.append(f"# {row.get('candidate_id')}")
        ps_lines.append(str(row.get("command", "")))
    (out_dir / "run_cf_random_jobs.sh").write_text("\n".join(sh_lines) + "\n", encoding="utf-8")
    (out_dir / "run_cf_random_jobs.ps1").write_text("\n".join(ps_lines) + "\n", encoding="utf-8")
    write_csv(out_dir / "cf_random_job_manifest.csv", commands)


def write_msa_helper_files(out_dir: Path, candidates: list[dict[str, object]]) -> None:
    fasta_lines: list[str] = []
    script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Set COLABFOLD_DB to your local ColabFold/MMseqs database path before running.",
        ': "${COLABFOLD_DB:?Set COLABFOLD_DB to the local ColabFold database path}"',
        "",
    ]
    for candidate in candidates:
        sequence = clean_sequence(candidate.get("sequence", ""))
        candidate_id = str(candidate.get("candidate_id", ""))
        if not sequence or not candidate_id:
            continue
        fasta_lines.append(f">{candidate_id}")
        fasta_lines.extend(sequence[index : index + 80] for index in range(0, len(sequence), 80))
        input_dir = Path(str(candidate.get("cf_random_input_dir", "")))
        fasta_path = input_dir / f"{candidate_id}.fasta"
        msa_dir = input_dir / f"{candidate_id}-search"
        script_lines.append(f"# {candidate_id}")
        script_lines.append(
            f"colabfold_search {quote_posix(script_path(fasta_path))} \"$COLABFOLD_DB\" {quote_posix(script_path(msa_dir))}"
        )
    (out_dir / "cf_random_msa_queries.fasta").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    (out_dir / "build_cf_random_msas.sh").write_text("\n".join(script_lines) + "\n", encoding="utf-8")


def find_result_files(candidate: dict[str, object], result_root: Path | None = None) -> list[Path]:
    roots: list[Path] = []
    if result_root:
        roots.append(result_root / str(candidate.get("candidate_id", "")))
    job_dir = Path(str(candidate.get("cf_random_job_dir", "")))
    if str(job_dir):
        roots.append(job_dir)
    files: list[Path] = []
    for root in roots:
        if root.exists():
            files.extend(
                path
                for path in root.rglob("*.csv")
                if any(term in path.name.lower() for term in ("tm", "plddt", "structures_of_interest"))
            )
    return sorted(set(files))


def read_numeric_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            return list(csv.DictReader(handle))
    except Exception:
        return []


def infer_tm_columns(rows: list[dict[str, str]]) -> tuple[str, str]:
    if not rows:
        return "", ""
    columns = list(rows[0].keys())
    tm_columns = [col for col in columns if "tm" in str(col).lower() and any(row_float(row.get(col), math.nan) == row_float(row.get(col), math.nan) for row in rows)]
    if len(tm_columns) >= 2:
        return tm_columns[0], tm_columns[1]
    numeric_columns: list[str] = []
    for col in columns:
        values = [row_float(row.get(col), math.nan) for row in rows]
        if any(value == value for value in values):
            numeric_columns.append(col)
    if len(numeric_columns) >= 2:
        return numeric_columns[0], numeric_columns[1]
    return "", ""


def parse_cf_random_outputs(candidates: list[dict[str, object]], result_root: Path | None = None) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for candidate in candidates:
        files = find_result_files(candidate, result_root)
        tm1_values: list[float] = []
        tm2_values: list[float] = []
        fs_region_values: list[tuple[float, float]] = []
        plddt_values: list[float] = []
        parsed_files: list[str] = []
        for path in files:
            rows = read_numeric_csv(path)
            if not rows:
                continue
            col1, col2 = infer_tm_columns(rows)
            if col1 and col2:
                values = [(row_float(row.get(col1), math.nan), row_float(row.get(col2), math.nan)) for row in rows]
                values = [(left, right) for left, right in values if left == left and right == right]
                if values:
                    parsed_files.append(str(path))
                    if "fs" in path.name.lower():
                        fs_region_values.extend(values)
                    tm1_values.extend(left for left, _ in values)
                    tm2_values.extend(right for _, right in values)
            for col in rows[0]:
                if "plddt" in col.lower():
                    plddt_values.extend(row_float(row.get(col), math.nan) for row in rows)
        plddt_values = [value for value in plddt_values if value == value]
        max_tm1 = max(tm1_values) if tm1_values else 0.0
        max_tm2 = max(tm2_values) if tm2_values else 0.0
        fold1_supported = max_tm1 >= 0.5
        fold2_supported = max_tm2 >= 0.5
        distinct_signal = bool(tm1_values and tm2_values and max(abs(left - right) for left, right in zip(tm1_values, tm2_values)) >= 0.2)
        fs_agreement = bool(fs_region_values and max(left for left, _ in fs_region_values) >= 0.45 and max(right for _, right in fs_region_values) >= 0.45)
        if files and parsed_files:
            execution_status = "completed_outputs_parsed"
        elif files:
            execution_status = "completed_outputs_unparsed"
        else:
            execution_status = execution_block_status(candidate)
        results.append(
            {
                "candidate_id": candidate.get("candidate_id", ""),
                "example_id": candidate.get("example_id", ""),
                "cf_random_execution_status": execution_status,
                "cf_random_mode": candidate.get("cf_random_mode", ""),
                "msa_status": candidate.get("msa_status", ""),
                "msa_depth": candidate.get("msa_depth", ""),
                "result_file_count": len(files),
                "parsed_result_file_count": len(parsed_files),
                "dominant_fold_tm_max": max_tm1,
                "alternative_fold_tm_max": max_tm2,
                "fold1_supported": fold1_supported,
                "fold2_supported": fold2_supported,
                "distinct_alternative_geometry": distinct_signal,
                "cf_random_recovered_two_conformations": fold1_supported and fold2_supported and distinct_signal,
                "mean_plddt": safe_mean(plddt_values),
                "parsed_result_files": ";".join(parsed_files[:10]),
                "blocked_reason": "" if parsed_files else execution_status,
            }
        )
    return results


def execution_block_status(candidate: dict[str, object]) -> str:
    run_status = str(candidate.get("cf_random_run_status", ""))
    if run_status == "blocked_cf_random_code_missing":
        return "not_run_cf_random_code_missing"
    if run_status == "blocked_msa_insufficient":
        return "not_run_msa_insufficient"
    if run_status == "blocked_reference_or_range_missing":
        return "not_run_reference_or_range_missing"
    if run_status == "ready_for_cf_random":
        return "not_run_outputs_missing"
    return "not_run_not_runnable"


def region_comparison(candidates: list[dict[str, object]], results: list[dict[str, object]]) -> list[dict[str, object]]:
    by_id = {row.get("candidate_id", ""): row for row in results}
    out: list[dict[str, object]] = []
    for candidate in candidates:
        result = by_id.get(candidate.get("candidate_id", ""), {})
        cf_two = boolish(result.get("cf_random_recovered_two_conformations"))
        cf_distinct = boolish(result.get("distinct_alternative_geometry"))
        region_agreement = boolish(result.get("fold1_supported")) and boolish(result.get("fold2_supported"))
        agreement_score = 0.0
        if region_agreement:
            agreement_score += 0.55
        if cf_distinct:
            agreement_score += 0.25
        agreement_score += 0.20 * row_float(candidate.get("geometry_plausibility_score"))
        out.append(
            {
                "candidate_id": candidate.get("candidate_id", ""),
                "example_id": candidate.get("example_id", ""),
                "switching_region": candidate.get("switching_region", ""),
                "peg_transition_family_pair": candidate.get("transition_family_pair", ""),
                "peg_context_cluster_id": candidate.get("context_cluster_id", ""),
                "cf_random_execution_status": result.get("cf_random_execution_status", ""),
                "cf_random_recovered_two_conformations": cf_two,
                "fold_switch_region_agreement": region_agreement,
                "distinct_alternative_geometry": cf_distinct,
                "region_agreement_score": agreement_score,
                "dominant_fold_tm_max": result.get("dominant_fold_tm_max", 0.0),
                "alternative_fold_tm_max": result.get("alternative_fold_tm_max", 0.0),
            }
        )
    return out


def triage_candidates(
    candidates: list[dict[str, object]],
    results: list[dict[str, object]],
    comparisons: list[dict[str, object]],
) -> list[dict[str, object]]:
    result_by_id = {row.get("candidate_id", ""): row for row in results}
    comp_by_id = {row.get("candidate_id", ""): row for row in comparisons}
    triage: list[dict[str, object]] = []
    for candidate in candidates:
        result = result_by_id.get(candidate.get("candidate_id", ""), {})
        comparison = comp_by_id.get(candidate.get("candidate_id", ""), {})
        status = str(result.get("cf_random_execution_status", ""))
        peg_supported = row_float(candidate.get("novelty_boosted_score")) >= 0.36 and boolish(candidate.get("geometry_gate_pass"))
        cf_supported = boolish(result.get("cf_random_recovered_two_conformations")) or boolish(
            comparison.get("fold_switch_region_agreement")
        )
        if "msa_insufficient" in status or "code_missing" in status:
            triage_label = "ambiguous_insufficient_msa"
        elif cf_supported and peg_supported:
            triage_label = "PEG + CF-random supported"
        elif cf_supported:
            triage_label = "CF-random-only"
        elif peg_supported and status.startswith("completed"):
            triage_label = "PEG-only"
        elif not peg_supported:
            triage_label = "likely false positive"
        else:
            triage_label = "ambiguous_insufficient_msa"
        promotion = atlas_recommendation_for_candidate(candidate, result, comparison, triage_label)
        triage.append(
            {
                "candidate_id": candidate.get("candidate_id", ""),
                "validation_rank": candidate.get("validation_rank", ""),
                "example_id": candidate.get("example_id", ""),
                "protein": candidate.get("protein", ""),
                "uniprot_id": candidate.get("uniprot_id", ""),
                "novelty_class": candidate.get("novelty_class", ""),
                "context_cluster_id": candidate.get("context_cluster_id", ""),
                "peg_novelty_score": candidate.get("peg_novelty_score", ""),
                "peg_priority_score": candidate.get("peg_priority_score", ""),
                "cf_random_execution_status": status,
                "cf_random_recovered_two_conformations": result.get("cf_random_recovered_two_conformations", ""),
                "fold_switch_region_agreement": comparison.get("fold_switch_region_agreement", ""),
                "triage_label": triage_label,
                "atlas_promotion_recommendation": promotion,
            }
        )
    return triage


def atlas_recommendation_for_candidate(
    candidate: dict[str, object],
    result: dict[str, object],
    comparison: dict[str, object],
    triage_label: str,
) -> str:
    if triage_label == "PEG + CF-random supported" and boolish(comparison.get("fold_switch_region_agreement")):
        return "expand_atlas_after_manual_structure_review"
    if triage_label == "PEG + CF-random supported":
        return "queue_specific_family_for_experimental_follow_up"
    if (
        row_float(candidate.get("geometry_plausibility_score")) >= 0.85
        and row_float(candidate.get("peg_novelty_score")) >= 0.5
        and candidate.get("novelty_class") == "truly_novel_family_pair"
    ):
        return "manual_follow_up_exceptional_peg_novelty"
    if triage_label == "PEG-only":
        return "manual_follow_up_peg_only"
    if triage_label == "ambiguous_insufficient_msa":
        return "rerun_after_real_msa_available"
    return "do_not_promote"


def write_reports(
    *,
    out_dir: Path,
    candidates: list[dict[str, object]],
    results: list[dict[str, object]],
    comparisons: list[dict[str, object]],
    triage: list[dict[str, object]],
) -> str:
    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    triage_counts = Counter(str(row.get("triage_label", "")) for row in triage)
    recommendation = overall_recommendation(triage)
    lines = [
        "# CF-random Candidate Report",
        "",
        "This validation layer keeps PEG frozen and uses CF-random only as an orthogonal support check.",
        "",
        f"- Validation candidates: `{len(candidates)}`",
        f"- CF-random parsed results: `{sum(1 for row in results if str(row.get('cf_random_execution_status', '')).startswith('completed'))}`",
        f"- PEG + CF-random supported: `{triage_counts.get('PEG + CF-random supported', 0)}`",
        f"- PEG-only: `{triage_counts.get('PEG-only', 0)}`",
        f"- Ambiguous / insufficient MSA: `{triage_counts.get('ambiguous_insufficient_msa', 0)}`",
        "",
        "## Triage Counts",
        "",
    ]
    for label, count in triage_counts.most_common():
        lines.append(f"- `{label}`: `{count}`")
    lines.extend(["", "## Atlas Expansion Recommendation", "", recommendation, "", "## Top Candidates", ""])
    for row in triage[:20]:
        lines.append(
            f"- `{row.get('candidate_id')}`: novelty `{row.get('novelty_class')}`, PEG score `{row.get('peg_novelty_score')}`, CF status `{row.get('cf_random_execution_status')}`, triage `{row.get('triage_label')}`"
        )
    (out_dir / "cf_random_candidate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    result_by_id = {row.get("candidate_id", ""): row for row in results}
    comp_by_id = {row.get("candidate_id", ""): row for row in comparisons}
    triage_by_id = {row.get("candidate_id", ""): row for row in triage}
    cluster_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for candidate in candidates:
        cluster_groups[str(candidate.get("context_cluster_id", "") or "unclustered")].append(candidate)
    for cluster_id, rows in list(cluster_groups.items())[:20]:
        ranked = sorted(rows, key=lambda row: row_int(row.get("validation_rank")))
        top = ranked[0]
        result = result_by_id.get(top.get("candidate_id", ""), {})
        comp = comp_by_id.get(top.get("candidate_id", ""), {})
        tri = triage_by_id.get(top.get("candidate_id", ""), {})
        content = [
            f"# {cluster_id}",
            "",
            f"- Representative candidate: `{top.get('candidate_id')}`",
            f"- Protein / UniProt: `{top.get('protein')}` / `{top.get('uniprot_id')}`",
            f"- PEG transition: `{top.get('transition_family_pair')}`",
            f"- Novelty class: `{top.get('novelty_class')}`",
            f"- PEG novelty score: `{top.get('peg_novelty_score')}`",
            f"- CF-random execution status: `{result.get('cf_random_execution_status', '')}`",
            f"- CF-random two-conformation support: `{result.get('cf_random_recovered_two_conformations', '')}`",
            f"- Fold-switch region agreement: `{comp.get('fold_switch_region_agreement', '')}`",
            f"- Triage: `{tri.get('triage_label', '')}`",
            "",
            "Why PEG liked it: novelty-boosted discovery prioritized context-sensitive same-sequence transition support while retaining the geometry plausibility gate.",
            "",
            "CF-random interpretation: use the generated job inputs and `run_cf_random_jobs.sh` once a real MSA and Linux/WSL CF-random environment are available; this report will upgrade from ambiguous to supported/rejected after result CSVs are ingested.",
        ]
        (report_dir / f"{safe_id(cluster_id)}.md").write_text("\n".join(content) + "\n", encoding="utf-8")
    return recommendation


def overall_recommendation(triage: list[dict[str, object]]) -> str:
    supported = [
        row
        for row in triage
        if row.get("atlas_promotion_recommendation") == "expand_atlas_after_manual_structure_review"
    ]
    follow_up = [
        row
        for row in triage
        if row.get("atlas_promotion_recommendation")
        in {"queue_specific_family_for_experimental_follow_up", "manual_follow_up_exceptional_peg_novelty"}
    ]
    if supported:
        return "expand the atlas with a small set of CF-random-supported candidates after manual structure review"
    if follow_up:
        return "queue specific families for experimental follow-up; do not auto-expand the atlas yet"
    if any(row.get("triage_label") == "ambiguous_insufficient_msa" for row in triage):
        return "keep all current shortlist members as manual follow-up only until real MSAs and CF-random outputs are available"
    return "discard candidates that remain unsupported by CF-random"


def build_cf_random_validation(
    *,
    novelty_dir: Path = DEFAULT_NOVELTY_DIR,
    same_sequence_dir: Path = DEFAULT_SAME_SEQUENCE_DIR,
    shard_grammar_dir: Path = DEFAULT_SHARD_GRAMMAR_DIR,
    mmcif_dir: Path = DEFAULT_MMCIF_DIR,
    cf_random_dir: Path = DEFAULT_CF_RANDOM_DIR,
    msa_root: Path | None = None,
    result_root: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_partial_neighbor: int = 35,
    n_msa: int = 5,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = build_validation_candidates(
        novelty_dir=novelty_dir,
        same_sequence_dir=same_sequence_dir,
        shard_grammar_dir=shard_grammar_dir,
        max_partial_neighbor=max_partial_neighbor,
    )
    candidates, job_commands = prepare_cf_random_inputs(
        candidates,
        out_dir=out_dir,
        mmcif_dir=mmcif_dir,
        cf_random_dir=cf_random_dir,
        msa_root=msa_root,
        n_msa=n_msa,
    )
    write_msa_helper_files(out_dir, candidates)
    results = parse_cf_random_outputs(candidates, result_root=result_root)
    comparisons = region_comparison(candidates, results)
    triage = triage_candidates(candidates, results, comparisons)

    write_csv(out_dir / "cf_random_validation_candidates.csv", candidates)
    write_csv(out_dir / "cf_random_results.csv", results)
    write_csv(out_dir / "cf_random_region_comparison.csv", comparisons)
    write_csv(out_dir / "cf_random_candidate_triage.csv", triage)
    recommendation = write_reports(
        out_dir=out_dir,
        candidates=candidates,
        results=results,
        comparisons=comparisons,
        triage=triage,
    )
    metadata = {
        "output_dir": str(out_dir),
        "validation_candidates": len(candidates),
        "ready_for_cf_random_jobs": sum(1 for row in candidates if row.get("cf_random_run_status") == "ready_for_cf_random"),
        "parsed_cf_random_results": sum(
            1 for row in results if str(row.get("cf_random_execution_status", "")).startswith("completed")
        ),
        "atlas_expansion_recommendation": recommendation,
        "outputs": {
            "validation_candidates": str(out_dir / "cf_random_validation_candidates.csv"),
            "cf_random_results": str(out_dir / "cf_random_results.csv"),
            "region_comparison": str(out_dir / "cf_random_region_comparison.csv"),
            "candidate_triage": str(out_dir / "cf_random_candidate_triage.csv"),
            "candidate_report": str(out_dir / "cf_random_candidate_report.md"),
            "job_manifest": str(out_dir / "cf_random_job_manifest.csv"),
            "job_script": str(out_dir / "run_cf_random_jobs.sh"),
            "msa_query_fasta": str(out_dir / "cf_random_msa_queries.fasta"),
            "msa_build_script": str(out_dir / "build_cf_random_msas.sh"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and ingest CF-random validation for PEG novelty candidates.")
    parser.add_argument("--novelty-dir", type=Path, default=DEFAULT_NOVELTY_DIR)
    parser.add_argument("--same-sequence-dir", type=Path, default=DEFAULT_SAME_SEQUENCE_DIR)
    parser.add_argument("--shard-grammar-dir", type=Path, default=DEFAULT_SHARD_GRAMMAR_DIR)
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_MMCIF_DIR)
    parser.add_argument("--cf-random-dir", type=Path, default=DEFAULT_CF_RANDOM_DIR)
    parser.add_argument("--msa-root", type=Path, default=None)
    parser.add_argument("--result-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-partial-neighbor", type=int, default=35)
    parser.add_argument("--n-msa", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_cf_random_validation(
        novelty_dir=args.novelty_dir,
        same_sequence_dir=args.same_sequence_dir,
        shard_grammar_dir=args.shard_grammar_dir,
        mmcif_dir=args.mmcif_dir,
        cf_random_dir=args.cf_random_dir,
        msa_root=args.msa_root,
        result_root=args.result_root,
        out_dir=args.out_dir,
        max_partial_neighbor=args.max_partial_neighbor,
        n_msa=args.n_msa,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
