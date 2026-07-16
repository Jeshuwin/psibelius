from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import subprocess
from collections import Counter
from pathlib import Path

from protein_ensemble.corpus.cf_random_validation import (
    extract_single_chain_pdb,
    mmcif_path_for_pdb,
    quote_posix,
    script_path,
    write_fasta,
    write_single_sequence_a3m,
)
from protein_ensemble.corpus.data_expansion import clean_sequence, read_csv, row_float, write_csv
from protein_ensemble.corpus.fold_switch_generator_atlas import boolish, row_int


DEFAULT_UNIQUENESS_DIR = Path("data/peg_candidate_uniqueness_audit")
DEFAULT_CF_RANDOM_VALIDATION_DIR = Path("data/peg_cf_random_validation")
DEFAULT_MMCIF_DIR = Path("data/mmcif")
DEFAULT_CF_RANDOM_DIR = Path("external/CF-random_code_only")
DEFAULT_OUT_DIR = Path("data/peg_cf_random_blind_validation")


def dependency_status(cf_random_dir: Path = DEFAULT_CF_RANDOM_DIR) -> dict[str, object]:
    missing: list[str] = []
    cf_main = cf_random_dir / "code" / "main.py"
    if not cf_main.exists():
        missing.append("cf_random_main_py")
    for module in ("Bio", "colabfold", "jax"):
        try:
            __import__(module)
        except Exception:
            missing.append(f"python_module_{module}")
    is_windows = platform.system().lower().startswith("windows")
    if is_windows:
        missing.append("linux_runtime_required")
    return {
        "cf_random_main": str(cf_main),
        "runtime_platform": platform.system(),
        "can_execute_blind_mode": not missing,
        "missing_runtime_requirements": ";".join(missing) if missing else "none",
    }


def load_representatives(uniqueness_dir: Path = DEFAULT_UNIQUENESS_DIR) -> list[dict[str, str]]:
    rows = read_csv(uniqueness_dir / "deduplicated_candidate_representatives.csv")
    priority = {"XCL1": 0, "BAX": 1, "SNAP25": 2, "SNCA": 3, "XRCC1": 4}
    rows.sort(key=lambda row: (priority.get(row.get("protein_id", ""), 99), row_int(row.get("representative_rank"))))
    return rows


def validation_candidate_by_id(cf_random_validation_dir: Path = DEFAULT_CF_RANDOM_VALIDATION_DIR) -> dict[str, dict[str, str]]:
    return {
        row.get("candidate_id", ""): row
        for row in read_csv(cf_random_validation_dir / "cf_random_validation_candidates.csv")
        if row.get("candidate_id")
    }


def expand_representatives_with_variants(
    representatives: list[dict[str, str]],
    *,
    cf_random_validation_dir: Path = DEFAULT_CF_RANDOM_VALIDATION_DIR,
    include_xrcc1_r399q: bool = True,
) -> list[dict[str, str]]:
    by_id = validation_candidate_by_id(cf_random_validation_dir)
    expanded: list[dict[str, str]] = []
    for row in representatives:
        canonical = dict(row)
        canonical["sequence_state"] = "canonical"
        canonical["sequence_state_role"] = "baseline_candidate"
        canonical["variant_family_id"] = f"{row.get('uniprot_id') or row.get('protein_id')}_family"
        canonical["variant_residue"] = ""
        canonical["variant_status"] = "canonical_candidate_chain"
        canonical["variant_affects_blind_sequence"] = "True"
        canonical["count_as_independent_discovery"] = "False"
        expanded.append(canonical)
        if include_xrcc1_r399q and row.get("protein_id") == "XRCC1":
            source = by_id.get(row.get("candidate_id", ""), {})
            sequence = clean_sequence(source.get("sequence", ""))
            segment = source.get("processed_segment", "")
            mutated, status, local_position = xrcc1_r399q_sequence(sequence, segment)
            variant = dict(row)
            variant["candidate_id"] = f"{row.get('candidate_id')}_R399Q"
            variant["sequence_state"] = "Arg399Gln"
            variant["sequence_state_role"] = "variant_candidate"
            variant["variant_family_id"] = "XRCC1_R399_family"
            variant["variant_residue"] = "Arg399Gln"
            variant["variant_status"] = status
            variant["variant_affects_blind_sequence"] = str(status == "mutation_applied")
            variant["count_as_independent_discovery"] = "False"
            variant["sequence_override"] = mutated
            variant["variant_local_position"] = local_position
            expanded.append(variant)
    return expanded


def xrcc1_r399q_sequence(sequence: str, processed_segment: str) -> tuple[str, str, int]:
    if not sequence:
        return "", "missing_sequence_for_variant", 0
    match = re.search(r"_(\d+)_(\d+)$", str(processed_segment or "")) or re.search(
        r"(\d+)-(\d+)", str(processed_segment or "")
    )
    if not match:
        return sequence, "unknown_segment_mapping_for_variant", 0
    start, end = int(match.group(1)), int(match.group(2))
    if not (start <= 399 <= end):
        return sequence, "mutation_outside_current_segment", 0
    local = 399 - start + 1
    if local < 1 or local > len(sequence):
        return sequence, "mutation_position_outside_sequence_length", local
    residue = sequence[local - 1]
    if residue != "R":
        return sequence, f"expected_R_at_399_found_{residue}", local
    return sequence[: local - 1] + "Q" + sequence[local:], "mutation_applied", local


def structure_reference_status(
    row: dict[str, str],
    *,
    mmcif_dir: Path,
    out_dir: Path,
) -> tuple[str, str, int, str]:
    pdb = row.get("reference_pdb1", "")
    chain = row.get("reference_chain1", "")
    if not pdb or not chain:
        return "", "missing_reference_metadata", 0, ""
    mmcif = mmcif_path_for_pdb(pdb, mmcif_dir)
    if not mmcif:
        return "", "mmcif_missing", 0, ""
    protein = row.get("protein_id", row.get("candidate_id", "candidate"))
    ref_dir = out_dir / "blind_mode_structure_refs"
    ref_path = ref_dir / f"{protein}_{pdb}_{chain}.pdb"
    ok, status, residues = extract_single_chain_pdb(mmcif, chain, ref_path)
    return (str(ref_path) if ok else "", status, residues, str(mmcif))


def prepare_blind_inputs(
    *,
    representatives: list[dict[str, str]],
    out_dir: Path = DEFAULT_OUT_DIR,
    mmcif_dir: Path = DEFAULT_MMCIF_DIR,
    cf_random_dir: Path = DEFAULT_CF_RANDOM_DIR,
    cf_random_validation_dir: Path = DEFAULT_CF_RANDOM_VALIDATION_DIR,
    n_msa: int = 0,
    seeds: int = 1,
) -> list[dict[str, object]]:
    dep = dependency_status(cf_random_dir)
    fasta_dir = out_dir / "blind_mode_fasta"
    refs_dir = out_dir / "blind_mode_structure_refs"
    jobs_dir = out_dir / "blind_mode_jobs"
    fasta_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    inputs: list[dict[str, object]] = []
    cf_main = cf_random_dir / "code" / "main.py"
    for rank, row in enumerate(representatives, start=1):
        candidate_id = str(row.get("candidate_id", ""))
        protein = row.get("protein_id", candidate_id)
        sequence = sequence_for_representative(row, cf_random_validation_dir=cf_random_validation_dir)
        blind_id = f"{rank:02d}_{protein}_{candidate_id}"
        job_dir = jobs_dir / blind_id
        input_dir = job_dir / "input_files"
        output_dir = job_dir / "output_files"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = fasta_dir / f"{blind_id}.fasta"
        job_fasta = input_dir / f"{blind_id}.fasta"
        if sequence:
            write_fasta(fasta_path, blind_id, sequence)
            write_fasta(job_fasta, blind_id, sequence)
        msa_dir = input_dir / f"{blind_id}-single_sequence"
        if sequence:
            write_single_sequence_a3m(msa_dir / "0.a3m", blind_id, sequence)
        ref_path, ref_status, ref_residues, mmcif_path = structure_reference_status(row, mmcif_dir=mmcif_dir, out_dir=out_dir)
        job_ref_path = ""
        if ref_path:
            job_ref_path = str(input_dir / Path(ref_path).name)
            Path(job_ref_path).write_text(Path(ref_path).read_text(encoding="utf-8"), encoding="utf-8")
        command = (
            f"cd \"$PEG_ROOT/{script_path(input_dir)}\" && "
            f"python \"$PEG_ROOT/{script_path(cf_main)}\" "
            f"--pname {quote_posix(blind_id)} --fname {quote_posix(Path(msa_dir).name)} "
            f"--option blind --nMSA {n_msa} --type ptm"
        )
        run_status = "ready_for_blind_mode"
        if not sequence:
            run_status = "blocked_missing_sequence"
        elif row.get("variant_status") == "mutation_outside_current_segment":
            run_status = "blocked_variant_outside_current_segment"
        elif not dep["can_execute_blind_mode"]:
            run_status = "blocked_runtime_requirements"
        inputs.append(
            {
                "blind_rank": rank,
                "candidate_id": candidate_id,
                "blind_job_id": blind_id,
                "protein_id": protein,
                "uniprot_id": row.get("uniprot_id", ""),
                "control_or_discovery": "positive_control" if protein == "XCL1" else "discovery_candidate",
                "sequence_state": row.get("sequence_state", "canonical"),
                "sequence_state_role": row.get("sequence_state_role", "baseline_candidate"),
                "variant_family_id": row.get("variant_family_id", ""),
                "variant_residue": row.get("variant_residue", ""),
                "variant_status": row.get("variant_status", ""),
                "variant_affects_blind_sequence": row.get("variant_affects_blind_sequence", ""),
                "count_as_independent_discovery": row.get("count_as_independent_discovery", "False"),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "switching_region": infer_switching_region(row, cf_random_validation_dir=cf_random_validation_dir),
                "fold_switch_region_annotation": infer_switching_region(row, cf_random_validation_dir=cf_random_validation_dir),
                "novelty_class": row.get("novelty_class", ""),
                "validation_tier": row.get("validation_tier", ""),
                "family_cluster": row.get("family_cluster", ""),
                "precursor_family": row.get("precursor_family", ""),
                "source_generator_family": row.get("source_generator_family", ""),
                "target_generator_family": row.get("target_generator_family", ""),
                "transition_family_pair": row.get("transition_family_pair", ""),
                "peg_novelty_score": row.get("novelty_score", ""),
                "representative_score": row.get("representative_score", ""),
                "reference_pdb": row.get("reference_pdb1", ""),
                "reference_chain": row.get("reference_chain1", ""),
                "single_chain_reference_pdb": ref_path,
                "single_chain_reference_status": ref_status,
                "single_chain_reference_residue_count": ref_residues,
                "source_mmcif": mmcif_path,
                "blind_fasta": str(fasta_path),
                "blind_job_fasta": str(job_fasta),
                "blind_msa_dir": str(msa_dir),
                "blind_msa_status": "single_sequence_placeholder",
                "blind_job_dir": str(job_dir),
                "blind_input_dir": str(input_dir),
                "blind_output_dir": str(output_dir),
                "blind_reference_copy": job_ref_path,
                "blind_command": command,
                "blind_run_status": run_status,
                "runtime_platform": dep["runtime_platform"],
                "missing_runtime_requirements": dep["missing_runtime_requirements"],
            }
        )
    write_blind_scripts(out_dir, inputs)
    return inputs


def sequence_for_representative(
    row: dict[str, str],
    *,
    cf_random_validation_dir: Path = DEFAULT_CF_RANDOM_VALIDATION_DIR,
) -> str:
    sequence = clean_sequence(row.get("sequence_override", "") or row.get("sequence", ""))
    if sequence:
        return sequence
    # The representative table stores only hashes. Fall back to current prepared validation candidates if needed.
    base_id = str(row.get("candidate_id", "")).replace("_R399Q", "")
    for candidate in read_csv(cf_random_validation_dir / "cf_random_validation_candidates.csv"):
        if candidate.get("candidate_id") == base_id:
            return clean_sequence(candidate.get("sequence", ""))
    return ""


def infer_switching_region(
    row: dict[str, str],
    *,
    cf_random_validation_dir: Path = DEFAULT_CF_RANDOM_VALIDATION_DIR,
) -> str:
    base_id = str(row.get("candidate_id", "")).replace("_R399Q", "")
    for candidate in read_csv(cf_random_validation_dir / "cf_random_validation_candidates.csv"):
        if candidate.get("candidate_id") == base_id and candidate.get("switching_region"):
            return candidate.get("switching_region", "")
    return ""


def write_blind_scripts(out_dir: Path, inputs: list[dict[str, object]]) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'PEG_ROOT="${PEG_ROOT:-$(pwd)}"',
        "",
    ]
    for row in inputs:
        lines.append(f"# {row.get('protein_id')} / {row.get('candidate_id')} / {row.get('blind_run_status')}")
        if row.get("blind_run_status") in {"ready_for_blind_mode", "blocked_runtime_requirements"}:
            lines.append(str(row.get("blind_command", "")))
    (out_dir / "run_cf_random_blind_jobs.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(
        out_dir / "cf_random_blind_job_manifest.csv",
        [
            {
                "blind_job_id": row.get("blind_job_id", ""),
                "candidate_id": row.get("candidate_id", ""),
                "protein_id": row.get("protein_id", ""),
                "blind_run_status": row.get("blind_run_status", ""),
                "command": row.get("blind_command", ""),
            }
            for row in inputs
        ],
    )


def attempt_execute_blind(inputs: list[dict[str, object]], *, execute: bool, timeout_seconds: int = 1800) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for row in inputs:
        if row.get("blind_run_status") != "ready_for_blind_mode":
            results.append(base_result(row, f"not_run_{row.get('blind_run_status')}"))
            continue
        if not execute:
            results.append(base_result(row, "not_run_execution_disabled"))
            continue
        input_dir = Path(str(row.get("blind_input_dir", "")))
        cf_main = Path.cwd() / "external" / "CF-random_code_only" / "code" / "main.py"
        command = [
            "python",
            str(cf_main),
            "--pname",
            str(row.get("blind_job_id")),
            "--fname",
            Path(str(row.get("blind_msa_dir"))).name,
            "--option",
            "blind",
            "--nMSA",
            "0",
            "--type",
            "ptm",
        ]
        try:
            proc = subprocess.run(command, cwd=input_dir, capture_output=True, text=True, timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            results.append(base_result(row, "execution_timeout"))
            continue
        status = "completed_process" if proc.returncode == 0 else "execution_failed"
        result = base_result(row, status)
        result.update(
            {
                "return_code": proc.returncode,
                "stdout_tail": proc.stdout[-1000:],
                "stderr_tail": proc.stderr[-1000:],
            }
        )
        results.append(result)
    return results


def base_result(row: dict[str, object], status: str) -> dict[str, object]:
    return {
        "candidate_id": row.get("candidate_id", ""),
        "blind_job_id": row.get("blind_job_id", ""),
        "protein_id": row.get("protein_id", ""),
        "uniprot_id": row.get("uniprot_id", ""),
        "control_or_discovery": row.get("control_or_discovery", ""),
        "cf_random_blind_execution_status": status,
        "plausible_alternate_conformation_produced": False,
        "fold_switch_like_output": False,
        "fold_switch_region_diverged_meaningfully": False,
        "stable_across_blind_seeds": "",
        "result_file_count": 0,
        "structures_of_interest_count": 0,
        "cluster_count": 0,
        "runtime_note": row.get("missing_runtime_requirements", ""),
    }


def ingest_blind_outputs(inputs: list[dict[str, object]], results: list[dict[str, object]]) -> list[dict[str, object]]:
    by_id = {row.get("candidate_id", ""): row for row in results}
    updated: list[dict[str, object]] = []
    for inp in inputs:
        result = dict(by_id.get(inp.get("candidate_id", ""), base_result(inp, "not_run_missing_result_row")))
        files = list(Path(str(inp.get("blind_job_dir", ""))).rglob("*")) if inp.get("blind_job_dir") else []
        csv_files = [path for path in files if path.suffix.lower() == ".csv"]
        soi_files = [path for path in csv_files if "structures_of_interest" in path.name]
        cluster_pngs = [path for path in files if "cluster" in path.name.lower() and path.suffix.lower() in {".png", ".svg"}]
        structures_count = sum(count_csv_rows(path) for path in soi_files)
        cluster_count = infer_cluster_count(soi_files)
        if soi_files and structures_count:
            result["cf_random_blind_execution_status"] = "completed_outputs_detected"
            result["structures_of_interest_count"] = structures_count
            result["cluster_count"] = cluster_count
            result["plausible_alternate_conformation_produced"] = cluster_count >= 2 or structures_count >= 2
            result["fold_switch_like_output"] = cluster_count >= 2
            result["fold_switch_region_diverged_meaningfully"] = cluster_count >= 2
        result["result_file_count"] = len(csv_files) + len(cluster_pngs)
        result["blind_output_files"] = ";".join(str(path) for path in (soi_files + cluster_pngs)[:10])
        updated.append(result)
    return updated


def count_csv_rows(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            return max(0, sum(1 for _ in csv.DictReader(handle)))
    except OSError:
        return 0


def infer_cluster_count(paths: list[Path]) -> int:
    clusters: set[str] = set()
    for path in paths:
        try:
            rows = list(csv.DictReader(path.open("r", encoding="utf-8", errors="ignore", newline="")))
        except OSError:
            continue
        for row in rows:
            for key, value in row.items():
                if "cluster" in str(key).lower() and value:
                    clusters.add(str(value))
    return len(clusters)


def region_comparisons(inputs: list[dict[str, object]], results: list[dict[str, object]]) -> list[dict[str, object]]:
    result_by_id = {row.get("candidate_id", ""): row for row in results}
    comparisons: list[dict[str, object]] = []
    for row in inputs:
        result = result_by_id.get(row.get("candidate_id", ""), {})
        comparisons.append(
            {
                "candidate_id": row.get("candidate_id", ""),
                "protein_id": row.get("protein_id", ""),
                "uniprot_id": row.get("uniprot_id", ""),
                "peg_fold_switch_region": row.get("fold_switch_region_annotation", ""),
                "single_chain_reference_pdb": row.get("single_chain_reference_pdb", ""),
                "whole_structure_similarity": "",
                "fold_switch_region_similarity": "",
                "alternative_conformation_evidence": result.get("plausible_alternate_conformation_produced", False),
                "fold_switch_region_diverged_meaningfully": result.get("fold_switch_region_diverged_meaningfully", False),
                "comparison_status": comparison_status(result),
            }
        )
    return comparisons


def comparison_status(result: dict[str, object]) -> str:
    status = str(result.get("cf_random_blind_execution_status", ""))
    if status.startswith("completed"):
        return "comparison_ready_from_blind_outputs"
    if "blocked_runtime_requirements" in status:
        return "blocked_runtime_requirements"
    if "execution_disabled" in status:
        return "pending_blind_execution"
    return status or "not_run"


def triage(inputs: list[dict[str, object]], results: list[dict[str, object]]) -> list[dict[str, object]]:
    result_by_id = {row.get("candidate_id", ""): row for row in results}
    rows: list[dict[str, object]] = []
    for inp in inputs:
        result = result_by_id.get(inp.get("candidate_id", ""), {})
        label = blind_triage_label(inp, result)
        rows.append(
            {
                "candidate_id": inp.get("candidate_id", ""),
                "protein_id": inp.get("protein_id", ""),
                "uniprot_id": inp.get("uniprot_id", ""),
                "control_or_discovery": inp.get("control_or_discovery", ""),
                "sequence_state": inp.get("sequence_state", ""),
                "variant_family_id": inp.get("variant_family_id", ""),
                "variant_residue": inp.get("variant_residue", ""),
                "variant_status": inp.get("variant_status", ""),
                "variant_affects_blind_sequence": inp.get("variant_affects_blind_sequence", ""),
                "count_as_independent_discovery": inp.get("count_as_independent_discovery", ""),
                "cf_random_blind_execution_status": result.get("cf_random_blind_execution_status", ""),
                "blind_triage_label": label,
                "msa_escalation_recommendation": msa_escalation_recommendation(inp, result, label),
                "peg_novelty_score": inp.get("peg_novelty_score", ""),
                "validation_tier": inp.get("validation_tier", ""),
                "plausible_alternate_conformation_produced": result.get("plausible_alternate_conformation_produced", False),
                "fold_switch_like_output": result.get("fold_switch_like_output", False),
                "runtime_note": result.get("runtime_note", ""),
            }
        )
    return rows


def blind_triage_label(inp: dict[str, object], result: dict[str, object]) -> str:
    status = str(result.get("cf_random_blind_execution_status", ""))
    if inp.get("variant_status") == "mutation_outside_current_segment":
        return "variant_outside_current_segment"
    if "blocked_runtime_requirements" in status:
        return "ambiguous_runtime_blocked"
    if "not_run" in status:
        return "ambiguous_not_run"
    if boolish(result.get("fold_switch_like_output")) and boolish(result.get("plausible_alternate_conformation_produced")):
        return "blind-mode supported"
    if boolish(result.get("plausible_alternate_conformation_produced")):
        return "blind-mode weakly supported"
    if status.startswith("completed"):
        return "blind-mode unsupported"
    return "ambiguous_unstable"


def msa_escalation_recommendation(inp: dict[str, object], result: dict[str, object], label: str) -> str:
    protein = str(inp.get("protein_id", ""))
    if protein == "XCL1":
        return "prioritize_as_positive_control_only"
    if label == "variant_outside_current_segment":
        return "provide_arg399_containing_xrcc1_sequence_before_msa_escalation"
    if label == "blind-mode supported":
        return "escalate_to_jackhmmer_uniref90_msa_generation"
    if label == "blind-mode weakly supported":
        return "escalate_if_tier1_or_manual_review_supports"
    if label.startswith("ambiguous"):
        return "do_not_decide_until_blind_mode_runs_cleanly"
    return "likely_not_worth_msa_escalation_yet"


def write_reports(
    *,
    out_dir: Path,
    inputs: list[dict[str, object]],
    results: list[dict[str, object]],
    triage_rows: list[dict[str, object]],
) -> str:
    counts = Counter(str(row.get("blind_triage_label", "")) for row in triage_rows)
    recommendation = overall_recommendation(triage_rows)
    lines = [
        "# CF-random Blind Candidate Report",
        "",
        "This pass uses single-chain, single-sequence placeholder inputs only. It does not build UniRef90/MSA searches and does not run the full MSA workflow.",
        "",
        f"- Blind-mode candidates: `{len(inputs)}`",
        f"- Completed blind outputs detected: `{sum(1 for row in results if str(row.get('cf_random_blind_execution_status', '')).startswith('completed'))}`",
        "",
        "## Triage",
        "",
    ]
    for label, count in counts.most_common():
        lines.append(f"- `{label}`: `{count}`")
    lines.extend(["", "## Recommendation", "", recommendation, "", "## Candidates", ""])
    for row in triage_rows:
        lines.append(
            f"- `{row.get('protein_id')}` / `{row.get('candidate_id')}` / `{row.get('sequence_state')}`: status `{row.get('cf_random_blind_execution_status')}`, triage `{row.get('blind_triage_label')}`, MSA decision `{row.get('msa_escalation_recommendation')}`"
        )
    (out_dir / "cf_random_blind_candidate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    xcl1 = next((row for row in triage_rows if row.get("protein_id") == "XCL1"), {})
    xcl1_input = next((row for row in inputs if row.get("protein_id") == "XCL1"), {})
    xcl1_lines = [
        "# XCL1 Blind Control Report",
        "",
        "XCL1 is treated as the positive control, not as a discovery target.",
        "",
        f"- Candidate ID: `{xcl1.get('candidate_id', '')}`",
        f"- UniProt: `{xcl1.get('uniprot_id', '')}`",
        f"- Fold-switch region annotation: `{xcl1_input.get('fold_switch_region_annotation', '')}`",
        f"- Blind execution status: `{xcl1.get('cf_random_blind_execution_status', '')}`",
        f"- Blind triage: `{xcl1.get('blind_triage_label', '')}`",
        f"- MSA escalation recommendation: `{xcl1.get('msa_escalation_recommendation', '')}`",
        "",
    ]
    if xcl1.get("blind_triage_label") == "blind-mode supported":
        xcl1_lines.append("Interpretation: blind mode produced a fold-switch-like positive-control signal.")
    elif str(xcl1.get("blind_triage_label", "")).startswith("ambiguous"):
        xcl1_lines.append("Interpretation: the control has not yet tested the biology because blind-mode execution is blocked or pending.")
    else:
        xcl1_lines.append("Interpretation: blind mode did not yet reproduce the expected positive-control signal.")
    (out_dir / "xcl1_blind_control_report.md").write_text("\n".join(xcl1_lines) + "\n", encoding="utf-8")
    return recommendation


def overall_recommendation(triage_rows: list[dict[str, object]]) -> str:
    supported = [row for row in triage_rows if row.get("blind_triage_label") == "blind-mode supported" and row.get("protein_id") != "XCL1"]
    weak = [row for row in triage_rows if row.get("blind_triage_label") == "blind-mode weakly supported" and row.get("protein_id") != "XCL1"]
    blocked = [row for row in triage_rows if str(row.get("blind_triage_label", "")).startswith("ambiguous")]
    if supported:
        return "Escalate blind-mode-supported discovery candidates to JackHMMER/UniRef90 MSA generation; keep XCL1 as positive control."
    if weak:
        return "Escalate only weakly supported Tier 1 candidates after manual review."
    if blocked:
        return "Do not start MSA work yet; first run blind mode in a Linux/ColabFold-capable environment."
    return "Do not escalate current candidates to MSA validation based on blind-mode results."


def build_cf_random_blind_validation(
    *,
    uniqueness_dir: Path = DEFAULT_UNIQUENESS_DIR,
    cf_random_validation_dir: Path = DEFAULT_CF_RANDOM_VALIDATION_DIR,
    mmcif_dir: Path = DEFAULT_MMCIF_DIR,
    cf_random_dir: Path = DEFAULT_CF_RANDOM_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    execute: bool = False,
    timeout_seconds: int = 1800,
    include_xrcc1_r399q: bool = True,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    representatives = load_representatives(uniqueness_dir)
    representatives = expand_representatives_with_variants(
        representatives,
        cf_random_validation_dir=cf_random_validation_dir,
        include_xrcc1_r399q=include_xrcc1_r399q,
    )
    inputs = prepare_blind_inputs(
        representatives=representatives,
        out_dir=out_dir,
        mmcif_dir=mmcif_dir,
        cf_random_dir=cf_random_dir,
        cf_random_validation_dir=cf_random_validation_dir,
    )
    results = attempt_execute_blind(inputs, execute=execute, timeout_seconds=timeout_seconds)
    results = ingest_blind_outputs(inputs, results)
    comparisons = region_comparisons(inputs, results)
    triage_rows = triage(inputs, results)

    write_csv(out_dir / "blind_mode_inputs.csv", inputs)
    write_csv(out_dir / "cf_random_blind_results.csv", results)
    write_csv(out_dir / "cf_random_blind_region_comparison.csv", comparisons)
    write_csv(out_dir / "cf_random_blind_candidate_triage.csv", triage_rows)
    recommendation = write_reports(out_dir=out_dir, inputs=inputs, results=results, triage_rows=triage_rows)

    metadata = {
        "output_dir": str(out_dir),
        "blind_mode_candidates": len(inputs),
        "xrcc1_r399q_included": include_xrcc1_r399q,
        "execute_requested": execute,
        "ready_for_blind_mode": sum(1 for row in inputs if row.get("blind_run_status") == "ready_for_blind_mode"),
        "completed_outputs_detected": sum(1 for row in results if str(row.get("cf_random_blind_execution_status", "")).startswith("completed")),
        "recommendation": recommendation,
        "outputs": {
            "blind_mode_inputs": str(out_dir / "blind_mode_inputs.csv"),
            "blind_fasta_dir": str(out_dir / "blind_mode_fasta"),
            "blind_structure_refs": str(out_dir / "blind_mode_structure_refs"),
            "blind_results": str(out_dir / "cf_random_blind_results.csv"),
            "region_comparison": str(out_dir / "cf_random_blind_region_comparison.csv"),
            "candidate_triage": str(out_dir / "cf_random_blind_candidate_triage.csv"),
            "candidate_report": str(out_dir / "cf_random_blind_candidate_report.md"),
            "xcl1_control_report": str(out_dir / "xcl1_blind_control_report.md"),
            "job_script": str(out_dir / "run_cf_random_blind_jobs.sh"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and optionally run CF-random blind-mode validation on deduplicated candidates.")
    parser.add_argument("--uniqueness-dir", type=Path, default=DEFAULT_UNIQUENESS_DIR)
    parser.add_argument("--cf-random-validation-dir", type=Path, default=DEFAULT_CF_RANDOM_VALIDATION_DIR)
    parser.add_argument("--mmcif-dir", type=Path, default=DEFAULT_MMCIF_DIR)
    parser.add_argument("--cf-random-dir", type=Path, default=DEFAULT_CF_RANDOM_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--no-xrcc1-r399q", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_cf_random_blind_validation(
        uniqueness_dir=args.uniqueness_dir,
        cf_random_validation_dir=args.cf_random_validation_dir,
        mmcif_dir=args.mmcif_dir,
        cf_random_dir=args.cf_random_dir,
        out_dir=args.out_dir,
        execute=args.execute,
        timeout_seconds=args.timeout_seconds,
        include_xrcc1_r399q=not args.no_xrcc1_r399q,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
