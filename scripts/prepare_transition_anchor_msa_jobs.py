#!/usr/bin/env python3
"""Prepare MSA, ACE, and CAAT job scripts for the PEG transition-anchor atlas."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
from pathlib import Path


DEFAULT_ANCHOR_DIR = Path("data/peg_transition_anchor_atlas")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def q(value: str | Path) -> str:
    return shlex.quote(str(value))


def source_conda_block() -> str:
    return """if [ -f "$HOME/localcolabfold/conda/etc/profile.d/conda.sh" ]; then
  source "$HOME/localcolabfold/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
"""


def write_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_job_rows(anchor_dir: Path, manifest: Path, max_candidates: int | None) -> list[dict[str, object]]:
    rows = read_csv(manifest)
    if max_candidates is not None:
        rows = rows[:max_candidates]

    job_rows: list[dict[str, object]] = []
    for row in rows:
        candidate_id = row["candidate_id"]
        fasta_path = anchor_dir / "inputs" / "fasta" / f"{candidate_id}.fasta"
        msa_dir = anchor_dir / "msas" / candidate_id
        caat_dir = anchor_dir / "caat" / candidate_id
        ref_dir = anchor_dir / "reference_pdbs"
        ref1 = f"{row.get('reference_pdb1', '').lower()}_{row.get('reference_chain1', '')}.pdb"
        ref2 = f"{row.get('reference_pdb2', '').lower()}_{row.get('reference_chain2', '')}.pdb"
        has_refs = bool(row.get("reference_pdb1") and row.get("reference_chain1") and row.get("reference_pdb2") and row.get("reference_chain2"))

        job_rows.append(
            {
                "candidate_id": candidate_id,
                "protein_id": row.get("protein_id", ""),
                "uniprot_id": row.get("uniprot_id", ""),
                "sequence_length": row.get("sequence_length", ""),
                "switching_region": row.get("switching_region", ""),
                "fasta_path": fasta_path.as_posix(),
                "msa_dir": msa_dir.as_posix(),
                "jackhmmer_stockholm": (msa_dir / f"{candidate_id}.msa").as_posix(),
                "jackhmmer_tblout": (msa_dir / f"{candidate_id}.tbl").as_posix(),
                "jackhmmer_log": (msa_dir / f"{candidate_id}.jackhmmer.out").as_posix(),
                "msa_fasta": (msa_dir / f"{candidate_id}.afa").as_posix(),
                "msa_a3m": (msa_dir / f"{candidate_id}.a3m").as_posix(),
                "caat_input_path": (msa_dir / f"{candidate_id}.a3m").as_posix(),
                "caat_result_dir": (caat_dir / "results").as_posix(),
                "caat_attention_dir": (caat_dir / "attention_outputs").as_posix(),
                "caat_visualization_dir": (caat_dir / "visualizations").as_posix(),
                "reference_pdb1": row.get("reference_pdb1", ""),
                "reference_chain1": row.get("reference_chain1", ""),
                "reference_pdb2": row.get("reference_pdb2", ""),
                "reference_chain2": row.get("reference_chain2", ""),
                "reference_pdb1_path": (ref_dir / ref1).as_posix() if has_refs else "",
                "reference_pdb2_path": (ref_dir / ref2).as_posix() if has_refs else "",
                "has_reference_pair": "1" if has_refs else "0",
            }
        )
    return job_rows


def write_reference_script(anchor_dir: Path, rows: list[dict[str, object]], mmcif_dir: Path) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /mnt/d/jeshuwin_plm",
        source_conda_block().rstrip(),
        "conda activate peg-ace || conda activate colabfold-conda || true",
        "",
        "# Extract clean single-chain PDB references from the local mmCIF mirror.",
    ]
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        for idx in ("1", "2"):
            pdb_id = str(row.get(f"reference_pdb{idx}", ""))
            chain_id = str(row.get(f"reference_chain{idx}", ""))
            out_key = f"reference_pdb{idx}_path"
            out_path = str(row.get(out_key, ""))
            if not pdb_id or not chain_id or not out_path:
                continue
            key = (pdb_id.lower(), chain_id, out_path)
            if key in seen:
                continue
            seen.add(key)
            lines.extend(
                [
                    f"if [ ! -s {q(out_path)} ]; then",
                    "  python scripts/extract_chain_pdb_from_mmcif.py \\",
                    f"    --mmcif-dir {q(mmcif_dir.as_posix())} \\",
                    f"    --pdb-id {q(pdb_id)} \\",
                    f"    --chain-id {q(chain_id)} \\",
                    f"    --out {q(out_path)}",
                    "else",
                    f"  echo 'Reference exists: {out_path}'",
                    "fi",
                    "",
                ]
            )
    write_executable(anchor_dir / "commands" / "extract_anchor_reference_chains.sh", "\n".join(lines) + "\n")


def write_msa_script(anchor_dir: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /mnt/d/jeshuwin_plm",
        source_conda_block().rstrip(),
        "conda activate peg-ace",
        "",
        ': "${UNIREF90_FASTA:?Set UNIREF90_FASTA=/path/to/uniref90.fasta or uniref90.fasta.gz}"',
        'MSA_CPU="${MSA_CPU:-16}"',
        'JACKHMMER_N="${JACKHMMER_N:-10}"',
        'JACKHMMER_E="${JACKHMMER_E:-1e-20}"',
        "",
        'if [[ "$UNIREF90_FASTA" == *.gz ]]; then',
        '  UNZIPPED="${UNIREF90_FASTA%.gz}"',
        '  if [ -s "$UNZIPPED" ]; then',
        '    echo "Using uncompressed UniRef90: $UNZIPPED"',
        '    UNIREF90_FASTA="$UNZIPPED"',
        '  else',
        '    echo "jackhmmer needs a rewindable database and cannot use gzip directly." >&2',
        '    echo "Decompress first: gzip -dc $UNIREF90_FASTA > $UNZIPPED" >&2',
        "    exit 2",
        "  fi",
        "fi",
        "",
        "command -v jackhmmer >/dev/null",
        "",
    ]
    for row in rows:
        cid = str(row["candidate_id"])
        lines.extend(
            [
                f"echo '[MSA] {cid}'",
                f"mkdir -p {q(row['msa_dir'])}",
                f"if [ ! -s {q(row['jackhmmer_stockholm'])} ]; then",
                "  jackhmmer -N \"$JACKHMMER_N\" --cpu \"$MSA_CPU\" \\",
                f"    -o {q(row['jackhmmer_log'])} \\",
                f"    -A {q(row['jackhmmer_stockholm'])} \\",
                f"    --tblout {q(row['jackhmmer_tblout'])} \\",
                "    --incdomE \"$JACKHMMER_E\" --incE \"$JACKHMMER_E\" \\",
                f"    {q(row['fasta_path'])} \"$UNIREF90_FASTA\"",
                "else",
                f"  echo '  exists: {row['jackhmmer_stockholm']}'",
                "fi",
                f"python - {q(row['jackhmmer_stockholm'])} {q(row['msa_fasta'])} {q(row['msa_a3m'])} <<'PY'",
                "import sys",
                "from Bio import AlignIO",
                "stockholm, afa, a3m = sys.argv[1:4]",
                "alignment = AlignIO.read(stockholm, 'stockholm')",
                "AlignIO.write(alignment, afa, 'fasta')",
                "AlignIO.write(alignment, a3m, 'fasta')",
                "print(f'  converted {stockholm} -> {a3m} ({len(alignment)} sequences)')",
                "PY",
                "",
            ]
        )
    write_executable(anchor_dir / "commands" / "run_anchor_msa_jobs.sh", "\n".join(lines) + "\n")


def write_ace_script(anchor_dir: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /mnt/d/jeshuwin_plm",
        source_conda_block().rstrip(),
        "conda activate peg-ace",
        "",
        "# Run after run_anchor_msa_jobs.sh and extract_anchor_reference_chains.sh.",
        'export MPLBACKEND="${MPLBACKEND:-Agg}"',
        'export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"',
        'export ACE_USE_CUDA="${ACE_USE_CUDA:-1}"',
        "",
        "mkdir -p data/peg_transition_anchor_atlas/ace_runs",
        "",
    ]
    for row in rows:
        if row.get("has_reference_pair") != "1":
            continue
        cid = str(row["candidate_id"])
        run_dir = f"data/peg_transition_anchor_atlas/ace_runs/{cid}"
        lines.extend(
            [
                f"echo '[ACE] {cid}'",
                f"mkdir -p {q(run_dir)}",
                f"if [ ! -s {q(row['jackhmmer_stockholm'])} ]; then echo 'Missing MSA for {cid}: {row['jackhmmer_stockholm']}' >&2; exit 1; fi",
                f"if [ ! -s {q(row['reference_pdb1_path'])} ]; then echo 'Missing reference: {row['reference_pdb1_path']}' >&2; exit 1; fi",
                f"if [ ! -s {q(row['reference_pdb2_path'])} ]; then echo 'Missing reference: {row['reference_pdb2_path']}' >&2; exit 1; fi",
                f"( cd {q(run_dir)} && python /mnt/d/jeshuwin_plm/external/dual_fold_coevolution/code/ACE.py \\",
                f"    --msa /mnt/d/jeshuwin_plm/{row['jackhmmer_stockholm']} \\",
                f"    --pdb1 /mnt/d/jeshuwin_plm/{row['reference_pdb1_path']} \\",
                f"    --pdb2 /mnt/d/jeshuwin_plm/{row['reference_pdb2_path']} \\",
                "    --Extra y ) \\",
                f"  2>&1 | tee {q(run_dir + '/ace.log')}",
                "",
            ]
        )
    write_executable(anchor_dir / "commands" / "run_anchor_ace_jobs.sh", "\n".join(lines) + "\n")


def write_caat_script(anchor_dir: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /mnt/d/jeshuwin_plm/external/CAAT",
        source_conda_block().rstrip(),
        "conda activate peg-caat",
        "",
        'CAAT_NUM_MODELS="${CAAT_NUM_MODELS:-1}"',
        "# Run attention extraction on the generated MSA when present; otherwise use the single FASTA.",
        "",
    ]
    for row in rows:
        cid = str(row["candidate_id"])
        input_path = f"/mnt/d/jeshuwin_plm/{row['caat_input_path']}"
        fasta_path = f"/mnt/d/jeshuwin_plm/{row['fasta_path']}"
        result_dir = f"/mnt/d/jeshuwin_plm/{row['caat_result_dir']}"
        attn_dir = f"/mnt/d/jeshuwin_plm/{row['caat_attention_dir']}"
        vis_dir = f"/mnt/d/jeshuwin_plm/{row['caat_visualization_dir']}"
        lines.extend(
            [
                f"echo '[CAAT] {cid}'",
                f"mkdir -p {q(result_dir)} {q(attn_dir)} {q(vis_dir)}",
                f"if [ -s {q(input_path)} ]; then QUERY={q(input_path)}; else QUERY={q(fasta_path)}; fi",
                "poetry run python scripts/run_attention_heads.py \\",
                '  --query-seq-path "$QUERY" \\',
                f"  --query-name {q(cid)} \\",
                "  --model-type alphafold2_ptm \\",
                '  --num-models "$CAAT_NUM_MODELS" \\',
                f"  --result-dir {q(result_dir)} \\",
                f"  --attention-output-dir {q(attn_dir)} \\",
                "  --save-attention-compressed \\",
                f"  2>&1 | tee {q('/mnt/d/jeshuwin_plm/' + row['caat_result_dir'] + '/caat_attention.log')}",
                "poetry run python scripts/run_analysis_pipeline.py \\",
                f"  --query-attn-dir {q(attn_dir + '/' + cid)} \\",
                f"  --query-name {q(cid)} \\",
                '  --query-seq-path "$QUERY" \\',
                f"  --output-dir {q(vis_dir)} \\",
                f"  2>&1 | tee {q('/mnt/d/jeshuwin_plm/' + row['caat_visualization_dir'] + '/caat_analysis.log')} || true",
                "",
            ]
        )
    write_executable(anchor_dir / "commands" / "run_anchor_caat_attention_jobs.sh", "\n".join(lines) + "\n")


def write_download_hint(anchor_dir: Path) -> None:
    text = """#!/usr/bin/env bash
set -euo pipefail

# UniRef90 is large. As of 2026-06-10, uniref90.fasta.gz is about 30 GB compressed.
# Put it on D: or another roomy disk, then export UNIREF90_FASTA for run_anchor_msa_jobs.sh.
mkdir -p /mnt/d/databases/uniprot/uniref90
cd /mnt/d/databases/uniprot/uniref90
wget -c https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref90/uniref90.fasta.gz

echo
echo "If jackhmmer accepts gzip on your install:"
echo "  export UNIREF90_FASTA=/mnt/d/databases/uniprot/uniref90/uniref90.fasta.gz"
echo
echo "If it does not, decompress first. This needs much more disk:"
echo "  gzip -dc uniref90.fasta.gz > uniref90.fasta"
echo "  export UNIREF90_FASTA=/mnt/d/databases/uniprot/uniref90/uniref90.fasta"
"""
    write_executable(anchor_dir / "commands" / "download_uniref90_hint.sh", text)


def write_report(anchor_dir: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "# Transition Anchor MSA / ACE / CAAT Job Prep",
        "",
        f"Prepared candidates: `{len(rows)}`",
        "",
        "## Order",
        "1. Install/refresh PEG ACE and CAAT environments.",
        "2. Download or point to UniRef90.",
        "3. Generate JackHMMER MSAs.",
        "4. Extract reference chains from local mmCIF.",
        "5. Run ACE.",
        "6. Run CAAT attention extraction.",
        "7. Convert ACE/CAAT outputs into the manual input CSVs, then rerun transition-anchor fusion.",
        "",
        "## Scripts",
        "- `commands/download_uniref90_hint.sh`",
        "- `commands/run_anchor_msa_jobs.sh`",
        "- `commands/extract_anchor_reference_chains.sh`",
        "- `commands/run_anchor_ace_jobs.sh`",
        "- `commands/run_anchor_caat_attention_jobs.sh`",
        "",
        "## Notes",
        "- ACE needs deep, biologically meaningful MSAs; shallow smoke-test alignments should not be interpreted as evidence.",
        "- CAAT is useful here as an attribution contrast, not as the biological truth.",
        "- The interesting PEG signal is often strong ACE with weak CAAT: a possible hidden transition anchor.",
    ]
    (anchor_dir / "msa_job_prep_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-dir", type=Path, default=DEFAULT_ANCHOR_DIR)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--mmcif-dir", type=Path, default=Path("data/mmcif"))
    parser.add_argument("--max-candidates", type=int)
    args = parser.parse_args()

    anchor_dir = args.anchor_dir
    manifest = args.candidate_manifest or anchor_dir / "transition_anchor_candidate_manifest.csv"
    rows = build_job_rows(anchor_dir, manifest, args.max_candidates)

    fields = [
        "candidate_id",
        "protein_id",
        "uniprot_id",
        "sequence_length",
        "switching_region",
        "fasta_path",
        "msa_dir",
        "jackhmmer_stockholm",
        "jackhmmer_tblout",
        "jackhmmer_log",
        "msa_fasta",
        "msa_a3m",
        "caat_input_path",
        "caat_result_dir",
        "caat_attention_dir",
        "caat_visualization_dir",
        "reference_pdb1",
        "reference_chain1",
        "reference_pdb2",
        "reference_chain2",
        "reference_pdb1_path",
        "reference_pdb2_path",
        "has_reference_pair",
    ]
    write_csv(anchor_dir / "msa_job_manifest.csv", rows, fields)
    write_download_hint(anchor_dir)
    write_msa_script(anchor_dir, rows)
    write_reference_script(anchor_dir, rows, args.mmcif_dir)
    write_ace_script(anchor_dir, rows)
    write_caat_script(anchor_dir, rows)
    write_report(anchor_dir, rows)

    metadata = {
        "candidate_count": len(rows),
        "anchor_dir": str(anchor_dir),
        "msa_job_manifest": str(anchor_dir / "msa_job_manifest.csv"),
        "commands": {
            "download_uniref90_hint": str(anchor_dir / "commands" / "download_uniref90_hint.sh"),
            "run_anchor_msa_jobs": str(anchor_dir / "commands" / "run_anchor_msa_jobs.sh"),
            "extract_anchor_reference_chains": str(anchor_dir / "commands" / "extract_anchor_reference_chains.sh"),
            "run_anchor_ace_jobs": str(anchor_dir / "commands" / "run_anchor_ace_jobs.sh"),
            "run_anchor_caat_attention_jobs": str(anchor_dir / "commands" / "run_anchor_caat_attention_jobs.sh"),
        },
    }
    (anchor_dir / "msa_job_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
