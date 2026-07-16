from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from protein_ensemble.preprocessing.download import _verified_ssl_context


UNIPROT_PROTEOME_FASTA_URL = (
    "https://rest.uniprot.org/uniprotkb/stream?"
    "compressed=false&format=fasta&query=%28proteome%3A{proteome_id}%29{reviewed_filter}"
)
XCL1_ACCESSION = "P47992"
XCL1_CANONICAL_SWITCH_FRAGMENT = "DPQATWVRDVVRSMDRKSNTRN"


@dataclass(frozen=True)
class ProteomeRecord:
    accession: str
    entry_name: str
    gene_name: str
    protein_name: str
    organism: str
    sequence: str


@dataclass(frozen=True)
class Signature:
    signature_id: str
    sequence: str
    source: str
    state_a: str
    state_b: str
    switchability_score: float | None = None
    classification: str | None = None


@dataclass(frozen=True)
class WindowMatch:
    start: int
    end: int
    identity: float
    matches: int
    mismatches: int
    window_sequence: str


def clean_sequence(sequence: str) -> str:
    return "".join(ch for ch in sequence.upper() if ch.isalpha())


def download_uniprot_proteome(
    proteome_id: str,
    out_path: str | Path,
    *,
    force: bool = False,
    reviewed_only: bool = True,
) -> Path:
    out_path = Path(out_path)
    if out_path.exists() and not force:
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    reviewed_filter = "%20AND%20%28reviewed%3Atrue%29" if reviewed_only else ""
    url = UNIPROT_PROTEOME_FASTA_URL.format(
        proteome_id=proteome_id,
        reviewed_filter=reviewed_filter,
    )
    with urlopen(url, timeout=180, context=_verified_ssl_context()) as response:
        data = response.read()
    out_path.write_bytes(data)
    return out_path


def parse_uniprot_header(header: str) -> tuple[str, str, str, str, str]:
    clean = header[1:] if header.startswith(">") else header
    parts = clean.split(" ", 1)
    id_part = parts[0]
    description = parts[1] if len(parts) > 1 else ""
    id_fields = id_part.split("|")
    accession = id_fields[1] if len(id_fields) >= 2 else id_part
    entry_name = id_fields[2] if len(id_fields) >= 3 else accession

    gene_match = re.search(r"\bGN=([^ ]+)", description)
    organism_match = re.search(r"\bOS=(.*?)(?:\sOX=|\sGN=|\sPE=|\sSV=|$)", description)
    protein_name = re.split(r"\sOS=", description, maxsplit=1)[0].strip()
    return (
        accession,
        entry_name,
        gene_match.group(1) if gene_match else "",
        protein_name,
        organism_match.group(1).strip() if organism_match else "",
    )


def read_fasta(path: str | Path) -> list[ProteomeRecord]:
    records: list[ProteomeRecord] = []
    header: str | None = None
    seq_lines: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    accession, entry_name, gene_name, protein_name, organism = parse_uniprot_header(header)
                    records.append(
                        ProteomeRecord(
                            accession=accession,
                            entry_name=entry_name,
                            gene_name=gene_name,
                            protein_name=protein_name,
                            organism=organism,
                            sequence=clean_sequence("".join(seq_lines)),
                        )
                    )
                header = line
                seq_lines = []
            else:
                seq_lines.append(line)
    if header is not None:
        accession, entry_name, gene_name, protein_name, organism = parse_uniprot_header(header)
        records.append(
            ProteomeRecord(
                accession=accession,
                entry_name=entry_name,
                gene_name=gene_name,
                protein_name=protein_name,
                organism=organism,
                sequence=clean_sequence("".join(seq_lines)),
            )
        )
    return records


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_signature_rows(
    *,
    extant_dir: Path | None,
    fold_switcher_dir: Path | None,
    switchability_dir: Path | None,
    include_xcl1_seed: bool = True,
) -> list[Signature]:
    signatures: dict[str, Signature] = {}

    if extant_dir is not None:
        table_path = extant_dir / "TableS1.csv"
        for row in read_csv(table_path):
            p1 = row.get("PDB1", "").strip()
            p2 = row.get(" PDB2", row.get("PDB2", "")).strip()
            fragment = clean_sequence(row.get(" Frag_seq", row.get("Frag_seq", "")))
            if not fragment:
                continue
            sig_id = f"extant_{p1}_{p2}".strip("_")
            signatures[sig_id] = Signature(
                signature_id=sig_id,
                sequence=fragment,
                source="extant_fold_switchers/TableS1.csv",
                state_a=p1,
                state_b=p2,
            )

    manifest_sequences: dict[str, str] = {}
    if fold_switcher_dir is not None:
        manifest_path = fold_switcher_dir / "manifest" / "fold_switcher_manifest.csv"
        for row in read_csv(manifest_path):
            sequence_id = row.get("sequence_id", "")
            sequence = clean_sequence(row.get("processed_sequence", ""))
            if sequence_id and sequence:
                manifest_sequences[sequence_id] = sequence

    score_rows = []
    if switchability_dir is not None:
        score_rows = read_csv(switchability_dir / "switchability_scores.csv")

    for row in score_rows:
        protein_id = row.get("protein_id", "")
        sequence = manifest_sequences.get(protein_id, "")
        if not sequence:
            continue
        sig_id = f"switchability_{protein_id}"
        signatures[sig_id] = Signature(
            signature_id=sig_id,
            sequence=sequence,
            source="switchability_scores.csv",
            state_a=row.get("state_a", ""),
            state_b=row.get("state_b", ""),
            switchability_score=float(row.get("switchability_score", "0") or 0),
            classification=row.get("classification", ""),
        )

    if include_xcl1_seed:
        signatures["xcl1_canonical_switch_fragment"] = Signature(
            signature_id="xcl1_canonical_switch_fragment",
            sequence=XCL1_CANONICAL_SWITCH_FRAGMENT,
            source="UniProt P47992 canonical XCL1 seed",
            state_a="2HDM_A",
            state_b="2N54_B/2JP1",
            switchability_score=1.0,
            classification="calibration_known_fold_switcher",
        )

    return sorted(signatures.values(), key=lambda item: (item.source, item.signature_id))


def signature_anchors(query: str, k: int = 7) -> list[str]:
    query = clean_sequence(query)
    anchors: list[str] = []
    for start in range(0, max(len(query) - k + 1, 0), k):
        anchor = query[start : start + k]
        if len(anchor) == k and "X" not in anchor:
            anchors.append(anchor)
    if not anchors and len(query) >= k:
        anchors.append(query[:k])
    return anchors


def window_identity(query: str, window: str) -> tuple[int, int]:
    matches = 0
    mismatches = 0
    for q, w in zip(query, window):
        if q == "X" or q == w:
            matches += 1
        else:
            mismatches += 1
    return matches, mismatches


def best_ungapped_window(query: str, target: str, *, anchor_k: int = 7) -> WindowMatch | None:
    query = clean_sequence(query)
    target = clean_sequence(target)
    q_len = len(query)
    if q_len == 0 or q_len > len(target):
        return None

    exact_start = target.find(query.replace("X", ""))
    if "X" not in query and exact_start >= 0:
        return WindowMatch(
            start=exact_start,
            end=exact_start + q_len,
            identity=1.0,
            matches=q_len,
            mismatches=0,
            window_sequence=target[exact_start : exact_start + q_len],
        )

    anchors = signature_anchors(query, k=anchor_k)
    if anchors and not any(anchor in target for anchor in anchors):
        return None

    best: WindowMatch | None = None
    for start in range(0, len(target) - q_len + 1):
        window = target[start : start + q_len]
        matches, mismatches = window_identity(query, window)
        identity = matches / q_len
        if best is None or identity > best.identity:
            best = WindowMatch(
                start=start,
                end=start + q_len,
                identity=identity,
                matches=matches,
                mismatches=mismatches,
                window_sequence=window,
            )
    return best


def chunk_bounds(sequence_length: int, start: int, end: int, pad: int) -> tuple[int, int]:
    return max(0, start - pad), min(sequence_length, end + pad)


def candidate_score(signature: Signature, match: WindowMatch) -> float:
    length_score = min(1.0, len(signature.sequence) / 40.0)
    source_score = 0.8
    if signature.switchability_score is not None:
        source_score = max(source_score, min(1.0, signature.switchability_score))
    if signature.signature_id.startswith("xcl1_"):
        source_score = 1.0
    return match.identity * (0.65 + 0.35 * length_score) * source_score


def match_class(signature: Signature, record: ProteomeRecord, match: WindowMatch) -> str:
    if record.accession == XCL1_ACCESSION or record.gene_name == "XCL1":
        return "calibration_xcl1"
    if match.identity >= 0.999:
        return "exact_known_fold_switch_signature"
    if signature.switchability_score is not None:
        return "fuzzy_high_switchability_signature"
    return "fuzzy_extant_fold_switch_signature"


def search_proteome(
    records: list[ProteomeRecord],
    signatures: list[Signature],
    *,
    min_identity: float,
    min_signature_length: int,
    chunk_pad: int,
    max_hits_per_protein: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[tuple[str, str]]]:
    hit_rows: list[dict[str, object]] = []
    hits_by_accession: dict[str, list[dict[str, object]]] = {}
    chunk_records: list[tuple[str, str]] = []

    usable_signatures = [
        signature
        for signature in signatures
        if len(signature.sequence) >= min_signature_length
    ]

    for record in records:
        protein_hits: list[dict[str, object]] = []
        for signature in usable_signatures:
            match = best_ungapped_window(signature.sequence, record.sequence)
            if match is None or match.identity < min_identity:
                continue
            c_start, c_end = chunk_bounds(len(record.sequence), match.start, match.end, chunk_pad)
            score = candidate_score(signature, match)
            domain_fraction = len(signature.sequence) / max(len(record.sequence), 1)
            row = {
                "accession": record.accession,
                "entry_name": record.entry_name,
                "gene_name": record.gene_name,
                "protein_name": record.protein_name,
                "protein_length": len(record.sequence),
                "signature_id": signature.signature_id,
                "signature_source": signature.source,
                "signature_state_a": signature.state_a,
                "signature_state_b": signature.state_b,
                "signature_length": len(signature.sequence),
                "hit_start_1based": match.start + 1,
                "hit_end_1based": match.end,
                "identity": match.identity,
                "matches": match.matches,
                "mismatches": match.mismatches,
                "hit_sequence": match.window_sequence,
                "signature_sequence": signature.sequence,
                "chunk_start_1based": c_start + 1,
                "chunk_end_1based": c_end,
                "chunk_length": c_end - c_start,
                "chunk_sequence": record.sequence[c_start:c_end],
                "domain_level_hit": domain_fraction < 0.60,
                "domain_fraction": domain_fraction,
                "switchability_prior": "" if signature.switchability_score is None else signature.switchability_score,
                "signature_classification": signature.classification or "",
                "proteome_hit_score": score,
                "match_class": match_class(signature, record, match),
            }
            protein_hits.append(row)

        protein_hits.sort(key=lambda item: float(item["proteome_hit_score"]), reverse=True)
        for row in protein_hits[:max_hits_per_protein]:
            hit_rows.append(row)
            hits_by_accession.setdefault(record.accession, []).append(row)
            chunk_id = (
                f"{record.accession}|{record.gene_name or record.entry_name}|"
                f"{row['chunk_start_1based']}-{row['chunk_end_1based']}|{row['signature_id']}"
            )
            chunk_records.append((chunk_id, str(row["chunk_sequence"])))

    summary_rows: list[dict[str, object]] = []
    for accession, rows in hits_by_accession.items():
        best = rows[0]
        summary_rows.append(
            {
                "accession": accession,
                "entry_name": best["entry_name"],
                "gene_name": best["gene_name"],
                "protein_name": best["protein_name"],
                "protein_length": best["protein_length"],
                "best_proteome_hit_score": best["proteome_hit_score"],
                "best_identity": best["identity"],
                "best_signature_id": best["signature_id"],
                "best_match_class": best["match_class"],
                "hit_count": len(rows),
                "domain_level_candidate": any(bool(row["domain_level_hit"]) for row in rows),
                "best_hit_start_1based": best["hit_start_1based"],
                "best_hit_end_1based": best["hit_end_1based"],
                "best_chunk_start_1based": best["chunk_start_1based"],
                "best_chunk_end_1based": best["chunk_end_1based"],
            }
        )
    summary_rows.sort(key=lambda item: float(item["best_proteome_hit_score"]), reverse=True)
    hit_rows.sort(key=lambda item: float(item["proteome_hit_score"]), reverse=True)
    return hit_rows, summary_rows, chunk_records


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        seen: set[str] = set()
        for header, sequence in records:
            if header in seen:
                continue
            seen.add(header)
            handle.write(f">{header}\n")
            for start in range(0, len(sequence), 80):
                handle.write(sequence[start : start + 80] + "\n")


def write_folddisco_plan(path: Path, hit_rows: list[dict[str, object]]) -> None:
    rows = []
    for row in hit_rows:
        accession = row["accession"]
        rows.append(
            {
                "chunk_id": f"{accession}_{row['chunk_start_1based']}_{row['chunk_end_1based']}",
                "accession": accession,
                "gene_name": row["gene_name"],
                "chunk_start_1based": row["chunk_start_1based"],
                "chunk_end_1based": row["chunk_end_1based"],
                "suggested_alphafold_model": f"AF-{accession}-F1",
                "matched_signature_id": row["signature_id"],
                "signature_state_a": row["signature_state_a"],
                "signature_state_b": row["signature_state_b"],
                "note": (
                    "Use protein_ensemble.proteome.resolve_structures to fetch the current "
                    "AlphaFold CIF/version before FoldDisco."
                ),
            }
        )
    write_csv(path, rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search a UniProt proteome for fold-switcher sequence/domain signatures."
    )
    parser.add_argument("--proteome-id", default="UP000005640")
    parser.add_argument("--proteome-fasta", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/proteome_search"))
    parser.add_argument("--extant-dir", type=Path, default=Path("external/extant_fold_switchers"))
    parser.add_argument("--fold-switcher-dir", type=Path, default=Path("data/fold_switchers"))
    parser.add_argument("--switchability-dir", type=Path, default=Path("data/switchability"))
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--include-unreviewed",
        action="store_true",
        help="Search all UniProtKB entries in the proteome instead of only reviewed entries.",
    )
    parser.add_argument("--min-identity", type=float, default=0.90)
    parser.add_argument("--min-signature-length", type=int, default=18)
    parser.add_argument("--chunk-pad", type=int, default=30)
    parser.add_argument("--max-hits-per-protein", type=int, default=5)
    parser.add_argument("--no-xcl1-seed", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    proteome_scope = "all" if args.include_unreviewed else "reviewed"
    fasta_path = args.proteome_fasta or args.out_dir / f"{args.proteome_id}_{proteome_scope}.fasta"
    download_uniprot_proteome(
        args.proteome_id,
        fasta_path,
        force=args.force_download,
        reviewed_only=not args.include_unreviewed,
    )

    records = read_fasta(fasta_path)
    signatures = load_signature_rows(
        extant_dir=args.extant_dir if args.extant_dir.exists() else None,
        fold_switcher_dir=args.fold_switcher_dir if args.fold_switcher_dir.exists() else None,
        switchability_dir=args.switchability_dir if args.switchability_dir.exists() else None,
        include_xcl1_seed=not args.no_xcl1_seed,
    )
    hit_rows, summary_rows, chunks = search_proteome(
        records,
        signatures,
        min_identity=args.min_identity,
        min_signature_length=args.min_signature_length,
        chunk_pad=args.chunk_pad,
        max_hits_per_protein=args.max_hits_per_protein,
    )

    write_csv(args.out_dir / "human_proteome_foldswitch_hits.csv", hit_rows)
    write_csv(args.out_dir / "human_proteome_foldswitch_summary.csv", summary_rows)
    write_fasta(args.out_dir / "human_proteome_foldswitch_chunks.fasta", chunks)
    write_folddisco_plan(args.out_dir / "folddisco_chunk_search_plan.csv", hit_rows)
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "proteome_id": args.proteome_id,
                "proteome_fasta": str(fasta_path),
                "proteome_record_count": len(records),
                "proteome_scope": proteome_scope,
                "signature_count": len(signatures),
                "hit_count": len(hit_rows),
                "candidate_protein_count": len(summary_rows),
                "min_identity": args.min_identity,
                "min_signature_length": args.min_signature_length,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(
        "Done: "
        f"{len(records)} proteins, {len(signatures)} signatures, "
        f"{len(summary_rows)} candidate proteins. Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
