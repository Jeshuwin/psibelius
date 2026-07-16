from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from protein_ensemble.preprocessing.download import (
    DownloadError,
    _verified_ssl_context,
    download_mmcif,
    mmcif_path,
)
from protein_ensemble.preprocessing.geometry import (
    TORSION_NAMES,
    build_backbone_graph,
    compute_backbone_torsions,
    compute_residue_frames,
)
from protein_ensemble.preprocessing.structure import (
    BackboneChain,
    StructureParseError,
    extract_backbone_chain,
)
from protein_ensemble.proteome.search import best_ungapped_window


UNIPROT_ENTRY_URL = "https://rest.uniprot.org/uniprotkb/{accession}.json"
ALPHAFOLD_API_URL = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
ALPHAFOLD_CIF_URL = "https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v{version}.cif"


@dataclass
class CandidateChunk:
    accession: str
    gene_name: str
    protein_name: str
    protein_length: int
    chunk_start: int
    chunk_end: int
    chunk_sequence: str
    signature_ids: list[str] = field(default_factory=list)
    match_classes: list[str] = field(default_factory=list)
    best_proteome_hit_score: float = 0.0
    best_identity: float = 0.0

    @property
    def chunk_id(self) -> str:
        return f"{safe_id(self.accession)}_{self.chunk_start}_{self.chunk_end}"

    @property
    def chunk_length(self) -> int:
        return self.chunk_end - self.chunk_start + 1


@dataclass(frozen=True)
class PdbXref:
    accession: str
    pdb_id: str
    chain_id: str
    uniprot_start: int
    uniprot_end: int
    method: str
    resolution: str


@dataclass(frozen=True)
class ChunkSlice:
    start0: int
    end0: int
    mode: str
    sequence_identity: float
    uniprot_start: int
    uniprot_end: int


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _to_int(value: object, default: int = 0) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        parsed = float(str(value))
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed):
        return default
    return parsed


def load_candidate_chunks(
    hits_csv: str | Path,
    *,
    accessions: set[str] | None = None,
) -> list[CandidateChunk]:
    chunks: dict[tuple[str, int, int], CandidateChunk] = {}
    for row in read_csv(hits_csv):
        accession = row.get("accession", "").strip()
        if accessions and accession not in accessions:
            continue
        chunk_start = _to_int(row.get("chunk_start_1based"))
        chunk_end = _to_int(row.get("chunk_end_1based"))
        if not accession or chunk_start <= 0 or chunk_end < chunk_start:
            continue

        key = (accession, chunk_start, chunk_end)
        chunk = chunks.get(key)
        if chunk is None:
            chunk = CandidateChunk(
                accession=accession,
                gene_name=row.get("gene_name", ""),
                protein_name=row.get("protein_name", ""),
                protein_length=_to_int(row.get("protein_length")),
                chunk_start=chunk_start,
                chunk_end=chunk_end,
                chunk_sequence=row.get("chunk_sequence", ""),
            )
            chunks[key] = chunk

        signature_id = row.get("signature_id", "")
        if signature_id and signature_id not in chunk.signature_ids:
            chunk.signature_ids.append(signature_id)
        match_class = row.get("match_class", "")
        if match_class and match_class not in chunk.match_classes:
            chunk.match_classes.append(match_class)
        chunk.best_proteome_hit_score = max(
            chunk.best_proteome_hit_score,
            _to_float(row.get("proteome_hit_score")),
        )
        chunk.best_identity = max(chunk.best_identity, _to_float(row.get("identity")))

    return sorted(
        chunks.values(),
        key=lambda item: (-item.best_proteome_hit_score, item.gene_name, item.accession),
    )


def _fetch_bytes(url: str, *, timeout_seconds: int = 90) -> bytes:
    request = Request(url, headers={"User-Agent": "Psibelius/0.1"})
    with urlopen(request, timeout=timeout_seconds, context=_verified_ssl_context()) as response:
        return response.read()


def fetch_json_cached(
    url: str,
    cache_path: str | Path,
    *,
    force: bool = False,
    timeout_seconds: int = 90,
) -> object | None:
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = _fetch_bytes(url, timeout_seconds=timeout_seconds)
    except (HTTPError, URLError, TimeoutError):
        return None
    cache_path.write_bytes(data)
    return json.loads(data.decode("utf-8"))


def download_file(
    url: str,
    dest: str | Path,
    *,
    force: bool = False,
    timeout_seconds: int = 180,
) -> Path:
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    data = _fetch_bytes(url, timeout_seconds=timeout_seconds)
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def get_property(xref: dict[str, object], key: str) -> str:
    for prop in xref.get("properties", []) or []:
        if not isinstance(prop, dict):
            continue
        if str(prop.get("key", "")).lower() == key.lower():
            return str(prop.get("value", ""))
    return ""


def parse_pdb_chain_ranges(accession: str, pdb_id: str, chains: str, method: str, resolution: str) -> list[PdbXref]:
    xrefs: list[PdbXref] = []
    for part in re.split(r"\s*,\s*", chains.strip()):
        match = re.match(r"(?P<chains>[^=]+)=(?P<start>\d+)-(?P<end>\d+)", part.strip())
        if not match:
            continue
        start = int(match.group("start"))
        end = int(match.group("end"))
        chain_names = re.split(r"[/\s]+", match.group("chains").strip())
        for chain_id in chain_names:
            chain_id = chain_id.strip()
            if chain_id:
                xrefs.append(
                    PdbXref(
                        accession=accession,
                        pdb_id=pdb_id.upper(),
                        chain_id=chain_id,
                        uniprot_start=start,
                        uniprot_end=end,
                        method=method,
                        resolution=resolution,
                    )
                )
    return xrefs


def parse_uniprot_pdb_xrefs(accession: str, payload: object | None) -> list[PdbXref]:
    if not isinstance(payload, dict):
        return []
    results: list[PdbXref] = []
    for xref in payload.get("uniProtKBCrossReferences", []) or []:
        if not isinstance(xref, dict) or xref.get("database") != "PDB":
            continue
        pdb_id = str(xref.get("id", "")).upper()
        chains = get_property(xref, "Chains")
        if not pdb_id or not chains:
            continue
        method = get_property(xref, "Method")
        resolution = get_property(xref, "Resolution")
        results.extend(parse_pdb_chain_ranges(accession, pdb_id, chains, method, resolution))
    return results


def fetch_uniprot_pdb_xrefs(
    accession: str,
    cache_dir: str | Path,
    *,
    force: bool = False,
) -> list[PdbXref]:
    payload = fetch_uniprot_entry(accession, cache_dir, force=force)
    return parse_uniprot_pdb_xrefs(accession, payload)


def fetch_uniprot_entry(
    accession: str,
    cache_dir: str | Path,
    *,
    force: bool = False,
) -> object | None:
    return fetch_json_cached(
        UNIPROT_ENTRY_URL.format(accession=accession),
        Path(cache_dir) / f"{accession}.json",
        force=force,
    )


def parse_uniprot_sequence(payload: object | None) -> str:
    if not isinstance(payload, dict):
        return ""
    sequence = payload.get("sequence")
    if not isinstance(sequence, dict):
        return ""
    return str(sequence.get("value", "")).strip()


def fetch_alphafold_prediction(
    accession: str,
    cache_dir: str | Path,
    *,
    force: bool = False,
) -> dict[str, object] | None:
    payload = fetch_json_cached(
        ALPHAFOLD_API_URL.format(accession=accession),
        Path(cache_dir) / f"{accession}.json",
        force=force,
    )
    if not isinstance(payload, list) or not payload:
        return None
    candidates = [item for item in payload if isinstance(item, dict)]
    if not candidates:
        return None
    return max(candidates, key=lambda item: _to_int(item.get("latestVersion")))


def alphafold_cif_url(accession: str, prediction: dict[str, object]) -> tuple[str, str]:
    url = str(prediction.get("cifUrl", "") or "")
    version = _to_int(prediction.get("latestVersion"), default=0)
    if not url:
        if version <= 0:
            version = 4
        url = ALPHAFOLD_CIF_URL.format(accession=accession, version=version)
    filename = Path(url.split("?", 1)[0]).name
    return url, filename or f"AF-{accession}-F1-model_v{version}.cif"


def download_alphafold_cif(
    accession: str,
    prediction: dict[str, object],
    model_dir: str | Path,
    *,
    force: bool = False,
) -> Path:
    url, filename = alphafold_cif_url(accession, prediction)
    return download_file(url, Path(model_dir) / filename, force=force, timeout_seconds=240)


def list_chain_ids(cif_path: str | Path) -> list[str]:
    try:
        import gemmi  # type: ignore
    except ImportError as exc:
        raise StructureParseError("gemmi is required for coordinate parsing") from exc
    structure = gemmi.read_structure(str(cif_path))
    if len(structure) == 0:
        return []
    return [str(chain.name) for chain in structure[0]]


def extract_backbone_auto(cif_path: str | Path, structure_id: str, preferred_chain: str | None = None) -> BackboneChain:
    chain_ids = list_chain_ids(cif_path)
    ordered: list[str] = []
    for chain_id in [preferred_chain, "A", *chain_ids]:
        if chain_id and chain_id not in ordered:
            ordered.append(chain_id)

    errors: list[str] = []
    for chain_id in ordered:
        try:
            return extract_backbone_chain(cif_path, structure_id, chain_id)
        except StructureParseError as exc:
            errors.append(f"{chain_id}: {exc}")
    raise StructureParseError("; ".join(errors) or f"No chains found in {cif_path}")


def sequence_identity(a: str, b: str) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(left == right for left, right in zip(a, b)) / len(a)


def locate_chunk(
    backbone: BackboneChain,
    chunk: CandidateChunk,
    *,
    prefer_uniprot_numbering: bool,
    uniprot_sequence: str | None = None,
    allow_partial_overlap: bool = False,
) -> ChunkSlice | None:
    observed = backbone.sequence
    expected = chunk.chunk_sequence
    if expected:
        start = observed.find(expected)
        if start >= 0:
            return ChunkSlice(
                start,
                start + len(expected),
                "exact_sequence",
                1.0,
                chunk.chunk_start,
                chunk.chunk_end,
            )

        match = best_ungapped_window(expected, observed)
        if match is not None and match.identity >= 0.95:
            return ChunkSlice(
                match.start,
                match.end,
                "fuzzy_sequence",
                match.identity,
                chunk.chunk_start,
                chunk.chunk_end,
            )

    if prefer_uniprot_numbering and len(observed) >= chunk.chunk_end:
        start0 = chunk.chunk_start - 1
        end0 = chunk.chunk_end
        candidate = observed[start0:end0]
        identity = sequence_identity(candidate, expected) if expected else 1.0
        if not expected or identity >= 0.80:
            return ChunkSlice(
                start0,
                end0,
                "uniprot_index",
                identity,
                chunk.chunk_start,
                chunk.chunk_end,
            )

    if allow_partial_overlap and uniprot_sequence:
        match = best_ungapped_window(observed, uniprot_sequence)
        if match is not None and match.identity >= 0.70:
            observed_uniprot_start = match.start + 1
            observed_uniprot_end = match.end
            overlap_start = max(observed_uniprot_start, chunk.chunk_start)
            overlap_end = min(observed_uniprot_end, chunk.chunk_end)
            if overlap_end >= overlap_start:
                start0 = overlap_start - observed_uniprot_start
                end0 = overlap_end - observed_uniprot_start + 1
                if end0 - start0 >= 12:
                    return ChunkSlice(
                        start0,
                        end0,
                        "partial_uniprot_alignment",
                        match.identity,
                        overlap_start,
                        overlap_end,
                    )

    return None


def write_torsion_table(
    path: str | Path,
    chunk: CandidateChunk,
    sequence: str,
    torsion_angles: np.ndarray,
    torsion_sincos: np.ndarray,
    torsion_mask: np.ndarray,
    *,
    uniprot_start: int,
) -> None:
    rows: list[dict[str, object]] = []
    for index, aa in enumerate(sequence):
        row: dict[str, object] = {
            "chunk_id": chunk.chunk_id,
            "accession": chunk.accession,
            "gene_name": chunk.gene_name,
            "residue_offset": index,
            "uniprot_position": uniprot_start + index,
            "aa": aa,
        }
        for torsion_index, name in enumerate(TORSION_NAMES):
            angle = torsion_angles[index, torsion_index]
            row[f"{name}_rad"] = "" if not torsion_mask[index, torsion_index] else float(angle)
            row[f"{name}_deg"] = "" if not torsion_mask[index, torsion_index] else float(np.rad2deg(angle))
            row[f"{name}_sin"] = float(torsion_sincos[index, torsion_index, 0])
            row[f"{name}_cos"] = float(torsion_sincos[index, torsion_index, 1])
            row[f"{name}_mask"] = bool(torsion_mask[index, torsion_index])
        rows.append(row)
    write_csv(path, rows)


def build_chunk_geometry(
    chunk: CandidateChunk,
    cif_path: str | Path,
    out_dir: str | Path,
    *,
    source: str,
    structure_id: str,
    preferred_chain: str | None = None,
    prefer_uniprot_numbering: bool = False,
    uniprot_sequence: str | None = None,
    allow_partial_overlap: bool = False,
    k_neighbors: int = 16,
) -> dict[str, object]:
    out_dir = Path(out_dir)
    backbone = extract_backbone_auto(cif_path, structure_id, preferred_chain=preferred_chain)
    chunk_slice = locate_chunk(
        backbone,
        chunk,
        prefer_uniprot_numbering=prefer_uniprot_numbering,
        uniprot_sequence=uniprot_sequence,
        allow_partial_overlap=allow_partial_overlap,
    )
    if chunk_slice is None:
        raise StructureParseError(
            f"Could not locate chunk {chunk.chunk_id} in {structure_id} chain {backbone.chain_id}"
        )

    coords = backbone.coords[chunk_slice.start0 : chunk_slice.end0].astype(np.float32)
    sequence = backbone.sequence[chunk_slice.start0 : chunk_slice.end0]
    torsion_angles, torsion_sincos, torsion_mask = compute_backbone_torsions(coords)
    frames, frame_origins = compute_residue_frames(coords)
    graph = build_backbone_graph(coords, k_neighbors=k_neighbors)

    source_id = safe_id(f"{source}_{structure_id}_{backbone.chain_id}")
    npz_path = out_dir / "chunk_geometry" / f"{chunk.chunk_id}_{source_id}.npz"
    torsion_path = out_dir / "torsions" / f"{chunk.chunk_id}_{source_id}_torsions.csv"
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "chunk_id": chunk.chunk_id,
        "accession": chunk.accession,
        "gene_name": chunk.gene_name,
        "protein_name": chunk.protein_name,
        "chunk_start_1based": chunk.chunk_start,
        "chunk_end_1based": chunk.chunk_end,
        "source": source,
        "structure_id": structure_id,
        "chain_id": backbone.chain_id,
        "cif_path": str(cif_path),
        "slice_start0": chunk_slice.start0,
        "slice_end0": chunk_slice.end0,
        "resolved_uniprot_start": chunk_slice.uniprot_start,
        "resolved_uniprot_end": chunk_slice.uniprot_end,
        "slice_mode": chunk_slice.mode,
        "slice_sequence_identity": chunk_slice.sequence_identity,
        "signature_ids": chunk.signature_ids,
        "match_classes": chunk.match_classes,
        "warnings": backbone.warnings,
    }

    np.savez_compressed(
        npz_path,
        sequence=np.asarray(sequence),
        coords=coords,
        mask=np.ones((len(sequence),), dtype=bool),
        torsion_angles=torsion_angles.astype(np.float32),
        torsion_sincos=torsion_sincos.astype(np.float32),
        torsion_mask=torsion_mask,
        frames=frames.astype(np.float32),
        frame_origins=frame_origins.astype(np.float32),
        edge_index=graph.edge_index,
        edge_kind=graph.edge_kind,
        edge_distance=graph.edge_distance,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    write_torsion_table(
        torsion_path,
        chunk,
        sequence,
        torsion_angles,
        torsion_sincos,
        torsion_mask,
        uniprot_start=chunk_slice.uniprot_start,
    )

    return {
        "structure_id": structure_id,
        "chain_id": backbone.chain_id,
        "sequence_length": len(sequence),
        "slice_mode": chunk_slice.mode,
        "slice_sequence_identity": chunk_slice.sequence_identity,
        "resolved_uniprot_start": chunk_slice.uniprot_start,
        "resolved_uniprot_end": chunk_slice.uniprot_end,
        "geometry_npz": str(npz_path),
        "torsion_csv": str(torsion_path),
    }


def xref_overlaps_chunk(xref: PdbXref, chunk: CandidateChunk) -> bool:
    return max(xref.uniprot_start, chunk.chunk_start) <= min(xref.uniprot_end, chunk.chunk_end)


def xref_sort_key(xref: PdbXref, chunk: CandidateChunk) -> tuple[int, float, str]:
    overlap = max(0, min(xref.uniprot_end, chunk.chunk_end) - max(xref.uniprot_start, chunk.chunk_start) + 1)
    resolution = _to_float(xref.resolution, default=99.0)
    return (-overlap, resolution, xref.pdb_id)


def resolve_chunks(
    chunks: list[CandidateChunk],
    out_dir: str | Path,
    *,
    mmcif_dir: str | Path,
    force_download: bool = False,
    build_alphafold: bool = True,
    fetch_xrefs: bool = True,
    build_experimental: bool = False,
    download_experimental: bool = False,
    max_pdb_per_candidate: int = 3,
    k_neighbors: int = 16,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    out_dir = Path(out_dir)
    model_dir = out_dir / "alphafold_models"
    alphafold_cache = out_dir / "alphafold_metadata"
    uniprot_cache = out_dir / "uniprot_entries"

    manifest_rows: list[dict[str, object]] = []
    xref_rows: list[dict[str, object]] = []
    source_rows: list[dict[str, object]] = []

    for chunk in chunks:
        xrefs: list[PdbXref] = []
        uniprot_sequence = ""
        if fetch_xrefs:
            uniprot_payload = fetch_uniprot_entry(chunk.accession, uniprot_cache, force=force_download)
            uniprot_sequence = parse_uniprot_sequence(uniprot_payload)
            xrefs = parse_uniprot_pdb_xrefs(chunk.accession, uniprot_payload)
            for xref in xrefs:
                xref_rows.append(
                    {
                        "accession": xref.accession,
                        "gene_name": chunk.gene_name,
                        "chunk_id": chunk.chunk_id,
                        "pdb_id": xref.pdb_id,
                        "chain_id": xref.chain_id,
                        "uniprot_start": xref.uniprot_start,
                        "uniprot_end": xref.uniprot_end,
                        "overlaps_chunk": xref_overlaps_chunk(xref, chunk),
                        "method": xref.method,
                        "resolution": xref.resolution,
                    }
                )

        base_row: dict[str, object] = {
            "chunk_id": chunk.chunk_id,
            "accession": chunk.accession,
            "gene_name": chunk.gene_name,
            "protein_name": chunk.protein_name,
            "protein_length": chunk.protein_length,
            "chunk_start_1based": chunk.chunk_start,
            "chunk_end_1based": chunk.chunk_end,
            "chunk_length": chunk.chunk_length,
            "signature_ids": ";".join(chunk.signature_ids),
            "match_classes": ";".join(chunk.match_classes),
            "best_proteome_hit_score": chunk.best_proteome_hit_score,
            "best_identity": chunk.best_identity,
            "pdb_xref_count": len({xref.pdb_id for xref in xrefs}),
            "overlapping_pdb_xref_count": len({xref.pdb_id for xref in xrefs if xref_overlaps_chunk(xref, chunk)}),
        }

        if build_alphafold:
            row = dict(base_row)
            row["source"] = "alphafold"
            prediction = fetch_alphafold_prediction(chunk.accession, alphafold_cache, force=force_download)
            if prediction is None:
                row["status"] = "missing_alphafold_prediction"
                manifest_rows.append(row)
            else:
                row["alphafold_latest_version"] = _to_int(prediction.get("latestVersion"))
                row["alphafold_global_metric"] = prediction.get("globalMetricValue", "")
                try:
                    cif_path = download_alphafold_cif(
                        chunk.accession,
                        prediction,
                        model_dir,
                        force=force_download,
                    )
                    built = build_chunk_geometry(
                        chunk,
                        cif_path,
                        out_dir,
                        source="alphafold",
                        structure_id=f"AF-{chunk.accession}-F1",
                        prefer_uniprot_numbering=True,
                        k_neighbors=k_neighbors,
                    )
                    row.update(built)
                    row["status"] = "success"
                    row["cif_path"] = str(cif_path)
                except (HTTPError, URLError, TimeoutError, OSError, StructureParseError, ValueError) as exc:
                    row["status"] = "failed"
                    row["error"] = str(exc)
                manifest_rows.append(row)
                source_rows.append(
                    {
                        "accession": chunk.accession,
                        "chunk_id": chunk.chunk_id,
                        "source": "alphafold",
                        "status": row["status"],
                        "latest_version": row.get("alphafold_latest_version", ""),
                        "global_metric": row.get("alphafold_global_metric", ""),
                        "cif_path": row.get("cif_path", ""),
                    }
                )

        if build_experimental:
            candidates = [xref for xref in xrefs if xref_overlaps_chunk(xref, chunk)]
            candidates = sorted(candidates, key=lambda xref: xref_sort_key(xref, chunk))[:max_pdb_per_candidate]
            if not candidates:
                row = dict(base_row)
                row.update({"source": "experimental_pdb", "status": "no_overlapping_pdb_xref"})
                manifest_rows.append(row)
            for xref in candidates:
                row = dict(base_row)
                row.update(
                    {
                        "source": "experimental_pdb",
                        "pdb_id": xref.pdb_id,
                        "xref_chain_id": xref.chain_id,
                        "xref_uniprot_start": xref.uniprot_start,
                        "xref_uniprot_end": xref.uniprot_end,
                    }
                )
                cif_path = mmcif_path(mmcif_dir, xref.pdb_id)
                if not cif_path.exists() and download_experimental:
                    try:
                        cif_path = download_mmcif(xref.pdb_id, mmcif_dir, force=force_download)
                    except DownloadError as exc:
                        row["status"] = "download_failed"
                        row["error"] = str(exc)
                        manifest_rows.append(row)
                        continue
                if not cif_path.exists():
                    row["status"] = "missing_cached_mmcif"
                    manifest_rows.append(row)
                    continue
                try:
                    built = build_chunk_geometry(
                        chunk,
                        cif_path,
                        out_dir,
                        source="experimental_pdb",
                        structure_id=xref.pdb_id,
                        preferred_chain=xref.chain_id,
                        prefer_uniprot_numbering=False,
                        uniprot_sequence=uniprot_sequence,
                        allow_partial_overlap=True,
                        k_neighbors=k_neighbors,
                    )
                    row.update(built)
                    row["status"] = "success"
                    row["cif_path"] = str(cif_path)
                except (StructureParseError, ValueError, OSError) as exc:
                    row["status"] = "failed"
                    row["error"] = str(exc)
                manifest_rows.append(row)
                source_rows.append(
                    {
                        "accession": chunk.accession,
                        "chunk_id": chunk.chunk_id,
                        "source": "experimental_pdb",
                        "status": row["status"],
                        "pdb_id": xref.pdb_id,
                        "chain_id": xref.chain_id,
                        "cif_path": row.get("cif_path", ""),
                    }
                )

    return manifest_rows, xref_rows, source_rows


def build_summary(manifest_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in manifest_rows:
        grouped.setdefault(str(row.get("chunk_id", "")), []).append(row)

    summary: list[dict[str, object]] = []
    for chunk_id, rows in sorted(grouped.items()):
        successes = [row for row in rows if row.get("status") == "success"]
        alphafold = [row for row in rows if row.get("source") == "alphafold"]
        experimental = [row for row in rows if row.get("source") == "experimental_pdb"]
        first = rows[0]
        summary.append(
            {
                "chunk_id": chunk_id,
                "accession": first.get("accession", ""),
                "gene_name": first.get("gene_name", ""),
                "protein_name": first.get("protein_name", ""),
                "chunk_start_1based": first.get("chunk_start_1based", ""),
                "chunk_end_1based": first.get("chunk_end_1based", ""),
                "best_proteome_hit_score": first.get("best_proteome_hit_score", ""),
                "alphafold_status": alphafold[0].get("status", "") if alphafold else "",
                "experimental_success_count": sum(row.get("status") == "success" for row in experimental),
                "total_success_count": len(successes),
                "geometry_npz": ";".join(str(row.get("geometry_npz", "")) for row in successes),
                "torsion_csv": ";".join(str(row.get("torsion_csv", "")) for row in successes),
            }
        )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve proteome fold-switch candidate chunks to coordinate-backed geometry records."
    )
    parser.add_argument(
        "--hits-csv",
        type=Path,
        default=Path("data/proteome_search_full/human_proteome_foldswitch_hits.csv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/human_candidate_structures"))
    parser.add_argument("--mmcif-dir", type=Path, default=Path("data/mmcif"))
    parser.add_argument("--accession", action="append", default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--skip-alphafold", action="store_true")
    parser.add_argument("--skip-uniprot-xrefs", action="store_true")
    parser.add_argument("--experimental", action="store_true", help="Attempt experimental PDB chunk geometry.")
    parser.add_argument(
        "--download-experimental",
        action="store_true",
        help="Download missing RCSB mmCIF files while attempting experimental PDB chunk geometry.",
    )
    parser.add_argument("--max-pdb-per-candidate", type=int, default=3)
    parser.add_argument("--k-neighbors", type=int, default=16)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    accessions = set(args.accession) if args.accession else None
    chunks = load_candidate_chunks(args.hits_csv, accessions=accessions)
    if args.limit is not None:
        chunks = chunks[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows, xref_rows, source_rows = resolve_chunks(
        chunks,
        args.out_dir,
        mmcif_dir=args.mmcif_dir,
        force_download=args.force_download,
        build_alphafold=not args.skip_alphafold,
        fetch_xrefs=not args.skip_uniprot_xrefs,
        build_experimental=args.experimental,
        download_experimental=args.download_experimental,
        max_pdb_per_candidate=args.max_pdb_per_candidate,
        k_neighbors=args.k_neighbors,
    )

    write_csv(args.out_dir / "candidate_structure_manifest.csv", manifest_rows)
    write_csv(args.out_dir / "candidate_pdb_xrefs.csv", xref_rows)
    write_csv(args.out_dir / "structure_sources.csv", source_rows)
    write_csv(args.out_dir / "candidate_structure_summary.csv", build_summary(manifest_rows))
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "hits_csv": str(args.hits_csv),
                "candidate_chunk_count": len(chunks),
                "manifest_row_count": len(manifest_rows),
                "pdb_xref_row_count": len(xref_rows),
                "build_alphafold": not args.skip_alphafold,
                "build_experimental": args.experimental,
                "download_experimental": args.download_experimental,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    success_count = sum(row.get("status") == "success" for row in manifest_rows)
    print(
        "Done: "
        f"{len(chunks)} chunks, {success_count} successful geometry records. "
        f"Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
