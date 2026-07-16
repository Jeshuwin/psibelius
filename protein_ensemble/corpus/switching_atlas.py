from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protein_ensemble.corpus.hard_benchmark import DEFAULT_HARD_BENCHMARK_OUT, boolish
from protein_ensemble.corpus.pdbe_experimental import read_csv, stable_hash, write_csv
from protein_ensemble.ensemble.context_presets import PRESETS
from protein_ensemble.ensemble.peg_inference import clean_sequence, infer_chunk_plan
from protein_ensemble.ensemble.torsion_path_sampler import safe_id


DEFAULT_SWITCHING_ATLAS_OUT = Path("data/psibelius_switching_atlas")
DEFAULT_SWITCHING_BENCHMARK_OUT = Path("data/psibelius_switching_benchmark")
DEFAULT_FOLD_SWITCHER_MANIFEST = Path("data/fold_switchers/manifest/fold_switcher_manifest.csv")
DEFAULT_SWITCHABILITY = Path("data/switchability/switchability_scores.csv")
DEFAULT_HARD_BENCHMARK_MANIFEST = DEFAULT_HARD_BENCHMARK_OUT / "benchmark_manifest.csv"
DEFAULT_HARD_BENCHMARK_METRICS = DEFAULT_HARD_BENCHMARK_OUT / "occupancy_metrics.csv"
DEFAULT_HARD_BENCHMARK_DRIVERS = DEFAULT_HARD_BENCHMARK_OUT / "context_drivers.csv"
DEFAULT_EXPERIMENTAL_ATLAS = Path("data/psibelius_experimental_atlas/corpus_manifest.csv")
DEFAULT_PISCES_MANIFEST = Path("data/processed/manifest.jsonl")
DEFAULT_MORPHEUS_DIR = Path("data/morpheus")
DEFAULT_TRAINING_CONTEXTS = (
    "default_cellular",
    "extracellular",
    "acidic_endosomal",
    "lysosomal",
    "antigen_bound",
    "tumor_like_extracellular",
    "thermophile_like",
    "halophile_like",
    "acidophile_like",
    "deep_sea_like",
)

MORPHEUS_LITERATURE_EXAMPLES = (
    ("RfaH", "positive", "metamorphic", 2.08, "RfaH C-terminal domain alpha-hairpin/beta-barrel switch"),
    ("XCL1", "positive", "metamorphic", 1.78, "Human lymphotactin chemokine/dimer fold switch"),
    ("KaiB", "positive", "metamorphic", 1.73, "Circadian-clock fold switch"),
    ("MAD2", "positive", "metamorphic", 1.66, "Mitotic checkpoint open/closed state switch"),
    ("Designed protein", "positive", "designed_metamorphic", 1.58, "Designed metamorphic protein from literature"),
    ("HIV-RT1", "positive", "metamorphic", 1.53, "HIV reverse transcriptase-derived switching example"),
    ("IscU", "positive", "metamorphic", 1.47, "Iron-sulfur cluster scaffold conformational switch"),
    ("MinE", "positive", "metamorphic", 1.47, "Bacterial division protein conformational switch"),
    ("Selecase", "positive", "metamorphic", 1.45, "Literature metamorphic/switching example"),
    ("CLIC1", "positive", "metamorphic", 1.37, "Chloride intracellular channel soluble/membrane-associated switch"),
    ("Luffaculin", "negative", "monomorphic", 1.53, "Morpheus monomorphic control"),
    ("Histone H3", "negative", "monomorphic", 1.50, "Morpheus monomorphic control"),
    ("Beta-lactamase", "negative", "monomorphic", 1.44, "Morpheus monomorphic control"),
    ("GFP", "negative", "monomorphic", 1.39, "Morpheus monomorphic control"),
    ("Chymotrypsinogen", "negative", "monomorphic", 1.38, "Morpheus monomorphic control"),
    ("Ribonuclease", "negative", "monomorphic", 1.29, "Morpheus monomorphic control"),
    ("Trypsin", "negative", "monomorphic", 1.27, "Morpheus monomorphic control"),
    ("Ubiquitin", "negative", "monomorphic", 1.26, "Morpheus monomorphic control"),
    ("Caspase-3", "negative", "monomorphic", 1.10, "Morpheus monomorphic control"),
)


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def row_float(value: object, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(str(value))
    except ValueError:
        return default
    return default if math.isnan(parsed) else parsed


def row_int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def source_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    counter = Counter(str(row.get("source", "")) for row in rows)
    return [{"source": source, "row_count": count} for source, count in sorted(counter.items())]


def switchability_by_id(path: Path = DEFAULT_SWITCHABILITY) -> dict[str, dict[str, str]]:
    output: dict[str, dict[str, str]] = {}
    for row in read_csv(path):
        for key in (row.get("protein_id", ""), row.get("state_a", ""), row.get("state_b", "")):
            if key:
                output[key.lower()] = row
    return output


def lookup_switchability(text: str, switchability: dict[str, dict[str, str]]) -> dict[str, str]:
    lowered = str(text).lower()
    for key, row in switchability.items():
        if key and key in lowered:
            return row
    return {}


def fold_switcher_rows(path: Path = DEFAULT_FOLD_SWITCHER_MANIFEST) -> list[dict[str, object]]:
    switchability = switchability_by_id()
    rows: list[dict[str, object]] = []
    for row in read_csv(path):
        sequence = clean_sequence(row.get("processed_sequence", ""))
        if not sequence:
            continue
        sequence_id = row.get("sequence_id", "")
        switch = lookup_switchability(sequence_id + " " + row.get("state_pdb_chains", ""), switchability)
        state_tokens = [token.strip() for token in row.get("state_pdb_chains", "").split(";") if token.strip()]
        rows.append(
            {
                "atlas_id": f"extant_{safe_id(sequence_id)}",
                "source": "extant_fold_switchers",
                "source_reference": row.get("source_reference", ""),
                "label": "positive",
                "subclass": "known_fold_switcher",
                "confidence": "known",
                "protein_id": sequence_id,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "state_a": state_tokens[0] if state_tokens else "",
                "state_b": state_tokens[1] if len(state_tokens) > 1 else "",
                "state_pair": row.get("state_pdb_chains", ""),
                "context": "experimental_state_pair",
                "assembly": "",
                "ligands": "",
                "ions": "",
                "waters": "",
                "interfaces": "",
                "occupancy_evidence": switch.get("switchability_score", ""),
                "switching_region": switch.get("top_switching_residues", ""),
                "switchability_score": switch.get("switchability_score", ""),
                "context_sensitivity_index": "",
                "sequence_status": "available",
            }
        )
    return rows


def hard_benchmark_rows(
    manifest_path: Path = DEFAULT_HARD_BENCHMARK_MANIFEST,
    metrics_path: Path = DEFAULT_HARD_BENCHMARK_METRICS,
    drivers_path: Path = DEFAULT_HARD_BENCHMARK_DRIVERS,
) -> list[dict[str, object]]:
    metrics = {row.get("benchmark_id", ""): row for row in read_csv(metrics_path)}
    drivers_by_id: dict[str, list[str]] = defaultdict(list)
    for row in read_csv(drivers_path):
        if row.get("driver") and len(drivers_by_id[row.get("benchmark_id", "")]) < 5:
            drivers_by_id[row.get("benchmark_id", "")].append(row.get("driver", ""))
    rows: list[dict[str, object]] = []
    for row in read_csv(manifest_path):
        sequence = clean_sequence(row.get("sequence", ""))
        if not sequence:
            continue
        category = row.get("category", "")
        metric = metrics.get(row.get("benchmark_id", ""), {})
        label = "ambiguous"
        subclass = category
        if category == "fold_switcher_positive":
            label = "positive"
            subclass = "known_fold_switcher"
        elif category in {"stable_control", "preserved_special_case"}:
            label = "negative"
            subclass = "monomorphic_or_preserved_control"
        elif row_float(metric.get("max_context_sensitivity_index")) >= 0.06 or boolish(metric.get("context_sensitive_prediction")):
            label = "context_sensitive"
            subclass = "context_sensitive_candidate"
        rows.append(
            {
                "atlas_id": f"hard_{safe_id(row.get('benchmark_id', ''))}",
                "source": "peg_hard_benchmark",
                "source_reference": str(manifest_path),
                "label": label,
                "subclass": subclass,
                "confidence": "benchmark",
                "protein_id": row.get("protein_id", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "state_a": "",
                "state_b": "",
                "state_pair": "",
                "context": metric.get("max_csi_context", ""),
                "assembly": "",
                "ligands": "",
                "ions": "",
                "waters": "",
                "interfaces": "",
                "occupancy_evidence": metric.get("max_context_sensitivity_index", ""),
                "switching_region": row.get("top_residue_hint", ""),
                "switchability_score": row.get("switchability_score", ""),
                "context_sensitivity_index": metric.get("max_context_sensitivity_index", ""),
                "context_drivers": "; ".join(drivers_by_id.get(row.get("benchmark_id", ""), [])),
                "sequence_status": "available",
            }
        )
    return rows


def experimental_atlas_rows(path: Path = DEFAULT_EXPERIMENTAL_ATLAS) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in read_csv(path):
        sequence = clean_sequence(row.get("sequence", ""))
        if not sequence or not boolish(row.get("representative_selected")):
            continue
        label = "negative" if row.get("curriculum_stage") == "A_clean_high_confidence" else "ambiguous"
        if row_float(row.get("interface_residue_count")) >= 15 or row_float(row.get("source_ligand_count")) > 0:
            label = "context_sensitive"
        rows.append(
            {
                "atlas_id": f"pdbe_{safe_id(row.get('chain_key', ''))}",
                "source": "psibelius_experimental_atlas",
                "source_reference": str(path),
                "label": label,
                "subclass": row.get("curriculum_stage", ""),
                "confidence": "experimental_context",
                "protein_id": row.get("chain_key", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "state_a": row.get("pdb_id", ""),
                "state_b": "",
                "state_pair": row.get("pdb_id", ""),
                "context": row.get("context_scope", ""),
                "assembly": row.get("assembly_class", ""),
                "ligands": row.get("source_ligand_types", ""),
                "ions": row.get("source_ion_types", ""),
                "waters": row.get("source_water_count", ""),
                "interfaces": row.get("interface_residue_count", ""),
                "occupancy_evidence": row.get("validation_outlier_fraction", ""),
                "switching_region": "",
                "switchability_score": "",
                "context_sensitivity_index": "",
                "sequence_status": "available",
            }
        )
    return rows


def pisces_control_rows(path: Path = DEFAULT_PISCES_MANIFEST, limit: int = 250) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in read_jsonl(path):
        if row.get("status") not in {"success", "skipped"}:
            continue
        if len(rows) >= limit:
            break
        sequence = ""
        out_path = Path(str(row.get("out_path", "")))
        if out_path.exists():
            try:
                with np.load(out_path, allow_pickle=False) as data:
                    sequence = clean_sequence(str(np.asarray(data["sequence"]).item()))
            except Exception:
                sequence = ""
        if not sequence:
            continue
        rows.append(
            {
                "atlas_id": f"pisces_{safe_id(str(row.get('pdb_chain', '')))}",
                "source": "pisces_clean_controls",
                "source_reference": str(path),
                "label": "negative",
                "subclass": "clean_monomorphic_control",
                "confidence": "clean_geometry",
                "protein_id": row.get("pdb_chain", ""),
                "sequence": sequence,
                "sequence_length": len(sequence),
                "state_a": row.get("pdb_chain", ""),
                "state_b": "",
                "state_pair": row.get("pdb_chain", ""),
                "context": "clean_xray_chain",
                "assembly": "",
                "ligands": "",
                "ions": "",
                "waters": "",
                "interfaces": "",
                "occupancy_evidence": "",
                "switching_region": "",
                "switchability_score": "",
                "context_sensitivity_index": "",
                "sequence_status": "available",
            }
        )
    return rows


def morpheus_literature_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, label, subclass, diversity, notes in MORPHEUS_LITERATURE_EXAMPLES:
        rows.append(
            {
                "atlas_id": f"morpheus_lit_{safe_id(name)}",
                "source": "morpheus_literature_table",
                "source_reference": "Bioinformatics btaf635 / Zenodo 14837336 biological examples",
                "label": label,
                "subclass": subclass,
                "confidence": "literature_name_only",
                "protein_id": name,
                "sequence": "",
                "sequence_length": "",
                "state_a": "",
                "state_b": "",
                "state_pair": "",
                "context": "",
                "assembly": "",
                "ligands": "",
                "ions": "",
                "waters": "",
                "interfaces": "",
                "occupancy_evidence": diversity,
                "switching_region": "",
                "switchability_score": diversity,
                "context_sensitivity_index": "",
                "notes": notes,
                "sequence_status": "missing_optional_morpheus_sequence_table",
            }
        )
    return rows


def discover_optional_morpheus_files(path: Path = DEFAULT_MORPHEUS_DIR) -> list[dict[str, object]]:
    if not path.exists():
        return [
            {
                "resource": "zenodo_14837336",
                "path": str(path),
                "status": "not_present",
                "note": "Place Morpheus CSV/TSV biological example or proteome prediction tables here to ingest examples.",
            }
        ]
    rows: list[dict[str, object]] = []
    for file_path in sorted(path.rglob("*")):
        if file_path.suffix.lower() not in {".csv", ".tsv", ".txt"}:
            continue
        rows.append({"resource": "morpheus_optional_table", "path": str(file_path), "status": "available", "note": ""})
    return rows


def optional_morpheus_rows(path: Path = DEFAULT_MORPHEUS_DIR) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    if not path.exists():
        return output
    for file_path in sorted(path.rglob("*")):
        if file_path.suffix.lower() not in {".csv", ".tsv", ".txt"}:
            continue
        delimiter = "\t" if file_path.suffix.lower() in {".tsv", ".txt"} else ","
        try:
            with file_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter=delimiter)
                for index, row in enumerate(reader):
                    lowered = {key.lower(): value for key, value in row.items() if key}
                    sequence = clean_sequence(
                        lowered.get("sequence")
                        or lowered.get("seq")
                        or lowered.get("protein_sequence")
                        or lowered.get("fasta")
                        or ""
                    )
                    label_text = " ".join(str(value).lower() for value in lowered.values())
                    if "mono" in label_text or "negative" in label_text:
                        label = "negative"
                    elif "context" in label_text:
                        label = "context_sensitive"
                    elif "switch" in label_text or "metamorphic" in label_text or "positive" in label_text:
                        label = "positive"
                    else:
                        label = "ambiguous"
                    protein = lowered.get("protein") or lowered.get("protein_id") or lowered.get("name") or lowered.get("accession") or f"row_{index}"
                    output.append(
                        {
                            "atlas_id": f"morpheus_optional_{safe_id(file_path.stem)}_{index}",
                            "source": "morpheus_optional_resource",
                            "source_reference": str(file_path),
                            "label": label,
                            "subclass": lowered.get("class") or lowered.get("classification") or lowered.get("label", ""),
                            "confidence": "external_table",
                            "protein_id": protein,
                            "sequence": sequence,
                            "sequence_length": len(sequence) if sequence else "",
                            "state_a": lowered.get("state_a", ""),
                            "state_b": lowered.get("state_b", ""),
                            "state_pair": lowered.get("state_pair", ""),
                            "context": lowered.get("context", ""),
                            "assembly": "",
                            "ligands": "",
                            "ions": "",
                            "waters": "",
                            "interfaces": "",
                            "occupancy_evidence": lowered.get("score") or lowered.get("diversity") or lowered.get("probability", ""),
                            "switching_region": lowered.get("switching_region", ""),
                            "switchability_score": lowered.get("score") or lowered.get("diversity", ""),
                            "context_sensitivity_index": "",
                            "sequence_status": "available" if sequence else "missing_sequence",
                        }
                    )
        except UnicodeDecodeError:
            continue
    return output


def merge_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_sequence: dict[str, dict[str, object]] = {}
    missing: list[dict[str, object]] = []
    priority = {"positive": 5, "context_sensitive": 4, "ambiguous": 3, "negative": 2}
    for row in rows:
        sequence = str(row.get("sequence", ""))
        if not sequence:
            missing.append(row)
            continue
        current = by_sequence.get(sequence)
        if current is None or priority.get(str(row.get("label")), 0) > priority.get(str(current.get("label")), 0):
            by_sequence[sequence] = row
        elif current is not None:
            current["source"] = ";".join(sorted(set(str(current.get("source", "")).split(";") + [str(row.get("source", ""))])))
            current["source_reference"] = ";".join(
                sorted(set(str(current.get("source_reference", "")).split(";") + [str(row.get("source_reference", ""))]))
            )
            if row.get("context_drivers") and not current.get("context_drivers"):
                current["context_drivers"] = row.get("context_drivers")
    merged = list(by_sequence.values()) + missing
    return sorted(merged, key=lambda row: (str(row.get("label", "")), str(row.get("protein_id", "")), str(row.get("atlas_id", ""))))


def benchmark_label(row: dict[str, object]) -> str:
    label = str(row.get("label", ""))
    if label in {"positive", "negative", "context_sensitive"}:
        return label
    return "ambiguous"


def occupancy_labels_for(row: dict[str, object]) -> dict[str, float]:
    label = str(row.get("label", "ambiguous"))
    csi = row_float(row.get("context_sensitivity_index"))
    switch_score = row_float(row.get("switchability_score"))
    if label == "positive":
        raw = {"A": 0.48, "B": 0.34, "C": 0.12, "D": 0.03, "E": 0.03}
    elif label == "context_sensitive":
        raw = {"A": 0.58, "B": 0.22 + 0.8 * csi, "C": 0.12, "D": 0.03, "E": 0.05}
    elif label == "negative":
        raw = {"A": 0.86, "B": 0.05, "C": 0.04, "D": 0.02, "E": 0.03}
    else:
        raw = {"A": 0.62, "B": 0.16, "C": 0.12, "D": 0.05, "E": 0.05}
    if switch_score > 0.5:
        raw["B"] += min(0.25, switch_score * 0.15)
        raw["A"] -= min(0.20, switch_score * 0.10)
    total = sum(max(0.0, value) for value in raw.values()) or 1.0
    return {basin: max(0.0, value) / total for basin, value in raw.items()}


def ramapath_features(row: dict[str, object]) -> dict[str, object]:
    switch_score = row_float(row.get("switchability_score"))
    csi = row_float(row.get("context_sensitivity_index"))
    region = str(row.get("switching_region", ""))
    boundary_hint = min(1.0, 0.3 + 0.7 * switch_score) if switch_score else (0.25 if csi else 0.05)
    return {
        "ramapath_shift_score": max(switch_score, csi),
        "ramapath_boundary_hint": boundary_hint,
        "ramapath_region_hint": region,
    }


def propagation_features(row: dict[str, object], chunk_count: int) -> dict[str, object]:
    label = str(row.get("label", ""))
    csi = row_float(row.get("context_sensitivity_index"))
    switch_score = row_float(row.get("switchability_score"))
    confidence = min(1.0, 0.25 + 0.45 * switch_score + 0.30 * csi)
    if label == "positive":
        confidence = max(confidence, 0.65)
    if label == "negative":
        confidence = min(confidence, 0.25)
    return {
        "propagation_confidence": confidence,
        "propagation_chain_length": max(1, chunk_count if label in {"positive", "context_sensitive"} else min(2, chunk_count)),
        "likely_nucleation_chunk": 1 if chunk_count else "",
    }


def build_training_examples(rows: list[dict[str, object]], contexts: tuple[str, ...]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in rows:
        sequence = clean_sequence(row.get("sequence", ""))
        if not sequence:
            continue
        chunks = infer_chunk_plan(sequence, safe_id(str(row.get("atlas_id", "query"))))
        chunk_count = len(chunks)
        occupancy = occupancy_labels_for(row)
        rama = ramapath_features(row)
        propagation = propagation_features(row, chunk_count)
        for context in contexts:
            if context not in PRESETS:
                continue
            output.append(
                {
                    "atlas_id": row.get("atlas_id", ""),
                    "protein_id": row.get("protein_id", ""),
                    "label": row.get("label", ""),
                    "subclass": row.get("subclass", ""),
                    "sequence": sequence,
                    "sequence_length": len(sequence),
                    "context": context,
                    "state_a": row.get("state_a", ""),
                    "state_b": row.get("state_b", ""),
                    "state_pair": row.get("state_pair", ""),
                    "chunk_count": chunk_count,
                    "chunk_features": f"chunk_count={chunk_count}; mean_chunk_length={len(sequence) / max(1, chunk_count):.1f}",
                    "ramapath_features": f"shift={rama['ramapath_shift_score']:.3f}; boundary={rama['ramapath_boundary_hint']:.3f}",
                    "propagation_features": f"confidence={propagation['propagation_confidence']:.3f}; chain_length={propagation['propagation_chain_length']}",
                    "occupancy_A": occupancy["A"],
                    "occupancy_B": occupancy["B"],
                    "occupancy_C": occupancy["C"],
                    "occupancy_D": occupancy["D"],
                    "occupancy_E": occupancy["E"],
                    **rama,
                    **propagation,
                    "source": row.get("source", ""),
                    "source_reference": row.get("source_reference", ""),
                }
            )
    return output


def build_switching_atlas(
    *,
    out_dir: Path = DEFAULT_SWITCHING_ATLAS_OUT,
    benchmark_dir: Path = DEFAULT_SWITCHING_BENCHMARK_OUT,
    pisces_limit: int = 250,
    contexts: tuple[str, ...] = DEFAULT_TRAINING_CONTEXTS,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.extend(fold_switcher_rows())
    rows.extend(hard_benchmark_rows())
    rows.extend(experimental_atlas_rows())
    rows.extend(pisces_control_rows(limit=pisces_limit))
    rows.extend(optional_morpheus_rows())
    rows.extend(morpheus_literature_rows())
    atlas_rows = merge_rows(rows)
    for row in atlas_rows:
        row["benchmark_label"] = benchmark_label(row)
        row["atlas_split"] = "heldout" if stable_hash(str(row.get("atlas_id", ""))) % 10 == 0 or row.get("label") == "positive" else "train"
    benchmark_rows = [
        row
        for row in atlas_rows
        if row.get("benchmark_label") in {"positive", "negative", "context_sensitive", "ambiguous"}
        and (row.get("sequence") or row.get("label") == "positive")
    ]
    training_examples = build_training_examples(atlas_rows, contexts)
    transition_rows = [
        {
            "atlas_id": row.get("atlas_id", ""),
            "protein_id": row.get("protein_id", ""),
            "state_a": row.get("state_a", ""),
            "state_b": row.get("state_b", ""),
            "state_pair": row.get("state_pair", ""),
            "switching_region": row.get("switching_region", ""),
            "ramapath_shift_score": ramapath_features(row)["ramapath_shift_score"],
            "context": row.get("context", ""),
            "label": row.get("label", ""),
        }
        for row in atlas_rows
        if row.get("state_a") or row.get("state_b") or row.get("switching_region")
    ]
    resources = discover_optional_morpheus_files()
    write_csv(out_dir / "switching_atlas_manifest.csv", atlas_rows)
    write_csv(out_dir / "state_transition_table.csv", transition_rows)
    write_csv(out_dir / "switching_atlas_training_examples.csv", training_examples)
    write_csv(out_dir / "source_summary.csv", source_summary(atlas_rows))
    write_csv(out_dir / "morpheus_resource_manifest.csv", resources)
    write_csv(benchmark_dir / "switching_benchmark_manifest.csv", benchmark_rows)
    metadata = {
        "atlas_row_count": len(atlas_rows),
        "sequence_available_count": sum(1 for row in atlas_rows if row.get("sequence")),
        "benchmark_row_count": len(benchmark_rows),
        "training_example_count": len(training_examples),
        "contexts": list(contexts),
        "label_counts": dict(Counter(str(row.get("label", "")) for row in atlas_rows)),
        "outputs": {
            "switching_atlas_manifest": str(out_dir / "switching_atlas_manifest.csv"),
            "state_transition_table": str(out_dir / "state_transition_table.csv"),
            "switching_atlas_training_examples": str(out_dir / "switching_atlas_training_examples.csv"),
            "switching_benchmark_manifest": str(benchmark_dir / "switching_benchmark_manifest.csv"),
            "morpheus_resource_manifest": str(out_dir / "morpheus_resource_manifest.csv"),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    (benchmark_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def parse_contexts(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in str(value or "").split(",") if part.strip()) or DEFAULT_TRAINING_CONTEXTS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the unified Psibelius fold-switch/metamorphic atlas.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SWITCHING_ATLAS_OUT)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_SWITCHING_BENCHMARK_OUT)
    parser.add_argument("--pisces-limit", type=int, default=250)
    parser.add_argument("--contexts", type=str, default=",".join(DEFAULT_TRAINING_CONTEXTS))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = build_switching_atlas(
        out_dir=args.out_dir,
        benchmark_dir=args.benchmark_dir,
        pisces_limit=args.pisces_limit,
        contexts=parse_contexts(args.contexts),
    )
    print(
        "Done: "
        f"{metadata['atlas_row_count']} atlas rows, "
        f"{metadata['benchmark_row_count']} benchmark rows, "
        f"{metadata['training_example_count']} training examples. "
        f"Output: {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
