from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from protein_ensemble.chemistry.components import ChemicalComponent, infer_component, load_component_registry


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def component_for_node(
    residue_name: str,
    node_type: str,
    registry: dict[str, ChemicalComponent],
) -> ChemicalComponent:
    name = residue_name.upper().strip()
    if name in registry:
        return registry[name]
    if node_type == "hypothetical_ion":
        return infer_component(name)
    return infer_component(name)


def graph_paths(input_dirs: list[Path], *, limit: int | None = None) -> list[tuple[str, Path]]:
    paths: list[tuple[str, Path]] = []
    for input_dir in input_dirs:
        label = input_dir.name
        graph_dir = input_dir / "context_graphs"
        if graph_dir.exists():
            paths.extend((label, path) for path in sorted(graph_dir.glob("*.npz")))
        perturbed_dir = input_dir / "perturbed_graphs"
        if perturbed_dir.exists():
            paths.extend((label, path) for path in sorted(perturbed_dir.glob("*.npz")))
    return paths[:limit] if limit is not None else paths


def enrich_graph(path: Path, out_path: Path, registry: dict[str, ChemicalComponent], *, source_label: str) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as graph:
        data = {key: np.asarray(graph[key]) for key in graph.files}

    residue_names = data["residue_name"].astype(str)
    node_types = data["node_type"].astype(str)
    components = [component_for_node(name, node_type, registry) for name, node_type in zip(residue_names, node_types)]

    component_id = np.asarray([component.component_id for component in components])
    component_kind = np.asarray([component.kind for component in components])
    base_aa = np.asarray([component.base_aa for component in components])
    formal_charge = np.asarray([component.formal_charge for component in components], dtype=np.float32)
    redox_state = np.asarray([component.redox_state for component in components])
    can_coordinate_metal = np.asarray([component.can_coordinate_metal for component in components], dtype=bool)
    is_covalent_modification = np.asarray([component.is_covalent_modification for component in components], dtype=bool)
    is_noncanonical = np.asarray([component.is_noncanonical for component in components], dtype=bool)
    is_metal = np.asarray([component.kind == "metal_ion" for component in components], dtype=bool)
    is_ligand_like = np.asarray([component.kind in {"ligand", "glycan", "ligand_or_unknown"} for component in components], dtype=bool)
    is_hypothetical = np.char.startswith(node_types.astype(str), "hypothetical")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        **data,
        component_id=component_id,
        component_kind=component_kind,
        base_aa=base_aa,
        formal_charge=formal_charge,
        redox_state=redox_state,
        can_coordinate_metal=can_coordinate_metal,
        is_covalent_modification=is_covalent_modification,
        is_noncanonical=is_noncanonical,
        is_metal=is_metal,
        is_ligand_like=is_ligand_like,
        is_hypothetical=is_hypothetical,
        source_graph_path=np.asarray(str(path)),
        source_label=np.asarray(source_label),
    )

    edge_count = int(np.asarray(data["edge_index"]).shape[1]) if "edge_index" in data else 0
    return {
        "mixed_graph": str(out_path),
        "source_graph": str(path),
        "source_label": source_label,
        "node_count": len(node_types),
        "edge_count": edge_count,
        "metal_node_count": int(np.sum(is_metal)),
        "ligand_like_node_count": int(np.sum(is_ligand_like)),
        "hypothetical_node_count": int(np.sum(is_hypothetical)),
        "noncanonical_node_count": int(np.sum(is_noncanonical)),
        "modified_residue_node_count": int(np.sum(is_covalent_modification)),
        "context_id": str(data.get("context_id", np.asarray("")).item()) if "context_id" in data else "",
        "scenario_id": str(data.get("scenario_id", np.asarray("")).item()) if "scenario_id" in data else "",
        "chunk_id": str(data.get("chunk_id", np.asarray("")).item()) if "chunk_id" in data else "",
        "accession": str(data.get("accession", np.asarray("")).item()) if "accession" in data else "",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export chemically enriched mixed context graph tensors.")
    parser.add_argument("--input-dir", action="append", type=Path, default=None)
    parser.add_argument("--registry-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/psibelius_mixed_graphs"))
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    input_dirs = args.input_dir or [
        Path("data/human_candidate_context"),
        Path("data/human_candidate_context_perturbations"),
        Path("data/human_candidate_context_perturbations_alphafold"),
    ]
    registry = load_component_registry(args.registry_csv)
    rows: list[dict[str, object]] = []
    for source_label, path in graph_paths(input_dirs, limit=args.limit):
        out_name = f"{source_label}__{path.stem}.npz"
        rows.append(enrich_graph(path, args.out_dir / "mixed_graphs" / out_name, registry, source_label=source_label))
    write_csv(args.out_dir / "mixed_graph_manifest.csv", rows)
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "input_dirs": [str(path) for path in input_dirs],
                "graph_count": len(rows),
                "registry_csv": "" if args.registry_csv is None else str(args.registry_csv),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Done: {len(rows)} mixed graphs. Output: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
