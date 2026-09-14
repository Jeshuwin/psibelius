"""Summarize the observed and potential state spaces of the PEG shard atlas."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-dir", type=Path, default=Path("data/psibelius_geometry_shards"))
    parser.add_argument("--compression-dir", type=Path, default=Path("data/psibelius_generator_compression"))
    parser.add_argument("--language-dir", type=Path, default=Path("data/peg_protein_language_atlas"))
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    geometry = json.loads((args.geometry_dir / "run_metadata.json").read_text(encoding="utf-8"))
    compression = json.loads((args.compression_dir / "run_metadata.json").read_text(encoding="utf-8"))
    language = json.loads((args.language_dir / "run_metadata.json").read_text(encoding="utf-8"))
    grammar_rows = read_csv(args.language_dir / "grammar_space_2156_analysis.csv")
    coverage_rows = read_csv(args.compression_dir / "generator_coverage_curves.csv")

    families = int(language["families"])
    subfamilies = int(language["subfamilies"])
    observed_pairs = sum(row.get("observed_taxonomy_pair", "").lower() == "true" for row in grammar_rows)
    observed_nodes = sum(row.get("observed_graph_node", "").lower() == "true" for row in grammar_rows)
    rows = [
        ("metadata_context_shards", geometry["metadata_shard_count"], "Full-PDB metadata/context coverage; not all coordinate-derived."),
        ("coordinate_backed_shards", geometry["coordinate_shard_count"], "Torsion/coordinate-derived shards in the current materialized corpus."),
        ("total_shards", geometry["shard_count"], "Combined coordinate and metadata/context records."),
        ("raw_generator_clusters", compression["raw_generator_count"], "Clustered generator candidates; not mathematical groups."),
        ("compressed_families", families, "Observed family labels."),
        ("compressed_subfamilies", subfamilies, "Observed subfamily labels."),
        ("potential_family_subfamily_space", families * subfamilies, "Cartesian state space; not all combinations are observed."),
        ("observed_family_subfamily_pairs", observed_pairs, "Observed sparse subset of the Cartesian state space."),
        ("observed_grammar_graph_nodes", observed_nodes, "Nodes used by the current language-atlas graph."),
        ("observed_grammar_graph_edges", language["graph_edges"], "Observed co-occurrence/transition/adjacency edges."),
        ("learned_grammar_rules", language["grammar_rules"], "Rule rows, not independent theorem statements."),
        ("finite_support_generator_candidates", geometry["finite_group_candidate_count"], "Finite-support generator candidates; not finite groups."),
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "shard_atlas_quantification.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value", "interpretation"])
        writer.writerows(rows)
    with (args.out_dir / "shard_coverage_series.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)
    display_names = {
        "metadata_context_shards": "Metadata/context shards",
        "coordinate_backed_shards": "Coordinate-backed shards",
        "total_shards": "Total shards",
        "raw_generator_clusters": "Raw generator clusters",
        "compressed_families": "Compressed families",
        "compressed_subfamilies": "Compressed subfamilies",
        "potential_family_subfamily_space": "Potential family/subfamily space",
        "observed_family_subfamily_pairs": "Observed family/subfamily pairs",
        "observed_grammar_graph_nodes": "Observed grammar-graph nodes",
        "observed_grammar_graph_edges": "Observed grammar-graph edges",
        "learned_grammar_rules": "Learned grammar-rule rows",
        "finite_support_generator_candidates": "Finite-support generator candidates",
    }
    tex_rows = [
        r"\begin{tabular}{@{}p{0.55\linewidth}r@{}}",
        r"\toprule",
        r"Quantity & Value \\",
        r"\midrule",
    ]
    for name, value, _ in rows:
        display_name = display_names[name]
        tex_rows.append("{} & {} {}".format(display_name, value, r"\\"))
    tex_rows.extend([r"\bottomrule", r"\end{tabular}"])
    (args.out_dir / "shard_atlas_quantification.tex").write_text("\n".join(tex_rows) + "\n", encoding="utf-8")
    print(f"Wrote atlas quantification to {args.out_dir}")


if __name__ == "__main__":
    main()
