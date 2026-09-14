"""Build deterministic release archives for frozen Psibelius runtime assets."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

ATLAS_PATHS = (
    "data/psibelius_geometry_shards",
    "data/psibelius_generator_compression",
    "data/psibelius_shard_grammar",
    "data/psibelius_fold_switch_generator_atlas",
)

MODEL_PATHS = (
    "data/peg_training_pipeline/models",
    "data/peg_basin_selector/basin_ranker_model.json",
    "data/peg_basin_selector/run_metadata.json",
    "data/peg_basin_occupancy/basin_occupancy_model.json",
    "data/peg_basin_occupancy/run_metadata.json",
    "data/peg_generator_family_training/generator_family_occupancy_model.json",
    "data/peg_generator_family_training/run_metadata.json",
    "data/peg_sequence_shard_state_predictor_residue_exact/sequence_shard_state_model.pt",
    "data/peg_sequence_shard_state_predictor_residue_exact/sequence_shard_vocab.json",
    "data/peg_sequence_shard_state_predictor_residue_exact/run_metadata.json",
    "data/peg_neural_shard_transformer/neural_shard_transformer.pt",
    "data/peg_neural_shard_transformer/neural_shard_vocab.json",
    "data/peg_neural_shard_transformer/run_metadata.json",
    "data/peg_shard_transition_specialist/neural_transition_specialist.pt",
    "data/peg_shard_transition_specialist/hybrid_reranker_model.json",
    "data/peg_shard_transition_specialist/run_metadata.json",
)

PISCES_PATHS = (
    "pisces/cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-1000_R0.25_Xray_d2026_05_28_chains3121",
    "pisces/cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-1000_R0.25_Xray_d2026_05_28_chains3121.fasta",
)


def iter_files(root: Path, paths: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for relative in paths:
        path = root / relative
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_dir():
            files.extend(item for item in path.rglob("*") if item.is_file())
        else:
            files.append(path)
    return sorted(set(files), key=lambda value: value.relative_to(root).as_posix())


def normalized_tarinfo(path: Path, root: Path) -> tarfile.TarInfo:
    info = tarfile.TarInfo(path.relative_to(root).as_posix())
    stat = path.stat()
    info.size = stat.st_size
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    return info


def build_archive(root: Path, output: Path, paths: tuple[str, ...]) -> dict[str, object]:
    files = iter_files(root, paths)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for path in files:
                    with path.open("rb") as source:
                        archive.addfile(normalized_tarinfo(path, root), source)
    digest_builder = hashlib.sha256()
    with output.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest_builder.update(chunk)
    digest = digest_builder.hexdigest()
    return {
        "archive": output.name,
        "sha256": digest,
        "bytes": output.stat().st_size,
        "source_files": len(files),
        "uncompressed_bytes": sum(path.stat().st_size for path in files),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist" / "release-assets")
    parser.add_argument("--version", default="0.2.0")
    parser.add_argument("--bundle", action="append", choices=("atlas", "models", "pisces"))
    args = parser.parse_args(argv)

    root = args.workspace.resolve()
    out_dir = args.out_dir.resolve()
    selections = {"atlas": ATLAS_PATHS, "models": MODEL_PATHS, "pisces": PISCES_PATHS}
    bundles = args.bundle or list(selections)
    rows = []
    for name in bundles:
        output = out_dir / f"psibelius-{name}-v{args.version}.tar.gz"
        print(f"Building {output}")
        rows.append({"bundle": name, **build_archive(root, output, selections[name])})
    manifest_path = out_dir / f"psibelius-release-assets-v{args.version}.json"
    manifest_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
