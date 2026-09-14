from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

from protein_ensemble.reproducibility.assets import AssetError, artifact_status, fetch_artifact, load_manifest


def test_repository_manifest_is_valid() -> None:
    manifest = load_manifest()
    assert "runtime" in manifest["profiles"]
    assert {"runtime_atlas", "runtime_models"}.issubset(manifest["artifacts"])


def test_fetch_file_artifact_and_receipt(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("psibelius\n", encoding="utf-8")
    asset = {
        "url": source.as_uri(),
        "filename": "source.txt",
        "destination": "data/example/source.txt",
        "archive": "file",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "version": "test",
        "expected_paths": ["data/example/source.txt"],
    }
    root = tmp_path / "install"
    receipt = fetch_artifact(root, tmp_path / "cache", "example", asset, force=False, accept_large_downloads=False)
    assert (root / "data/example/source.txt").read_text(encoding="utf-8") == "psibelius\n"
    assert receipt["sha256"] == asset["sha256"]
    assert artifact_status(root, "example", asset)["installed"]


def test_fetch_tar_artifact(tmp_path: Path) -> None:
    archive = tmp_path / "payload.tar.gz"
    payload = b"frozen atlas\n"
    with tarfile.open(archive, "w:gz") as handle:
        info = tarfile.TarInfo("data/atlas/version.txt")
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
    asset = {
        "url": archive.as_uri(),
        "filename": archive.name,
        "destination": ".",
        "archive": "tar.gz",
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "version": "test",
        "expected_paths": ["data/atlas/version.txt"],
    }
    root = tmp_path / "install"
    fetch_artifact(root, tmp_path / "cache", "atlas", asset, force=False, accept_large_downloads=False)
    assert (root / "data/atlas/version.txt").read_bytes() == payload


def test_manifest_loader_rejects_unknown_schema(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": 2, "artifacts": {}}), encoding="utf-8")
    try:
        load_manifest(path)
    except AssetError as exc:
        assert "Unsupported manifest schema" in str(exc)
    else:
        raise AssertionError("invalid schema was accepted")
