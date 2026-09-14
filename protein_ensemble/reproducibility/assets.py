"""Fetch and verify versioned Psibelius datasets and model artifacts.

The downloader intentionally uses only the Python standard library so it can run
immediately after cloning the repository. Large biological datasets are never
downloaded unless the caller explicitly accepts them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "config" / "reproducibility_manifest.json"
DEFAULT_CACHE = Path(os.environ.get("PSIBELIUS_CACHE", Path.home() / ".cache" / "psibelius"))
LARGE_DOWNLOAD_GIB = 1.0
CHUNK_SIZE = 8 * 1024 * 1024


class AssetError(RuntimeError):
    """Raised when an artifact cannot be installed or verified."""


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise AssetError(f"Unsupported manifest schema in {path}")
    if not isinstance(manifest.get("artifacts"), dict):
        raise AssetError(f"Manifest has no artifact map: {path}")
    return manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_names(manifest: dict[str, Any], requested: Iterable[str]) -> list[str]:
    names: list[str] = []
    profiles = manifest.get("profiles", {})
    artifacts = manifest["artifacts"]
    for value in requested:
        expanded = profiles.get(value, [value])
        for name in expanded:
            if name not in artifacts:
                raise AssetError(f"Unknown artifact or profile: {value}")
            if name not in names:
                names.append(name)
    return names


def _destination(root: Path, asset: dict[str, Any]) -> Path:
    return root / str(asset.get("destination", "."))


def _expected_paths(root: Path, asset: dict[str, Any]) -> list[Path]:
    return [root / str(value) for value in asset.get("expected_paths", [])]


def artifact_status(root: Path, name: str, asset: dict[str, Any]) -> dict[str, Any]:
    expected = _expected_paths(root, asset)
    destination = _destination(root, asset)
    paths = expected or [destination]
    missing = [str(path.relative_to(root)) for path in paths if not path.exists()]
    return {
        "name": name,
        "installed": not missing,
        "missing": missing,
        "version": asset.get("version", ""),
        "size_gib": asset.get("size_gib", 0),
    }


def _download(url: str, destination: Path, *, force: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    if force:
        part.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
    if destination.exists():
        return destination

    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "Psibelius reproducibility installer/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=120)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        raise AssetError(f"Could not download {url}: {exc}") from exc

    status = getattr(response, "status", 200)
    mode = "ab" if offset and status == 206 else "wb"
    if mode == "wb":
        offset = 0
    total_header = response.headers.get("Content-Length")
    total = (int(total_header) + offset) if total_header else None
    downloaded = offset
    last_report = time.monotonic()
    with response, part.open(mode) as handle:
        while chunk := response.read(CHUNK_SIZE):
            handle.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if now - last_report >= 5:
                if total:
                    print(f"  {downloaded / 2**20:.1f}/{total / 2**20:.1f} MiB", flush=True)
                else:
                    print(f"  {downloaded / 2**20:.1f} MiB", flush=True)
                last_report = now
    part.replace(destination)
    return destination


def _safe_member_path(root: Path, member_name: str) -> None:
    candidate = (root / member_name).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise AssetError(f"Archive path escapes destination: {member_name}") from exc


def _extract(archive: Path, root: Path, archive_type: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if archive_type == "tar.gz":
        with tarfile.open(archive, "r:gz") as handle:
            for member in handle.getmembers():
                _safe_member_path(root, member.name)
                if member.issym() or member.islnk():
                    raise AssetError(f"Links are not accepted in release archives: {member.name}")
            if sys.version_info >= (3, 12):
                handle.extractall(root, filter="data")
            else:
                handle.extractall(root)
    elif archive_type == "zip":
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                _safe_member_path(root, member.filename)
            handle.extractall(root)
    else:
        raise AssetError(f"Unsupported archive type: {archive_type}")


def _write_receipt(root: Path, receipt: dict[str, Any]) -> None:
    path = root / "data" / "provenance" / "artifact_receipts.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, sort_keys=True) + "\n")


def fetch_artifact(
    root: Path,
    cache: Path,
    name: str,
    asset: dict[str, Any],
    *,
    force: bool,
    accept_large_downloads: bool,
) -> dict[str, Any]:
    size_gib = float(asset.get("size_gib", 0) or 0)
    if size_gib >= LARGE_DOWNLOAD_GIB and not accept_large_downloads:
        raise AssetError(
            f"{name} is approximately {size_gib:.1f} GiB. "
            "Rerun with --accept-large-downloads after checking disk space."
        )
    url = str(asset["url"])
    filename = str(asset.get("filename") or Path(urllib.parse.urlparse(url).path).name)
    cached = cache / filename
    print(f"[{name}] downloading {url}")
    _download(url, cached, force=force)
    actual_sha = sha256_file(cached)
    expected_sha = str(asset.get("sha256", "")).lower()
    if expected_sha and actual_sha != expected_sha:
        cached.unlink(missing_ok=True)
        raise AssetError(f"Checksum mismatch for {name}: expected {expected_sha}, got {actual_sha}")

    archive_type = str(asset.get("archive", "file"))
    destination = _destination(root, asset)
    if archive_type == "file":
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, destination)
    else:
        print(f"[{name}] extracting into {root}")
        _extract(cached, root, archive_type)

    status = artifact_status(root, name, asset)
    if not status["installed"]:
        raise AssetError(f"{name} extracted but expected paths are missing: {status['missing']}")
    receipt = {
        "artifact": name,
        "version": asset.get("version", ""),
        "url": url,
        "sha256": actual_sha,
        "bytes": cached.stat().st_size,
        "installed_at_unix": int(time.time()),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    _write_receipt(root, receipt)
    return receipt


def _module_check(name: str) -> tuple[bool, str]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - doctor should report every import failure.
        return False, f"{type(exc).__name__}: {exc}"
    return True, str(getattr(module, "__version__", "available"))


def doctor(root: Path, manifest: dict[str, Any], *, require_runtime: bool) -> int:
    failed = False
    print(f"Psibelius root: {root}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    for module_name in ("numpy", "gemmi", "matplotlib"):
        ok, detail = _module_check(module_name)
        print(f"{'OK' if ok else 'FAIL':4} module {module_name}: {detail}")
        failed |= not ok
    torch_ok, torch_detail = _module_check("torch")
    print(f"{'OK' if torch_ok else 'INFO':4} optional module torch: {torch_detail}")
    if torch_ok:
        import torch

        print(f"INFO torch CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"INFO torch device: {torch.cuda.get_device_name(0)}")
    for command in ("git", "rsync", "colabfold_batch", "foldseek", "jackhmmer"):
        path = shutil.which(command)
        print(f"{'OK' if path else 'INFO':4} optional command {command}: {path or 'not installed'}")

    runtime_names = _asset_names(manifest, ["runtime"])
    for name in runtime_names:
        state = artifact_status(root, name, manifest["artifacts"][name])
        label = "OK" if state["installed"] else ("FAIL" if require_runtime else "INFO")
        print(f"{label:4} artifact {name} {state['version']}: {'installed' if state['installed'] else 'missing'}")
        if require_runtime and not state["installed"]:
            failed = True
    return 1 if failed else 0


def _run_smoke_tests(root: Path) -> int:
    tests = [
        "tests/test_fasta_and_geometry.py",
        "tests/test_peg_inference.py",
        "tests/test_coordinate_ensemble_corpus.py",
    ]
    available = [value for value in tests if (root / value).exists()]
    command = [sys.executable, "-m", "pytest", "-q", *available]
    print("Running:", " ".join(command))
    return subprocess.run(command, cwd=root, check=False).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Install and verify versioned Psibelius assets.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List profiles and artifacts.")
    list_parser.add_argument("names", nargs="*")

    status_parser = subparsers.add_parser("status", help="Check installed artifact paths.")
    status_parser.add_argument("names", nargs="*", default=["runtime"])

    fetch_parser = subparsers.add_parser("fetch", help="Download and install artifacts or profiles.")
    fetch_parser.add_argument("names", nargs="+", help="Artifact names or profile names.")
    fetch_parser.add_argument("--force", action="store_true")
    fetch_parser.add_argument("--accept-large-downloads", action="store_true")

    doctor_parser = subparsers.add_parser("doctor", help="Check Python, tools, and runtime assets.")
    doctor_parser.add_argument("--require-runtime", action="store_true")
    subparsers.add_parser("smoke-test", help="Run the clean-install smoke suite.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    manifest = load_manifest(args.manifest.resolve())
    if args.command == "list":
        print("Profiles:")
        for name, members in manifest.get("profiles", {}).items():
            print(f"  {name}: {', '.join(members)}")
        print("Artifacts:")
        for name, asset in manifest["artifacts"].items():
            print(f"  {name}: {asset.get('version', '')} ({asset.get('size_gib', 0)} GiB)")
        return 0
    if args.command == "status":
        names = _asset_names(manifest, args.names or ["runtime"])
        states = [artifact_status(root, name, manifest["artifacts"][name]) for name in names]
        for state in states:
            print(json.dumps(state, sort_keys=True))
        return 0 if all(state["installed"] for state in states) else 1
    if args.command == "fetch":
        names = _asset_names(manifest, args.names)
        for name in names:
            state = artifact_status(root, name, manifest["artifacts"][name])
            if state["installed"] and not args.force:
                print(f"[{name}] already installed")
                continue
            receipt = fetch_artifact(
                root,
                args.cache_dir.resolve(),
                name,
                manifest["artifacts"][name],
                force=args.force,
                accept_large_downloads=args.accept_large_downloads,
            )
            print(json.dumps(receipt, sort_keys=True))
        return 0
    if args.command == "doctor":
        return doctor(root, manifest, require_runtime=args.require_runtime)
    if args.command == "smoke-test":
        return _run_smoke_tests(root)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
