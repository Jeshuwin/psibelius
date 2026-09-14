"""Install auxiliary research repositories at locked commits."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = ROOT / "config" / "external_sources.lock.json"


def git(*args: str, cwd: Path | None = None, capture: bool = False) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        text=True,
        capture_output=capture,
    )
    return result.stdout.strip() if capture else ""


def load_lock(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("sources"), dict):
        raise ValueError(f"Invalid external source lock: {path}")
    return data


def source_status(root: Path, name: str, record: dict[str, str]) -> tuple[bool, str]:
    destination = root / record["destination"]
    if not (destination / ".git").exists():
        return False, "missing"
    try:
        head = git("rev-parse", "HEAD", cwd=destination, capture=True)
    except subprocess.CalledProcessError:
        return False, "unreadable"
    return head == record["commit"], head


def install_source(root: Path, name: str, record: dict[str, str]) -> None:
    destination = root / record["destination"]
    ok, detail = source_status(root, name, record)
    if ok:
        print(f"[{name}] locked commit already installed")
        return
    if destination.exists():
        raise RuntimeError(
            f"{destination} already exists at {detail}. Move it aside or use a clean root; "
            "the installer will not overwrite third-party work."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    git("clone", "--filter=blob:none", "--no-checkout", record["url"], str(destination))
    git("fetch", "--depth", "1", "origin", record["commit"], cwd=destination)
    git("checkout", "--detach", record["commit"], cwd=destination)
    ok, detail = source_status(root, name, record)
    if not ok:
        raise RuntimeError(f"{name} checkout mismatch: expected {record['commit']}, got {detail}")
    print(f"[{name}] installed {record['commit']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--name", action="append", default=[])
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)

    lock = load_lock(args.lock.resolve())
    sources = lock["sources"]
    selected = args.name or list(sources)
    unknown = sorted(set(selected) - set(sources))
    if unknown:
        raise SystemExit(f"Unknown source names: {', '.join(unknown)}")

    failed = False
    for name in selected:
        record = sources[name]
        if args.status:
            ok, detail = source_status(args.root.resolve(), name, record)
            print(f"{'OK' if ok else 'MISSING':7} {name}: {detail}")
            failed |= not ok
        else:
            install_source(args.root.resolve(), name, record)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
