from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.parse import unquote


LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "#")


def markdown_files(paths: list[Path]) -> list[Path]:
    files: set[Path] = set()
    for path in paths:
        if path.is_file() and path.suffix.lower() == ".md":
            files.add(path)
        elif path.is_dir():
            files.update(path.rglob("*.md"))
    return sorted(files)


def broken_local_links(path: Path) -> list[str]:
    failures: list[str] = []
    text = path.read_text(encoding="utf-8")
    for match in LINK_PATTERN.finditer(text):
        raw_target = match.group(1).strip().strip("<>")
        if not raw_target or raw_target.startswith(EXTERNAL_PREFIXES):
            continue
        target_text = unquote(raw_target.split("#", 1)[0])
        if not target_text:
            continue
        target = (path.parent / target_text).resolve()
        if not target.exists():
            failures.append(f"{path.as_posix()}: {raw_target}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Check local links in Markdown documentation.")
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("README.md"), Path("docs")])
    args = parser.parse_args()

    files = markdown_files(args.paths)
    failures = [failure for path in files for failure in broken_local_links(path)]
    if failures:
        print("Broken local documentation links:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print(f"Checked {len(files)} Markdown files: local links OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
