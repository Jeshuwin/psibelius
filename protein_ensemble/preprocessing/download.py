from __future__ import annotations

import ssl
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


RCSB_MMCIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif"
RCSB_ASSEMBLY_MMCIF_URL = "https://files.rcsb.org/download/{pdb_id}-assembly{assembly_id}.cif"


class DownloadError(RuntimeError):
    """Raised when an mmCIF file cannot be downloaded."""


def _verified_ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    strict_flag = getattr(ssl, "VERIFY_X509_STRICT", None)
    if strict_flag is not None:
        context.verify_flags &= ~strict_flag
    return context


def mmcif_path(mmcif_dir: str | Path, pdb_id: str) -> Path:
    return Path(mmcif_dir) / f"{pdb_id.upper()}.cif"


def assembly_mmcif_path(assembly_dir: str | Path, pdb_id: str, assembly_id: int = 1) -> Path:
    return Path(assembly_dir) / f"{pdb_id.upper()}-assembly{assembly_id}.cif"


def download_mmcif(
    pdb_id: str,
    mmcif_dir: str | Path,
    *,
    force: bool = False,
    timeout_seconds: int = 60,
) -> Path:
    """Download one mmCIF file from RCSB if it is missing."""

    dest = mmcif_path(mmcif_dir, pdb_id)
    if dest.exists() and not force:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".cif.tmp")
    url = RCSB_MMCIF_URL.format(pdb_id=pdb_id.upper())

    try:
        with urlopen(url, timeout=timeout_seconds, context=_verified_ssl_context()) as response:
            data = response.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        raise DownloadError(f"Failed to download {pdb_id.upper()} from {url}: {exc}") from exc

    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def download_assembly_mmcif(
    pdb_id: str,
    assembly_dir: str | Path,
    *,
    assembly_id: int = 1,
    force: bool = False,
    timeout_seconds: int = 60,
) -> Path:
    """Download one biological assembly mmCIF file from RCSB if it is missing."""

    dest = assembly_mmcif_path(assembly_dir, pdb_id, assembly_id)
    if dest.exists() and not force:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".cif.tmp")
    url = RCSB_ASSEMBLY_MMCIF_URL.format(
        pdb_id=pdb_id.upper(),
        assembly_id=assembly_id,
    )

    try:
        with urlopen(url, timeout=timeout_seconds, context=_verified_ssl_context()) as response:
            data = response.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        raise DownloadError(
            f"Failed to download assembly {assembly_id} for {pdb_id.upper()} from {url}: {exc}"
        ) from exc

    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest
