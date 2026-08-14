from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import polars as pl


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, chunk_size: int = 1024 * 1024) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return sha256_file(destination)

    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(url) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=chunk_size)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return sha256_file(destination)


def extract_zip(archive: Path, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    extracted: list[Path] = []

    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe archive member: {member.filename}")
            bundle.extract(member, destination)
            if not member.is_dir():
                extracted.append(target)
    return extracted


def csv_to_parquet(source_root: Path, destination_root: Path) -> list[Path]:
    outputs: list[Path] = []
    for csv_path in sorted(source_root.rglob("*.csv")):
        relative = csv_path.relative_to(source_root).with_suffix(".parquet")
        output = destination_root / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        pl.scan_csv(csv_path, infer_schema_length=10_000).sink_parquet(
            output,
            compression="zstd",
            statistics=True,
        )
        outputs.append(output)
    return outputs
