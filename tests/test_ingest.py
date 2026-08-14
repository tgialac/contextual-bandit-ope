import zipfile
from pathlib import Path

import pytest

from bandit_engine.ingest import extract_zip, sha256_file


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "value.txt"
    path.write_bytes(b"bandit-engine")
    assert sha256_file(path) == "157650845faa6c9821517c8fe47144d757c64a4d37c839db1ce41c967f94a0d5"


def test_extract_zip_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        extract_zip(archive, tmp_path / "output")
