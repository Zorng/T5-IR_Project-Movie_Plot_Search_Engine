import importlib.util
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_deployment_index.py"
spec = importlib.util.spec_from_file_location("prepare_deployment_index", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def archive(path, entries):
    with zipfile.ZipFile(path, "w") as zf:
        for name, contents in entries:
            zf.writestr(name, contents)


def test_rejects_mismatched_fingerprint_and_unexpected_files(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "EXPECTED_FILES", {"movies.csv": "not-the-hash"})
    path = tmp_path / "input.zip"
    archive(path, [("movies.csv", "wrong"), ("../outside", "ignored")])
    out = tmp_path / "output"
    out.mkdir()
    with pytest.raises(ValueError, match="Fingerprint mismatch"):
        module.extract_verified(path, out)
    assert not (tmp_path / "outside").exists()


def test_rejects_missing_and_duplicate_expected_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "EXPECTED_FILES", {"movies.csv": "unused"})
    path = tmp_path / "input.zip"
    out = tmp_path / "output"
    out.mkdir()
    archive(path, [("other.csv", "value")])
    with pytest.raises(ValueError, match="exactly one"):
        module.extract_verified(path, out)
    with pytest.warns(UserWarning):
        archive(path, [("movies.csv", "a"), ("movies.csv", "b")])
    with pytest.raises(ValueError, match="exactly one"):
        module.extract_verified(path, out)


def test_rejects_existing_incompatible_build_without_replacing_it(tmp_path):
    build = tmp_path / "existing"
    build.mkdir()
    sentinel = build / "sentinel"
    sentinel.write_text("keep")
    with pytest.raises(FileNotFoundError):
        module.prepare(build)
    assert sentinel.read_text() == "keep"
