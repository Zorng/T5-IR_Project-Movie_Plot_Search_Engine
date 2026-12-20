"""Download the pinned Kaggle snapshot and build a verified deployment index."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from movie_search.corpus import prepare_corpus, sha256_file, write_movies
from movie_search.indexing import build_index
from movie_search.storage import load_index, save_index

DATASET = "tmdb/tmdb-movie-metadata/2"
EXPECTED_FILES = {
    "tmdb_5000_movies.csv": "1e0584a8dd374120e4ed4f2b81f0d2bd0eb95a554708e4a350d00ed5c46d2825",
    "tmdb_5000_credits.csv": "9d0050599ff88d40366c4841204b1489862bca346bfa46c20b05a65d14508435",
}
EXPECTED_CORPUS = "539af9deb95e0b1320a6d854302b516e6052fb20b15f629447b0567debd96657"
MAX_CSV_BYTES = 100_000_000
ROOT = Path(__file__).resolve().parents[1]


def extract_verified(archive: Path, directory: Path) -> None:
    """Extract only the two expected CSVs and verify their recorded hashes."""
    with zipfile.ZipFile(archive) as zf:
        for name, expected_hash in EXPECTED_FILES.items():
            entries = [item for item in zf.infolist() if item.filename == name]
            if len(entries) != 1 or entries[0].is_dir() or entries[0].file_size > MAX_CSV_BYTES:
                raise ValueError(f"Expected exactly one bounded {name} in the archive")
            dest = directory / name
            with zf.open(entries[0]) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
            if sha256_file(dest) != expected_hash:
                raise ValueError(f"Fingerprint mismatch for {name}; check the dataset version")


def prepare(build_dir: Path) -> None:
    if build_dir.exists():
        index = load_index(build_dir, expected_corpus_id=EXPECTED_CORPUS)
        print(f"Verified existing build: {build_dir} ({index.num_documents} movies)")
        return

    kaggle = shutil.which("kaggle")
    if not kaggle:
        raise RuntimeError("Kaggle CLI is unavailable; install the deployment dependencies")

    with tempfile.TemporaryDirectory(prefix="movie-corpus-") as tmp:
        root = Path(tmp)
        subprocess.run([kaggle, "datasets", "download", DATASET, "--path", str(root), "--quiet"], check=True)
        archives = list(root.glob("*.zip"))
        if len(archives) != 1:
            raise ValueError("Kaggle download did not produce exactly one ZIP archive")
        extract_verified(archives[0], root)
        result = prepare_corpus(root)
        corpus_path = root / "movies.jsonl"
        write_movies(result.records, corpus_path)
        corpus_id = sha256_file(corpus_path)
        if corpus_id != EXPECTED_CORPUS:
            raise ValueError("Prepared corpus fingerprint differs from the agreed corpus; review the data and code")
        records = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        index = build_index(records, corpus_id=corpus_id)
        save_index(index, build_dir)
        load_index(build_dir, expected_corpus_id=EXPECTED_CORPUS)
        print(f"Prepared {index.num_documents} movies: {build_dir} (corpus {corpus_id})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "artifacts" / "deployment")
    args = parser.parse_args()
    try:
        prepare(args.build_dir)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"Deployment index preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
