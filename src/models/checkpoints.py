"""Fetch the published seed-42 weights, keeping local training outputs intact."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

BASE_URL = "https://github.com/Janci-Kundana/brainscan/releases/download/v1.0.0"
DIRECTORY = Path(__file__).resolve().parents[2] / "checkpoints"
CHECKSUMS = {
    filename: digest
    for digest, filename in (
        line.split() for line in Path(__file__).with_name("SHA256SUMS.txt").read_text().splitlines()
    )
}


def _validate(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {path}. Move any custom weights aside and retry.")


def ensure_checkpoint(name: str) -> Path:
    """Return a verified release file, downloading only if absent."""
    filename = f"kaggle_{name}_unique_clean_s42_f0_best.pt"
    if filename not in CHECKSUMS:
        raise ValueError(f"No published checkpoint for {name!r}")
    path = DIRECTORY / filename
    digest = CHECKSUMS[filename]
    if path.exists():
        _validate(path, digest)
        return path

    DIRECTORY.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{filename}"
    print(f"Downloading {filename} ...", flush=True)
    with tempfile.TemporaryDirectory(dir=DIRECTORY) as folder:
        temp = Path(folder) / filename
        try:
            with urlopen(url, timeout=90) as response, temp.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        except OSError as exc:
            raise RuntimeError(f"Could not download {url} to {path}. Retry or copy the file manually. {exc}") from exc
        _validate(temp, digest)
        if path.exists():
            _validate(path, digest)
        else:
            temp.replace(path)
    return path
