import hashlib
import json
from pathlib import Path
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_checkpoint(config, root, checkpoint=None):
    target = Path(checkpoint) if checkpoint else root / config["checkpoint"]
    expected_size = int(config["checkpoint_bytes"])
    expected_hash = config["checkpoint_sha256"]
    if target.is_file():
        found = sha256(target)
        if target.stat().st_size == expected_size and found == expected_hash:
            print("Checkpoint SHA-256 verified.", flush=True)
            return target
        raise ValueError(f"Unexpected checkpoint at {target}. Use the matching Retina weights.")
    elif checkpoint:
        raise FileNotFoundError(target)

    target.parent.mkdir(parents=True, exist_ok=True)
    url = config["checkpoint_url"]
    if not url.startswith("https://github.com/347251369/scAnnoAKM/releases/download/"):
        raise ValueError("Unexpected checkpoint URL.")
    request = urllib.request.Request(url, headers={"User-Agent": "scAnnoAKM-demo"})
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / "checkpoint.part"
        digest = hashlib.sha256()
        size = 0
        print(f"Downloading Retina weights ({expected_size / 1e6:.0f} MB)...", flush=True)
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as stream:
            for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                size += len(chunk)
                if size > expected_size:
                    raise ValueError("Unexpected checkpoint size.")
                digest.update(chunk)
                stream.write(chunk)
        if size != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError("Downloaded weights failed size or SHA-256 verification.")
        if target.exists():
            raise FileExistsError(f"Checkpoint appeared during download: {target}")
        tmp.replace(target)
    print("Checkpoint downloaded and SHA-256 verified.", flush=True)
    return target


if __name__ == "__main__":
    try:
        ensure_checkpoint(json.loads((ROOT / "config.json").read_text(encoding="utf-8")), ROOT)
    except (OSError, ValueError) as error:
        sys.exit(f"Checkpoint error: {error}")
