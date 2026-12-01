"""Download the three paper datasets from the pinned ODSR release."""

import argparse
import hashlib
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "5acd95a97afdc2d2a19536a3ccf41086d3b03c05"
SOURCE = f"https://media.githubusercontent.com/media/Rongfeng-Guo/ODSR-KDD-2026/{REVISION}/dataset"
DATASETS = ("epinions", "yelp2018", "douban-book")


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(relative, expected):
    target = ROOT / relative
    if target.is_file() and checksum(target) == expected:
        print(f"Verified {relative}")
        return
    source_name = target.relative_to(ROOT / "external" / "ODSR" / "dataset")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with urlopen(Request(f"{SOURCE}/{source_name.as_posix()}?download=true"), timeout=120) as response:
            with tmp.open("wb") as stream:
                copyfileobj(response, stream)
        if checksum(tmp) != expected:
            raise ValueError(f"SHA-256 mismatch for {relative}. Check the upstream LFS download.")
        os.replace(tmp, target)
        print(f"Downloaded and verified {relative}")
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    for line in (ROOT / "DATA_SHA256SUMS").read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        relative = Path(filename)
        if relative.parent.name in args.datasets:
            fetch(relative, expected)


if __name__ == "__main__":
    main()
