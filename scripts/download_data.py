"""Download the Drebin-215 feature dataset (two CSV files, ~6.5 MB) and verify the checksums.

The files contain only 0/1 feature values and labels: no apps, no code.
Source: Yerima, S. "Android malware dataset for machine learning 2", figshare (2018),
https://doi.org/10.6084/m9.figshare.5854653
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

FILES = [
    ("drebin-215.csv", "https://ndownloader.figshare.com/files/10391991", "6de74b625e6b4cef4215a6311f752efa"),
    ("feature-categories.csv", "https://ndownloader.figshare.com/files/10391994", "165c8b9c616ee844b8f9d8298f4ed760"),
]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    out = Path(__file__).resolve().parents[1] / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    for name, url, expected in FILES:
        dest = out / name
        if dest.exists() and md5(dest) == expected:
            print(f"ok      {name} (already downloaded)")
            continue
        print(f"fetch   {name} from {url}")
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        got = md5(tmp)
        if got != expected:
            tmp.unlink()
            print(f"ERROR   {name}: checksum {got} does not match {expected}")
            return 1
        tmp.replace(dest)
        print(f"ok      {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
