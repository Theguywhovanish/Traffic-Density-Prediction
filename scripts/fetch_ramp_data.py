"""Download and check the January 2018 D4 cache and station snapshot for offline audits."""
from pathlib import Path
import hashlib
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/processed/evo_d04"
SOURCE = "https://huggingface.co/datasets/yind7/EvoXXLTraffic/resolve/main/"
FILES = {
    "caches/pems04/2018/data.npz": "c773994ceff7aaf0be45693c5a3cf946bf38a05355c29fa7912bd9ce5aa4e3b5",
    "metadata_snapshots/d04/d04_text_meta_2018_01_26.txt": "3c970b38d8c7716394eed2d1d0a41549d7433e02719db4169b9757a1abede9bd",
}
PRE_JANUARY = {
    "metadata_snapshots/d04/d04_text_meta_2017_12_22.txt": "7b0682b846ff09d77656807d6aae49062f882c00bce142a9f5338cee99fc8abe",
}


def check(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path}")


def inputs(download=False, files=FILES):
    paths = []
    for remote, expected in files.items():
        path = FOLDER / Path(remote).name
        if not path.exists() and download:
            FOLDER.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".download")
            with urllib.request.urlopen(SOURCE + remote, timeout=180) as response, temp.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            check(temp, expected)
            temp.rename(path)
        else:
            check(path, expected)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for item in inputs(download=True, files={**FILES, **PRE_JANUARY}):
        print("SHA256 OK", item)
