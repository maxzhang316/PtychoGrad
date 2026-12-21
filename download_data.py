"""Optional full-size V8 inputs. The small example runs offline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from v8_common import ROOT, sha256

# Pin prepared measurements to the same commit as the model.
REVISION = "f1899f41b5a0e7e09ab9927c0164beeae9b5ceb3"
BASE = f"https://media.githubusercontent.com/media/maxzhang316/V8/{REVISION}/data"


@dataclass(frozen=True)
class Dataset:
    config: str
    filename: str
    size: int
    digest: str


DATASETS = {
    "SAMPLE": Dataset(
        "config_sample.yaml",
        "sample_B_10x10.npz", 5643832,
        "b6bec8f5f9f9c0f43e70c8a63caf0b78f87d9cd8c0108131245ccd3fab99c27b",
    ),
    "A": Dataset(
        "config_abtem_a_v0.8.5_200pass_timed.yaml",
        "abtem_dataset_a_v8.npz", 222684004,
        "80c6dbd344695c12a2763d737e29030721331f7bd0c75512b762f524dc3955d8",
    ),
    "B": Dataset(
        "config_abtem_b_v0.8.5_200pass_timed.yaml",
        "abtem_dataset_b_pc_v8.npz", 205202408,
        "e83bc31e87ca8761dc3c3b7a8945055f53cc17e8331b2d2ff9fae1cdffed336b",
    ),
    "C": Dataset(
        "config_abtem_c_v0.8.5_200pass_timed.yaml",
        "abtem_dataset_c_pc_noise_v8.npz", 200580880,
        "f62f925bdad59b47434a20ebb2a91a897eada325bf1fbaf4f33ff166dc4bff0a",
    ),
    "D": Dataset(
        "config_abtem_graphene_complex_v0.8.5.yaml",
        "abtem_graphene_complex_v8.npz", 204437523,
        "ec138fca3341da59746b4a4a91f885a258e6fd76014f700051dc28ab7c563f40",
    ),
}


def verify(path: Path, dataset: Dataset) -> None:
    if path.stat().st_size != dataset.size or sha256(path) != dataset.digest:
        raise ValueError(
            f"{path} does not match the expected {dataset.filename} ({dataset.size:,} bytes). "
            "Check for an incomplete download or a Git LFS pointer. Move the file before retrying."
        )


def ensure_data(key: str, *, download: bool = False) -> Path:
    """Reuse verified local data. Never replace an existing file."""
    dataset = DATASETS[key]
    path = ROOT / "data" / dataset.filename
    if path.exists():
        verify(path, dataset)
        return path
    if key == "SAMPLE":
        raise FileNotFoundError(f"Restore {path.name} from the project archive.")
    if not download:
        raise FileNotFoundError(
            f"Missing {path}. Copy the full archive here or run python download_data.py {key}."
        )
    path.parent.mkdir(exist_ok=True, parents=True)
    print(f"Fetching {path.name} ({dataset.size / 1e6:.1f} MB)", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        with urlopen(f"{BASE}/{path.name}", timeout=120) as src, tmp.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        verify(tmp, dataset)
        # Publish the verified file only if another process has not created it.
        path.hardlink_to(tmp)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=str.upper, choices=list(DATASETS))
    for key in parser.parse_args().datasets:
        print("Verified", ensure_data(key, download=True))


if __name__ == "__main__":
    main()
