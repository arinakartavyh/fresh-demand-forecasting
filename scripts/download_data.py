"""Download FreshRetailNet-50K (CC BY 4.0) parquet files from Hugging Face."""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fresh_demand.data import HF_BASE, SPLITS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    out = Path(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        dst = out / f"{split}.parquet"
        if dst.exists():
            print(f"{dst} exists, skipping")
            continue
        print(f"downloading {split} ...")
        urllib.request.urlretrieve(f"{HF_BASE}/{split}.parquet", dst)
    print("done")


if __name__ == "__main__":
    main()
