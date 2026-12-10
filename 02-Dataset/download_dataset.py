"""
download_dataset.py
Mengunduh dataset publik Kaggle 'developerghost/water-potability' (Watera.csv, 100.000 baris)
secara langsung ke 02-Dataset/water_quality_raw.csv untuk reproduksibilitas penuh.
"""

import io
import zipfile
from pathlib import Path
import requests

DATASET_PAGE = "https://www.kaggle.com/datasets/developerghost/water-potability"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/developerghost/water-potability"
OUT_PATH = Path(__file__).resolve().parent / "water_quality_raw.csv"


def main():
    print(f"Downloading dataset from: {DATASET_PAGE}")
    resp = requests.get(DOWNLOAD_URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open("Watera.csv") as src, open(OUT_PATH, "wb") as dst:
            dst.write(src.read())
    print(f"Saved raw dataset to: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
