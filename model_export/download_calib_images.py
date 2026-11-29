"""Download Ultralytics' official coco128-seg calibration images (128 diverse
COCO segmentation images covering all 80 classes) into model_export/calib_images/."""

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import requests

COCO128_SEG_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "calib_images",
        help="Destination folder for calibration .jpg images",
    )
    args = parser.parse_args()

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "coco128-seg.zip"
        print(f"Downloading {COCO128_SEG_URL} ...")
        with requests.get(COCO128_SEG_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

        count = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.lower().endswith(".jpg") and "/images/" in member:
                    dst = out_dir / Path(member).name
                    with zf.open(member) as src, dst.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    count += 1

    print(f"Saved {count} COCO calibration images to {out_dir}")


if __name__ == "__main__":
    main()
