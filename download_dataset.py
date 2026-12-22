"""Download the Iranian Churn dataset from the UCI Machine Learning Repository."""
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = DATA_DIR / "iranian_churn.csv"
URL = "https://archive.ics.uci.edu/static/public/563/data.csv"


def main():
    if DATA_PATH.exists() and DATA_PATH.stat().st_size > 1000:
        print(f"Dataset already exists ({DATA_PATH.stat().st_size:,} bytes): {DATA_PATH}")
        return

    print("Downloading the UCI Iranian Churn dataset...")
    try:
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Dataset download failed. Check your internet connection, then run "
            "python download_dataset.py again."
        ) from exc

    content = response.content
    if len(content) < 1000 or b"," not in content[:5000]:
        raise RuntimeError("The downloaded file does not look like the expected CSV. Please retry later.")
    DATA_PATH.write_bytes(content)
    print(f"Download complete: {len(content):,} bytes saved to {DATA_PATH}")


if __name__ == "__main__":
    main()
