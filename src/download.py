"""Download the two one-week Azure traces into data/raw (skips existing files)."""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

RAW.mkdir(parents=True, exist_ok=True)
for kind in ("code", "conv"):
    name = f"AzureLLMInferenceTrace_{kind}_1week.csv"
    target = RAW / name
    if target.exists():
        print("exists:", name)
        continue
    print("downloading:", name)
    partial = target.with_suffix(".part")
    urlretrieve(BASE + name, partial)
    partial.rename(target)
