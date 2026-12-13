"""Check a completed run's loss sums, checkpoint versions and checksums."""
import argparse
import csv
import json
import math
from pathlib import Path

from .losses import LOSS_NAMES, LossConfig
from .model import load_model
from .train import sha256


def verify_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    epochs = manifest["options"]["epochs"]
    if manifest["status"] != "complete":
        raise ValueError("Training run is incomplete")
    config = LossConfig(**manifest["loss_config"])
    with (directory / "results.csv").open(newline="", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    if [int(row["epoch"]) for row in history] != list(range(1, epochs + 1)):
        raise ValueError("Epoch history is incomplete")
    for row in history:
        for split in ("train", "val"):
            terms = {name: float(row[f"{split}/{name}"]) for name in LOSS_NAMES}
            total = float(row[f"{split}/loss"])
            if not math.isfinite(total) or not math.isclose(config.total(terms), total, abs_tol=1e-7):
                raise ValueError(f"Invalid weighted objective for {split}, epoch {row['epoch']}")
    best = min(history, key=lambda row: float(row["val/loss"]))
    if int(best["epoch"]) != manifest["best_epoch"]:
        raise ValueError("Best epoch differs from the validation history")
    for name, epoch in (("best.pt", manifest["best_epoch"]), ("last.pt", epochs)):
        path = directory / "weights" / name
        if sha256(path) != manifest["weights_sha256"][name]:
            raise ValueError(f"Checksum mismatch for {name}")
        _, checkpoint = load_model(path)
        if (checkpoint["epoch"] != epoch or checkpoint["model_config"] != manifest["model_config"]
                or checkpoint["loss_config"] != manifest["loss_config"]):
            raise ValueError(f"Run configuration or epoch mismatch for {name}")
    return {"status": "passed", "epochs": epochs, "best_epoch": manifest["best_epoch"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_run(args.run), indent=2))


if __name__ == "__main__":
    main()
