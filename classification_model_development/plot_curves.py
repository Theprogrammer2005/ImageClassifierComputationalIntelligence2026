import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "classification_model_development"

figure, axes = plt.subplots(1, 2, figsize=(12, 4))
for axis, metric, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
    for name in ("small", "baseline", "deep"):
        with open(RESULTS_DIR / "logs" / f"{name}.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        epochs = [int(row["epoch"]) for row in rows]
        line, = axis.plot(epochs, [float(row[f"val_{metric}"]) for row in rows], label=f"{name} val")
        axis.plot(epochs, [float(row[f"train_{metric}"]) for row in rows], "--", color=line.get_color(), label=f"{name} train")
    axis.set(title=title, xlabel="Epoch")
    axis.legend()
figure.tight_layout()
figure.savefig(RESULTS_DIR / "curves.png", dpi=200)