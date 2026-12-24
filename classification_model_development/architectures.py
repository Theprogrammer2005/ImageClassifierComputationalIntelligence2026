import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import NUM_EPOCHS, TRAINED_WEIGHTS_DIR, set_global_determinism
from data_pipeline import load_locked_dataset
from model import FixedBenchmarkMLP
from optimizers.implementations import AdamStrategy
from trainer import BenchmarkHarness

ARCHITECTURES = {
    "small": (784, 128, 10),
    "baseline": (784, 256, 128, 10),
    "deep": (784, 512, 256, 128, 10),
}
LEARNING_RATE = 1e-4
RESULTS_DIR = ROOT / "results" / "classification_model_development"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    args = parser.parse_args()

    set_global_determinism()
    splits = load_locked_dataset()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, dims in ARCHITECTURES.items():
        model = FixedBenchmarkMLP(layer_dims=dims)
        initial_path = model.save_weights(TRAINED_WEIGHTS_DIR / f"{name}_initial.npz")
        harness = BenchmarkHarness(
            model=model,
            train_data=splits["train"],
            val_data=splits["val"],
            initial_weights_path=initial_path,
            num_epochs=args.epochs,
            log_dir=RESULTS_DIR / "logs",
        )
        run = harness.run(run_id=name, optimizer=AdamStrategy(lr=LEARNING_RATE))
        rows.append(
            {
                "name": name,
                "layers": "-".join(map(str, dims)),
                "parameters": model.total_parameters(),
                "best_epoch": run["best_val_epoch"],
                "best_val_acc": round(run["best_val_acc"] * 100, 2),
                "best_val_loss": round(run["best_val_loss"], 4),
                "total_time_sec": round(sum(r["epoch_time_sec"] for r in run["history"]), 1),
            }
        )

    with open(RESULTS_DIR / "architectures.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(row)


if __name__ == "__main__":
    main()