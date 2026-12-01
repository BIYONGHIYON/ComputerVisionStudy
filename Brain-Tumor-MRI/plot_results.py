"""Render the assignment figures from the recorded CSV and JSON outputs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_curves(results):
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for row, variant in enumerate(("A", "B")):
        with (results / variant / "history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(record["epoch"]) for record in history]
        best_epoch = json.loads((results / variant / "validation.json").read_text())["epoch"]
        for column, metric in enumerate(("loss", "accuracy")):
            axis = axes[row, column]
            for split, color in (("train", "#246494"), ("val", "#bc581d")):
                axis.plot(
                    epochs, [float(record[f"{split}_{metric}"]) for record in history],
                    marker="o", markersize=3, color=color,
                    label="Training" if split == "train" else "Validation",
                )
            axis.axvline(best_epoch, color="0.4", linestyle=":", label="Best validation accuracy")
            axis.set(title=f"{variant} | {metric.capitalize()}", xlabel="Epoch", ylabel=metric.capitalize())
            axis.set_xticks(epochs[::2])
            axis.grid(alpha=0.2)
            axis.legend(loc="best", fontsize=8)
    figure.savefig(results / "learning_curves.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    plot_curves(args.results)
