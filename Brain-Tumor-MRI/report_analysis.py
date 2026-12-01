"""Class-distribution chart and a post-hoc look at the saved test predictions for REPORT.md.

Everything here reads files that earlier steps wrote. The model is never run, so the test set is
not used again for any modelling decision.
"""

import csv
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import experiment as base

ARCHIVE = base.ROOT / "archive"
RESULTS = base.ROOT / "results"
OUTPUT = base.ROOT / "improvement"
SHORT = ("glioma", "meningioma", "no tumor", "pituitary")
SERIES = (("train", "Train (85% of Training)", "#2a78d6"),
          ("validation", "Validation (15% of Training)", "#eb6834"),
          ("test", "Test (Testing folder)", "#1baf7a"))


def split_entries():
    entries = {"train": [], "validation": []}
    with (RESULTS / "split.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            entries[row["split"]].append((ARCHIVE / row["file"], base.CLASSES.index(row["class"])))
    entries["test"] = base.examples(ARCHIVE, "Testing")
    return entries


def plot_distribution(entries, output):
    counts = {split: Counter(label for _, label in rows) for split, rows in entries.items()}
    figure, axis = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    x = np.arange(len(base.CLASSES))
    width = 0.2
    for offset, (split, label, color) in zip((-1, 0, 1), SERIES):
        values = [counts[split][index] for index in range(len(base.CLASSES))]
        bars = axis.bar(x + offset * (width + 0.02), values, width, color=color, label=label)
        axis.bar_label(bars, padding=2, fontsize=8, color="#52514e")
    axis.set_xticks(x, SHORT)
    axis.set(ylabel="Images", title="Images per class")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_ylim(0, 850)
    axis.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    figure.savefig(output, dpi=170)
    plt.close(figure)
    return {split: {base.CLASSES[label]: count for label, count in sorted(value.items())}
            for split, value in counts.items()}


def describe(path):
    with Image.open(path) as image:
        size = image.size
        grey = np.asarray(image.convert("L").resize((base.SIZE, base.SIZE), base.RESAMPLE))
    return {"hash": base.file_hash(path), "size": size, "mean": float(grey.mean())}


def ratio(rows, key="correct"):
    return [sum(row[key] for row in rows), len(rows)]


def main():
    entries = split_entries()
    counts = plot_distribution(entries, RESULTS / "class_distribution.png")

    folders = {folder: base.examples(ARCHIVE, folder) for folder in ("Training", "Testing")}
    info = {folder: [(label, describe(path)) for path, label in rows] for folder, rows in folders.items()}
    source = {
        folder: {
            name: {
                "512x512": sum(item["size"] == (512, 512) for label, item in rows if label == index),
                "images": sum(label == index for label, _ in rows),
                "mean_grey_level": round(float(np.mean(
                    [item["mean"] for label, item in rows if label == index])), 1),
            }
            for index, name in enumerate(base.CLASSES)
        }
        for folder, rows in info.items()
    }
    training_hashes = {item["hash"] for _, item in info["Training"]}

    with (OUTPUT / "C/test_predictions.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    if [row["file"] for row in predictions] != [
            path.relative_to(ARCHIVE).as_posix() for path, _ in folders["Testing"]]:
        raise ValueError("Saved predictions do not match the Testing folder")
    rows = []
    for row, (_, item) in zip(predictions, info["Testing"]):
        rows.append({
            "true": row["true"], "predicted": row["predicted"], "hash": item["hash"],
            "correct": row["true"] == row["predicted"], "is_512": item["size"] == (512, 512),
            "in_training": item["hash"] in training_hashes,
            "confidence": max(float(row[name]) for name in base.CLASSES),
        })

    seen, unique = set(), []
    for row in rows:
        if row["hash"] not in seen:
            seen.add(row["hash"])
            unique.append(row)
    by_source = {}
    for name in base.CLASSES:
        members = [row for row in rows if row["true"] == name]
        other = [row for row in members if not row["is_512"]]
        by_source[name] = {
            "512x512_correct": ratio([row for row in members if row["is_512"]]),
            "other_correct": ratio(other),
            "other_predicted_no_tumor": sum(row["predicted"] == "no_tumor" for row in other),
        }
    errors = Counter(f"{row['true']} -> {row['predicted']}" for row in rows if not row["correct"])
    analysis = {
        "note": "Post-hoc analysis of saved test predictions; not used for any modelling decision.",
        "class_counts": counts,
        "image_source": source,
        "test_accuracy_by_source": by_source,
        "test_true_counts": dict(Counter(row["true"] for row in rows)),
        "test_predicted_counts": dict(Counter(row["predicted"] for row in rows)),
        "test_error_types": dict(errors.most_common()),
        "test_files_identical_to_training": dict(Counter(row["true"] for row in rows if row["in_training"])),
        "test_accuracy_subsets": {
            "all_test_images": ratio(rows),
            "excluding_files_identical_to_training": ratio([row for row in rows if not row["in_training"]]),
            "unique_test_files": ratio(unique),
        },
    }
    base.write_json(OUTPUT / "test_analysis.json", analysis)

    # Row 1: training glioma, row 2: test glioma predicted as no tumor, row 3: training no tumor.
    train_split = {path for path, _ in entries["train"]}
    groups = (
        ("Train glioma", [path for path, label in folders["Training"]
                          if label == 0 and path in train_split]),
        ("Test glioma -> no_tumor", [path for (path, _), row in zip(folders["Testing"], rows)
                                     if row["true"] == "glioma_tumor" and row["predicted"] == "no_tumor"]),
        ("Train no_tumor", [path for path, label in folders["Training"]
                            if label == 2 and path in train_split]),
    )
    panels, shown = [], set()
    for title, paths in groups:
        taken = 0
        for path in paths:
            digest = base.file_hash(path)
            if digest in shown or taken == 4:
                continue
            shown.add(digest)
            taken += 1
            with Image.open(path) as image:
                size = "x".join(map(str, image.size))
                panels.append((f"{title}\noriginal {size}",
                               image.convert("RGB").resize((base.SIZE, base.SIZE), base.RESAMPLE)))
    base.image_grid(panels, OUTPUT / "C_test_shift.png")
    print(json.dumps(analysis["test_accuracy_subsets"]), flush=True)


if __name__ == "__main__":
    main()
