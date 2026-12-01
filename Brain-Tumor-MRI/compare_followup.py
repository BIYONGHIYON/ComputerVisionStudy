"""Evaluate the validation winner and reuse its saved test predictions."""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
from PIL import Image

import experiment as base
from improve import OUTPUT, VARIANTS, augmentation_figure, split, validation_winner


def load_scores(path, entries):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = [(path.relative_to(base.ROOT / "archive").as_posix(), base.CLASSES[label])
                for path, label in entries]
    if [(row["file"], row["true"]) for row in rows] != expected:
        raise ValueError(f"Predictions do not match the test manifest: {path}")
    return np.array([[float(row[label]) for label in base.CLASSES] for row in rows])


def evaluate_winner(device):
    selection = json.loads((OUTPUT / "selection.json").read_text())
    candidates = selection["candidates"]
    if any(name not in candidates for name in VARIANTS):
        raise ValueError("Complete validation for all candidates before testing")
    winner = validation_winner(candidates)
    if selection["winner"] != winner:
        raise ValueError("Recorded winner does not match the validation results")
    output = OUTPUT / "comparison.json"
    existing = json.loads(output.read_text()).get("final_test") if output.exists() else None
    if existing is not None and existing["variant"] != winner:
        raise ValueError("This test set already has a recorded evaluation")

    info = candidates[winner]
    checkpoint = base.ROOT / info["checkpoint"]
    checksum = base.file_hash(checkpoint)
    if selection["checkpoint_sha256"] != checksum:
        raise ValueError("The selected checkpoint has changed")
    provenance = {
        "checkpoint_sha256": checksum, "recipe": info["recipe"],
        "mean": info["mean"], "std": info["std"],
    }
    archive = base.ROOT / "archive"
    test = base.examples(archive, "Testing")
    folder = OUTPUT / winner
    folder.mkdir(exist_ok=True)
    prediction_file = folder / "test_predictions.csv"
    provenance_file = folder / "test_provenance.json"
    if prediction_file.exists():
        stored = json.loads(provenance_file.read_text()) if provenance_file.exists() else {}
        evaluated_at = stored.pop("evaluated_at", None)
        if stored != provenance or evaluated_at is None:
            raise ValueError(f"Unverified cached predictions in {folder}")
        scores = load_scores(prediction_file, test)
    else:
        if existing is not None:
            raise FileNotFoundError(f"Restore the recorded predictions at {prediction_file}")
        model = base.build_model().to(device=device, memory_format=torch.channels_last)
        model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
        pixels = base.load_images(test)
        stream = base.batches(pixels, test, device, torch.tensor(info["mean"], device=device),
                              torch.tensor(info["std"], device=device))
        _, _, predictions = base.run_epoch(model, stream, save_predictions=True)
        scores = np.concatenate(predictions)
        # Later calls reuse these predictions instead of running the test set again.
        evaluated_at = datetime.now().isoformat(timespec="seconds")
        base.write_json(provenance_file, {**provenance, "evaluated_at": evaluated_at})
        base.save_predictions(prediction_file, test, scores)

    metrics = {**base.classification_metrics(test, scores), "variant": winner,
               "evaluated_at": evaluated_at}
    base.write_json(folder / "test_metrics.json", metrics)
    base.write_json(output, {"validation_winner": winner, "candidates": candidates, "final_test": metrics})

    training, _ = split()
    augmentation_figure(base.load_images(training[:1])[0], OUTPUT / f"{winner}_augmentation.png")
    mistakes = defaultdict(list)
    for (path, label), probabilities in zip(test, scores):
        predicted = int(probabilities.argmax())
        if predicted != label:
            mistakes[label, predicted].append((path, label, predicted, probabilities[predicted]))
    # Twelve distinct images (Testing contains byte-identical copies), drawn in turn from each
    # (true, predicted) pair in order of frequency: every error type appears once and the most
    # frequent types fill the remaining panels.
    queues = sorted(mistakes.values(), key=len, reverse=True)
    seen, chosen = set(), [[] for _ in queues]
    while sum(map(len, chosen)) < 12 and any(queues):
        for queue, picked in zip(queues, chosen):
            while queue and sum(map(len, chosen)) < 12:
                entry = queue.pop(0)
                digest = base.file_hash(entry[0])
                if digest not in seen:
                    seen.add(digest)
                    picked.append(entry)
                    break
    panels = []
    for path, label, predicted, confidence in (entry for picked in chosen for entry in picked):
        with Image.open(path) as image:
            panels.append((f"True: {base.CLASSES[label]}\n"
                           f"Pred: {base.CLASSES[predicted]} ({confidence:.2f})",
                           image.convert("RGB").resize((128, 128), base.RESAMPLE)))
    base.image_grid(panels, OUTPUT / f"{winner}_misses.png")
    print(f"Test {winner}: accuracy={metrics['accuracy']:.4f}, macro F1={metrics['macro']['f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("mps", "cpu", "cuda"))
    args = parser.parse_args()
    evaluate_winner(torch.device(args.device))
