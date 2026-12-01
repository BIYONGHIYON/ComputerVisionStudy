"""Train candidate C, select a model by validation accuracy, and classify a single MRI image."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance

import experiment as base


OUTPUT = base.ROOT / "improvement"
# Augmentation applies to training batches only. For every candidate, validation and test
# images are only resized to 128x128 and normalized with the training-set statistics.
BASELINES = {
    "A": {"resolution_aug": False, "broad": False, "framing_aug": False},
    "B": {"resolution_aug": True, "broad": False, "framing_aug": False},
}
VARIANTS = {
    # B plus wider rotation, shift and intensity ranges and a foreground-based random zoom.
    "C": {"resolution_aug": True, "broad": True, "framing_aug": True},
}


def validation_winner(candidates):
    # Stable insertion order breaks ties in favor of the earliest candidate.
    return max(candidates, key=lambda name: candidates[name]["metrics"]["accuracy"])


def split():
    training, validation = [], []
    with (base.ROOT / "results/split.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            target = training if row["split"] == "train" else validation
            target.append((base.ROOT / "archive" / row["file"], base.CLASSES.index(row["class"])))
    return training, validation


def augmentation_figure(pixels, output):
    """One training image next to the augmentations used for C."""
    original = Image.fromarray(pixels)
    shift = 0.06 * base.SIZE
    base.image_grid([
        ("Original", original),
        ("Rotation 15 deg", base.affine(original, angle=15)),
        ("Horizontal flip", original.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        ("Zoom 1.1x", base.affine(original, zoom=1.1)),
        ("Shift 6%", base.affine(original, dx=shift, dy=-shift)),
        ("Brightness +15%", ImageEnhance.Brightness(original).enhance(1.15)),
        ("Contrast +15%", ImageEnhance.Contrast(original).enhance(1.15)),
        ("128 > 96 > 128", base.reduce_resolution(original)),
        ("Foreground zoom", Image.fromarray(base.reframe(pixels))),
    ], output)


def train(device):
    OUTPUT.mkdir(exist_ok=True)
    training, validation = split()
    if tuple(map(len, (training, validation))) != (2439, 431):
        raise ValueError("Unexpected training/validation split")
    original = base.ROOT / "results"
    config = json.loads((original / "configuration.json").read_text())
    split_hash = base.file_hash(original / "split.csv")
    candidates = {
        name: {
            "metrics": json.loads((original / name / "validation.json").read_text()),
            "checkpoint": f"results/{name}/best.pt",
            "recipe": recipe, "mean": config["mean"], "std": config["std"],
        }
        for name, recipe in BASELINES.items()
    }
    for name, recipe in VARIANTS.items():
        directory = OUTPUT / name
        directory.mkdir(exist_ok=True)
        summary_path = directory / "validation.json"
        metadata_path = directory / "config.json"
        if summary_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if metadata["split_sha256"] != split_hash or metadata["recipe"] != recipe:
                raise ValueError(f"Stored configuration differs for {name}")
            candidates[name] = {**metadata, "metrics": json.loads(summary_path.read_text())}
            print(f"{name}: reused completed training", flush=True)
            continue
        print(f"{name}: {recipe}", flush=True)
        train_pixels = base.load_images(training)
        val_pixels = base.load_images(validation)
        # Histogram moments avoid a full float64 image array on the 8 GB machine.
        hist = np.stack([np.bincount(train_pixels[..., k].ravel(), minlength=256)
                         for k in range(3)]).astype(np.float64)
        levels = np.arange(256) / 255.0
        mean = (hist @ levels) / hist.sum(1)
        std = np.sqrt((hist * (levels - mean[:, None]) ** 2).sum(1) / hist.sum(1))
        metadata = {
            "recipe": recipe, "checkpoint": f"improvement/{name}/best.pt",
            "mean": mean.tolist(), "std": std.tolist(), "split_sha256": split_hash,
        }
        if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
            raise ValueError(f"Stored configuration differs for {name}")
        base.write_json(metadata_path, metadata)
        metrics, _ = base.train_variant(
            name, directory, training, validation, train_pixels, val_pixels, device,
            torch.tensor(mean, dtype=torch.float32, device=device),
            torch.tensor(std, dtype=torch.float32, device=device), **recipe,
        )
        candidates[name] = {**metadata, "metrics": metrics}
        del train_pixels, val_pixels
        if device.type == "mps":
            torch.mps.empty_cache()
    winner = validation_winner(candidates)
    base.write_json(OUTPUT / "selection.json", {
        "winner": winner, "classes": base.CLASSES, "candidates": candidates,
        "checkpoint_sha256": base.file_hash(base.ROOT / candidates[winner]["checkpoint"]),
    })
    print(f"Selected {winner}: {candidates[winner]['metrics']['accuracy']:.4f}", flush=True)


def predict(image_path, device, candidate=None):
    record = json.loads((OUTPUT / "selection.json").read_text())
    name = candidate or record["winner"]
    selected = record["candidates"][name]
    checkpoint = base.ROOT / selected["checkpoint"]
    if name == record["winner"] and base.file_hash(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("The selected checkpoint has changed")
    pixels = base.load_images([(image_path, None)])[0].astype(np.float32) / 255
    normalized = (pixels - np.asarray(selected["mean"], dtype=np.float32)) / np.asarray(
        selected["std"], dtype=np.float32)
    model = base.build_model().to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    with torch.inference_mode():
        image = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0).to(device)
        probabilities = model(image).softmax(1)[0].cpu().tolist()
    print(json.dumps(dict(zip(record["classes"], probabilities)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--candidate", choices=(*BASELINES, *VARIANTS), help="Checkpoint for --predict")
    args = parser.parse_args()
    if args.predict:
        predict(args.predict, torch.device(args.device), args.candidate)
    else:
        if args.candidate:
            parser.error("--candidate requires --predict")
        train(torch.device(args.device))
