"""Train and compare two augmentation settings for the assignment CNN."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance
from torch import nn


ROOT = Path(__file__).resolve().parent
CLASSES = ("glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor")
SEED = 42
BATCH_SIZE = 32
SIZE = 128
MAX_EPOCHS = 20
RESAMPLE = Image.Resampling.BILINEAR


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def write_csv(path, header, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def examples(archive, folder):
    return [
        (path, label)
        for label, name in enumerate(CLASSES)
        for path in sorted((archive / folder / name).glob("*.jpg"))
    ]


def split_training(archive):
    groups = defaultdict(list)
    for path, label in examples(archive, "Training"):
        groups[file_hash(path)].append((path, label))

    per_class = defaultdict(list)
    for group in groups.values():
        label = group[0][1]
        if any(entry[1] != label for entry in group):
            raise ValueError(f"Conflicting labels for identical image {group[0][0]}")
        per_class[label].append(group)

    counts = [sum(map(len, per_class[label])) for label in range(len(CLASSES))]
    ideals = [count * 0.15 for count in counts]
    targets = [math.floor(value) for value in ideals]
    remainder = math.ceil(sum(counts) * 0.15) - sum(targets)
    for label in sorted(range(len(CLASSES)), key=lambda i: ideals[i] % 1, reverse=True)[:remainder]:
        targets[label] += 1

    rng = random.Random(SEED)
    training, validation = [], []
    for label, target in enumerate(targets):
        groups_for_label = per_class[label]
        rng.shuffle(groups_for_label)
        remaining = target
        for group in groups_for_label:
            if len(group) <= remaining:
                validation.extend(group)
                remaining -= len(group)
            else:
                training.extend(group)
        if remaining:
            raise ValueError(f"Could not reach the validation target for {CLASSES[label]}")
    return sorted(training), sorted(validation)


def load_images(entries):
    images = np.empty((len(entries), SIZE, SIZE, 3), dtype=np.uint8)
    for index, (path, _) in enumerate(entries):
        with Image.open(path) as image:
            images[index] = np.asarray(image.convert("RGB").resize((SIZE, SIZE), RESAMPLE))
    return images


def affine(image, angle=0, zoom=1, dx=0, dy=0):
    radians = math.radians(angle)
    a = math.cos(radians) / zoom
    b = math.sin(radians) / zoom
    cx = cy = (SIZE - 1) / 2
    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        (a, b, cx - a * (cx + dx) - b * (cy + dy),
         -b, a, cy + b * (cx + dx) - a * (cy + dy)),
        resample=RESAMPLE,
    )


def reduce_resolution(image):
    return image.resize((96, 96), RESAMPLE).resize((SIZE, SIZE), RESAMPLE)


def reframe(pixels, rng=None):
    """Zoom using the foreground extent, keeping an 8-pixel margin and a side of at least 95/128.

    With an rng the crop side is random between that limit and the full image; without one the
    tightest crop is used (for figures).
    """
    grey = np.asarray(Image.fromarray(pixels).convert("L"))
    mask = grey > 12
    rows = np.flatnonzero(mask.sum(1) >= 4)
    cols = np.flatnonzero(mask.sum(0) >= 4)
    if not (rows.size and cols.size):
        return pixels
    side = max(rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1)
    side = max(round(SIZE * 0.74), min(SIZE, side + 8))
    if rng is not None:
        side = rng.randint(side, SIZE)
    top = int(np.clip((rows[0] + rows[-1] + 1 - side) // 2, 0, SIZE - side))
    left = int(np.clip((cols[0] + cols[-1] + 1 - side) // 2, 0, SIZE - side))
    crop = pixels[top:top + side, left:left + side]
    return np.asarray(Image.fromarray(crop).resize((SIZE, SIZE), RESAMPLE))


def augment(pixels, rng, reduce_detail, broad=False):
    angle = 15 if broad else 10
    shift = 0.06 if broad else 0.05
    jitter = 0.15 if broad else 0.10
    image = affine(
        Image.fromarray(pixels),
        angle=rng.uniform(-angle, angle),
        zoom=rng.uniform(0.9, 1.1),
        dx=rng.uniform(-shift, shift) * SIZE,
        dy=rng.uniform(-shift, shift) * SIZE,
    )
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(1 - jitter, 1 + jitter))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(1 - jitter, 1 + jitter))
    if reduce_detail:
        image = reduce_resolution(image)
    return np.asarray(image)


def augmentation_figure(pixels, output):
    original = Image.fromarray(pixels)
    panels = [
        ("Original", original),
        ("Rotation", affine(original, angle=10)),
        ("Horizontal flip", original.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        ("Zoom", affine(original, zoom=1.1)),
        ("Translation", affine(original, dx=6, dy=-6)),
        ("Brightness", ImageEnhance.Brightness(original).enhance(1.1)),
        ("Contrast", ImageEnhance.Contrast(original).enhance(1.1)),
        ("128 > 96 > 128 (B)", reduce_resolution(original)),
    ]
    image_grid(panels, output)


def image_grid(panels, output):
    if not panels:
        return
    cell_width, cell_height = 210, 177
    canvas = Image.new("RGB", (4 * cell_width, math.ceil(len(panels) / 4) * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(panels):
        x = (index % 4) * cell_width
        y = (index // 4) * cell_height
        canvas.paste(image, (x + (cell_width - SIZE) // 2, y + 8))
        draw.multiline_text((x + cell_width // 2, y + 139), label, fill="black", anchor="ma", align="center")
    canvas.save(output)


def build_model():
    layers = []
    in_channels = 3
    for out_channels in (32, 64, 128, 256):
        for _ in range(3):
            layers.extend((
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ))
            in_channels = out_channels
        layers.append(nn.MaxPool2d(2))
    layers.extend((
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(8 * 8 * 256, 256, bias=False),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(256, len(CLASSES)),
    ))
    return nn.Sequential(*layers)


def batches(images, entries, device, mean, std, epoch=None, resolution_aug=False, broad=False,
            framing_aug=False):
    indices = np.arange(len(entries))
    if epoch is not None:
        np.random.default_rng(SEED + epoch).shuffle(indices)
    rng = random.Random(SEED + epoch) if epoch is not None else None
    resolution_rng = random.Random(SEED + 10_000 + (epoch or 0))
    framing_rng = random.Random(SEED + 20_000 + (epoch or 0))

    for offset in range(0, len(indices), BATCH_SIZE):
        selected = indices[offset:offset + BATCH_SIZE]
        pixels = images[selected]
        if rng is not None:
            for position in range(len(pixels)):
                reduce_detail = resolution_aug and resolution_rng.random() < 0.25
                if framing_aug and framing_rng.random() < 0.5:
                    pixels[position] = reframe(pixels[position], framing_rng)
                pixels[position] = augment(pixels[position], rng, reduce_detail, broad)
        inputs = torch.from_numpy(pixels).to(device=device, dtype=torch.float32)
        inputs.div_(255).sub_(mean).div_(std)
        labels = torch.as_tensor([entries[index][1] for index in selected], device=device)
        yield inputs.permute(0, 3, 1, 2), labels


def run_epoch(model, stream, optimizer=None, save_predictions=False):
    model.train(optimizer is not None)
    device = next(model.parameters()).device
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    count = 0
    outputs = []
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, labels in stream:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            # CrossEntropyLoss computes log-softmax internally.
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.detach() * labels.numel()
            correct += (logits.detach().argmax(1) == labels).sum()
            count += labels.numel()
            if save_predictions:
                outputs.append(logits.softmax(1).cpu().numpy())
    return float(total_loss.item() / count), float(correct.item() / count), outputs


def train_variant(name, output, training, validation, train_pixels, val_pixels, device, mean, std,
                  *, resolution_aug=None, broad=False, framing_aug=False):
    if resolution_aug is None:
        resolution_aug = name == "B"
    output.mkdir(exist_ok=True)
    checkpoint = output / "best.pt"
    last_path = output / "last.pt"
    torch.manual_seed(SEED)
    model = build_model()
    model = model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    best_accuracy, best_loss = -1.0, float("inf")
    stalled, lr_stalled = 0, 0
    if last_path.exists():
        last = torch.load(last_path, map_location=device)
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        history, best_accuracy, best_loss = last["history"], last["best_accuracy"], last["best_loss"]
        stalled, lr_stalled = last["stalled"], last["lr_stalled"]

    for epoch in range(len(history) + 1, MAX_EPOCHS + 1):
        if stalled >= 5:
            break
        torch.manual_seed(SEED + epoch)
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy, _ = run_epoch(
            model, batches(train_pixels, training, device, mean, std, epoch, resolution_aug, broad,
                           framing_aug), optimizer
        )
        val_loss, val_accuracy, _ = run_epoch(model, batches(val_pixels, validation, device, mean, std))
        history.append([epoch, lr, train_loss, train_accuracy, val_loss, val_accuracy])
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            save_checkpoint(checkpoint, {"epoch": epoch, "model": model.state_dict()})
        if val_loss < best_loss:
            best_loss, stalled, lr_stalled = val_loss, 0, 0
        else:
            stalled += 1
            lr_stalled += 1
            if lr_stalled == 3:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.1
                lr_stalled = 0
        save_checkpoint(last_path, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
            "best_accuracy": best_accuracy, "best_loss": best_loss, "stalled": stalled,
            "lr_stalled": lr_stalled,
        })
        write_csv(output / "history.csv", (
            "epoch", "learning_rate", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
        ), history)
        print(f"{name} {epoch:2d}/{MAX_EPOCHS} | train {train_loss:.4f} / {train_accuracy:.4f} "
              f"| val {val_loss:.4f} / {val_accuracy:.4f} | lr {lr:g}", flush=True)

    best = torch.load(checkpoint, map_location=device)
    model.load_state_dict(best["model"])
    loss, _, outputs = run_epoch(
        model, batches(val_pixels, validation, device, mean, std), save_predictions=True
    )
    probabilities = np.concatenate(outputs)
    summary = classification_metrics(validation, probabilities)
    summary.update(epoch=best["epoch"], loss=loss, epochs_run=len(history))
    write_json(output / "validation.json", summary)
    save_predictions(output / "validation_predictions.csv", validation, probabilities)
    return summary, probabilities


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def classification_metrics(entries, probabilities):
    truth = np.array([label for _, label in entries])
    predicted = probabilities.argmax(1)
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    per_class = {}
    for label, name in enumerate(CLASSES):
        tp = int(matrix[label, label])
        support = int(matrix[label].sum())
        predicted_count = int(matrix[:, label].sum())
        per_class[name] = {
            "precision": tp / predicted_count if predicted_count else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + predicted_count) if support + predicted_count else 0.0,
            "support": support,
        }
    macro = {metric: sum(row[metric] for row in per_class.values()) / len(CLASSES)
             for metric in ("precision", "recall", "f1")}
    return {
        "accuracy": float((truth == predicted).mean()),
        "per_class": per_class,
        "macro": macro,
        "confusion_counts": matrix.tolist(),
        "confusion_row_percent": (100 * matrix / matrix.sum(1, keepdims=True)).tolist(),
    }


def save_predictions(path, entries, probabilities):
    write_csv(path, ("file", "true", "predicted", *CLASSES), (
        (f"{image.parent.parent.name}/{image.parent.name}/{image.name}", CLASSES[label],
         CLASSES[probs.argmax()], *map(float, probs))
        for (image, label), probs in zip(entries, probabilities)
    ))


def compare_validation(output, entries, scores_a, scores_b):
    rows = []
    panels = []
    for winner, first, second in (("A", scores_a, scores_b), ("B", scores_b, scores_a)):
        indices = [index for index, (_, label) in enumerate(entries)
                   if first[index].argmax() == label and second[index].argmax() != label]
        for index in indices:
            path, label = entries[index]
            rows.append((path.name, CLASSES[label], CLASSES[scores_a[index].argmax()],
                         CLASSES[scores_b[index].argmax()], winner))
        for index, pixels in zip(indices[:4], load_images([entries[index] for index in indices[:4]])):
            label = entries[index][1]
            panels.append((
                f"{winner} correct | True: {CLASSES[label]}\n"
                f"A: {CLASSES[scores_a[index].argmax()]}  B: {CLASSES[scores_b[index].argmax()]}",
                Image.fromarray(pixels),
            ))
    write_csv(output / "validation_disagreements.csv", ("file", "true", "A", "B", "correct_variant"), rows)
    image_grid(panels, output / "validation_disagreements.png")
    return dict(Counter(row[-1] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "archive")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device_name = args.device or ("mps" if torch.backends.mps.is_available() else
                                  "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    print(f"Device: {device} | PyTorch: {torch.__version__}", flush=True)

    training, validation = split_training(args.archive)
    train_pixels, val_pixels = load_images(training), load_images(validation)
    mean_values = train_pixels.mean(axis=(0, 1, 2)) / 255
    std_values = train_pixels.std(axis=(0, 1, 2)) / 255
    mean = torch.tensor(mean_values, dtype=torch.float32, device=device)
    std = torch.tensor(std_values, dtype=torch.float32, device=device)
    write_csv(args.output / "split.csv", ("split", "file", "class"), (
        (name, path.relative_to(args.archive).as_posix(), CLASSES[label])
        for name, entries in (("train", training), ("validation", validation))
        for path, label in entries
    ))
    write_json(args.output / "configuration.json", {
        "seed": SEED, "classes": CLASSES, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
        "device": device_name, "torch": str(torch.__version__), "train_size": len(training),
        "validation_size": len(validation), "mean": mean_values.tolist(), "std": std_values.tolist(),
        "resolution_augmentation": {"probability": 0.25, "intermediate_size": 96},
    })
    print(f"Train: {len(training)} | validation: {len(validation)}", flush=True)
    augmentation_figure(train_pixels[0], args.output / "augmentation_examples.png")

    variant_args = (training, validation, train_pixels, val_pixels, device, mean, std)
    summary_a, scores_a = train_variant("A", args.output / "A", *variant_args)
    summary_b, scores_b = train_variant("B", args.output / "B", *variant_args)
    winner = "B" if summary_b["accuracy"] > summary_a["accuracy"] else "A"
    disagreements = compare_validation(args.output, validation, scores_a, scores_b)
    write_json(args.output / "comparison.json", {
        "A": summary_a, "B": summary_b, "selected": winner, "only_correct": disagreements,
    })
    print(f"Selected {winner} by validation accuracy", flush=True)


if __name__ == "__main__":
    main()
