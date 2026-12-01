"""Render a report and figures from the recorded validation and test results."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "improvement"
LABELS = {"glioma_tumor": "신경교종", "meningioma_tumor": "수막종",
          "no_tumor": "종양 없음", "pituitary_tumor": "뇌하수체 종양"}
AUGMENTATION = {
    "A": "기본 증강",
    "B": "A + 해상도 증강",
    "C": "B + 넓은 증강 범위 + 전경 기반 줌",
}


def pct(value):
    return f"{100 * value:.2f}%"


def plot_curves(folder, best_epoch, output):
    with (folder / "history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    epochs = [int(record["epoch"]) for record in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for axis, metric in zip(axes, ("loss", "accuracy")):
        for split, color in (("train", "#246494"), ("val", "#bc581d")):
            axis.plot(epochs, [float(record[f"{split}_{metric}"]) for record in history],
                      marker="o", markersize=3, color=color,
                      label="Training" if split == "train" else "Validation")
        axis.axvline(best_epoch, color="0.4", linestyle=":", label="Best validation accuracy")
        axis.set(title=f"{folder.name} | {metric.capitalize()}", xlabel="Epoch", ylabel=metric.capitalize())
        axis.set_xticks(epochs[::2])
        axis.grid(alpha=0.2)
        axis.legend(loc="best", fontsize=8)
    figure.savefig(output, dpi=170)
    plt.close(figure)


def plot_confusion(test, classes, output):
    counts = np.asarray(test["confusion_counts"])
    percent = np.asarray(test["confusion_row_percent"])
    names = [name.replace("_tumor", "") for name in classes]
    figure, axis = plt.subplots(figsize=(5.6, 4.8), layout="constrained")
    axis.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(classes)):
        for j in range(len(classes)):
            axis.text(j, i, f"{counts[i, j]}\n{percent[i, j]:.1f}%", ha="center", va="center",
                      color="white" if percent[i, j] > 55 else "black", fontsize=9)
    axis.set_xticks(range(len(classes)), names)
    axis.set_yticks(range(len(classes)), names)
    axis.set(xlabel="Predicted", ylabel="True", title="Test confusion matrix (count, row %)")
    figure.savefig(output, dpi=170)
    plt.close(figure)


def main():
    comparison = json.loads((OUT / "comparison.json").read_text())
    classes = json.loads((OUT / "selection.json").read_text())["classes"]
    candidates = comparison["candidates"]
    selected = comparison["validation_winner"]
    validation_best = candidates[selected]["metrics"]
    epoch = validation_best["epoch"]
    lines = [
        "# MRI 14층 CNN 검증 결과", "",
        "세 후보 모두 증강은 학습 배치에만 적용하고, 검증·테스트 이미지는 128×128 리사이즈와 "
        "학습 세트 통계 기반 정규화만 거친다. "
        f"검증 정확도가 가장 높은 **{selected}**의 **{epoch}번째 epoch**를 선택했다.", "",
        "| 후보 | 학습 증강 | 선택/수행 epoch | 검증 정확도 | 검증 macro-F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for name, candidate in candidates.items():
        validation = candidate["metrics"]
        lines.append(f"| {name} | {AUGMENTATION[name]} | {validation['epoch']}/{validation['epochs_run']} | "
                     f"{pct(validation['accuracy'])} | {pct(validation['macro']['f1'])} |")
    baseline = "../results" if selected in ("A", "B") else "."
    folder = (OUT if selected not in ("A", "B") else ROOT / "results") / selected
    plot_curves(folder, epoch, OUT / f"{selected}_learning_curves.png")
    lines += [
        "",
        f"![{selected} 증강 예시]({selected}_augmentation.png)", "",
        f"![{selected} 학습 곡선]({selected}_learning_curves.png)", "",
        f"[선정 모델 학습 기록]({baseline}/{selected}/history.csv) · "
        f"[선정 모델 검증 지표]({baseline}/{selected}/validation.json)",
    ]

    test = comparison.get("final_test")
    if test:
        plot_confusion(test, classes, OUT / f"{selected}_confusion.png")
        correct = int(np.trace(np.asarray(test["confusion_counts"])))
        total = int(np.sum(test["confusion_counts"]))
        lines += [
            "", "## 테스트 결과", "",
            f"최종 테스트 모델은 검증 정확도로 선정한 **{selected}**다. "
            f"`Testing` 폴더 {total}장에 대한 예측은 {test['evaluated_at'].replace('T', ' ')[:16]}에 저장했고, "
            "아래 지표와 그림은 이 예측에서 계산했다. "
            f"테스트 정확도는 **{pct(test['accuracy'])}** ({correct}/{total}), "
            f"macro-F1은 **{pct(test['macro']['f1'])}**로, 검증 정확도 {pct(validation_best['accuracy'])}보다 "
            f"{100 * (validation_best['accuracy'] - test['accuracy']):.2f}%p 낮다.", "",
            "| 클래스 | 정밀도 | 재현율 | F1 | 이미지 수 |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, row in test["per_class"].items():
            lines.append(f"| {LABELS.get(name, name)} | {pct(row['precision'])} | {pct(row['recall'])} | "
                         f"{pct(row['f1'])} | {row['support']} |")
        macro = test["macro"]
        lines += [
            f"| **macro 평균** | {pct(macro['precision'])} | {pct(macro['recall'])} | {pct(macro['f1'])} | {total} |",
            "",
            f"![테스트 혼동 행렬]({selected}_confusion.png)", "",
            f"![테스트 오분류 예시]({selected}_misses.png)", "",
            f"[테스트 지표]({selected}/test_metrics.json) · [테스트 예측]({selected}/test_predictions.csv)",
        ]
    lines += ["", "[실험 설계](RESEARCH.md) · [전체 지표](comparison.json)", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
