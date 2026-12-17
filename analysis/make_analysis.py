"""生成交付用的分析素材：混淆矩阵、调参曲线、错误样本清单。

用法：
    python analysis/make_analysis.py
输出：
    analysis/confusion_*.csv / .png
    analysis/errors_*.csv / error_grid_*.png
    analysis/tuning_metrics.csv
    analysis/curves_*.png
    analysis/summary.csv
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paddle
from PIL import Image

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate import predict_scores  # noqa: E402
from models import build_resnet18, build_vgg16  # noqa: E402
from train_local import image_entries, validation_metrics  # noqa: E402

OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)
TEST_DIR = ROOT / "十二生肖数据集" / "测试集"

BUILDERS = {"resnet18": build_resnet18, "vgg16": build_vgg16}
BEST = {
    "resnet18": ROOT / "runs" / "hp-tune-adamw-3e-5-bs32" / "best.pdparams",
    "vgg16": ROOT / "runs" / "vgg-tune-adamw-1e-5-bs32" / "best.pdparams",
}

TUNING_RUNS = {
    "resnet18": [
        "hp-tune-adamw-3e-5-bs32", "hp-tune-momentum-3e-3-bs16", "hp-tune-adam-1e-5-bs16",
        "hp-tune-adamw-1e-5-bs16", "hp-tune-momentum-1e-3-bs16", "hp-tune-adam-3e-5-bs16",
        "hp-tune-sgd-3e-3-bs16", "hp-tune-sgd-1e-3-bs16", "hp-tune-adamw-1e-4-bs16",
        "hp-tune-sgd-1e-2-bs16", "hp-tune-adam-1e-4-bs16", "hp-tune-momentum-1e-2-bs16",
    ],
    "vgg16": [
        "vgg-tune-adamw-1e-5-bs16", "vgg-tune-adamw-1e-5-bs32", "vgg-tune-adamw-3e-5-bs16",
        "vgg-tune-adamw-3e-5-bs32", "vgg-tune-adam-1e-5-bs16", "vgg-tune-adam-3e-5-bs16",
        "vgg-tune-adam-1e-4-bs16", "vgg-tune-momentum-1e-3-bs16", "vgg-tune-momentum-3e-3-bs16",
        "vgg-tune-sgd-1e-3-bs16",
    ],
}
BEST_RUN = {"resnet18": "hp-tune-adamw-3e-5-bs32", "vgg16": "vgg-tune-adamw-1e-5-bs32"}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def softmax_row(scores):
    scores = scores - scores.max()
    exp = np.exp(scores)
    return exp / exp.sum()


def predict(model_name):
    classes = sorted(path.name for path in TEST_DIR.iterdir() if path.is_dir())
    entries = image_entries(TEST_DIR, classes)
    labels = np.array([label for _, label in entries], dtype=np.int64)

    model = BUILDERS[model_name]()
    model.set_state_dict(paddle.load(str(BEST[model_name])))
    scores = predict_scores(model, entries, 16, flip=True)
    predicted = scores.argmax(axis=1)
    return classes, entries, labels, predicted, scores


def save_confusion(model_name, classes, labels, predicted):
    size = len(classes)
    matrix = np.zeros((size, size), dtype=int)
    for truth, guess in zip(labels, predicted):
        matrix[truth, guess] += 1

    write_rows(OUT / f"confusion_{model_name}.csv",
               ["true\\pred"] + classes,
               [[classes[i]] + list(matrix[i]) for i in range(size)])

    figure, axis = plt.subplots(figsize=(8.4, 7))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(size), classes, rotation=45, ha="right")
    axis.set_yticks(range(size), classes)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(f"{model_name} confusion matrix (test set, n={len(labels)})")
    threshold = matrix.max() / 2
    for i in range(size):
        for j in range(size):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                      color="white" if matrix[i, j] > threshold else "#222222", fontsize=9)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(OUT / f"confusion_{model_name}.png", dpi=150)
    plt.close(figure)
    return matrix


def save_errors(model_name, classes, entries, labels, predicted, scores):
    probabilities = np.array([softmax_row(row) for row in scores])
    rows = []
    for index, (path, _) in enumerate(entries):
        if predicted[index] == labels[index]:
            continue
        rows.append({
            "path": path.relative_to(ROOT).as_posix(),
            "true": classes[labels[index]],
            "pred": classes[predicted[index]],
            "confidence": round(float(probabilities[index, predicted[index]]), 4),
        })
    rows.sort(key=lambda row: row["confidence"], reverse=True)
    write_rows(OUT / f"errors_{model_name}.csv",
               ["path", "true", "pred", "confidence"],
               [[row["path"], row["true"], row["pred"], row["confidence"]] for row in rows])

    top = rows[:12]
    figure, axes = plt.subplots(3, 4, figsize=(13, 10))
    for axis, row in zip(axes.ravel(), top):
        axis.imshow(Image.open(ROOT / row["path"]).convert("RGB"))
        axis.axis("off")
        axis.set_title(f"true {row['true']} -> pred {row['pred']}\nconf {row['confidence']:.1%}",
                       fontsize=9)
    for axis in axes.ravel()[len(top):]:
        axis.axis("off")
    figure.suptitle(f"{model_name}: top-{len(top)} confident errors (test set)")
    figure.tight_layout()
    figure.savefig(OUT / f"error_grid_{model_name}.png", dpi=130)
    plt.close(figure)
    return rows


def save_tuning():
    header = ["run", "model", "optimizer", "learning_rate", "batch_size", "epoch",
              "train_loss", "val_loss", "accuracy", "precision_macro", "recall_macro",
              "f1_macro", "photo_accuracy", "cartoon_accuracy", "other_accuracy", "seconds"]
    combined = []
    series = {}
    for model_name, runs in TUNING_RUNS.items():
        for run in runs:
            run_dir = ROOT / "runs" / run
            config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            epochs = read_rows(run_dir / "metrics.csv")
            series[run] = epochs
            for row in epochs:
                combined.append([
                    run, model_name, config["optimizer"], config["learning_rate"],
                    config["batch_size"], int(float(row["epoch"])),
                    row.get("train_loss", ""), row.get("val_loss", ""),
                    row["accuracy"], row["precision_macro"], row["recall_macro"],
                    row["f1_macro"], row.get("photo_accuracy", ""),
                    row.get("cartoon_accuracy", ""), row.get("other_accuracy", ""),
                    row.get("seconds", ""),
                ])
    write_rows(OUT / "tuning_metrics.csv", header, combined)

    for model_name, runs in TUNING_RUNS.items():
        figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
        for run in runs:
            rows = series[run]
            epochs = [int(float(row["epoch"])) for row in rows]
            accuracy = [float(row["accuracy"]) for row in rows]
            loss = [float(row["val_loss"]) for row in rows]
            is_best = run == BEST_RUN[model_name]
            left.plot(epochs, loss, color="#0F6CBD" if is_best else "#B8BCC2",
                      linewidth=2.2 if is_best else 1, marker="o" if is_best else None,
                      label=BEST_RUN[model_name] if is_best else None)
            right.plot(epochs, accuracy, color="#0F6CBD" if is_best else "#B8BCC2",
                       linewidth=2.2 if is_best else 1, marker="o" if is_best else None,
                       label=BEST_RUN[model_name] if is_best else None)
        left.set_title(f"{model_name}: validation loss")
        left.set_xlabel("epoch")
        left.set_ylabel("loss")
        right.set_title(f"{model_name}: validation accuracy")
        right.set_xlabel("epoch")
        right.set_ylabel("accuracy")
        for axis in (left, right):
            axis.grid(alpha=0.3)
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(OUT / f"curves_{model_name}.png", dpi=150)
        plt.close(figure)


def main():
    paddle.set_device("cpu")
    paddle.seed(0)
    summary = []
    for model_name in ("resnet18", "vgg16"):
        classes, entries, labels, predicted, scores = predict(model_name)
        metrics = validation_metrics(labels, predicted)
        matrix = save_confusion(model_name, classes, labels, predicted)
        errors = save_errors(model_name, classes, entries, labels, predicted, scores)
        summary.append([
            model_name, len(labels), int((predicted == labels).sum()),
            round(float(metrics["accuracy"]), 4), round(float(metrics["precision_macro"]), 4),
            round(float(metrics["recall_macro"]), 4), round(float(metrics["f1_macro"]), 4),
            int(matrix.trace()), len(errors),
        ])
        print(f"{model_name}: accuracy={metrics['accuracy']:.4f}, errors={len(errors)}")
    write_rows(OUT / "summary.csv",
               ["model", "samples", "correct", "accuracy", "precision", "recall", "f1",
                "confusion_diagonal", "errors"],
               summary)
    save_tuning()
    print("analysis done ->", OUT)


if __name__ == "__main__":
    main()
