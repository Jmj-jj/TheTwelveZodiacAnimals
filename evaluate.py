"""评估训练好的模型在测试集/验证集上的表现，支持水平翻转 TTA。

用法示例：
    python evaluate.py resnet18 --weights runs/supplement-retrain/resnet18/best.pdparams --split 测试集
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import paddle

from config import SEED
from models import build_resnet18, build_vgg16
from train_local import image_entries, image_tensor, validation_groups, validation_metrics

ROOT = Path(__file__).resolve().parent


def predict_scores(model, entries, batch_size, flip=False):
    model.eval()
    chunks = []
    with paddle.no_grad():
        for offset in range(0, len(entries), batch_size):
            rows = entries[offset:offset + batch_size]
            inputs = np.stack([image_tensor(path) for path, _ in rows])
            scores = model(paddle.to_tensor(inputs))
            if flip:
                flipped = np.ascontiguousarray(inputs[..., ::-1])
                scores = (scores + model(paddle.to_tensor(flipped))) / 2
            chunks.append(scores.numpy())
    return np.concatenate(chunks)


def evaluate(args):
    paddle.set_device("cpu")
    paddle.seed(SEED)
    model = {"vgg16": build_vgg16, "resnet18": build_resnet18}[args.model]()
    model.set_state_dict(paddle.load(str(args.weights)))

    split = args.dataset / args.split
    classes = sorted(p.name for p in split.iterdir() if p.is_dir())
    entries = image_entries(split, classes)
    labels = np.array([label for _, label in entries], dtype=np.int64)
    scores = predict_scores(model, entries, args.batch_size, flip=args.flip)
    if args.weights2 is not None:
        model2 = {"vgg16": build_vgg16, "resnet18": build_resnet18}[args.model2]()
        model2.set_state_dict(paddle.load(str(args.weights2)))
        w = args.ensemble_weight
        scores = w * scores + (1 - w) * predict_scores(model2, entries, args.batch_size, flip=args.flip)
    predicted = scores.argmax(axis=1)

    metrics = validation_metrics(labels, predicted)
    groups = validation_groups(split, classes)
    metrics.update({key: (predicted[mask] == labels[mask]).mean() for key, mask in groups.items()})

    row = dict(model=args.model, weights=str(args.weights), split=args.split,
               mode="hflip" if args.flip else "original",
               samples=len(entries), correct=int((predicted == labels).sum()),
               accuracy=round(metrics["accuracy"], 4),
               precision_macro=round(metrics["precision_macro"], 4),
               recall_macro=round(metrics["recall_macro"], 4),
               f1_macro=round(metrics["f1_macro"], 4))
    for key in ("photo_accuracy", "cartoon_accuracy", "other_accuracy"):
        if key in groups:
            row[key] = round((predicted[groups[key]] == labels[groups[key]]).mean(), 4)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["vgg16", "resnet18"])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--weights2", type=Path)
    parser.add_argument("--model2", choices=["vgg16", "resnet18"])
    parser.add_argument("--ensemble-weight", type=float, default=0.5)
    parser.add_argument("--dataset", type=Path, default=ROOT / "十二生肖数据集")
    parser.add_argument("--split", default="测试集")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    row = evaluate(args)
    fields = ["model", "weights", "split", "mode", "samples", "correct", "accuracy",
              "precision_macro", "recall_macro", "f1_macro",
              "photo_accuracy", "cartoon_accuracy", "other_accuracy"]
    if args.output:
        write_header = not args.output.is_file()
        with args.output.open("a", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in fields})
    for key in fields:
        if key in row:
            print(f"{key}: {row[key]}")
