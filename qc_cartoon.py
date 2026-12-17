"""用最优 ResNet18 模型对爬取的候选图做初筛预测。

对每张候选图输出预测生肖与置信度，供后续人工/抽样复核。
用法：
    python qc_cartoon.py --crawl runs/cartoon-crawl --weights runs/hp-tune-adamw-3e-5-bs32/best.pdparams
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import paddle

from config import SEED
from models import build_resnet18
from train_local import image_tensor

CLASSES = ["dog", "dragon", "goat", "horse", "monkey", "ox",
           "pig", "rabbit", "ratt", "rooster", "snake", "tiger"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crawl", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("runs/hp-tune-adamw-3e-5-bs32/best.pdparams"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    paddle.set_device("cpu")
    paddle.seed(SEED)
    model = build_resnet18()
    model.set_state_dict(paddle.load(str(args.weights)))
    model.eval()

    rows = []
    for cls_dir in sorted(p for p in args.crawl.iterdir() if p.is_dir()):
        for img in sorted(cls_dir.glob("*.jpg")):
            with paddle.no_grad():
                tensor = paddle.to_tensor(image_tensor(img)[None])
                scores = model(tensor)
                probs = paddle.nn.functional.softmax(scores, axis=1).numpy()[0]
                pred = int(probs.argmax())
            rows.append({"file": str(img), "target": cls_dir.name,
                         "pred": CLASSES[pred], "conf": round(float(probs[pred]), 3),
                         "correct": cls_dir.name == CLASSES[pred]})

    if args.output:
        with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["file", "target", "pred", "conf", "correct"])
            writer.writeheader()
            writer.writerows(rows)

    # 按类汇总
    from collections import defaultdict
    stat = defaultdict(lambda: [0, 0])
    for r in rows:
        stat[r["target"]][0] += 1
        stat[r["target"]][1] += r["correct"]
    print(f"{'class':10} total  correct  rate")
    for cls in CLASSES:
        if cls in stat:
            t, c = stat[cls]
            print(f"{cls:10} {t:5d} {c:7d} {c / t:.1%}")
    print(f"{'ALL':10} {len(rows):5d} {sum(r['correct'] for r in rows):7d} "
          f"{sum(r['correct'] for r in rows) / len(rows):.1%}")


if __name__ == "__main__":
    main()
