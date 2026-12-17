"""随机抽一张图，输出模型预测的生肖与置信度。

用法示例：
    python predict_demo.py                          # 从测试集随机抽一张
    python predict_demo.py --seed 7                 # 固定随机结果，便于演示
    python predict_demo.py --image D:\\photo.jpg     # 指定自己的图片
    python predict_demo.py --model vgg16 --flip     # 换模型并开启水平翻转 TTA
"""
import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paddle
from PIL import Image

from models import build_resnet18, build_vgg16
from train_local import image_tensor

ROOT = Path(__file__).resolve().parent

CN_NAMES = {
    "dog": "狗", "dragon": "龙", "goat": "羊", "horse": "马", "monkey": "猴",
    "ox": "牛", "pig": "猪", "rabbit": "兔", "ratt": "鼠", "rooster": "鸡",
    "snake": "蛇", "tiger": "虎",
}

DEFAULT_WEIGHTS = {
    "resnet18": ROOT / "runs" / "hp-tune-adamw-3e-5-bs32" / "best.pdparams",
    "vgg16": ROOT / "runs" / "vgg-tune-adamw-1e-5-bs32" / "best.pdparams",
}

BUILDERS = {"resnet18": build_resnet18, "vgg16": build_vgg16}

matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False


def softmax(scores):
    scores = scores - scores.max()
    exp = np.exp(scores)
    return exp / exp.sum()


def predict(model, image_path, flip):
    batch = image_tensor(image_path)[None, ...]
    scores = model(paddle.to_tensor(batch)).numpy()
    if flip:
        flipped = np.ascontiguousarray(batch[..., ::-1])
        scores = (scores + model(paddle.to_tensor(flipped)).numpy()) / 2
    return softmax(scores[0])


def pick_image(seed):
    test_dir = ROOT / "十二生肖数据集" / "测试集"
    files = sorted(path for path in test_dir.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"测试集为空：{test_dir}")
    rng = random.Random(seed)
    return rng.choice(files), True


def main(args):
    paddle.set_device("cpu")
    paddle.seed(0)

    if args.image is not None:
        image_path = Path(args.image)
        if not image_path.is_file():
            raise SystemExit(f"图片不存在：{image_path}")
        from_dataset = False
    else:
        image_path, from_dataset = pick_image(args.seed)

    weights = args.weights or DEFAULT_WEIGHTS[args.model]
    if not Path(weights).is_file():
        raise SystemExit(f"权重不存在：{weights}")

    model = BUILDERS[args.model]()
    model.set_state_dict(paddle.load(str(weights)))
    model.eval()

    classes = sorted(CN_NAMES)
    probs = predict(model, image_path, args.flip)
    order = np.argsort(probs)[::-1]

    predicted = classes[order[0]]
    print(f"图片：{image_path}")
    if from_dataset:
        truth = image_path.parent.name
        print(f"真实类别：{CN_NAMES.get(truth, truth)}（{truth}）")
    print(f"模型：{args.model}（{'水平翻转 TTA' if args.flip else '单次推理'}）")
    print(f"预测结果：{CN_NAMES[predicted]}（{predicted}），置信度 {probs[order[0]]:.2%}")
    print("Top-3：")
    for index in order[:3]:
        print(f"  {CN_NAMES[classes[index]]}({classes[index]})  {probs[index]:.2%}")

    output_dir = ROOT / "runs" / "demo"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"prediction_{image_path.stem}.png"

    figure, axis = plt.subplots(figsize=(6, 6.6))
    axis.imshow(Image.open(image_path).convert("RGB"))
    axis.axis("off")
    correct = (not from_dataset) or (image_path.parent.name == predicted)
    axis.set_title(
        f"预测：{CN_NAMES[predicted]}  置信度 {probs[order[0]]:.1%}\n"
        f"第二候选：{CN_NAMES[classes[order[1]]]} {probs[order[1]]:.1%}",
        fontsize=15,
        color="#00693E" if correct else "#B00020",
    )
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(f"结果图已保存：{output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["resnet18", "vgg16"], default="resnet18")
    parser.add_argument("--weights", type=Path, help="自定义权重路径")
    parser.add_argument("--image", type=Path, help="指定图片；缺省从测试集随机抽取")
    parser.add_argument("--seed", type=int, default=None, help="随机种子，便于复现")
    parser.add_argument("--flip", action="store_true", help="开启水平翻转 TTA")
    main(parser.parse_args())
