"""统计数据集各划分/类别的图像风格特征，用于检查训练集与测试集是否同分布。

每个指标都在 128x128 缩略图上计算，输出：
- 按 split x category 的风格均值
- 训练集与测试集的标准化偏离（单位：合并标准差）
- 各组内近重复对数（衡量风格多样性）
用法：
    python analyze_style.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "十二生肖数据集"
MANIFEST = DATA / "数据集清单.csv"
SPLITS = ["训练集", "验证集", "测试集"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

METRICS = ["bg_uniform", "ink_ratio", "flat_ratio", "edge_density",
           "sat_mean", "sat_std", "color_unique", "wm_score"]

NAMES = {
    "bg_uniform": "边框纯色度",
    "ink_ratio": "近白像素比",
    "flat_ratio": "平坦块比例",
    "edge_density": "边缘密度",
    "sat_mean": "饱和度均值",
    "sat_std": "饱和度波动",
    "color_unique": "颜色数比",
    "wm_score": "底部右角文字倾向",
}


def load_lookup():
    """构建 (split, filename) -> category 的映射。"""
    lookup = {}
    with MANIFEST.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = Path(row["dest_path"]).name
            lookup[(row["split"], name)] = row.get("category", "?")
    return lookup


def style_feature(path):
    """在 128x128 缩略图上提取风格特征。"""
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((128, 128), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    gray = arr.mean(axis=2)

    # 边框环带的颜色一致性：外圈 10 像素与其中位色的偏差
    ring = np.zeros((128, 128), dtype=bool)
    ring[:10, :] = ring[-10:, :] = True
    ring[:, :10] = ring[:, -10:] = True
    ring_pixels = arr[ring]
    ring_median = np.median(ring_pixels, axis=0)
    deviation = np.abs(ring_pixels - ring_median).max(axis=1)
    bg_uniform = float((deviation < 14).mean())

    # 近白像素比：白底剪贴画的典型特征
    ink_ratio = float((arr.min(axis=2) > 235).mean())

    # 平坦块比例：矢量插画有大面积纯色块
    blocks = gray.reshape(32, 4, 32, 4).std(axis=(1, 3))
    flat_ratio = float((blocks < 4).mean())

    # 边缘密度
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    edge_density = float((gx + gy) / 2 / 255)

    # 饱和度
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    sat = hsv[:, :, 1]
    sat_mean = float(sat.mean())
    sat_std = float(sat.std())

    # 量化后的颜色丰富度
    quant = (arr.astype(np.int16) >> 5).astype(np.int32)
    codes = quant[:, :, 0] * 64 + quant[:, :, 1] * 8 + quant[:, :, 2]
    color_unique = float(len(np.unique(codes)) / 512)

    # 底部右侧条带的边缘集中度：水印/logo 常见位置
    corner = gray[112:128, 80:128]
    corner_edge = (np.abs(np.diff(corner, axis=1)).mean() + np.abs(np.diff(corner, axis=0)).mean()) / 2 / 255
    wm_score = float(corner_edge / (edge_density + 1e-6))

    return {
        "bg_uniform": bg_uniform, "ink_ratio": ink_ratio, "flat_ratio": flat_ratio,
        "edge_density": edge_density, "sat_mean": sat_mean, "sat_std": sat_std,
        "color_unique": color_unique, "wm_score": wm_score,
    }


def signature(path):
    """用于近重复检测的 16x16 归一化灰度签名。"""
    with Image.open(path) as image:
        small = np.asarray(image.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32)
    flat = small.ravel()
    return (flat - flat.mean()) / (flat.std() + 1e-6)


def count_near_dup(sigs, threshold=0.12):
    """统计互相接近的图片对数。"""
    if len(sigs) < 2:
        return 0
    mat = np.stack(sigs)
    dist = np.abs(mat[:, None, :] - mat[None, :, :]).mean(axis=2)
    upper = dist[np.triu_indices(len(sigs), k=1)]
    return int((upper < threshold).sum()), float(upper.mean())


def main():
    lookup = load_lookup()
    records = []
    for split in SPLITS:
        for cls_dir in sorted(p for p in (DATA / split).iterdir() if p.is_dir()):
            for path in sorted(cls_dir.iterdir()):
                if path.suffix.lower() not in EXTS:
                    continue
                try:
                    feats = style_feature(path)
                    sig = signature(path)
                except Exception as exc:
                    print(f"skip {path.name}: {exc}")
                    continue
                category = lookup.get((split, path.name), "?")
                records.append({"split": split, "class": cls_dir.name,
                                "category": category, "file": path.name,
                                **feats, "_sig": sig})
    print(f"共分析 {len(records)} 张\n")

    groups = defaultdict(list)
    for rec in records:
        groups[(rec["split"], rec["category"])].append(rec)

    cats = sorted({r["category"] for r in records},
                  key=lambda c: ["实物图", "卡通", "其他", "?"].index(c) if c in ["实物图", "卡通", "其他", "?"] else 9)

    header = f"{'类别':<8}{'划分':<8}{'数量':>6}" + "".join(f"{NAMES[m]:>12}" for m in METRICS) + f"{'近重复对':>10}"
    print(header)
    print("-" * len(header.encode("gbk", errors="ignore")))
    for cat in cats:
        for split in SPLITS:
            rows = groups.get((split, cat), [])
            if not rows:
                continue
            cells = "".join(f"{np.mean([r[m] for r in rows]):>12.3f}" for m in METRICS)
            dup, _ = count_near_dup([r["_sig"] for r in rows])
            print(f"{cat:<8}{split:<8}{len(rows):>6}{cells}{dup:>10}")

    print("\n训练集 vs 测试集 标准化偏离（|均值差| / 合并标准差，>1.0 记为可疑）：")
    print(f"{'类别':<8}" + "".join(f"{NAMES[m]:>12}" for m in METRICS))
    for cat in cats:
        train = groups.get(("训练集", cat), [])
        test = groups.get(("测试集", cat), [])
        if not train or not test:
            continue
        cells = ""
        for m in METRICS:
            a = np.array([r[m] for r in train])
            b = np.array([r[m] for r in test])
            pooled = np.sqrt((a.var() + b.var()) / 2) + 1e-6
            shift = abs(a.mean() - b.mean()) / pooled
            mark = "!" if shift > 1.0 else " "
            cells += f"{shift:>11.2f}{mark}"
        print(f"{cat:<8}{cells}")

    out = ROOT / "runs" / "style-audit.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "class", "category", "file"] + METRICS)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in ["split", "class", "category", "file"] + METRICS})
    print(f"\n明细已写入 {out}")


if __name__ == "__main__":
    main()
