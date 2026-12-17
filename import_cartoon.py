"""将人工确认合格的卡通候选图入库到训练集，并更新数据集清单。

从 qc.csv 中取「模型预测正确」且未在剔除清单中的图，每类按置信度降序
取缺口数张，resize 224x224 后复制到 训练集/{class}/，并追加清单记录。
用法：
    python import_cartoon.py --classes goat,horse,monkey,ox,pig,rabbit,ratt,rooster,snake,tiger --exclude exclude.txt
"""
import argparse
import csv
import hashlib
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "十二生肖数据集"
MANIFEST = DATASET / "数据集清单.csv"
TRAIN = DATASET / "训练集"

GAP = {"dog": 30, "tiger": 30, "dragon": 29, "rabbit": 28, "horse": 25,
       "rooster": 23, "monkey": 20, "ox": 17, "snake": 16, "goat": 15,
       "pig": 9, "ratt": 9}

FIELDS = ["dest_path", "split", "class", "category", "category_key", "source",
          "source_rel", "orig_filename", "md5", "w", "h", "src_w", "src_h"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qc", type=Path, default=Path("runs/cartoon-crawl/qc.csv"))
    parser.add_argument("--classes", type=str,
                        help="逗号分隔的类名，缺省入库全部有缺口的类")
    parser.add_argument("--exclude", type=Path, help="剔除清单文件（每行一个文件名）")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    classes = args.classes.split(",") if args.classes else list(GAP)
    exclude = set()
    if args.exclude:
        exclude = {line.strip() for line in args.exclude.read_text(encoding="utf-8").splitlines()
                   if line.strip()}

    with MANIFEST.open(encoding="utf-8-sig") as stream:
        existing = list(csv.DictReader(stream))
    max_n = 0
    for row in existing:
        if row.get("source") == "Supplement_web":
            match = re.search(r"_web_(\d+)\.jpg", row.get("dest_path", ""))
            if match:
                max_n = max(max_n, int(match.group(1)))

    with args.qc.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))

    picked = {}
    for cls in classes:
        candidates = [r for r in rows
                      if r["target"] == cls and r["correct"] == "True"
                      and Path(r["file"]).name not in exclude]
        candidates.sort(key=lambda r: -float(r["conf"]))
        picked[cls] = candidates[:GAP[cls]]

    counter = max_n
    new_rows = []
    for cls in classes:
        for row in picked[cls]:
            src = Path(row["file"])
            counter += 1
            dest_name = f"{cls}_supplement-01_web_{counter}.jpg"
            dest = TRAIN / cls / dest_name
            with Image.open(src) as image:
                src_w, src_h = image.size
                resized = image.convert("RGB").resize((224, 224), Image.BILINEAR)
            if args.dry_run:
                new_rows.append({"class": cls, "file": src.name, "dest": dest_name})
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            resized.save(dest, quality=95)
            new_rows.append({
                "dest_path": str(dest).replace("\\", "/"),
                "split": "训练集", "class": cls, "category": "卡通",
                "category_key": "C", "source": "Supplement_web",
                "source_rel": "web", "orig_filename": src.name,
                "md5": hashlib.md5(dest.read_bytes()).hexdigest(),
                "w": "224", "h": "224", "src_w": str(src_w), "src_h": str(src_h),
            })

    if args.dry_run:
        print(f"dry-run: 将入库 {len(new_rows)} 张")
        for cls in classes:
            print(f"  {cls}: {len(picked[cls])} 张")
    else:
        with MANIFEST.open("a", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writerows(new_rows)
        print(f"已入库 {len(new_rows)} 张，清单已追加")


if __name__ == "__main__":
    main()
