"""生成候选卡通图的人工复核预览页。

展示每类「模型预测正确」且置信度最高的缺口数张候选图，供人工快速剔除
非卡通/非目标生肖的图。输出自包含 HTML，浏览器打开后可直接看图。
用法：
    python preview_cartoon.py --qc runs/cartoon-crawl/qc.csv --crawl runs/cartoon-crawl
"""
import argparse
import csv
import html
from collections import defaultdict
from pathlib import Path

GAP = {"dog": 30, "tiger": 30, "dragon": 29, "rabbit": 28, "horse": 25,
       "rooster": 23, "monkey": 20, "ox": 17, "snake": 16, "goat": 15,
       "pig": 9, "ratt": 9}

ORDER = ["dog", "dragon", "goat", "horse", "monkey", "ox", "pig",
         "rabbit", "ratt", "rooster", "snake", "tiger"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qc", type=Path, default=Path("runs/cartoon-crawl/qc.csv"))
    parser.add_argument("--crawl", type=Path, default=Path("runs/cartoon-crawl"))
    parser.add_argument("--output", type=Path, default=Path("runs/cartoon-crawl/preview.html"))
    args = parser.parse_args()

    with args.qc.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))

    # 每类取「预测正确」中置信度最高的缺口数张
    by_class = defaultdict(list)
    for row in rows:
        if row["correct"] == "True":
            by_class[row["target"]].append(row)
    for rows_list in by_class.values():
        rows_list.sort(key=lambda r: -float(r["conf"]))

    sections = []
    total = 0
    for cls in ORDER:
        picked = by_class.get(cls, [])[:GAP[cls]]
        total += len(picked)
        items = []
        for row in picked:
            rel = Path(row["file"]).name
            src = f"{cls}/{rel}"
            items.append(
                f'<div class="item"><img src="{src}" loading="lazy">'
                f'<div class="cap">{rel}<br>conf {row["conf"]}</div></div>'
            )
        sections.append(
            f'<section><h2>{cls}（需补 {GAP[cls]}，已选 {len(picked)}）</h2>'
            f'<div class="grid">{"".join(items)}</div></section>'
        )

    page = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>卡通候选图复核（共 {total} 张）</title>
<style>
  body {{ font-family: -apple-system, "Microsoft YaHei", sans-serif; margin: 16px; background:#f5f5f5; }}
  h1 {{ font-size: 18px; }}
  h2 {{ font-size: 15px; margin: 20px 0 8px; border-left: 4px solid #e67e22; padding-left: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px; }}
  .item {{ background:#fff; border:1px solid #ddd; border-radius:6px; padding:6px; }}
  .item img {{ width:100%; height:120px; object-fit:cover; border-radius:4px; }}
  .cap {{ font-size:11px; color:#666; margin-top:4px; word-break:break-all; }}
</style></head>
<body>
<h1>卡通候选图人工复核（共 {total} 张）</h1>
<p>请浏览每类候选图，剔除「非卡通」或「非目标生肖」的图；确认后告知需要排除的文件名。</p>
{''.join(sections)}
</body></html>"""

    args.output.write_text(page, encoding="utf-8")
    print(f"已生成 {args.output}，共 {total} 张候选图")


if __name__ == "__main__":
    main()
