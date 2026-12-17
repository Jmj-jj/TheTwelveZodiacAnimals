"""爬取生肖卡通图片，用于补充训练集卡通类样本。

来源为必应国内版图片搜索（cn.bing.com），下载候选图供后续质检筛选。
用法：
    python crawl_cartoon.py --target runs/cartoon-crawl --multiplier 3
"""
import argparse
import csv
import hashlib
import io
import re
import time
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent

# 训练集类名 -> 中文搜索词（用更具体的双字词，避免单字返回无关结果）
ZODIAC = {
    "dog": "小狗", "dragon": "卡通龙", "goat": "山羊", "horse": "小马",
    "monkey": "猴子", "ox": "卡通牛", "pig": "小猪", "rabbit": "兔子",
    "ratt": "老鼠", "rooster": "公鸡", "snake": "卡通蛇", "tiger": "老虎",
}

# 各生肖卡通需补数量（补到 50 张/类）
GAP = {"dog": 30, "tiger": 30, "dragon": 29, "rabbit": 28, "horse": 25,
       "rooster": 23, "monkey": 20, "ox": 17, "snake": 16, "goat": 15,
       "pig": 9, "ratt": 9}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
}

MIN_EDGE = 200  # 过滤过小的低质量图

# URL 含以下子串的视为 logo/图标/无关内容，直接跳过
BLOCKED_SUBSTR = (
    "logo", "icon", "avatar", "favicon", "company", "cnblogs",
    "yun-campus", ".edu.cn", "megamai", "mengniu", "iqiyipic",
    "wallhaven", "logo800",
)


def search_urls(keyword, count):
    """从必应图片搜索解析图片原始 URL（murl），并过滤 logo/图标等无关结果。"""
    urls = []
    first = 0
    while len(urls) < count and first < 210:
        url = f"https://cn.bing.com/images/search?q={quote(keyword)}&first={first}"
        resp = requests.get(url, headers=HEADERS, timeout=25)
        resp.raise_for_status()
        found = re.findall(r'murl&quot;:&quot;(.*?)&quot;', resp.text)
        if not found:
            break
        for item in found:
            low = item.lower()
            if any(bad in low for bad in BLOCKED_SUBSTR):
                continue
            urls.append(item)
        first += 35
        time.sleep(0.8)
    return urls


def download(url, path):
    """下载并校验图片，返回 md5；失败或过小返回 None。"""
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    data = resp.content
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        if min(image.size) < MIN_EDGE:
            return None
    path.write_bytes(data)
    return hashlib.md5(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT / "runs" / "cartoon-crawl")
    parser.add_argument("--multiplier", type=int, default=3,
                        help="每张缺口的候选倍数（便于质检筛选）")
    parser.add_argument("--classes", type=str,
                        help="逗号分隔的类名子集，缺省爬全部")
    args = parser.parse_args()

    classes = args.classes.split(",") if args.classes else list(ZODIAC)
    args.target.mkdir(parents=True, exist_ok=True)

    seen = set()
    manifest = []
    for cls in classes:
        zh = ZODIAC[cls]
        need = GAP[cls] * args.multiplier
        class_dir = args.target / cls
        class_dir.mkdir(exist_ok=True)
        keywords = [f"{zh} 卡通", f"{zh} 卡通图片", f"{zh} 简笔画", f"{zh} 卡通画"]
        got = 0
        for kw in keywords:
            if got >= need:
                break
            try:
                urls = search_urls(kw, need - got)
            except Exception as exc:
                print(f"{cls} ({zh}) 搜索失败: {exc}", flush=True)
                continue
            for url in urls:
                if got >= need:
                    break
                try:
                    md5 = download(url, class_dir / f"{cls}_{got:03d}.jpg")
                except Exception:
                    continue
                if md5 is None or md5 in seen:
                    continue
                seen.add(md5)
                manifest.append({"class": cls, "md5": md5, "url": url, "keyword": kw})
                got += 1
                time.sleep(0.3)
        print(f"{cls} ({zh}): 下载 {got}/{need}", flush=True)

    out = args.target / "manifest.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["class", "md5", "url", "keyword"])
        writer.writeheader()
        writer.writerows(manifest)
    print(f"done, 共 {len(manifest)} 张，清单已写入 {out}")


if __name__ == "__main__":
    main()
