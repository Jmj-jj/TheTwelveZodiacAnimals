# 十二生肖图像识别（The Twelve Zodiac Animals）

基于 PaddlePaddle 的 12 类生肖图像分类项目：**ResNet18（自主实现）** 与 **改进版 VGG16** 双模型对比，包含数据采集清洗、超参调优（22 组实验）、测试集评估与本地单图演示。

## 结果速览

测试集 360 张，评估方式为水平翻转 TTA：

| 模型 | 最优配置 | 测试准确率 | 精确率 | 召回率 | 实物图 / 卡通 / 其他 |
|---|---|---|---|---|---|
| ResNet18 | AdamW 3e-5，batch_size 32 | **87.50%** | 87.80% | 87.50% | 92.8% / 83.87% / 64.58% |
| VGG16 | AdamW 1e-5，batch_size 32 | **83.06%** | 83.57% | 83.06% | 90.4% / 66.13% / 66.67% |

同口径（1796 张训练图、无增强、3 epoch）下 ResNet18 领先 4.44 个百分点，差距主要来自卡通类。

## 数据集

`十二生肖数据集/`：12 个类别，按实物图 / 卡通 / 其他三种风格组织。

| 划分 | 数量 |
|---|---|
| 训练集 | 1796 |
| 验证集 | 180 |
| 测试集 | 360 |

类别：`dog` `dragon` `goat` `horse` `monkey` `ox` `pig` `rabbit` `ratt` `rooster` `snake` `tiger`。

## 目录结构

```
├── config.py                 # 图像尺寸、类别数、随机种子
├── models.py                 # ResNet18 与 VGG16 网络定义
├── train_local.py            # 训练入口（冻结骨干 + 末段微调，支持特征缓存）
├── evaluate.py               # 测试集/验证集评估，支持水平翻转 TTA
├── predict_demo.py           # 命令行单图预测演示
├── predict_demo.ipynb        # Notebook 版单图演示（显示图片 + 双模型预测）
├── aistudio_train.ipynb      # AIStudio 训练与时长汇总
├── aistudio_results.ipynb    # 22 组调参结果可视化
├── main.ipynb                # 模型结构与前向验证
├── analyze_style.py          # 风格分布分析
├── crawl_cartoon.py / qc_cartoon.py / preview_cartoon.py / import_cartoon.py
│                             # 卡通样本爬取、质检、预览与入库
├── 十二生肖_超参调优对比表.xlsx  # 22 组实验的准确率 / 精确率 / 召回率 / F1 / 时长
├── aistudio_logs/            # AIStudio 两次训练的 run.json 与 metrics.csv
├── 十二生肖数据集/            # 训练 / 验证 / 测试集
├── 十二生肖_AIStudio上传包.zip # AIStudio 一键上传包（Git LFS）
└── runs/                     # 实验产物（仅上传关键权重）
```

## 环境

- Python 3.10
- PaddlePaddle 2.6.2（CPU 即可运行）
- numpy、Pillow

```bash
pip install paddlepaddle==2.6.2 numpy pillow
```

## 快速开始

```bash
# 训练最优 ResNet18 配置（约 160s，CPU）
python train_local.py resnet18 --output runs/resnet18-best --epochs 3 \
  --optimizer adamw --learning-rate 3e-5 --batch-size 32 \
  --fine-tune-from runs/hp-tune-adamw-3e-5-bs32/best.pdparams \
  --style-weight 1.5 --feature-cache runs/_feature_cache

# 测试集评估（水平翻转 TTA）
python evaluate.py resnet18 --weights runs/hp-tune-adamw-3e-5-bs32/best.pdparams --split 测试集 --flip

# 单图演示：从测试集随机抽一张，或指定图片
python predict_demo.py --seed 7 --flip
python predict_demo.py --image D:\photo.jpg --model vgg16 --flip
```

`predict_demo.ipynb` 可直接 Run All：显示图片并同时输出 ResNet18 / VGG16 的预测生肖与置信度。

## 超参调优

共 22 组实验，完整指标见 `十二生肖_超参调优对比表.xlsx`：

- ResNet18：12 组，AdamW / Adam / momentum / SGD × 学习率 1e-5~1e-2，batch_size 16/32
- VGG16：10 组，同类优化器 × 学习率 1e-5~3e-3

主要结论：

1. AdamW 与 Adam 最稳定；SGD 可收敛但略低；momentum 对学习率最敏感，VGG16 在 lr=3e-3 时训练发散（15.83%）。
2. 最优学习率 ResNet18 为 3e-5、VGG16 为 1e-5；升至 1e-4 两者均下降，末段微调学习率过大会破坏预训练特征。
3. batch_size 16→32 对两个模型均为正向，ResNet18 提升 1.39 个百分点，卡通类提升约 4.9 个百分点。
4. 「其他」类准确率停留在 65% 左右，主要受标注口径限制，而非模型容量。

## 权重说明

仓库通过 Git LFS 提供以下权重：

- `runs/hp-tune-adamw-3e-5-bs32/best.pdparams`：ResNet18 最优，87.50%
- `runs/vgg-tune-adamw-1e-5-bs32/best.pdparams`：VGG16 最优，83.06%

拉取仓库后若权重是 LFS 指针文件，执行：

```bash
git lfs install
git lfs pull
```

## AIStudio

`十二生肖_AIStudio上传包.zip` 内含代码、数据集与续训起点 checkpoint，上传解压到 `/home/aistudio/work` 后可直接运行；训练记录见 `aistudio_logs/`。注意解压时若中文目录名乱码，用 `python -m zipfile -e <zip> <目标目录>` 重新解压。

## 说明

- 测试集仅 360 张，95% 置信区间约 ±3.6 个百分点，1~2 个百分点的名次差异不作为结论。
- 水平翻转 TTA 会让推理耗时翻倍，但稳定带来约 1.9 个百分点的提升（ResNet18 84.17% → 86.11%）。
