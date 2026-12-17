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
├── requirements.txt          # 运行依赖
├── analysis/                 # 混淆矩阵、调参曲线、错误样本清单（make_analysis.py 生成）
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
pip install -r requirements.txt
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

## 在 AIStudio 上运行

`十二生肖_AIStudio上传包.zip` 内含代码、数据集与续训起点 checkpoint，按下面步骤可在 AIStudio 复现训练。

**1. 创建项目**

在 [AIStudio](https://aistudio.baidu.com) 创建项目，框架选 **PaddlePaddle 2.6**（与本地一致），环境按需选择 CPU 或 GPU。

> 注意：`train_local.py` 中固定了 `paddle.set_device("cpu")`，即使选择 GPU 环境也默认用 CPU 训练。若要用 GPU，把该行改为 `paddle.set_device("gpu" if paddle.is_compiled_with_cuda() else "cpu")`，但数值会与本文表格存在细微差异。

**2. 准备上传包**

仓库中的 zip 由 Git LFS 托管，本地需先拉取：

```bash
git lfs install
git lfs pull
```

**3. 上传并挂载**

推荐走「数据集」：左侧「数据集」→ 创建数据集 → 上传 `十二生肖_AIStudio上传包.zip` → 创建版本 → 回到项目「数据」里添加并挂载，路径形如 `/home/aistudio/data/dataXXXXX/`。也可以直接上传到 `/home/aistudio/work`（单文件较大时可能受上传限制）。

**4. 解压（务必用 Python 解压）**

系统自带的 `unzip` 会把中文目录名解成乱码，用 Python 自带解压可正确还原：

```bash
cd /home/aistudio/work
python -m zipfile -e /home/aistudio/data/dataXXXXX/十二生肖_AIStudio上传包.zip /home/aistudio/work
ls /home/aistudio/work/zodiac_aistudio
```

应能看到 `十二生肖数据集`、`train_local.py` 等。若仍是乱码，删除目录后用同一条命令重新解压。

**5. 训练**

```bash
cd /home/aistudio/work/zodiac_aistudio

# ResNet18 最优配置
python -u train_local.py resnet18 --output runs/aistudio-resnet18 --epochs 3 \
  --optimizer adamw --learning-rate 3e-5 --batch-size 32 \
  --fine-tune-from runs/resnet18-style-sampling/style-1_5/best.pdparams \
  --style-weight 1.5 --feature-cache runs/_feature_cache | tee aistudio-resnet18.log

# VGG16 最优配置
python -u train_local.py vgg16 --output runs/aistudio-vgg16 --epochs 3 \
  --optimizer adamw --learning-rate 1e-5 --batch-size 32 \
  --fine-tune-from runs/supplement-retrain/vgg16/best.pdparams \
  --style-weight 1.5 --feature-cache runs/_feature_cache | tee aistudio-vgg16.log
```

首次运行会生成特征缓存，之后同配置自动复用。终端里不要使用 `%cd`、`!python`（那是 Notebook 魔法命令），Notebook 单元格中才需要加这些前缀。

**6. 运行 Notebook**

把 `aistudio_train.ipynb`（训练 + 时长汇总）和 `predict_demo.ipynb`（单图预测演示）上传到 `/home/aistudio/work/zodiac_aistudio`，打开后 **Run All**。`aistudio_results.ipynb` 只依赖 `十二生肖_超参调优对比表.xlsx`，用于展示 22 组调参结果。

**7. 记录训练时长**

终端每轮会打印 `epoch x/3: accuracy=..., 约 140s`；训练结束后 `runs/aistudio-*/run.json` 中：

- `feature_seconds`：特征提取耗时
- `epoch_phase_seconds`：训练总耗时

本仓库 `aistudio_logs/` 下保存了两次 AIStudio 训练的 `run.json` 与 `metrics.csv`，可直接作为训练记录。

**8. 下载产物**

在右侧文件树中把 `runs/aistudio-resnet18/`、`runs/aistudio-vgg16/` 及对应日志下载回本地；`/home/aistudio/work` 为持久化存储，重启不会丢失。

**9. 常见问题**

- 中文目录乱码：见第 4 步，用 `python -m zipfile -e` 重新解压。
- `权重不存在`：`predict_demo.ipynb` 会自动按 `runs/aistudio-*` → 本地最优 → 回退 checkpoint 的顺序查找；若提示找不到，先完成第 5 步训练。
- 上传被拒：zip 超过网页上传限制时，改用「数据集」方式挂载。


## 分析素材

`analysis/` 下为报告与答辩用的分析结果，可执行 `python analysis/make_analysis.py` 重新生成：

| 文件 | 内容 |
|---|---|
| `confusion_{model}.csv/.png` | 两个最优模型在测试集上的混淆矩阵 |
| `errors_{model}.csv` | 全部错判样本（路径、真实类、预测类、置信度） |
| `error_grid_{model}.png` | 置信度最高的 12 个错判样本拼图 |
| `tuning_metrics.csv` | 22 组调参实验逐 epoch 的损失、准确率、精确率、召回率、F1 |
| `curves_{model}.png` | 验证集损失与准确率曲线（最优组高亮） |
| `summary.csv` | 两模型测试集指标汇总 |

## 说明

- 测试集仅 360 张，95% 置信区间约 ±3.6 个百分点，1~2 个百分点的名次差异不作为结论。
- 水平翻转 TTA 会让推理耗时翻倍，但稳定带来约 1.9 个百分点的提升（ResNet18 84.17% → 86.11%）。
