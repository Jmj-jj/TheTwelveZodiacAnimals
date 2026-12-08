# 项目：基于CNN的十二生肖图像识别系统
# 负责人：组员B
# 功能：自主搭建CNN网络模型
# 框架：PaddlePaddle 2.6.2

import paddle
import paddle.nn as nn
from config import NUM_CLASSES


# ==========================================
# 公共损失函数：交叉熵
# ==========================================

def build_loss():
    return nn.CrossEntropyLoss()


# ==========================================
# 模型一：改进版 VGG16
# ==========================================

class VGG16(nn.Layer):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        # 特征提取部分
        self.features = nn.Sequential(
            # 第一组卷积：2个卷积层
            nn.Conv2D(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2D(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2, 2),

            # 第二组卷积：2个卷积层
            nn.Conv2D(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2D(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2, 2),

            # 第三组卷积：3个卷积层
            nn.Conv2D(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2D(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2D(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2, 2),

            # 第四组卷积：3个卷积层
            nn.Conv2D(256, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2D(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2D(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2, 2),

            # 第五组卷积：3个卷积层
            nn.Conv2D(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2D(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2D(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(2, 2)
        )

        # 分类部分
        self.classifier = nn.Sequential(
            # 将多维特征图展开
            nn.Flatten(),

            # 第一个全连接层
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.5),

            # 第二个全连接层
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),

            # 第三个全连接层：12分类
            nn.Linear(256, num_classes)
        )

    # 定义前向传播过程
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# VGG16 模型构建接口
def build_vgg16():
    return VGG16()


# ==========================================
# 模型二：自主实现 ResNet18
# ==========================================

# 1. 定义基础残差模块
class BasicBlock(nn.Layer):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # 主路径：第一个卷积层
        self.conv1 = nn.Conv2D(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias_attr=False
        )

        self.bn1 = nn.BatchNorm2D(out_channels)
        self.relu = nn.ReLU()

        # 主路径：第二个卷积层
        self.conv2 = nn.Conv2D(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias_attr=False
        )

        self.bn2 = nn.BatchNorm2D(out_channels)

        # 快捷路径：匹配输入输出维度
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2D(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias_attr=False
                ),
                nn.BatchNorm2D(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    # 残差模块的前向传播
    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 核心：残差连接
        out = out + identity

        out = self.relu(out)

        return out


# 2. 定义完整的 ResNet18 网络
class ResNet18(nn.Layer):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        # 初始特征提取
        self.stem = nn.Sequential(
            nn.Conv2D(
                3, 64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias_attr=False
            ),
            nn.BatchNorm2D(64),
            nn.ReLU(),
            nn.MaxPool2D(
                kernel_size=3,
                stride=2,
                padding=1
            )
        )

        # 第一组残差模块
        self.layer1 = nn.Sequential(
            BasicBlock(64, 64),
            BasicBlock(64, 64)
        )

        # 第二组残差模块
        self.layer2 = nn.Sequential(
            BasicBlock(64, 128, stride=2),
            BasicBlock(128, 128)
        )

        # 第三组残差模块
        self.layer3 = nn.Sequential(
            BasicBlock(128, 256, stride=2),
            BasicBlock(256, 256)
        )

        # 第四组残差模块
        self.layer4 = nn.Sequential(
            BasicBlock(256, 512, stride=2),
            BasicBlock(512, 512)
        )

        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2D(1)

        # 展平
        self.flatten = nn.Flatten()

        # 12分类输出层
        self.fc = nn.Linear(512, num_classes)

    # 定义整个网络的前向传播
    def forward(self, x):
        x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)

        return x


# 3. ResNet18 模型构建接口
def build_resnet18():
    return ResNet18()
