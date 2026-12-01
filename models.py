# 项目：基于CNN的十二生肖图像识别系统
# 负责人：组员B
# 功能：自主搭建CNN网络模型
# 框架：PaddlePaddle 2.6.2

import paddle
import paddle.nn as nn
from config import NUM_CLASSES


# ==========================================
# 模型一：改进版AlexNet
# ==========================================

class AlexNet(nn.Layer):

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        # 特征提取部分
        self.features = nn.Sequential(

            # 第1个卷积层
            nn.Conv2D(3, 64, kernel_size=11,
                      stride=4, padding=2),
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=3, stride=2),

            # 第2个卷积层
            nn.Conv2D(64, 192, kernel_size=5,
                      stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=3, stride=2),

            # 第3个卷积层
            nn.Conv2D(192, 384, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU(),

            # 第4个卷积层
            nn.Conv2D(384, 256, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU(),

            # 第5个卷积层
            nn.Conv2D(256, 256, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2D(kernel_size=3, stride=2)
        )

        # 分类部分
        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    # 定义前向传播过程
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# AlexNet模型构建接口
def build_alexnet():
    return AlexNet()


# 定义交叉熵损失函数
def build_loss():
    return nn.CrossEntropyLoss()


# ==========================================
# 模型二：改进版VGG16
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


# VGG16模型构建接口
def build_vgg16():
    return VGG16()


# ==========================================
# 模型二：改进版VGG16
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


# VGG16模型构建接口
def build_vgg16():
    return VGG16()


# ==========================================
# 模型二：改进版VGG16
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


# VGG16模型构建接口
def build_vgg16():
    return VGG16()
