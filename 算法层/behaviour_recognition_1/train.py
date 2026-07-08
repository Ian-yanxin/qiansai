# train/train_yolo.py

import os
from ultralytics import YOLO

def train_yolo_custom_dataset():
    """
    使用GPU训练自定义数据集的YOLOv8模型
    数据集需按照YOLO格式组织：
        dataset/
        ├── images/
        │   ├── train/
        │   └── val/
        └── labels/
            ├── train/
            └── val/

    标签文件格式：每行 class_id x_center y_center width height（归一化坐标）
    """

    # 加载预训练模型
    model = YOLO('yolov8n.pt')  # 使用官方COCO预训练权重

    # 数据集配置文件内容（保存为 dataset.yaml 后传入）
    # dataset.yaml 示例内容：
    """
    path: ./dataset          # 数据集根目录
    train: images/train      # 训练集图片路径（相对于path）
    val: images/val          # 验证集图片路径（相对于path）
    nc: 1                    # 类别数量（本场景只需要person类）
    names: ['person']        # 类别名称列表
    """

    # 训练参数配置
    results = model.train(
        data='dataset.yaml',   # 数据集配置文件路径
        epochs=100,            # 训练轮数
        imgsz=640,             # 输入图像尺寸
        batch=16,              # 批次大小（根据GPU显存调整）
        device=0,              # GPU设备编号（0表示第一块GPU）
        workers=8,             # 数据加载线程数
        lr0=0.01,              # 初始学习率
        lrf=0.01,              # 最终学习率因子
        momentum=0.937,        # SGD动量
        weight_decay=0.0005,   # 权重衰减
        warmup_epochs=3,       # 预热轮数
        warmup_momentum=0.8,   # 预热阶段动量
        warmup_bias_lr=0.1,    # 预热阶段偏置学习率
        box=7.5,               # 边界框损失权重
        cls=0.5,               # 类别损失权重
        dfl=1.5,               # 分布焦点损失权重
        hsv_h=0.015,           # HSV色调增强幅度（夜间场景可调低）
        hsv_s=0.7,             # HSV饱和度增强幅度
        hsv_v=0.4,             # HSV亮度增强幅度
        degrees=0.0,           # 旋转角度（步行场景不宜过大）
        translate=0.1,         # 平移增强
        scale=0.5,             # 缩放增强
        shear=0.0,             # 剪切变换
        perspective=0.0,       # 透视变换
        flipud=0.0,            # 上下翻转概率
        fliplr=0.5,            # 左右翻转概率
        mosaic=1.0,            # Mosaic数据增强
        mixup=0.0,             # MixUp增强
        copy_paste=0.0,        # Copy-Paste增强
        resume=False,          # 是否恢复之前训练
        amp=True,              # 自动混合精度训练
        project='runs/train',  # 输出目录
        name='loitering_model' # 实验名称
    )

    # 保存最佳模型权重
    model.export(format='onnx')  # 可选导出ONNX格式用于部署

    print("Training completed!")
    return model


def train_yolo_night_optimized():
    """
    夜间场景优化训练
    重点：降低色彩增强强度、增加曝光变化鲁棒性
    """
    model = YOLO('yolov8n.pt')

    results = model.train(
        data='night_dataset.yaml',
        epochs=150,
        imgsz=640,
        batch=16,
        device=0,
        hsv_h=0.005,      # 降低色调变化（夜间色彩不稳定）
        hsv_s=0.3,        # 降低饱和度变化
        hsv_v=0.5,        # 保持亮度变化范围
        scale=0.3,        # 缩小缩放范围（夜间目标尺度相对稳定）
        degrees=0.0,      # 不使用旋转
        fliplr=0.5,
        mosaic=0.5,       # 降低mosaic概率
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.2,      # 随机擦除增强，提升遮挡鲁棒性
        project='runs/train',
        name='night_optimized'
    )

    return model


if __name__ == "__main__":
    # 执行训练
    train_yolo_custom_dataset()
