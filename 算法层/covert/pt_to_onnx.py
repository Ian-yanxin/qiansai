#!/usr/bin/env python3
"""
PyTorch 模型转 ONNX 通用脚本
支持 YOLO 系列（通过 ultralytics）和普通 PyTorch 模型（需自定义）
"""

import os
import argparse
import torch

def export_yolo_to_onnx(pt_path, output_path, imgsz=640):
    """使用 ultralytics 导出 YOLO 模型"""
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("请安装 ultralytics: pip install ultralytics")
    model = YOLO(pt_path)
    model.export(format='onnx', imgsz=imgsz)
    # ultralytics 默认输出在同目录下，文件名与输入相同但扩展名为 .onnx
    default_onnx = os.path.splitext(pt_path)[0] + '.onnx'
    if output_path and output_path != default_onnx:
        os.rename(default_onnx, output_path)
    print(f"ONNX 模型已导出至: {output_path or default_onnx}")

def export_general_pt_to_onnx(pt_path, output_path, input_size, model_class=None, **kwargs):
    """
    通用 PyTorch 模型导出 ONNX
    需要提供模型类（或已加载的模型）和示例输入
    """
    if model_class is None:
        raise ValueError("请提供模型类或使用 YOLO 专用模式")
    # 加载模型
    model = torch.load(pt_path, map_location='cpu')
    model.eval()
    # 创建示例输入
    dummy_input = torch.randn(*input_size)
    # 导出
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size', 2: 'height', 3: 'width'}},  # 可调整
        opset_version=11,
        **kwargs
    )
    print(f"ONNX 模型已导出至: {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch (.pt) 转 ONNX')
    parser.add_argument('pt_model', type=str, help='输入的 .pt 模型文件路径')
    parser.add_argument('--output', '-o', type=str, default=None, help='输出的 .onnx 文件路径')
    parser.add_argument('--imgsz', type=int, default=640, help='YOLO 模型的输入尺寸 (默认: 640)')
    parser.add_argument('--mode', choices=['yolo', 'general'], default='yolo',
                        help='导出模式: yolo (使用 ultralytics) 或 general (通用)')
    args = parser.parse_args()

    if args.mode == 'yolo':
        export_yolo_to_onnx(args.pt_model, args.output, args.imgsz)
    else:
        # 通用模式需用户额外提供模型类，这里仅提示
        print("通用模式需要您自定义脚本，请参考 README")
