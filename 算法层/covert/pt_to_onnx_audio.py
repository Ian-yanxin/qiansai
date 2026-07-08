#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音频分类 PyTorch 模型 (.pt/.pth) 转 ONNX 脚本
从 model_config.json 读取 max_len 和 feat_dim，导出 batch=1 的固定形状 ONNX
"""

import os
import json
import argparse
import torch
import numpy as np

def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)

def export_audio_model_to_onnx(pt_path, config_path, output_path, opset_version=11):
    # 1. 读取配置
    config = load_config(config_path)
    max_len = config['max_len']
    feat_dim = config['feat_dim']
    print("模型输入尺寸: max_len={}, feat_dim={}".format(max_len, feat_dim))

    # 2. 加载模型（假设 .pt 文件保存了完整模型对象）
    try:
        model = torch.load(pt_path, map_location='cpu')
        model.eval()
    except Exception as e:
        print("加载模型失败: {}".format(e))
        print("如果模型只保存了 state_dict，请修改脚本手动构建模型实例。")
        return

    print("模型已加载: {}".format(pt_path))

    # 3. 创建示例输入 (batch=1)
    dummy_input = torch.randn(1, max_len, feat_dim)   # 形状 (batch, time, features)

    # 4. 导出 ONNX，不设置 dynamic_axes，完全固定形状
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['output'],
        opset_version=opset_version,
        do_constant_folding=True,
        # 不指定 dynamic_axes，保持所有维度固定
    )
    print("ONNX 模型已导出至: {}".format(output_path))
    print("提示: 导出模型已固定 batch=1，若需支持可变 batch，请自行修改脚本。")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch 音频模型转 ONNX')
    parser.add_argument('pt_model', type=str, help='输入的 .pt/.pth 模型文件')
    parser.add_argument('--config', '-c', type=str, default='./model_config.json',
                        help='模型配置文件路径（包含 max_len, feat_dim）')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出的 .onnx 文件路径（默认与输入同名）')
    parser.add_argument('--opset', type=int, default=11, help='ONNX opset 版本')
    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.splitext(args.pt_model)[0] + '.onnx'

    export_audio_model_to_onnx(args.pt_model, args.config, args.output, args.opset)
