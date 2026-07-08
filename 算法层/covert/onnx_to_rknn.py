#!/usr/bin/env python3
"""
ONNX 模型转 RKNN 脚本
适用于 RV1126B 等 Rockchip NPU 平台
"""

import os
import argparse
from rknn.api import RKNN

def convert_onnx_to_rknn(onnx_path, target_platform='rv1126b', quant_dtype='i8', output_path=None, dataset='./dataset.txt'):
    """
    将 ONNX 模型转换为 RKNN 格式
    """
    if not os.path.exists(onnx_path):
        print(f"错误：找不到模型文件 {onnx_path}")
        return False

    if output_path is None:
        base, _ = os.path.splitext(onnx_path)
        output_path = f"{base}.rknn"

    print(">>> 初始化 RKNN 对象...")
    rknn = RKNN(verbose=True)

    print(">>> 配置模型...")
    # 根据模型预处理调整 mean/std，此处为示例
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                target_platform=target_platform)

    print(f">>> 加载 ONNX 模型: {onnx_path}...")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print(f"加载模型失败，错误码: {ret}")
        rknn.release()
        return False

    print(f">>> 构建 RKNN 模型 (目标平台: {target_platform}, 量化: {quant_dtype})...")
    do_quant = (quant_dtype == 'i8')
    # 如果量化，必须提供 dataset 文件
    if do_quant and not os.path.exists(dataset):
        print(f"错误：量化需要 dataset 文件，但找不到 {dataset}")
        rknn.release()
        return False
    ret = rknn.build(do_quantization=do_quant, dataset=dataset)
    if ret != 0:
        print(f"构建模型失败，错误码: {ret}")
        rknn.release()
        return False

    print(f">>> 导出 RKNN 模型至: {output_path}...")
    ret = rknn.export_rknn(export_path=output_path)
    if ret != 0:
        print(f"导出模型失败，错误码: {ret}")
        rknn.release()
        return False

    print(">>> 模型转换成功！")
    rknn.release()
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ONNX 转 RKNN 转换脚本')
    parser.add_argument('onnx_model', type=str, help='输入的 ONNX 模型文件路径')
    parser.add_argument('--target', '-t', type=str, default='rv1126b',
                        help='目标平台 (例如: rv1126b, rk3588), 默认为 rv1126b')
    parser.add_argument('--quant', '-q', type=str, default='i8', choices=['i8', 'fp'],
                        help='量化类型: i8 (量化) 或 fp (不量化), 默认为 i8')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出的 RKNN 模型文件路径')
    parser.add_argument('--dataset', '-d', type=str, default='./dataset.txt',
                        help='量化校准数据集文件路径 (仅量化时需要)')
    args = parser.parse_args()
    success = convert_onnx_to_rknn(args.onnx_model, args.target, args.quant, args.output, args.dataset)
    exit(0 if success else 1)
