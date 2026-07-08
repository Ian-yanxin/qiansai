# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
音频 ONNX 模型转 RKNN 脚本（兼容 Python 3.5+）
"""

import os
import json
import argparse
from rknn.api import RKNN

def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)

def convert_audio_onnx_to_rknn(onnx_path, config_path, target_platform='rv1126b',
                               quant_dtype='i8', output_path=None, dataset_txt=None):
    config = load_config(config_path)
    max_len = config['max_len']
    feat_dim = config['feat_dim']
    input_shape = [1, max_len, feat_dim]
    print("输入形状: {}".format(input_shape))

    if output_path is None:
        base, _ = os.path.splitext(onnx_path)
        output_path = base + '.rknn'

    rknn = RKNN(verbose=True)

    rknn.config(
        target_platform=target_platform,
    )

    print("加载 ONNX: {}".format(onnx_path))
    ret = rknn.load_onnx(
        model=onnx_path,
        inputs=['input'],
        input_size_list=[input_shape]
    )
    if ret != 0:
        print("加载 ONNX 失败，错误码: {}".format(ret))
        rknn.release()
        return False

    do_quant = (quant_dtype == 'i8')
    if do_quant and (dataset_txt is None or not os.path.exists(dataset_txt)):
        print("错误：INT8 量化需要提供有效的 dataset.txt 文件")
        rknn.release()
        return False

    print("构建 RKNN (平台: {}, 量化: {})".format(target_platform, quant_dtype))
    ret = rknn.build(do_quantization=do_quant, dataset=dataset_txt)
    if ret != 0:
        print("构建失败，错误码: {}".format(ret))
        rknn.release()
        return False

    print("导出 RKNN 至: {}".format(output_path))
    ret = rknn.export_rknn(export_path=output_path)
    if ret != 0:
        print("导出失败，错误码: {}".format(ret))
        rknn.release()
        return False

    print(">>> RKNN 转换成功！")
    rknn.release()
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='音频 ONNX 转 RKNN')
    parser.add_argument('onnx_model', type=str, help='输入的 ONNX 模型文件')
    parser.add_argument('--config', '-c', type=str, default='./saved_model/model_config.json',
                        help='模型配置文件')
    parser.add_argument('--target', '-t', type=str, default='rv1126b',
                        help='目标平台 (rv1126b, rk3588 等)')
    parser.add_argument('--quant', '-q', type=str, default='i8', choices=['i8', 'fp'],
                        help='量化类型: i8 或 fp')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='输出 .rknn 文件路径')
    parser.add_argument('--dataset', '-d', type=str, default='dataset_rknn/quant_dataset.txt',
                        help='量化校准 dataset.txt 路径 (仅 i8 需要)')
    args = parser.parse_args()

    success = convert_audio_onnx_to_rknn(
        args.onnx_model,
        args.config,
        args.target,
        args.quant,
        args.output,
        args.dataset
    )
    exit(0 if success else 1)
