#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RV1126B NPU 音频分类推理脚本（三分类）
支持自定义输入/输出目录、模型路径、配置路径，并集成 MQTT 消息发送。
所有路径均使用相对路径（相对于当前工作目录），方便在不同目录间移植。
增加 --debug 参数，打印每个样本的详细概率。
"""

import os
import json
import shutil
import argparse
import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm
from rknnlite.api import RKNNLite

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

# ================== 命令行参数 ==================
parser = argparse.ArgumentParser(description='RV1126B NPU 音频分类推理')
parser.add_argument('--input', '-i', type=str, default='../data',
                    help='输入音频目录（支持 .wav，递归搜索子目录）')
parser.add_argument('--output', '-o', type=str, default='../outputs',
                    help='输出根目录，结果将按类别子目录存放')
parser.add_argument('--model', '-m', type=str, default='../model/best_model.rknn',
                    help='RKNN 模型文件路径')
parser.add_argument('--config', '-c', type=str, default='../model/model_config.json',
                    help='模型配置文件路径（包含 max_len, feat_dim, idx_to_class）')
parser.add_argument('--folder-action', type=str, choices=['keep', 'clear'], default='clear',
                    help='输出目录处理方式: keep=保留已有文件, clear=删除旧目录重新创建')
parser.add_argument('--clean', action='store_true',
                    help='快捷方式，等同于 --folder-action clear')
parser.add_argument('--mqtt', action='store_true',
                    help='启用 MQTT 消息发送（默认不启用）')
parser.add_argument('--mqtt-broker', type=str, default='localhost',
                    help='MQTT 代理地址')
parser.add_argument('--mqtt-port', type=int, default=1883,
                    help='MQTT 代理端口')
parser.add_argument('--mqtt-topic', type=str, default='sound_recognition',
                    help='MQTT 发布主题')
parser.add_argument('--verbose', action='store_true',
                    help='显示详细日志')
parser.add_argument('--debug', action='store_true',
                    help='打印每个样本的 logits 和概率分布（用于调试）')
args = parser.parse_args()

should_clear = args.clean or (args.folder_action == 'clear')
use_mqtt = args.mqtt
verbose = args.verbose
debug = args.debug

print("========== 推理配置 ==========")
print(f"输入目录: {args.input}")
print(f"输出目录: {args.output}")
print(f"模型文件: {args.model}")
print(f"配置文件: {args.config}")
print(f"清理输出: {should_clear}")
print(f"MQTT 发送: {'启用' if use_mqtt else '禁用'}")
print(f"详细模式: {'启用' if verbose else '禁用'}")
print(f"调试模式: {'启用' if debug else '禁用'}")
print("==============================\n")

# ================== 路径初始化（保持相对路径） ==================
INPUT_DIR = args.input
OUTPUT_DIR = args.output
MODEL_RKNN_PATH = args.model
CONFIG_PATH = args.config

if should_clear and os.path.exists(OUTPUT_DIR):
    print(f"清理模式：删除 {OUTPUT_DIR}")
    shutil.rmtree(OUTPUT_DIR)
    print("已删除")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================== 特征提取（优化版，避免重复加载） ==================
def extract_features_from_audio(y, sr, n_mels=64, n_fft=1024, hop_length=512, n_mfcc=20):
    """
    从已加载的音频数据 (y, sr) 提取特征，返回形状 (time, feat_dim)
    所有特征均为二维矩阵 (帧数, 特征维度)
    """
    max_len = 5 * sr
    if len(y) > max_len:
        y = y[:max_len]
    if len(y) < 0.1 * sr:
        return None

    fmax = sr // 2
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft,
                                              hop_length=hop_length, n_mels=n_mels, fmax=fmax)
    log_mel = librosa.power_to_db(mel_spec, ref=np.max).T

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft,
                                 hop_length=hop_length).T
    frames = mfccs.shape[0]
    if frames < 3:
        return None

    width = min(9, frames - 1)
    if width % 2 == 0:
        width -= 1
    if width < 1:
        width = 1

    mfcc_delta = librosa.feature.delta(mfccs.T, width=width).T
    mfcc_delta2 = librosa.feature.delta(mfccs.T, order=2, width=width).T

    zero_crossing = librosa.feature.zero_crossing_rate(y, hop_length=hop_length).T
    if zero_crossing.ndim == 1:
        zero_crossing = zero_crossing.reshape(-1, 1)

    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft,
                                                          hop_length=hop_length).T
    if spectral_centroid.ndim == 1:
        spectral_centroid = spectral_centroid.reshape(-1, 1)

    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft,
                                                            hop_length=hop_length).T
    if spectral_bandwidth.ndim == 1:
        spectral_bandwidth = spectral_bandwidth.reshape(-1, 1)

    rms = librosa.feature.rms(y=y, frame_length=hop_length*2, hop_length=hop_length)[0]
    if rms.ndim == 1:
        rms = rms.reshape(-1, 1)

    min_frames = min(log_mel.shape[0], mfccs.shape[0], mfcc_delta.shape[0],
                     mfcc_delta2.shape[0], zero_crossing.shape[0],
                     spectral_centroid.shape[0], spectral_bandwidth.shape[0], rms.shape[0])

    log_mel = log_mel[:min_frames, :]
    mfccs = mfccs[:min_frames, :]
    mfcc_delta = mfcc_delta[:min_frames, :]
    mfcc_delta2 = mfcc_delta2[:min_frames, :]
    zero_crossing = zero_crossing[:min_frames, :]
    spectral_centroid = spectral_centroid[:min_frames, :]
    spectral_bandwidth = spectral_bandwidth[:min_frames, :]
    rms = rms[:min_frames, :]

    features = np.concatenate([
        log_mel, mfccs, mfcc_delta, mfcc_delta2,
        zero_crossing, spectral_centroid, spectral_bandwidth, rms
    ], axis=1)

    return features.astype(np.float32)

def preprocess_feature(feature, max_len, feat_dim):
    """将特征填充/截断到固定长度，并检查维度"""
    if feature is None:
        return None
    if feature.ndim != 2:
        raise ValueError(f"特征维度异常: 期望二维，得到 {feature.ndim} 维")
    cur_len = feature.shape[0]
    if cur_len < max_len:
        pad_width = max_len - cur_len
        feature = np.pad(feature, ((0, pad_width), (0, 0)), mode='constant')
    else:
        feature = feature[:max_len, :]
    if feature.shape[1] != feat_dim:
        raise ValueError(f"特征维度不匹配: 期望 {feat_dim}, 得到 {feature.shape[1]}")
    return feature

# ================== 加载配置 ==================
def load_config():
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(f"配置文件不存在: {CONFIG_PATH}")
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    max_len = config.get('max_len', 435)
    feat_dim = config.get('feat_dim', 128)
    idx_to_class_raw = config.get('idx_to_class', {'0': 'other', '1': 'glass_breaking', '2': 'gun_shot'})
    idx_to_class = {int(k): v for k, v in idx_to_class_raw.items()}
    return max_len, feat_dim, idx_to_class

# ================== 加载 RKNN 模型 ==================
def load_rknn_model():
    if not os.path.exists(MODEL_RKNN_PATH):
        raise FileNotFoundError(
            f"RKNN 模型文件不存在: {MODEL_RKNN_PATH}\n请先在 PC 端使用 RKNN-Toolkit2 转换生成 .rknn 文件。")

    rknn_lite = RKNNLite()
    print("--> 加载 RKNN 模型")
    ret = rknn_lite.load_rknn(MODEL_RKNN_PATH)
    if ret != 0:
        raise RuntimeError("加载 RKNN 模型失败，错误码: {}".format(ret))
    print("--> 初始化 RKNN 运行时")
    ret = rknn_lite.init_runtime()
    if ret != 0:
        raise RuntimeError("初始化 RKNN 运行时失败，错误码: {}".format(ret))
    print("RKNN 模型加载成功，NPU 已就绪")
    return rknn_lite

# ================== 单个音频分类（NPU 推理） ==================
def classify_audio(rknn_lite, file_path, idx_to_class, max_len, feat_dim, debug=False):
    """
    对单个音频文件进行分类，返回 (类别ID, 类别名称, 置信度)
    避免重复加载音频：只加载一次，用于能量检测和特征提取。
    """
    try:
        y, sr = librosa.load(file_path, sr=None)
    except Exception as e:
        if verbose:
            print(f"加载音频失败 {file_path}: {e}")
        return 0, 'other', 0.0

    # 能量过滤
    rms_energy = np.sqrt(np.mean(y ** 2))
    if rms_energy < 0.005:
        return 0, 'other', 0.0

    # 特征提取
    feat = extract_features_from_audio(y, sr)
    if feat is None:
        return 0, 'other', 0.0
    try:
        feat = preprocess_feature(feat, max_len, feat_dim)
    except ValueError as e:
        if verbose:
            print(f"预处理失败 {file_path}: {e}")
        return 0, 'other', 0.0

    # 构建输入
    input_data = np.expand_dims(feat, axis=0).astype(np.float32)

    # NPU 推理
    try:
        outputs = rknn_lite.inference(inputs=[input_data])
        logits = outputs[0]  # shape (1, num_classes)
    except Exception as e:
        if verbose:
            print(f"NPU 推理失败 {file_path}: {e}")
        return 0, 'other', 0.0

    # Softmax
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    max_prob = np.max(probs)
    pred_idx = int(np.argmax(probs))

    # 调试输出
    if debug:
        print(f"\n文件: {os.path.basename(file_path)}")
        print(f"  logits: {logits.flatten()}")
        print(f"  probs:  {probs.flatten()}")
        print(f"  预测类别: {pred_idx} ({idx_to_class.get(pred_idx, 'unknown')}) 置信度: {max_prob:.4f}")

    if max_prob < 0.1:
        pred_idx = 0
        max_prob = probs[0, 0]

    class_name = idx_to_class.get(pred_idx, 'unknown')
    return pred_idx, class_name, float(max_prob)

# ================== 批量分类与整理 ==================
def classify_and_organize():
    max_len, feat_dim, idx_to_class = load_config()
    rknn_lite = load_rknn_model()

    if not os.path.exists(INPUT_DIR):
        print(f"输入目录不存在: {INPUT_DIR}")
        return

    # 递归搜索音频文件
    audio_files = []
    for root, dirs, files in os.walk(INPUT_DIR):
        for f in files:
            if f.lower().endswith('.wav'):
                rel_path = os.path.relpath(os.path.join(root, f), INPUT_DIR)
                audio_files.append(rel_path)

    if not audio_files:
        print("没有找到 .wav 文件")
        return

    print(f"找到 {len(audio_files)} 个音频文件")

    # MQTT 初始化
    mqtt_client = None
    if use_mqtt:
        try:
            import paho.mqtt.client as mqtt
            mqtt_client = mqtt.Client()
            mqtt_client.connect(args.mqtt_broker, args.mqtt_port, 60)
            mqtt_client.loop_start()
            print(f"MQTT 已连接至 {args.mqtt_broker}:{args.mqtt_port}")
        except Exception as e:
            print(f"MQTT 连接失败: {e}，将跳过发送")
            mqtt_client = None

    results = []

    try:
        for rel_path in tqdm(audio_files, desc="分类音频"):
            full_path = os.path.join(INPUT_DIR, rel_path)
            fname = os.path.basename(rel_path)

            try:
                final_class, class_name, confidence = classify_audio(
                    rknn_lite, full_path, idx_to_class, max_len, feat_dim, debug=debug
                )
                status = 'success'
            except Exception as e:
                print(f"处理 {fname} 时出错: {e}")
                final_class = 0
                class_name = 'ERROR'
                confidence = 0.0
                status = f'error: {str(e)}'

            if status == 'success':
                class_dir = os.path.join(OUTPUT_DIR, str(final_class))
                os.makedirs(class_dir, exist_ok=True)
                dest_path = os.path.join(class_dir, fname)
                shutil.copy2(full_path, dest_path)

                if use_mqtt and mqtt_client is not None:
                    try:
                        payload = json.dumps({"class": final_class})
                        mqtt_client.publish(args.mqtt_topic, payload)
                    except Exception as e:
                        print(f"MQTT 发送失败: {e}")

            results.append({
                'filename': fname,
                'relative_path': rel_path,
                'predicted_class': class_name,
                'final_label': final_class,
                'confidence': confidence,
                'status': status
            })

    finally:
        rknn_lite.release()
        print("NPU 资源已释放")

    csv_path = os.path.join(OUTPUT_DIR, "result.csv")
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n分类完成！结果已保存至: {csv_path}")
    print(f"音频文件已按类别编号复制到: {OUTPUT_DIR}")

    if mqtt_client is not None:
        try:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
        except:
            pass

if __name__ == '__main__':
    classify_and_organize()