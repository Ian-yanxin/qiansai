import os
import shutil
import argparse
import json
import random
import re
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import fbeta_score

# ================== 命令行参数 ==================
parser = argparse.ArgumentParser(description='音频分类模型训练 (三分类: 其他, 玻璃, 枪声)')
parser.add_argument('--folder-action', type=str, choices=['keep', 'clear'], default='clear',
                    help='模型及结果文件夹处理方式')
parser.add_argument('--clean', action='store_true', help='快捷方式，等同于 --folder-action clear')
args = parser.parse_args()
should_clear = args.clean or (args.folder_action == 'clear')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

BASE_PATH = os.path.abspath('.')
TRAIN_PATH = os.path.join(BASE_PATH, "dataset/train/")
VAL_PATH   = os.path.join(BASE_PATH, "dataset/val/")
TEST_PATH  = os.path.join(BASE_PATH, "dataset/test/")
MODEL_SAVE_DIR = "saved_model"
MODEL_PTH_PATH = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
MODEL_PT_PATH  = os.path.join(MODEL_SAVE_DIR, "best_model.pt")
CONFIG_PATH = os.path.join(MODEL_SAVE_DIR, "model_config.json")

if should_clear:
    for d in [MODEL_SAVE_DIR]:
        if os.path.exists(d):
            shutil.rmtree(d)
            print(f"已删除 {d}")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ---------- 稳健的特征提取 ----------
def extract_log_mel_and_delta(file_path, n_mels=64, n_fft=1024, hop_length=512, n_mfcc=20):
    try:
        y, sr = librosa.load(file_path, sr=None)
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
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length).T
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length).T
        rms = librosa.feature.rms(y=y, hop_length=hop_length).T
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
        features = np.concatenate([log_mel, mfccs, mfcc_delta, mfcc_delta2,
                                   zero_crossing, spectral_centroid, spectral_bandwidth, rms], axis=1)
        return features.astype(np.float32)
    except Exception as e:
        print(f"特征提取失败 {file_path}: {e}")
        return None

# ---------- 类别名提取 ----------
def extract_class_name(filename):
    match = re.search(r'_\d+', filename)
    if match:
        return filename[:match.start()]
    else:
        return filename.split('_')[0]

# ---------- 加载数据（平衡采样） ----------
def load_data(data_path, target_classes=['glass_breaking', 'gun_shot'], other_ratio=0.5):
    files = [f for f in os.listdir(data_path) if f.endswith('.wav')]
    if not files:
        raise RuntimeError(f"目录 {data_path} 中没有 .wav 文件")
    class_counts = {}
    for fname in files:
        cls = extract_class_name(fname)
        class_counts[cls] = class_counts.get(cls, 0) + 1
    target_counts = {cls: class_counts.get(cls, 0) for cls in target_classes}
    min_target = min(target_counts.values()) if target_counts.values() else 1
    # 其他类采样数量为最小目标类的 other_ratio 倍
    other_sample_count = int(min_target * other_ratio)
    target_files = [f for f in files if extract_class_name(f) in target_classes]
    other_available = [f for f in files if extract_class_name(f) not in target_classes]
    random.shuffle(other_available)
    other_selected = other_available[:other_sample_count]
    selected_files = target_files + other_selected
    random.shuffle(selected_files)
    features_list = []
    labels = []
    for fname in selected_files:
        cls = extract_class_name(fname)
        if cls in target_classes:
            label = 1 if cls == 'glass_breaking' else 2
        else:
            label = 0
        fpath = os.path.join(data_path, fname)
        feat = extract_log_mel_and_delta(fpath)
        if feat is None:
            print(f"跳过文件（特征提取失败）: {fname}")
            continue
        features_list.append(feat)
        labels.append(label)
    if len(features_list) == 0:
        raise RuntimeError(f"没有成功提取任何特征，请检查数据。")
    max_len = max(feat.shape[0] for feat in features_list)
    padded = []
    for feat in features_list:
        cur_len = feat.shape[0]
        if cur_len < max_len:
            pad_width = max_len - cur_len
            padded_seq = np.pad(feat, ((0, pad_width), (0, 0)), mode='constant')
        else:
            padded_seq = feat[:max_len, :]
        padded.append(padded_seq)
    X = np.array(padded, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    feat_dim = X.shape[2]
    idx_to_class = {0: 'other', 1: 'glass_breaking', 2: 'gun_shot'}
    label_mapping = {'other': 0, 'glass_breaking': 1, 'gun_shot': 2}
    return X, y, max_len, feat_dim, idx_to_class, label_mapping

# ---------- 数据增强 ----------
def spec_augment(mel_spectrogram, time_mask_param=30, freq_mask_param=12, num_masks=3):
    augmented = mel_spectrogram.copy()
    t_steps, f_steps = augmented.shape
    for _ in range(num_masks):
        t = np.random.randint(0, time_mask_param)
        t0 = np.random.randint(0, t_steps - t)
        augmented[t0:t0 + t, :] = 0
    for _ in range(num_masks):
        f = np.random.randint(0, freq_mask_param)
        f0 = np.random.randint(0, f_steps - f)
        augmented[:, f0:f0 + f] = 0
    return augmented

def add_noise(x, noise_level=0.015):
    if np.random.random() < 0.5:
        noise = np.random.normal(0, noise_level, x.shape)
        return x + noise
    return x

def mixup_augmentation(x1, y1, x2, y2, alpha=0.3):
    lam = np.random.beta(alpha, alpha)
    mixed_x = lam * x1 + (1 - lam) * x2
    mixed_y = lam * y1 + (1 - lam) * y2
    return mixed_x, mixed_y

# ---------- Focal Loss（玻璃类权重加强） ----------
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        # 为每个类别设置不同权重：玻璃类(1)权重最高，枪声(2)次之，其他(0)最低
        alpha_t = torch.where(targets == 0, self.alpha * 0.5,
                              torch.where(targets == 1, self.alpha * 1.5, self.alpha * 1.0))
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ---------- 时间注意力 ----------
class TimeAttention(nn.Module):
    def __init__(self, hidden_size):
        super(TimeAttention, self).__init__()
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output):
        attn_weights = torch.softmax(self.attention(lstm_output), dim=1)
        weighted = torch.sum(lstm_output * attn_weights, dim=1)
        return weighted

# ---------- CRNN 模型 ----------
class CRNNModel(nn.Module):
    def __init__(self, input_shape, num_classes=3):
        super(CRNNModel, self).__init__()
        max_len, feat_dim = input_shape
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding='same'),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.3),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.25)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding='same'),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.3),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.25)
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding='same'),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.3),
            nn.MaxPool2d((2, 1)),
            nn.Dropout2d(0.25)
        )
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding='same'),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.3),
            nn.MaxPool2d((2, 1)),
            nn.Dropout2d(0.25)
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, max_len, feat_dim)
            dummy = self.conv_block1(dummy)
            dummy = self.conv_block2(dummy)
            dummy = self.conv_block3(dummy)
            dummy = self.conv_block4(dummy)
            _, c, t, f = dummy.shape
            self.lstm_input_size = c * f

        self.bilstm1 = nn.LSTM(self.lstm_input_size, 256, batch_first=True, bidirectional=True)
        self.bilstm2 = nn.LSTM(512, 128, batch_first=True, bidirectional=True)
        self.bilstm3 = nn.LSTM(256, 64, batch_first=True, bidirectional=True)

        self.attention = TimeAttention(128)

        self.fc1 = nn.Linear(128, 512)
        self.leaky1 = nn.LeakyReLU(0.3)
        self.drop1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.leaky2 = nn.LeakyReLU(0.3)
        self.drop2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(256, 128)
        self.leaky3 = nn.LeakyReLU(0.3)
        self.drop3 = nn.Dropout(0.3)
        self.fc_out = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        batch_size, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(batch_size, t, -1)
        x, _ = self.bilstm1(x)
        x, _ = self.bilstm2(x)
        x, _ = self.bilstm3(x)
        x = self.attention(x)
        x = self.fc1(x)
        x = self.leaky1(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.leaky2(x)
        x = self.drop2(x)
        x = self.fc3(x)
        x = self.leaky3(x)
        x = self.drop3(x)
        out = self.fc_out(x)
        return out

# ---------- 寻找最佳阈值（玻璃类使用F2-score） ----------
def find_best_thresholds(model, val_loader, device, beta=2):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            probs = torch.softmax(logits, dim=1)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    best_thresholds = {}
    for class_id in range(3):
        best_thresh = 0.5
        best_score = 0.0
        probs_class = all_probs[:, class_id]
        for thresh in np.linspace(0.05, 0.95, 50):
            y_pred = (probs_class >= thresh).astype(int)
            try:
                # 对玻璃类使用F2-score，其他使用F1
                if class_id == 1:
                    score = fbeta_score(all_labels, y_pred, pos_label=class_id, beta=2)
                else:
                    score = fbeta_score(all_labels, y_pred, pos_label=class_id, beta=1)
            except:
                score = 0.0
            if score > best_score:
                best_score = score
                best_thresh = thresh
        best_thresholds[class_id] = best_thresh
        print(f"类别 {class_id} 最佳阈值: {best_thresh:.3f}, 优化分数: {best_score:.4f}")
    return best_thresholds

# ---------- 导出 TorchScript ----------
def convert_to_torchscript(model, input_shape, save_path):
    model.eval()
    original_device = next(model.parameters()).device
    model.cpu()
    max_len, feat_dim = input_shape
    dummy_input = torch.randn(1, max_len, feat_dim)
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(save_path)
    print(f"TorchScript 模型已保存到: {save_path}")
    model.to(original_device)
    return traced_model

# ---------- 训练主函数 ----------
def train_model(train_path, val_path, test_path, epochs=120, batch_size=32, patience=15):
    print("=" * 50)
    print("开始训练三分类声音分类模型 (其他, 玻璃, 枪声)")
    print("=" * 50)
    print(f"早停 patience: {patience} 轮")

    X_train, y_train, max_len_train, feat_dim, idx_to_class, label_mapping = load_data(train_path, other_ratio=0.5)
    X_val, y_val, max_len_val, _, _, _ = load_data(val_path, other_ratio=0.5)
    X_test, y_test, max_len_test, _, _, _ = load_data(test_path, other_ratio=0.5)

    global_max_len = max(max_len_train, max_len_val, max_len_test)
    def align_length(X, target_len):
        cur_len = X.shape[1]
        if cur_len < target_len:
            pad_width = target_len - cur_len
            return np.pad(X, ((0,0), (0,pad_width), (0,0)), mode='constant')
        elif cur_len > target_len:
            return X[:, :target_len, :]
        return X

    X_train = align_length(X_train, global_max_len)
    X_val   = align_length(X_val, global_max_len)
    X_test  = align_length(X_test, global_max_len)

    num_classes = 3
    input_shape = (global_max_len, feat_dim)
    print(f"特征形状: {input_shape}, 类别数: {num_classes}")
    print(f"训练集样本数: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")
    print(f"训练集各类别数: {np.bincount(y_train)}")

    X_train_t = torch.from_numpy(X_train).float()
    y_train_t = torch.from_numpy(y_train).long()
    X_val_t   = torch.from_numpy(X_val).float()
    y_val_t   = torch.from_numpy(y_val).long()
    X_test_t  = torch.from_numpy(X_test).float()
    y_test_t  = torch.from_numpy(y_test).long()

    train_dataset = TensorDataset(X_train_t, y_train_t)
    val_dataset   = TensorDataset(X_val_t, y_val_t)
    test_dataset  = TensorDataset(X_test_t, y_test_t)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = CRNNModel(input_shape, num_classes).to(device)

    # Focal Loss alpha=0.25，内部权重调整
    criterion = FocalLoss(alpha=0.25, gamma=2)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-6)

    def soft_cross_entropy(pred, soft_targets):
        log_prob = nn.functional.log_softmax(pred, dim=1)
        loss = - (soft_targets * log_prob).sum(dim=1).mean()
        return loss

    best_val_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            if np.random.random() < 0.5:
                indices = torch.randperm(batch_x.size(0)).to(device)
                batch_x2 = batch_x[indices]
                batch_y2 = batch_y[indices]
                y_onehot = nn.functional.one_hot(batch_y, num_classes).float()
                y2_onehot = nn.functional.one_hot(batch_y2, num_classes).float()
                mixed_x, mixed_y = mixup_augmentation(batch_x.cpu().numpy(), y_onehot.cpu().numpy(),
                                                      batch_x2.cpu().numpy(), y2_onehot.cpu().numpy())
                mixed_x = torch.from_numpy(mixed_x).float().to(device)
                mixed_y = torch.from_numpy(mixed_y).float().to(device)
                mixed_x_np = mixed_x.cpu().numpy()
                for i in range(mixed_x_np.shape[0]):
                    mixed_x_np[i] = spec_augment(mixed_x_np[i], time_mask_param=20, freq_mask_param=10, num_masks=3)
                    mixed_x_np[i] = add_noise(mixed_x_np[i], noise_level=0.015)
                mixed_x = torch.from_numpy(mixed_x_np).float().to(device)
                outputs = model(mixed_x)
                loss = soft_cross_entropy(outputs, mixed_y)
            else:
                x_np = batch_x.cpu().numpy()
                for i in range(x_np.shape[0]):
                    x_np[i] = spec_augment(x_np[i], time_mask_param=20, freq_mask_param=10, num_masks=3)
                    x_np[i] = add_noise(x_np[i], noise_level=0.015)
                aug_x = torch.from_numpy(x_np).float().to(device)
                outputs = model(aug_x)
                loss = criterion(outputs, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # 验证
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_x)
                pred = torch.argmax(outputs, dim=1)
                val_correct += (pred == batch_y).sum().item()
                val_total += batch_y.size(0)
        val_acc = val_correct / val_total

        status = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), MODEL_PTH_PATH)
            status = "  * 保存最佳模型 *"
        else:
            epochs_no_improve += 1
            status = f"  未提升 ({epochs_no_improve}/{patience})"

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Acc: {val_acc:.4f} | Best: {best_val_acc:.4f}{status}")

        scheduler.step(val_acc)

        if epochs_no_improve >= patience:
            print(f"\n早停触发：验证准确率连续 {patience} 轮未提升，停止训练。")
            break

    # 加载最佳模型
    if os.path.exists(MODEL_PTH_PATH):
        model.load_state_dict(torch.load(MODEL_PTH_PATH))
    else:
        print("警告：未找到保存的最佳模型，使用当前模型。")
    model.eval()

    # 测试集评估
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            outputs = model(batch_x)
            pred = torch.argmax(outputs, dim=1)
            test_correct += (pred == batch_y).sum().item()
            test_total += batch_y.size(0)
    test_acc = test_correct / test_total
    print(f"\n最终测试准确率: {test_acc:.4f}")

    # 寻找最佳阈值（玻璃类用F2）
    best_thresholds = find_best_thresholds(model, val_loader, device, beta=2)
    print(f"最佳阈值: {best_thresholds}")

    config = {
        'max_len': global_max_len,
        'feat_dim': feat_dim,
        'num_classes': num_classes,
        'idx_to_class': idx_to_class,
        'label_mapping': label_mapping,
        'thresholds': best_thresholds,
        'feature_params': {'n_mels': 64, 'n_fft': 1024, 'hop_length': 512, 'n_mfcc': 20}
    }
    with open(CONFIG_PATH, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"模型配置已保存到 {CONFIG_PATH}")

    convert_to_torchscript(model, input_shape, MODEL_PT_PATH)
    print("模型转换完成，推理时可直接加载 .pt 文件。")

    return model

if __name__ == '__main__':
    for p in [TRAIN_PATH, VAL_PATH, TEST_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"数据集目录不存在: {p}\n请先运行 pretest.py 划分数据集")
    train_model(TRAIN_PATH, VAL_PATH, TEST_PATH, epochs=20, batch_size=32, patience=15)
