import cv2
import os
import time
import numpy as np
from tqdm import tqdm
import argparse
import shutil
import json
import paho.mqtt.client as mqtt
import albumentations as A
from copy import deepcopy
from datetime import timedelta
from collections import defaultdict

# =============================
# RKNN 库导入（仅用于检测模型）
# =============================
try:
    from rknnlite.api import RKNNLite
except ImportError:
    print("错误: 未找到 rknnlite 库，请确认已安装 RKNN-Toolkit-Lite")
    exit(1)

# =============================
# 配置与常量（使用相对于脚本上一级的路径）
# =============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

OUTPUT_DIR = os.path.join(PARENT_DIR, 'outputs')
RECORDS_DET_PATH = os.path.join(OUTPUT_DIR, 'face_records.txt')
RECORDS_TRACK_FIRST_PATH = os.path.join(OUTPUT_DIR, 'face_records_track_first.txt')
RECORDS_TRACK_BEST_PATH = os.path.join(OUTPUT_DIR, 'face_records_track_best.txt')
RECORDS_TRACK_BEST_END_PATH = os.path.join(OUTPUT_DIR, 'face_records_track_best_on_end.txt')
PREVIEW_OUT = os.path.join(OUTPUT_DIR, 'preview.mp4')

# =============================
# 工具函数（与 face_detection_new.py 完全一致）
# =============================
def hms_str(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    td = timedelta(seconds=int(seconds))
    h, remainder = divmod(td.seconds, 3600)
    m, s = divmod(remainder, 60)
    h += td.days * 24
    return f"{h:02d}:{m:02d}:{s:02d}"


def safe_clip_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def draw_preview(frame, xyxy_list, ids_list, confs_list, saved_flags, time_text):
    out = frame.copy()
    H, W = out.shape[:2]
    cv2.rectangle(out, (10, 10), (200, 45), (0, 0, 0), -1)
    cv2.putText(out, time_text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    for i, (xyxy, tid, conf) in enumerate(zip(xyxy_list, ids_list, confs_list)):
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID:{tid} | {conf:.2f}"
        if saved_flags and saved_flags[i]:
            label += " ★"
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        bx1, by1 = x1, max(0, y1 - th - 8)
        bx2, by2 = x1 + tw + 8, y1
        cv2.rectangle(out, (bx1, by1), (bx2, by2), (0, 255, 0), -1)
        cv2.putText(out, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out


def append_records_header_if_needed(path, header_line):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(header_line + "\n")


def append_records(path, face_records):
    if not face_records:
        return
    with open(path, 'a', encoding='utf-8') as f:
        for r in face_records:
            f.write(
                f"{r['face_id']},{r['track_id']},{r['time']},{r['timestamp']:.2f},"
                f"{r['confidence']:.4f},{r['image_path']},{r['frame_count']}\n"
            )


def save_image(face_img, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    return cv2.imwrite(file_path, face_img)


def handle_csv_action(csv_action, detect_mode, track_strategy=None):
    if csv_action == 'append':
        return
    if csv_action == 'clear':
        if detect_mode:
            files_to_clear = [RECORDS_DET_PATH]
        else:
            if track_strategy == 'first':
                files_to_clear = [RECORDS_TRACK_FIRST_PATH]
            elif track_strategy == 'best':
                files_to_clear = [RECORDS_TRACK_BEST_PATH]
            elif track_strategy == 'best_end':
                files_to_clear = [RECORDS_TRACK_BEST_END_PATH]
            else:
                raise ValueError(f"未知的track策略: {track_strategy}")
        for fpath in files_to_clear:
            if os.path.exists(fpath):
                os.remove(fpath)
                print(f"已删除旧记录文件: {fpath}")
    else:
        raise ValueError(f"未知的 csv_action: {csv_action}")


def handle_img_action(img_action):
    if img_action == 'keep':
        return
    if img_action == 'clear':
        if os.path.exists(OUTPUT_DIR):
            for filename in os.listdir(OUTPUT_DIR):
                file_path = os.path.join(OUTPUT_DIR, filename)
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                except Exception as e:
                    print(f"删除 {file_path} 失败: {e}")
            print(f"已清空图片文件夹: {OUTPUT_DIR}")
        else:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
    else:
        raise ValueError(f"未知的 img_action: {img_action}")


def publish_mqtt(broker, port, topic, payload):
    client = mqtt.Client()
    try:
        client.connect(broker, port, 60)
        client.publish(topic, payload)
        client.disconnect()
        print(f"MQTT消息已发布: {payload}")
    except Exception as e:
        print(f"MQTT发布失败: {e}")


# =============================
# NPU 推理引擎（适配 RV1126B，无 core_mask 参数）
# =============================
class NPUInferenceEngine:
    def __init__(self, det_model_path, input_size=(640, 640)):
        self.det_model_path = det_model_path
        self.input_size = input_size
        self.det_rknn = None
        self._load_det_model()

    def _load_det_model(self):
        print(f'加载检测模型: {self.det_model_path}')
        self.det_rknn = RKNNLite()
        ret = self.det_rknn.load_rknn(self.det_model_path)
        if ret != 0:
            raise RuntimeError(f'加载检测模型失败: {ret}')
        # RV1126B 不支持 core_mask，直接无参初始化
        ret = self.det_rknn.init_runtime()
        if ret != 0:
            raise RuntimeError(f'初始化检测模型运行时失败: {ret}')
        print('检测模型加载完成')

    def detect(self, frame, conf_threshold=0.5, iou_threshold=0.45):
        if self.det_rknn is None:
            raise RuntimeError("检测模型未初始化")

        h, w = frame.shape[:2]
        # 确保输入图像内存连续
        frame = np.ascontiguousarray(frame)
        # 预处理
        input_data = cv2.resize(frame, self.input_size)
        input_data = cv2.cvtColor(input_data, cv2.COLOR_BGR2RGB)
        input_data = np.ascontiguousarray(input_data)
        # 归一化到 [0,1]
        input_data = input_data.astype(np.float32) / 255.0
        input_data = np.expand_dims(input_data, axis=0)
        input_data = np.ascontiguousarray(input_data)

        # 调试输出（可注释掉）
        print(f"[DEBUG] Input shape: {input_data.shape}, dtype: {input_data.dtype}")

        try:
            outputs = self.det_rknn.inference(inputs=[input_data])
        except Exception as e:
            print(f"NPU 推理异常: {e}")
            return []

        if outputs and len(outputs) > 0:
            print(f"[DEBUG] Output shape: {outputs[0].shape}")

        detections = self._postprocess_yolo(outputs, conf_threshold, iou_threshold, (w, h))
        # 确保始终返回列表
        return detections if isinstance(detections, list) else []

    def _postprocess_yolo(self, outputs, conf_thresh, iou_thresh, orig_size):
        if not outputs or len(outputs) == 0:
            return []

        out = outputs[0]
        print(f"[DEBUG] Postprocess input shape: {out.shape}")

        # 维度处理
        if out.ndim == 3:
            if out.shape[1] == 5:          # (1, 5, N)
                out = out.transpose(0, 2, 1).reshape(-1, 5)
            elif out.shape[2] == 5:        # (1, N, 5)
                out = out.reshape(-1, 5)
            else:
                # 如果包含类别（如 84），取前5个
                out = out.transpose(0, 2, 1).reshape(-1, out.shape[1])
        elif out.ndim == 2:
            if out.shape[0] == 5:
                out = out.T
            if out.shape[1] > 5:
                out = out[:, :5]
        else:
            return []

        if out.shape[1] < 5:
            print(f"[ERROR] Unexpected output shape: {out.shape}")
            return []

        out = out.astype(np.float32)
        # sigmoid
        scores = 1.0 / (1.0 + np.exp(-out[:, 4]))
        valid_idx = np.where(scores >= conf_thresh)[0]
        if len(valid_idx) == 0:
            return []

        x_c = 1.0 / (1.0 + np.exp(-out[:, 0]))
        y_c = 1.0 / (1.0 + np.exp(-out[:, 1]))
        box_w = 1.0 / (1.0 + np.exp(-out[:, 2]))
        box_h = 1.0 / (1.0 + np.exp(-out[:, 3]))

        input_w, input_h = self.input_size
        x1 = (x_c - box_w / 2) * input_w
        y1 = (y_c - box_h / 2) * input_h
        x2 = (x_c + box_w / 2) * input_w
        y2 = (y_c + box_h / 2) * input_h

        scale_x = orig_size[0] / input_w
        scale_y = orig_size[1] / input_h

        boxes = []
        confidences = []
        for idx in valid_idx:
            bx1 = int(np.clip(x1[idx] * scale_x, 0, orig_size[0] - 1))
            by1 = int(np.clip(y1[idx] * scale_y, 0, orig_size[1] - 1))
            bx2 = int(np.clip(x2[idx] * scale_x, 0, orig_size[0] - 1))
            by2 = int(np.clip(y2[idx] * scale_y, 0, orig_size[1] - 1))
            if bx2 > bx1 and by2 > by1:
                boxes.append([bx1, by1, bx2, by2])
                confidences.append(float(scores[idx]))

        if not boxes:
            return []

        # NMS
        nms_boxes = [[b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in boxes]
        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences, conf_thresh, iou_thresh)
        if len(indices) == 0:
            return []

        final = []
        for i in indices.flatten():
            final.append({
                'box': boxes[i],
                'confidence': confidences[i],
                'class_id': 0
            })
        return final

    def release(self):
        if self.det_rknn:
            self.det_rknn.release()


# =============================
# 简易跟踪器（基于 IoU 匹配）
# =============================
class SimpleTracker:
    def __init__(self, track_buffer=30, match_thresh=0.5):
        self.tracks = {}
        self.next_id = 0
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh

    def update(self, detections):
        if not detections:
            for tid in list(self.tracks.keys()):
                self.tracks[tid]['lost'] += 1
            to_del = [tid for tid, t in self.tracks.items() if t['lost'] > self.track_buffer]
            for tid in to_del:
                del self.tracks[tid]
            return []

        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = list(self.tracks.keys())
        iou_matrix = np.zeros((len(unmatched_tracks), len(unmatched_dets)), dtype=np.float32)

        for i, tid in enumerate(unmatched_tracks):
            tx1, ty1, tx2, ty2 = self.tracks[tid]['box']
            tarea = (tx2 - tx1) * (ty2 - ty1)
            for j, didx in enumerate(unmatched_dets):
                dx1, dy1, dx2, dy2 = detections[didx]['box']
                darea = (dx2 - dx1) * (dy2 - dy1)
                ix1 = max(tx1, dx1); iy1 = max(ty1, dy1)
                ix2 = min(tx2, dx2); iy2 = min(ty2, dy2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    iou = inter / (tarea + darea - inter + 1e-8)
                    iou_matrix[i, j] = iou

        matched = []
        while True:
            if iou_matrix.size == 0:
                break
            max_iou = np.max(iou_matrix)
            if max_iou < self.match_thresh:
                break
            idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            tid_idx, det_idx = idx[0], idx[1]
            tid = unmatched_tracks[tid_idx]
            didx = unmatched_dets[det_idx]

            self.tracks[tid]['box'] = detections[didx]['box']
            self.tracks[tid]['lost'] = 0
            if detections[didx]['confidence'] > self.tracks[tid].get('max_conf', 0):
                self.tracks[tid]['max_conf'] = detections[didx]['confidence']
                self.tracks[tid]['best_box'] = detections[didx]['box']
            matched.append((tid, detections[didx]))

            iou_matrix = np.delete(iou_matrix, tid_idx, axis=0)
            iou_matrix = np.delete(iou_matrix, det_idx, axis=1)
            unmatched_tracks.pop(tid_idx)
            unmatched_dets.pop(det_idx)

        for didx in unmatched_dets:
            new_id = self.next_id
            self.next_id += 1
            self.tracks[new_id] = {
                'box': detections[didx]['box'],
                'lost': 0,
                'max_conf': detections[didx]['confidence'],
                'best_box': detections[didx]['box']
            }
            matched.append((new_id, detections[didx]))

        for tid in unmatched_tracks:
            self.tracks[tid]['lost'] += 1

        to_del = [tid for tid, t in self.tracks.items() if t['lost'] > self.track_buffer]
        for tid in to_del:
            del self.tracks[tid]

        active = []
        for tid, t in self.tracks.items():
            if t['lost'] <= self.track_buffer:
                active.append({
                    'id': tid,
                    'box': t['box'],
                    'confidence': t['max_conf'],
                    'best_box': t.get('best_box', t['box'])
                })
        return active


# =============================
# LBPH 人脸识别数据库（支持递归遍历所有子文件夹）
# =============================
class FaceDatabase:
    def __init__(self, recog_threshold=80.0):
        self.recog_threshold = recog_threshold
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.label_map = {}
        self.next_label = 0

    def load_known_faces(self, folder_path, augment_count=0, is_vip=False):
        """
        递归遍历 folder_path 及其所有子文件夹，加载所有图片文件。
        图片命名规则：姓名_编号.扩展名（编号从0开始），同一人可有多张。
        若文件名无下划线，则整个文件名（不含扩展名）作为姓名。
        """
        if not folder_path or not os.path.isdir(folder_path):
            return

        if augment_count > 0:
            transform = A.Compose([
                A.Rotate(limit=20, p=0.8),
                A.RandomScale(scale_limit=0.25, p=0.8),
                A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.8),
                A.HorizontalFlip(p=0.5),
                A.GaussNoise(var_limit=(10.0, 40.0), p=0.3),
            ])
        else:
            transform = None

        images = []
        labels = []

        # 递归遍历所有子目录
        for root, dirs, files in os.walk(folder_path):
            for filename in files:
                if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                base = os.path.splitext(filename)[0]
                name = base.split('_')[0] if '_' in base else base
                img_path = os.path.join(root, filename)
                img_bgr = cv2.imread(img_path)
                if img_bgr is None:
                    print(f"警告: 无法读取图片 {img_path}，已跳过")
                    continue

                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (100, 100))
                label = self._get_label(name, is_vip)
                images.append(gray)
                labels.append(label)

                if augment_count > 0:
                    for _ in range(augment_count):
                        augmented = transform(image=img_bgr)['image']
                        aug_gray = cv2.cvtColor(augmented, cv2.COLOR_BGR2GRAY)
                        aug_gray = cv2.resize(aug_gray, (100, 100))
                        images.append(aug_gray)
                        labels.append(label)

        if images:
            self.recognizer.train(images, np.array(labels, dtype=np.int32))
            print(f"已训练 {len(images)} 张样本，类别数: {len(self.label_map)}")

    def _get_label(self, name, is_vip):
        for label, (n, t) in self.label_map.items():
            if n == name:
                return label
        label = self.next_label
        self.next_label += 1
        ptype = 'vip' if is_vip else 'attendee'
        self.label_map[label] = (name, ptype)
        return label

    def recognize_face(self, face_img):
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (100, 100))
        label, confidence = self.recognizer.predict(gray)
        if confidence < self.recog_threshold and label in self.label_map:
            name, ptype = self.label_map[label]
            return name, ptype
        return None, None


# =============================
# 视频处理函数（完整功能）
# =============================
def process_video_track(video_path, engine, face_db,
                        confidence_threshold=0.5,
                        sample_interval=1,
                        save_strategy='best_end',
                        preview_out=PREVIEW_OUT,
                        flush_every=200,
                        track_loss_threshold=500,
                        track_buffer=30,
                        match_thresh=0.5,
                        duration=-1,
                        enable_mqtt=False,
                        mqtt_broker='localhost',
                        mqtt_port=1883,
                        mqtt_topic='face_detection',
                        vote_interval=1,
                        vote_threshold=0.5):
    assert save_strategy in ['first', 'best', 'best_end']

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return 0, 0, [], []

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 1e-6:
        fps = 25.0
        print("警告: 无法读取 FPS，使用回退值 25.0")

    preview_fps = max(fps / max(sample_interval, 1), 1.0)

    ret, frame0 = cap.read()
    if not ret:
        print("视频为空或无法读取第一帧")
        cap.release()
        return 0, 0, [], []
    H, W = frame0.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(preview_out, fourcc, preview_fps, (W, H))

    if save_strategy == 'first':
        record_path = RECORDS_TRACK_FIRST_PATH
    elif save_strategy == 'best':
        record_path = RECORDS_TRACK_BEST_PATH
    else:
        record_path = RECORDS_TRACK_BEST_END_PATH

    header = "人脸ID,TrackID,时间(HH:MM:SS),时间戳(秒),置信度,图片路径,帧号"
    append_records_header_if_needed(record_path, header)

    face_id_counter = 0
    saved_count = 0
    total_face_count = 0
    attendee_set = set()
    vip_set = set()

    saved_tracks_first = set()
    best_cache = {}
    best_end_cache = {}
    lost_counter = {}
    previous_active_ids = set()
    track_votes = {}

    frame_count = 0
    pending_records = []
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc=f"Track({save_strategy}) 模式")

    tracker = SimpleTracker(track_buffer=track_buffer, match_thresh=match_thresh)

    def decide_identity(votes):
        if not votes:
            return None, None
        from collections import Counter
        counter = Counter(votes)
        most_common = counter.most_common(1)[0]
        name, ptype = most_common[0]
        total = sum(counter.values())
        ratio = most_common[1] / total
        if ratio >= vote_threshold:
            return name, ptype
        return None, None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            pbar.update(1)

            timestamp = frame_count / fps
            if duration > 0 and timestamp > duration:
                break

            if frame_count % sample_interval != 0:
                frame_count += 1
                continue

            time_str = hms_str(timestamp)

            # 1. 检测
            dets = engine.detect(frame, conf_threshold=confidence_threshold)
            detections = [{'box': d['box'], 'confidence': d['confidence']} for d in dets]

            # 2. 跟踪
            active_tracks = tracker.update(detections)
            current_active_ids = {t['id'] for t in active_tracks}

            # 3. best_end 丢失处理
            if save_strategy == 'best_end':
                for tid in (previous_active_ids - current_active_ids):
                    lost_counter[tid] = lost_counter.get(tid, 0) + 1
                for tid in current_active_ids:
                    lost_counter[tid] = 0

                to_remove = []
                for tid, loss_cnt in lost_counter.items():
                    if loss_cnt >= track_loss_threshold:
                        if tid in track_votes:
                            name, ptype = decide_identity(track_votes[tid])
                            if name is not None:
                                if ptype == 'attendee':
                                    attendee_set.add(name)
                                elif ptype == 'vip':
                                    vip_set.add(name)
                            del track_votes[tid]
                        if tid in best_end_cache:
                            entry = best_end_cache.pop(tid)
                            final_face_id = face_id_counter
                            face_id_counter += 1
                            filename = os.path.join(OUTPUT_DIR, f"face_{final_face_id:05d}_track{tid}_BEST_END.jpg")
                            if save_image(entry['face_img'], filename):
                                saved_count += 1
                                pending_records.append({
                                    'face_id': final_face_id,
                                    'track_id': tid,
                                    'time': entry['time'],
                                    'timestamp': entry['timestamp'],
                                    'confidence': entry['confidence'],
                                    'image_path': filename,
                                    'frame_count': entry['frame_count']
                                })
                        to_remove.append(tid)
                for tid in to_remove:
                    del lost_counter[tid]

            # 4. 处理每个轨迹
            saved_flags = [False] * len(active_tracks)
            for idx, track in enumerate(active_tracks):
                tid = track['id']
                box = track['box']
                x1, y1, x2, y2 = [int(v) for v in box]
                conf = track['confidence']

                clipped = safe_clip_box(x1, y1, x2, y2, W, H)
                if clipped is None:
                    continue
                cx1, cy1, cx2, cy2 = clipped
                face_img = frame[cy1:cy2, cx1:cx2]
                if face_img.size == 0 or face_img.shape[0] < 5 or face_img.shape[1] < 5:
                    continue

                total_face_count += 1

                # 识别（按 vote_interval）
                if frame_count % vote_interval == 0:
                    name, ptype = face_db.recognize_face(face_img)
                    if name is not None:
                        track_votes.setdefault(tid, []).append((name, ptype))

                # 保存策略
                if save_strategy == 'first':
                    if tid not in saved_tracks_first:
                        filename = os.path.join(
                            OUTPUT_DIR,
                            f"face_{face_id_counter:05d}_track{tid}_t_{time_str.replace(':', '-')}_f{frame_count}_c{conf:.2f}.jpg"
                        )
                        if save_image(face_img, filename):
                            saved_flags[idx] = True
                            saved_count += 1
                            pending_records.append({
                                'face_id': face_id_counter,
                                'track_id': tid,
                                'time': time_str,
                                'timestamp': timestamp,
                                'confidence': conf,
                                'image_path': filename,
                                'frame_count': frame_count
                            })
                            face_id_counter += 1
                            saved_tracks_first.add(tid)

                elif save_strategy == 'best':
                    entry = best_cache.get(tid)
                    if entry is None or conf > entry['confidence']:
                        filename = os.path.join(OUTPUT_DIR, f"face_{tid}_BEST.jpg")
                        if save_image(face_img, filename):
                            saved_flags[idx] = True
                            best_cache[tid] = {
                                'face_id': tid,
                                'track_id': tid,
                                'time': time_str,
                                'timestamp': timestamp,
                                'confidence': conf,
                                'image_path': filename,
                                'frame_count': frame_count
                            }

                else:  # best_end
                    entry = best_end_cache.get(tid)
                    if entry is None or conf > entry['confidence']:
                        best_end_cache[tid] = {
                            'face_id': None,
                            'track_id': tid,
                            'time': time_str,
                            'timestamp': timestamp,
                            'confidence': conf,
                            'frame_count': frame_count,
                            'face_img': deepcopy(face_img)
                        }
                        saved_flags[idx] = True

            # 5. 预览
            xyxy_list = [t['box'] for t in active_tracks]
            ids_list = [t['id'] for t in active_tracks]
            confs_list = [t['confidence'] for t in active_tracks]
            preview = draw_preview(frame, xyxy_list, ids_list, confs_list, saved_flags, time_str)
            vw.write(preview)

            if save_strategy in ('first', 'best_end') and len(pending_records) >= flush_every:
                append_records(record_path, pending_records)
                pending_records.clear()

            previous_active_ids = current_active_ids
            frame_count += 1

        # 收尾
        for tid, votes in track_votes.items():
            name, ptype = decide_identity(votes)
            if name is not None:
                if ptype == 'attendee':
                    attendee_set.add(name)
                elif ptype == 'vip':
                    vip_set.add(name)

        if save_strategy == 'first':
            if pending_records:
                append_records(record_path, pending_records)

        elif save_strategy == 'best':
            if best_cache:
                best_records = []
                for tid, entry in best_cache.items():
                    final_face_id = face_id_counter
                    face_id_counter += 1
                    new_filename = os.path.join(OUTPUT_DIR, f"face_{final_face_id:05d}_track{tid}_BEST.jpg")
                    if os.path.exists(entry['image_path']):
                        os.rename(entry['image_path'], new_filename)
                    entry['face_id'] = final_face_id
                    entry['image_path'] = new_filename
                    best_records.append(entry)
                saved_count = len(best_records)
                append_records(record_path, best_records)

        else:  # best_end
            for tid, entry in best_end_cache.items():
                final_face_id = face_id_counter
                face_id_counter += 1
                filename = os.path.join(OUTPUT_DIR, f"face_{final_face_id:05d}_track{tid}_BEST_END.jpg")
                if save_image(entry['face_img'], filename):
                    saved_count += 1
                    pending_records.append({
                        'face_id': final_face_id,
                        'track_id': tid,
                        'time': entry['time'],
                        'timestamp': entry['timestamp'],
                        'confidence': entry['confidence'],
                        'image_path': filename,
                        'frame_count': entry['frame_count']
                    })
            if pending_records:
                unique_records = {}
                for rec in pending_records:
                    tid = rec['track_id']
                    if tid not in unique_records or rec['confidence'] > unique_records[tid]['confidence']:
                        unique_records[tid] = rec
                final_records = list(unique_records.values())
                append_records(record_path, final_records)

    finally:
        pbar.close()
        cap.release()
        vw.release()

    print(f"Track 模式完成! 策略: {save_strategy}")
    print(f"共保存 {saved_count} 张人脸；预览已导出到 {preview_out}")
    print(f"视频中检测到人脸总个数（以人脸ID为准）: {saved_count}")
    print(f"考勤人员出现: {sorted(attendee_set) if attendee_set else '无'}")
    print(f"VIP客户出现: {sorted(vip_set) if vip_set else '无'}")

    if enable_mqtt:
        payload = json.dumps({
            "total_faces": saved_count,
            "attendees": list(attendee_set),
            "vips": list(vip_set)
        })
        publish_mqtt(mqtt_broker, mqtt_port, mqtt_topic, payload)

    return saved_count, total_face_count, list(attendee_set), list(vip_set)


# =============================
# 纯检测模式
# =============================
def process_video_detect(video_path, engine,
                         confidence_threshold=0.5,
                         sample_interval=3,
                         flush_every=200,
                         duration=-1):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 1e-6:
        fps = 25.0
        print("警告: 无法读取 FPS，使用回退值 25.0")

    print(f"视频FPS: {fps}")
    print(f"总帧数: {total_frames}")
    print(f"采样间隔: 每 {sample_interval} 帧取 1 帧")

    append_records_header_if_needed(
        RECORDS_DET_PATH,
        "人脸ID,TrackID(无),时间(HH:MM:SS),时间戳(秒),置信度,图片路径,帧号"
    )

    all_face_count = 0
    total_detected = 0
    frame_count = 0
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="检测模式: 处理视频")
    pending_records = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            pbar.update(1)

            timestamp = frame_count / fps
            if duration > 0 and timestamp > duration:
                break

            if frame_count % sample_interval != 0:
                frame_count += 1
                continue

            dets = engine.detect(frame, conf_threshold=confidence_threshold)
            if dets:
                total_detected += len(dets)
                for det in dets:
                    x1, y1, x2, y2 = det['box']
                    conf = det['confidence']
                    clipped = safe_clip_box(x1, y1, x2, y2, frame.shape[1], frame.shape[0])
                    if clipped is None:
                        continue
                    cx1, cy1, cx2, cy2 = clipped
                    face_img = frame[cy1:cy2, cx1:cx2]
                    if face_img.size == 0 or face_img.shape[0] < 5 or face_img.shape[1] < 5:
                        continue

                    time_str = hms_str(timestamp)
                    face_filename = os.path.join(
                        OUTPUT_DIR,
                        f"face_{all_face_count:05d}_t_{time_str.replace(':', '-')}_f{frame_count}_c{conf:.2f}.jpg"
                    )
                    if save_image(face_img, face_filename):
                        pending_records.append({
                            'face_id': all_face_count,
                            'track_id': -1,
                            'time': time_str,
                            'timestamp': timestamp,
                            'confidence': conf,
                            'image_path': face_filename,
                            'frame_count': frame_count
                        })
                        all_face_count += 1

                if len(pending_records) >= flush_every:
                    append_records(RECORDS_DET_PATH, pending_records)
                    pending_records.clear()

            frame_count += 1

        if pending_records:
            append_records(RECORDS_DET_PATH, pending_records)

    finally:
        pbar.close()
        cap.release()

    print(f"检测模式完成! 共保存 {all_face_count} 张人脸，总检测到人脸数: {total_detected}")
    return all_face_count, total_detected


# =============================
# 主函数
# =============================
def main():
    parser = argparse.ArgumentParser(description='RV1126 NPU 人脸检测识别 (YOLOv11n RKNN + LBPH)')
    parser.add_argument('--video', type=str, default='../data/1.mp4', help='输入视频路径')
    parser.add_argument('--mode', type=str, choices=['detect', 'track'], default='track', help='运行模式')
    parser.add_argument('--conf', type=float, default=0.5, help='检测置信度阈值')
    parser.add_argument('--sample-interval', type=int, default=3, help='采样间隔')
    parser.add_argument('--batch-size', type=int, default=8, help='detect 模式批量大小（仅保留，未使用）')
    parser.add_argument('--flush-every', type=int, default=200, help='记录批量写入大小')
    parser.add_argument('--save-strategy', type=str, choices=['first', 'best', 'best_end'], default='best_end',
                        help='track 去重保存策略')
    parser.add_argument('--preview-out', type=str, default=PREVIEW_OUT, help='预览视频输出路径')
    parser.add_argument('--track-loss-threshold', type=int, default=500,
                        help='best_end 策略下，连续丢失多少采样帧后认为轨迹结束')
    parser.add_argument('--csv-action', type=str, choices=['append', 'clear'], default='clear',
                        help='CSV文件处理方式')
    parser.add_argument('--img-action', type=str, choices=['keep', 'clear'], default='clear',
                        help='图片文件夹处理方式')
    parser.add_argument('--track-buffer', type=int, default=30,
                        help='跟踪器保留丢失轨迹的最大帧数')
    parser.add_argument('--match-thresh', type=float, default=0.5,
                        help='跟踪器 IoU 匹配阈值')
    parser.add_argument('--duration', type=float, default=-1,
                        help='处理视频时长（秒），-1 表示全部')
    parser.add_argument('--known-attendees', type=str, default='../attendees',
                        help='考勤人员图片文件夹路径')
    parser.add_argument('--known-vips', type=str, default='../vips',
                        help='VIP客户图片文件夹路径')
    parser.add_argument('--enable-mqtt', action='store_true',
                        help='是否启用MQTT推送')
    parser.add_argument('--mqtt-broker', type=str, default='localhost',
                        help='MQTT Broker地址')
    parser.add_argument('--mqtt-port', type=int, default=1883,
                        help='MQTT端口')
    parser.add_argument('--mqtt-topic', type=str, default='face_attendance',
                        help='MQTT发布主题')
    parser.add_argument('--augment-count', type=int, default=10,
                        help='每张已知人脸图片生成的增强版本数量（0表示不增强）')
    parser.add_argument('--recog-threshold', type=float, default=80.0,
                        help='LBPH 识别距离阈值（越小越严格，建议 60~100）')
    parser.add_argument('--vote-interval', type=int, default=1,
                        help='对同一轨迹进行人脸识别的帧间隔（1表示每帧识别）')
    parser.add_argument('--vote-threshold', type=float, default=0.5,
                        help='投票比例阈值，只有得票率超过该值才确定身份')
    parser.add_argument('--det-model', type=str, required=True,
                        help='YOLOv11n 检测模型的 RKNN 文件路径')
    parser.add_argument('--output-action', type=str, choices=['clear', 'keep'], default='clear',
                        help='outputs 文件夹处理方式：clear=清空并重建，keep=保留')

    args = parser.parse_args()

    # 处理 output-action
    if args.output_action == 'clear':
        if os.path.exists(OUTPUT_DIR):
            shutil.rmtree(OUTPUT_DIR)
            print(f"已清空输出目录: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"重建输出目录: {OUTPUT_DIR}")
    else:
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    handle_img_action(args.img_action)
    handle_csv_action(
        csv_action=args.csv_action,
        detect_mode=(args.mode == 'detect'),
        track_strategy=args.save_strategy if args.mode == 'track' else None
    )

    # 初始化 NPU 引擎
    print("初始化 NPU 推理引擎...")
    engine = NPUInferenceEngine(args.det_model)

    # 初始化人脸数据库
    face_db = FaceDatabase(recog_threshold=args.recog_threshold)
    face_db.load_known_faces(args.known_attendees, augment_count=args.augment_count, is_vip=False)
    face_db.load_known_faces(args.known_vips, augment_count=args.augment_count, is_vip=True)

    start_time = time.time()

    if args.mode == 'detect':
        saved_count, total_detected = process_video_detect(
            args.video, engine,
            confidence_threshold=args.conf,
            sample_interval=args.sample_interval,
            flush_every=args.flush_every,
            duration=args.duration
        )
        print(f"检测到人脸总个数: {total_detected}")
        if args.enable_mqtt:
            payload = json.dumps({
                "total_faces": total_detected,
                "attendees": [],
                "vips": []
            })
            publish_mqtt(args.mqtt_broker, args.mqtt_port, args.mqtt_topic, payload)
    else:
        saved_count, total_face_count, attendee_list, vip_list = process_video_track(
            args.video, engine, face_db,
            confidence_threshold=args.conf,
            sample_interval=args.sample_interval,
            save_strategy=args.save_strategy,
            preview_out=args.preview_out,
            flush_every=args.flush_every,
            track_loss_threshold=args.track_loss_threshold,
            track_buffer=args.track_buffer,
            match_thresh=args.match_thresh,
            duration=args.duration,
            enable_mqtt=args.enable_mqtt,
            mqtt_broker=args.mqtt_broker,
            mqtt_port=args.mqtt_port,
            mqtt_topic=args.mqtt_topic,
            vote_interval=args.vote_interval,
            vote_threshold=args.vote_threshold
        )

    elapsed = time.time() - start_time
    print(f"处理时间: {elapsed:.2f} 秒")

    engine.release()


if __name__ == "__main__":
    main()
